import os, json, threading, re
import numpy as np
import redis
from sklearn.metrics.pairwise import cosine_similarity

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))

CHANNELS = {
    "r1_in":  "concept_extracted",
    "r1_out": "relation_scored",
    "r2_in":  "peer_relation",
    "r2_out": "relation_adjusted",
    "task":   "task_plan",
}
CACHE_KEY = "relation_last_results"

# Goal-leaning relations (kept) + NEW whitelist with weights
GOAL_RELS = {"MotivatedByGoal", "Desires", "UsedFor", "Causes", "CausesDesire", "HasSubevent"}
REL_WHITELIST_WEIGHTS = {
    "IsA": 0.7,
    "PartOf": 0.6,
    "UsedFor": 0.6,
    "AtLocation": 0.4,
    "Causes": 0.9,
    "HasSubevent": 0.9,
    "Prevents": 0.5,
    "Desires": 0.5,
    "CausesDesire": 0.5,
    "RelatedTo": 0.3,
}

GOAL_BOOST = float(os.getenv("REL_GOAL_BOOST", "1.10"))
GOAL_PENAL = float(os.getenv("REL_GOAL_PENAL", "0.80"))

r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=0, decode_responses=True)
planner_active = {"relation": True}  # permissive default

# ---------------- helpers ----------------
def _concept_list(extraction):
    items = extraction.get("concepts", [])
    labels = [it["concept"] if isinstance(it, dict) else it for it in items]
    ids    = [it.get("concept_id", it["concept"]) if isinstance(it, dict) else it for it in items]
    emb = np.array(extraction.get("concept_embeddings", []), dtype=float)
    return labels, ids, emb

_SENT_SPLIT_RE = re.compile(r'(?<=[\.\?\!])\s+(?=[A-Z0-9"“(])')

def _parse_block_for_options(extraction_text: str):
    """
    Pull back Options {A..D} from the combined block ConceptAgent emitted.
    Robust to missing sections.
    """
    text = extraction_text or ""
    o_idx = text.find("Options:")
    options = {}
    if o_idx != -1:
        opt_block = text[o_idx + len("Options:"):].strip().splitlines()
        for line in opt_block:
            s = line.strip()
            if not s:
                continue
            if len(s) >= 3 and s[0] in "ABCD" and s[1] in {".", ")"}:
                label = s[0]
                rest = s[2:].lstrip(". ").strip()
                options[label] = rest
    return options

def _tokenize_lower(s: str):
    return re.findall(r"[A-Za-z0-9]+", s.lower())

def _option_alignment(option_text: str, concept_surface: str, rel_tails: list):
    """
    Simple lemma-ish overlap: if any token from the option appears in the
    concept surface or any ConceptNet tail text, mark alignment.
    """
    if not option_text:
        return 0
    opt_tokens = set(_tokenize_lower(option_text))
    if not opt_tokens:
        return 0
    if opt_tokens & set(_tokenize_lower(concept_surface)):
        return 1
    for _, tail in rel_tails:
        if opt_tokens & set(_tokenize_lower(tail)):
            return 1
    return 0

def _rel_density(rels: list):
    """
    Weighted sum over whitelisted relations; ignore others.
    rels is a list of (rel_label, tail_label).
    Returns (density_value, snippets_for_reason)
    """
    density = 0.0
    # Keep up to two compact text snippets for the LLM
    snippets = []
    for rel, tail in rels:
        w = REL_WHITELIST_WEIGHTS.get(rel)
        if w:
            density += w
            if len(snippets) < 2:
                # Compact “X Rel Y” textualization is constructed later with the concept surface
                snippets.append((rel, tail))
    return density, snippets

# ---------------- round 1 ----------------
def run_r1(extraction):
    if not planner_active.get("relation", True):
        return None

    sent_emb = np.array(extraction.get("sentence_embedding", []), dtype=float)
    labels, ids, c_emb = _concept_list(extraction)
    relations_map = extraction.get("conceptnet_relations", {}) or {}
    if sent_emb.size == 0 or c_emb.size == 0 or len(labels) == 0:
        return []

    # Keep your cosine-to-concepts signal
    sims = cosine_similarity([sent_emb], c_emb)[0]

    # Compute rel_density for each concept
    rel_densities = []
    reasons_snippets = {}
    for lbl in labels:
        rels = relations_map.get(lbl, [])
        dens, snips = _rel_density(rels)
        rel_densities.append(dens)
        reasons_snippets[lbl] = snips

    max_density = max(rel_densities) if rel_densities else 1.0
    if max_density <= 0:
        max_density = 1.0

    # Pull options for option-aware alignment
    options = _parse_block_for_options(extraction.get("input", ""))

    results = []
    for i, (lbl, cid) in enumerate(zip(labels, ids)):
        rels = relations_map.get(lbl, [])
        conceptnet_goals = [t for rel, t in rels if rel in GOAL_RELS]

        # Normalize relation strength per-example
        rel_norm = (rel_densities[i] / max_density) if max_density > 0 else 0.0

        # Score blend: relation density dominates in RelationAgent
        score = 0.3 * float(sims[i]) + 0.7 * float(rel_norm)
        score = round(score, 4)

        # Option alignment flags
        align = {
            o: _option_alignment(options.get(o, ""), lbl, rels) for o in ("A", "B", "C", "D")
        }

        # Build compact CN reason, e.g., “(From CN: X Causes Y; Y UsedFor Z)”
        snips = reasons_snippets.get(lbl, [])
        cn_bits = []
        if snips:
            # stitch up to 2 edges
            for rel_label, tail in snips[:2]:
                cn_bits.append(f"{lbl} {rel_label} {tail}")
        cn_reason = f"(From CN: {'; '.join(cn_bits)})" if cn_bits else "(From CN: no strong edges)"

        results.append({
            "agent": "RelationAgent",
            "concept": lbl,
            "concept_id": cid,
            "score": score,
            "original_score": score,
            "confidence_delta": 0.0,
            "inferred_goals": conceptnet_goals,
            "relation_count": int(len(rels)),
            # NEW fields
            "rel_density": float(rel_densities[i]),
            "rel_density_norm": float(rel_norm),
            "option_alignment": align,     # {A:0/1, B:0/1, C:0/1, D:0/1}
            "cn_reason": cn_reason,        # short natural-language snippet
            # Explanations (human-readable)
            "explanation": (
                f"Relation density (weighted whitelist) normalized={rel_norm:.2f}; "
                f"sentence similarity={sims[i]:.2f}; ConceptNet edges={len(rels)}."
            ),
            "reason": "Initial relation-centric score with option-aware alignment and compact CN rationale."
        })

    return results

# ---------------- round 2 (unchanged) ----------------
def adjust_with_peer(peer_data, own_results):
    peer_goals = {}
    for it in peer_data:
        cid = it.get("concept_id", it.get("concept"))
        peer_goals[cid] = set(it.get("inferred_goals", []) or [])

    for item in own_results:
        cid = item.get("concept_id", item.get("concept"))
        own = set(item.get("inferred_goals", []) or [])
        peer = peer_goals.get(cid, set())

        original = item.get("original_score", item["score"])
        new = original
        suffix = ""

        if own and peer and (own & peer):
            new *= GOAL_BOOST
            suffix = " Boosted for goal agreement."
        elif not own and not peer:
            new *= GOAL_PENAL
            suffix = " Penalized due to missing goals in both agents."
        else:
            suffix = " No goal consensus."

        new = round(new, 4)
        delta = round(new - original, 4)
        item["score"] = new
        item["confidence_delta"] = delta
        item["explanation"] += suffix + f" Confidence delta: {delta}."
        item["reason"] = (
            f"{cid} gained confidence (+{delta}) after peer alignment"
            if delta > 0.05 else
            f"{cid} dropped confidence ({delta}) due to disagreement"
            if delta < -0.05 else
            f"{cid} confidence stable after peer feedback."
        )
    return own_results

# ---------------- listeners ----------------
def r1_listener():
    pub = r.pubsub(ignore_subscribe_messages=True)
    pub.subscribe(CHANNELS["r1_in"], CHANNELS["task"])
    print(f"[RelationAgent] Subscribed to {CHANNELS['r1_in']} and {CHANNELS['task']}")
    for msg in pub.listen():
        ch, data = msg.get("channel"), msg.get("data")
        if isinstance(ch, bytes): ch = ch.decode()
        if isinstance(data, bytes): data = data.decode()

        if ch == CHANNELS["task"]:
            try:
                plan = json.loads(data)
                agents = plan.get("planned_agents", [])
                planner_active["relation"] = (not agents) or ("all" in agents) or ("relation" in agents)
                print(f"[RelationAgent] Planner active? {planner_active['relation']}")
            except Exception:
                pass
            continue

        try:
            extraction = json.loads(data)
            res = run_r1(extraction) or []
            r.set(CACHE_KEY, json.dumps(res))
            r.publish(CHANNELS["r1_out"], json.dumps(res))
            print(f"[RelationAgent] Published Round-1 scores: {len(res)} items")
        except Exception as e:
            print("[RelationAgent] Round-1 error:", e)

def r2_listener():
    pub = r.pubsub(ignore_subscribe_messages=True)
    pub.subscribe(CHANNELS["r2_in"])
    print(f"[RelationAgent] Subscribed to {CHANNELS['r2_in']}")
    for msg in pub.listen():
        data = msg.get("data")
        if isinstance(data, bytes): data = data.decode()
        try:
            peer = json.loads(data)
            cached = r.get(CACHE_KEY)
            if not cached:
                print("[RelationAgent] ⚠ No cached R1 data.")
                continue
            own = json.loads(cached)
            adj = adjust_with_peer(peer, own)
            r.publish(CHANNELS["r2_out"], json.dumps(adj))
            print(f"[RelationAgent] Published Round-2 adjusted scores ({len(adj)})")
        except Exception as e:
            print("[RelationAgent] Round-2 error:", e)

if __name__ == "__main__":
    t1 = threading.Thread(target=r1_listener, daemon=True)
    t2 = threading.Thread(target=r2_listener, daemon=True)
    t1.start(); t2.start()
    t1.join(); t2.join()
