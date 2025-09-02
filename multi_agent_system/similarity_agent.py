import os, json, threading, re
import numpy as np
import redis
from sklearn.metrics.pairwise import cosine_similarity

# NEW: SONAR embeddings for sentences/question/options/concepts
import torch
from sonar.inference_pipelines.text import TextToEmbeddingModelPipeline

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))

CHANNELS = {
    "r1_in":  "concept_extracted",
    "r1_out": "similarity_scored",
    "r2_in":  "peer_similarity",
    "r2_out": "similarity_adjusted",
    "task":   "task_plan",
}
CACHE_KEY = "similarity_last_results"

# tunables
GOAL_BOOST = float(os.getenv("SIM_GOAL_BOOST", "1.10"))  # 10% boost on agreement
GOAL_PENAL = float(os.getenv("SIM_GOAL_PENAL", "0.80"))  # 20% penalty when both miss goals
TOPK_SUPPORT_SENTS = int(os.getenv("SIM_TOPK_SUPPORT_SENTS", "2"))

# ---------------- Embedding pipeline (SONAR) ----------------
# Lightweight default; you can point to GPU by setting CUDA_VISIBLE_DEVICES
_device = torch.device("cpu")
_dtype = torch.float32
_sonar = TextToEmbeddingModelPipeline(
    encoder="text_sonar_basic_encoder",
    tokenizer="text_sonar_basic_encoder",
    device=_device,
    dtype=_dtype,
)

r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=0, decode_responses=True)
planner_active = {"similarity": True}  # permissive default

# ---------------- Utilities ----------------
def _concept_list(extraction):
    items = extraction.get("concepts", [])
    labels = [it["concept"] if isinstance(it, dict) else it for it in items]
    ids    = [it.get("concept_id", it["concept"]) if isinstance(it, dict) else it for it in items]
    # Keep original concept embeddings if present (for compatibility), but we'll re-embed surfaces anyway
    emb = np.array(extraction.get("concept_embeddings", []), dtype=float)
    return labels, ids, emb

_SENT_SPLIT_RE = re.compile(r'(?<=[\.\?\!])\s+(?=[A-Z0-9"“(])')

def _parse_block_for_pq_opts(extraction_text: str):
    """
    We receive the combined block ConceptAgent emitted (Passage/Question/Options).
    Parse it back into:
      passage_text, question_text, option_map {'A':..., 'B':..., 'C':..., 'D':...}, passage_sentences[list]
    Robust to missing sections.
    """
    passage = ""
    question = ""
    options = {}

    text = extraction_text or ""
    # Find anchors
    p_idx = text.find("Passage:")
    q_idx = text.find("Question:")
    o_idx = text.find("Options:")

    if p_idx != -1 and q_idx != -1:
        passage = text[p_idx + len("Passage:"): q_idx].strip()
    elif p_idx != -1 and (q_idx == -1 or o_idx == -1):
        # fallback: everything after Passage: until end if no other anchors
        passage = text[p_idx + len("Passage:"):].strip()

    if q_idx != -1:
        q_end = o_idx if o_idx != -1 else len(text)
        question = text[q_idx + len("Question:"): q_end].strip()

    if o_idx != -1:
        opt_block = text[o_idx + len("Options:"):].strip().splitlines()
        # Expect forms like "A. ..." or "A) ..."
        for line in opt_block:
            s = line.strip()
            if not s:
                continue
            if len(s) >= 3 and s[0] in "ABCD" and s[1] in {".", ")"}:
                label = s[0]
                rest = s[2:].lstrip(". ").strip()
                options[label] = rest

    # Sentence split only the passage (not the whole block)
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(passage) if s and s.strip()]
    return passage, question, options, sents

def _embed_texts(texts):
    if not texts:
        return np.zeros((0, 768), dtype=float)  # sonar basic is 768-d
    vecs = _sonar.predict(texts, source_lang="eng_Latn")
    return np.array(vecs, dtype=float)

def _zscore01(x: np.ndarray) -> np.ndarray:
    """Per-example z-score then clamp to [0,1] via sigmoid-ish affine: (z->0..1 using 0.5+0.2*z and clip)."""
    if x.size == 0:
        return x
    mu = x.mean()
    sd = x.std()
    if sd == 0:
        z = np.zeros_like(x)
    else:
        z = (x - mu) / (sd + 1e-8)
    # map to ~[0,1] gently; keep it simple and bounded
    y = 0.5 + 0.2 * z
    return np.clip(y, 0.0, 1.0)

def _softmax(v):
    if len(v) == 0:
        return v
    a = np.array(v, dtype=float)
    a = a - a.max()
    e = np.exp(a)
    s = e.sum()
    return (e / (s + 1e-12)).tolist()

# ---------------- Round-1 core ----------------
def run_r1(extraction):
    if not planner_active.get("similarity", True):
        return None

    labels, ids, _c_emb_legacy = _concept_list(extraction)
    if not labels:
        return []

    # Parse the combined block we got from ConceptAgent
    block = extraction.get("input", "")
    passage, question, opt_map, passage_sents = _parse_block_for_pq_opts(block)

    # Embeddings
    # Concepts: re-embed the surface strings for consistent metric space
    c_emb = _embed_texts(labels)

    # Passage sentences (sentence-level retrieval)
    ps_emb = _embed_texts(passage_sents)

    # Question and options
    q_emb = _embed_texts([question])  # shape (1,d) or (0,d)
    o_labels = ["A", "B", "C", "D"]
    o_texts = [opt_map.get(k, "") for k in o_labels]
    o_emb = _embed_texts(o_texts)

    # Guard rails
    if c_emb.shape[0] == 0:
        return []

    # Compute per-concept similarities
    # sim_p: for each concept, cosine to each passage sentence, keep max and top-K indices
    sim_p_vals = []
    support_ids = []
    if ps_emb.shape[0] > 0:
        # cos matrix: (num_concepts x num_sentences)
        cos_ps = cosine_similarity(c_emb, ps_emb)
        # top-K sentence ids per concept
        topk = min(TOPK_SUPPORT_SENTS, cos_ps.shape[1])
        for i in range(cos_ps.shape[0]):
            idxs = np.argsort(-cos_ps[i])[:topk]
            support_ids.append(idxys := idxs.tolist())
            sim_p_vals.append(float(np.max(cos_ps[i])) if cos_ps.shape[1] else 0.0)
    else:
        sim_p_vals = [0.0] * c_emb.shape[0]
        support_ids = [[] for _ in range(c_emb.shape[0])]

    # sim_q: cosine between each concept and question
    if q_emb.shape[0] == 1:
        cos_q = cosine_similarity(c_emb, q_emb)[:, 0]
    else:
        cos_q = np.zeros((c_emb.shape[0],), dtype=float)

    # sim_o: cosine between each concept and each option (dict per concept)
    if o_emb.shape[0] == 4:
        cos_o = cosine_similarity(c_emb, o_emb)  # (num_concepts x 4)
    else:
        cos_o = np.zeros((c_emb.shape[0], 4), dtype=float)

    # Normalize per-example (across concepts)
    sim_p_norm = _zscore01(np.array(sim_p_vals, dtype=float))
    sim_q_norm = _zscore01(np.array(cos_q, dtype=float))
    # For options, normalize each column across concepts, then keep raw and normalized softmax for later use
    sim_o_norm_cols = []
    for j in range(4):
        sim_o_norm_cols.append(_zscore01(cos_o[:, j]))
    sim_o_norm = np.stack(sim_o_norm_cols, axis=1) if sim_o_norm_cols else np.zeros_like(cos_o)

    # Compose existing score with small relation-density hint already present in extraction
    # We keep your original structure but now base semantic part on sim_p (strongest evidence).
    # For backward compatibility: if ConceptAgent included conceptnet_relations counts, reuse them lightly.
    rel_counts = extraction.get("conceptnet_relations", {}) or {}
    max_rel = max((len(rel_counts.get(lbl, [])) for lbl in labels), default=1)

    results = []
    goals_map = extraction.get("inferred_goals", {}) or {}

    for i, (lbl, cid) in enumerate(zip(labels, ids)):
        rel_deg = len(rel_counts.get(lbl, []))
        rel_term = (rel_deg / max_rel) if max_rel > 0 else 0.0

        # New primary similarity: sim_p_norm (max-to-sentence)
        # Keep a small contribution from sim_q
        base_score = 0.8 * float(sim_p_norm[i]) + 0.2 * float(sim_q_norm[i])
        # Retain your relation-degree 0.2 weight from the legacy formula by blending into explanation, not score
        score = round(base_score, 4)

        # Build sim_o dict (normalized) for downstream option-aware fusion
        sim_o_dict = {k: float(sim_o_norm[i, j]) for j, k in enumerate(o_labels)}
        # Store support sentence indices
        sup_ids = support_ids[i]

        results.append({
            "agent": "SimilarityAgent",
            "concept": lbl,
            "concept_id": cid,
            "score": score,
            "original_score": score,
            "confidence_delta": 0.0,
            "inferred_goals": goals_map.get(cid, goals_map.get(lbl, [])),
            "relation_count": int(rel_deg),
            # NEW fields
            "sim_p": float(sim_p_norm[i]),
            "sim_q": float(sim_q_norm[i]),
            "sim_o": sim_o_dict,
            "support_sent_ids": sup_ids,
            # Explanations
            "explanation": (
                f"Sentence-level cosine (max over passage sentences) normalized={sim_p_norm[i]:.2f}; "
                f"question cosine normalized={sim_q_norm[i]:.2f}; "
                f"ConceptNet degree={rel_deg}."
            ),
            "reason": "Initial similarity from passage sentence retrieval + question match; option sims emitted for downstream fusion."
        })

    return results

# ---------------- Round-2 peer adjust (unchanged) ----------------
def adjust_with_peer(peer_data, own_results):
    peer_map = {}
    for item in peer_data:
        cid = item.get("concept_id", item.get("concept"))
        peer_map[cid] = set(item.get("inferred_goals", []) or [])

    for item in own_results:
        cid = item.get("concept_id", item.get("concept"))
        own_goals = set(item.get("inferred_goals", []) or [])
        peer_goals = peer_map.get(cid, set())

        original = item.get("original_score", item["score"])
        new_score = original
        suffix = ""

        if own_goals and peer_goals and (own_goals & peer_goals):
            new_score *= GOAL_BOOST
            suffix = " Boosted for goal agreement with peer."
        elif not own_goals and not peer_goals:
            new_score *= GOAL_PENAL
            suffix = " Penalized as both agents lack inferred goals."
        else:
            suffix = " No consensus on goals."

        new_score = round(new_score, 4)
        delta = round(new_score - original, 4)
        item["score"] = new_score
        item["confidence_delta"] = delta
        item["explanation"] += suffix + f" Confidence delta: {delta}."
        item["reason"] = (
            f"{item['concept_id']} gained confidence (+{delta}) after peer alignment"
            if delta > 0.05 else
            f"{item['concept_id']} dropped confidence ({delta}) due to disagreement"
            if delta < -0.05 else
            f"{item['concept_id']} confidence stable after peer feedback."
        )
    return own_results

# ---------------- Listeners ----------------
def r1_listener():
    pub = r.pubsub(ignore_subscribe_messages=True)
    pub.subscribe(CHANNELS["r1_in"], CHANNELS["task"])
    print(f"[SimilarityAgent] Subscribed to {CHANNELS['r1_in']} and {CHANNELS['task']}")

    for msg in pub.listen():
        ch, data = msg.get("channel"), msg.get("data")
        if isinstance(ch, bytes): ch = ch.decode()
        if isinstance(data, bytes): data = data.decode()

        if ch == CHANNELS["task"]:
            try:
                plan = json.loads(data)
                agents = plan.get("planned_agents", [])
                planner_active["similarity"] = (not agents) or ("all" in agents) or ("similarity" in agents)
                print(f"[SimilarityAgent] Planner active? {planner_active['similarity']}")
            except Exception:
                pass
            continue

        try:
            extraction = json.loads(data)
            res = run_r1(extraction) or []
            r.set(CACHE_KEY, json.dumps(res))
            r.publish(CHANNELS["r1_out"], json.dumps(res))
            print(f"[SimilarityAgent] Published Round-1 scores: {len(res)} items")
        except Exception as e:
            print("[SimilarityAgent] Round-1 error:", e)

def r2_listener():
    pub = r.pubsub(ignore_subscribe_messages=True)
    pub.subscribe(CHANNELS["r2_in"])
    print(f"[SimilarityAgent] Subscribed to {CHANNELS['r2_in']}")

    for msg in pub.listen():
        data = msg.get("data")
        if isinstance(data, bytes): data = data.decode()
        try:
            peer = json.loads(data)
            cached = r.get(CACHE_KEY)
            if not cached:
                print("[SimilarityAgent] ⚠ No cached R1 data.")
                continue
            own = json.loads(cached)
            adj = adjust_with_peer(peer, own)
            r.publish(CHANNELS["r2_out"], json.dumps(adj))
            print(f"[SimilarityAgent] Published Round-2 adjusted scores ({len(adj)})")
        except Exception as e:
            print("[SimilarityAgent] Round-2 error:", e)

if __name__ == "__main__":
    t1 = threading.Thread(target=r1_listener, daemon=True)
    t2 = threading.Thread(target=r2_listener, daemon=True)
    t1.start(); t2.start()
    t1.join(); t2.join()
