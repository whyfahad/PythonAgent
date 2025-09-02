#!/usr/bin/env python3
"""
coordinator_agent.py — central orchestrator

Highlights
- Concept-only merge fallback + plan fallback
- Accepts both "*_adjusted" and "*_scored" streams from scorers
- SONAR+ConceptNet fusion → option priors + evidence bullets (quotes + CN chains)
- GraphReasoner integration (option priors + support chains) with tunable blend
- NLI (BART-MNLI) labels/probs normalization + soft reweight + optional override
- NLI-based elimination hints for LLM; structured prompt with (Facts + Graph + Verifier)
- NLI contradiction pruning before final fuse
- Second-pass NLI challenge when LLM disagrees with a confident NLI top pick
- Evidence-aware LLM payload for MCQ (debounced)
- Safe gating using Verifier coverage (option_coverage + contradiction count)
- Publish guard: avoid republishing identical answers/scores/coverage
- Regen hook for low coverage / contradictions
- Caches last outputs in Redis so late-joining agents can catch up
- verification_input publisher (debounced), per-id verifier cache, and republish when coverage arrives late
- Listens to BOTH "graph_reasoned" and "graph_result"; fuses LLM votes + graph + coverage into final answer_letter
"""

import os
import json
import time
import re
import math
import hashlib
import redis

# ----------------------------- Redis wiring -----------------------------
REDIS_HOST = os.environ.get("REDIS_HOST", "localhost")
REDIS_PORT = int(os.environ.get("REDIS_PORT", "6379"))
r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=0, decode_responses=True)

SUB_CHANNELS = [
    # Scorer outputs (support both names)
    "similarity_adjusted",
    "relation_adjusted",
    "similarity_scored",
    "relation_scored",

    # New agents
    "option_nli_scores",
    "graph_reasoned",
    "graph_result",  # ← alias some publishers use

    # Other agents
    "goal_predicted",
    "debater_challenges",
    "verification_result",
    "critique_result",
    "concept_extracted",

    # Orchestration / IO
    "task_plan",
    "user_input",
    "llm_output",
]

PUBLISH_CHANNEL         = "coordinator_output"
FINAL_ANSWER_CHANNEL    = "final_answer"
LLM_INPUT_CHANNEL       = "llm_input"
LLM_REGEN_CHANNEL       = "llm_regen_request"
VERIFICATION_IN_CHANNEL = "verification_input"

# ----------------------------- Policy thresholds -----------------------------
MIN_COVERAGE        = float(os.environ.get("MIN_COVERAGE", "0.55"))   # option coverage (0..1)
MAX_CONTRADICTIONS  = int(os.environ.get("MAX_CONTRADICTIONS", "0"))  # max allowed contradiction count
DEBUG_ACCEPT        = os.environ.get("DEBUG_ACCEPT", "0") == "1"      # accept answer even with low coverage (for debugging)

CORE_ENTITY_HINTS = {"ascetic", "ascetics", "vegetarian", "vegetarians", "anxi", "zhenyuan", "guo shu"}

# Default when no task_plan is provided
DEFAULT_PLAN = ["similarity", "relation", "goal_prediction"]
SAFE_CORE    = {"similarity", "relation"}  # never drop these if they show up later

# Fusion tunables
FUSE_TOP_M_CONCEPTS = int(os.getenv("FUSE_TOP_M_CONCEPTS", "8"))
PRIOR_TEMP          = float(os.getenv("PRIOR_TEMP", "0.7"))
EVIDENCE_PER_OPT    = int(os.getenv("EVIDENCE_PER_OPT", "3"))

# Graph fusion: blend graph priors with fusion priors (0..1), higher → graph favored
FUSE_GRAPH_ALPHA    = float(os.getenv("FUSE_GRAPH_ALPHA", "0.6"))

# Optional graph confidence override (default OFF)
GRAPH_OVERRIDE_P = float(os.getenv("GRAPH_OVERRIDE_P", "0.0"))  # e.g., 0.7 to enable
GRAPH_MARGIN     = float(os.getenv("GRAPH_MARGIN", "0.15"))

# Final answer fusion weights (LLM votes vs graph vs coverage)
FUSE_ALPHA_LLM   = float(os.getenv("FUSE_ALPHA_LLM",   "0.55"))
FUSE_ALPHA_GRAPH = float(os.getenv("FUSE_ALPHA_GRAPH", "0.35"))
FUSE_ALPHA_COV   = float(os.getenv("FUSE_ALPHA_COV",   "0.10"))

# ---------- NLI knobs ----------
# NLI elimination hints for LLM prompt
NLI_FILTER_THRESH  = float(os.getenv("NLI_FILTER_THRESH",  "0.68"))
NLI_FILTER_MARGIN  = float(os.getenv("NLI_FILTER_MARGIN",  "0.18"))
# NLI second-pass re-ask trigger
NLI_REASK_THRESH   = float(os.getenv("NLI_REASK_THRESH",   "0.70"))
NLI_REASK_MARGIN   = float(os.getenv("NLI_REASK_MARGIN",   "0.15"))
# Hard prune options that look contradicted
NLI_CONTRA_DROP    = float(os.getenv("NLI_CONTRA_DROP",    "0.60"))  # drop if contr >= this
NLI_ENT_ENFORCE    = float(os.getenv("NLI_ENT_ENFORCE",    "0.00"))  # protect from drop if entail >= this (0 disables)
# LLM prompting flags
LLM_COT            = os.getenv("LLM_COT", "1") == "1"
LLM_FEWSHOT        = int(os.getenv("LLM_FEWSHOT", "0"))

# ---------- Publish guard knobs ----------
PUB_EPS   = float(os.getenv("PUB_EPS", "0.03"))   # min fused-score delta to republish
PUB_ROUND = int(os.getenv("PUB_ROUND", "3"))      # rounding for fused signature

# ----------------------------- Local cache -----------------------------
data_cache = {
    "similarity": None,
    "relation": None,
    "goal_predicted": None,
    "debater": None,
    "verifier": None,                 # legacy display (challenges only)
    "verification_payload": None,     # full verifier payload incl. coverage
    "question": "",
    "passage": "",                    # canonical passage (for verifier / regen / quotes)
    "options": [],                    # list ["A. ...", ...]
    "options_dict": {"A":"", "B":"", "C":"", "D":""},  # dict form for verifier/regen
    "task_type": "",
    "id": "",
    "round2_triggered": False,
    "timestamp": time.time(),
    "planned_agents": [],
    "critique": None,
    "llm_result": None,
    "concept_labels": {},   # concept_id -> surface text
    "concept_defs": {},     # concept_id -> short def
    "concept_ids": [],      # from ConceptAgent (concept_extracted)

    # New caches
    "nli_scores": {},            # labels: {"A":"entails|neutral|contradicts",...}
    "nli_probs": {},             # probs:  {"A":{"entails":p,"neutral":p,"contradicts":p},...}
    "graph_scores": {},          # {"A": float, ...}
    "graph_chains": {},          # {"A": [{"prem":"\"...\"","edge":"TYPE"}, ...], ...}
    "passage_quotes": [],        # short list of sentences from graph agent

    # regen / gating
    "regen_sent_for": "",        # prevent spam: remember which id we requested regen for
    "evidence_sent_for": "",     # prevent duplicate evidence-aware MCQ send

    # verification debounce
    "last_verif_sig": "",        # signature of last verification_input sent

    # debounce
    "last_merge_sig": "",
    "last_merge_ts": 0.0,
}

# per-id caches so coverage arriving late still updates harness
verification_by_id = {}    # id -> full verification_result payload
last_published_by_id = {}  # id -> last coordinator result dict
last_cov_sig_by_id = {}
last_pubkey_by_id = {}     # id -> (letter, fused_key, coverage_sig)

# ----------------------------- helpers -----------------------------
def _same_id(a, b) -> bool:
    return (str(a) or "") == (str(b) or "") and (str(a) or "") != ""

def _apply_nli_reweight(prior_soft: dict, nli_scores: dict, w_ent=1.35, w_neu=1.0, w_con=0.15):
    if not prior_soft or not nli_scores:
        return prior_soft
    keys = [k for k in ["A","B","C","D"] if k in prior_soft]
    weighted = {}
    for k in keys:
        lab = (nli_scores.get(k) or "").lower() if isinstance(nli_scores.get(k), str) else ""
        w = w_neu
        if lab == "entails": w = w_ent
        elif lab == "contradicts": w = w_con
        weighted[k] = prior_soft.get(k, 0.0) * w
    s = sum(weighted.values()) or 1.0
    return {k: v/s for k,v in weighted.items()}

def _nli_override_decision(llm_letter: str, nli_scores: dict, prior_soft: dict):
    if not nli_scores:
        return llm_letter, False
    entails = [k for k,v in nli_scores.items() if isinstance(v, str) and (v or "").lower() == "entails"]
    contradicts = [k for k,v in nli_scores.items() if isinstance(v, str) and (v or "").lower() == "contradicts"]
    if not entails:
        return llm_letter, False
    if llm_letter and llm_letter in contradicts:
        best = sorted(entails, key=lambda x: prior_soft.get(x, 0.0), reverse=True)[0]
        return best, True
    if len(entails) == 1 and (not llm_letter or (isinstance(nli_scores.get(llm_letter), str) and nli_scores.get(llm_letter,"").lower() != "entails")):
        return entails[0], True
    return llm_letter, False

def _coerce_float(x, default=0.0):
    try:
        return float(x)
    except Exception:
        return default

def _normalize_nli_scores(scores):
    labels, probs = {}, {}
    for k, v in (scores or {}).items():
        if isinstance(v, str):
            lab = v.strip().lower()
            labels[k] = lab
            probs[k] = {
                "entails": 1.0 if lab == "entails" else 0.0,
                "neutral": 1.0 if lab == "neutral" else 0.0,
                "contradicts": 1.0 if lab == "contradicts" else 0.0,
            }
            continue
        if isinstance(v, dict) and any(t in v for t in ("entails","entailment","neutral","contradicts","contradiction","E","N","C")):
            e = _coerce_float(v.get("entails", v.get("entailment", v.get("E", 0.0))), 0.0)
            n = _coerce_float(v.get("neutral",  v.get("N", 0.0)), 0.0)
            c = _coerce_float(v.get("contradicts", v.get("contradiction", v.get("C", 0.0))), 0.0)
            s = e + n + c
            if s <= 0.0:
                e, n, c = 0.0, 1.0, 0.0
            else:
                e, n, c = e/s, n/s, c/s
            probs[k] = {"entails": e, "neutral": n, "contradicts": c}
            labels[k] = max([("entails", e), ("neutral", n), ("contradicts", c)], key=lambda x: x[1])[0]
            continue
        if isinstance(v, dict) and "label" in v:
            lab = str(v.get("label","")).strip().lower() or "neutral"
            conf = _coerce_float(v.get("conf", 1.0), 1.0)
            conf = max(0.0, min(1.0, conf))
            rest = (1.0 - conf) / 2.0
            base = {"entails": rest, "neutral": rest, "contradicts": rest}
            if lab in base:
                base[lab] = conf
            s = sum(base.values()) or 1.0
            base = {kk: vv/s for kk, vv in base.items()}
            probs[k] = base
            labels[k] = max(base.items(), key=lambda x: x[1])[0]
            continue
        labels[k] = "neutral"
        probs[k]  = {"entails": 0.0, "neutral": 1.0, "contradicts": 0.0}
    return labels, probs

def _apply_nli_reweight_soft(prior_soft: dict, nli_probs: dict, w=(1.6, 1.0, 0.2)):
    if not prior_soft or not nli_probs:
        return prior_soft
    w_ent, w_neu, w_con = w
    out = {}
    for k, p in prior_soft.items():
        pr = nli_probs.get(k) or {}
        scale = pr.get("entails", 0.0)*w_ent + pr.get("neutral", 0.0)*w_neu + pr.get("contradicts", 0.0)*w_con
        out[k] = float(p) * float(scale or 1.0)
    s = sum(out.values()) or 1.0
    return {k: v/s for k, v in out.items()}

def _safe_votes(v):
    return v if isinstance(v, dict) else {}

def _load_defs():
    try:
        raw = r.get("concept_definitions_last")
        return json.loads(raw) if raw else {}
    except Exception:
        return {}

def _normalize_options(options):
    """
    Normalize to ["A. text", "B. text", "C. text", "D. text"]
    Accepts list[str] (with/without labels) or dict {"A":..., "B":...}
    """
    if isinstance(options, dict):
        seq = [options.get("A",""), options.get("B",""), options.get("C",""), options.get("D","")]
    else:
        seq = options or []
    cleaned = []
    for i, raw in enumerate(seq[:4]):
        s = str(raw or "").strip()
        s = re.sub(r"^([A-D])\.\s*\1\.\s*", r"\1. ", s)  # collapse "A. A."
        if not re.match(r"^[A-D]\.\s", s):
            lbl = chr(ord('A') + i) if i < 26 else '?'
            s = f"{lbl}. {s}"
        cleaned.append(s)
    while len(cleaned) < 4:
        lbl = chr(ord('A') + len(cleaned))
        cleaned.append(f"{lbl}. ...")
    return cleaned[:4]

def _options_to_dict(options_list):
    out = {"A":"", "B":"", "C":"", "D":""}
    for i, s in enumerate(options_list[:4]):
        m = re.match(r"^\s*([A-D])\.\s*(.*)$", s or "")
        if m:
            out[m.group(1).upper()] = (m.group(2) or "").strip()
        else:
            out[chr(ord('A') + i)] = (s or "").strip()
    return out

def _is_generic_phrase(label: str) -> bool:
    if not label:
        return True
    s = label.strip().lower()
    if s in {"today", "yesterday", "tomorrow"}:
        return True
    toks = s.split()
    if len(toks) == 1:
        return False
    if toks[0] in {"all", "any", "every", "each", "some", "the"}:
        return True
    if toks[-1] in {"people", "person", "someone", "somebody", "something",
                    "things", "place", "places", "stuff", "concept", "idea", "topic"}:
        return True
    if " thing" in s or " things" in s:
        return True
    if s.startswith("all ") and (" people" in s or " person" in s):
        return True
    return False

def _should_keep_concept(concept_id: str, surface: str) -> bool:
    if not concept_id:
        return False
    if concept_id.startswith("wd:"):
        if surface and (surface in CORE_ENTITY_HINTS or not _is_generic_phrase(surface)):
            return True
        return False
    if concept_id.startswith("cn:"):
        return not _is_generic_phrase(surface or "")
    return True

def _clean_llm_rationale(text: str) -> str:
    if not text:
        return ""
    t = text.strip()
    parts = re.split(r"(?:\n|\r)\s*Answer:\s*", t, flags=re.IGNORECASE)
    if len(parts) > 2:
        t = "Answer: " + parts[1]
    t = t.split(" | ", 1)[0]
    t = re.split(r"(?:\n|\r)\s*Question:\s*Passage:", t, maxsplit=1, flags=re.IGNORECASE)[0]
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()

def _have_content(x):
    if x is None:
        return False
    if isinstance(x, list):
        return len(x) > 0
    if isinstance(x, dict):
        return len(x) > 0
    return bool(x)

def _ready_to_merge():
    plan = data_cache["planned_agents"] or DEFAULT_PLAN
    have_sim = ("similarity" in plan) and _have_content(data_cache["similarity"])
    have_rel = ("relation" in plan) and _have_content(data_cache["relation"])
    have_concepts = _have_content(data_cache.get("concept_ids"))
    return bool(have_sim or have_rel or have_concepts)

def _signature_for_merge():
    parts = {
        "id": data_cache.get("id", ""),
        "q": data_cache.get("question", ""),
        "sim": data_cache.get("similarity") or [],
        "rel": data_cache.get("relation") or [],
        "go": data_cache.get("goal_predicted") or {},
        "opts": _normalize_options(data_cache.get("options") or []),
        "task": data_cache.get("task_type") or "",
        "llm": data_cache.get("llm_result") or {},
        "concept_ids": data_cache.get("concept_ids") or [],
        "ver": (data_cache.get("verification_payload") or {}).get("coverage", {}),
        "nli": data_cache.get("nli_scores") or {},
        "graph": {
            "scores": data_cache.get("graph_scores") or {},
            "chains": data_cache.get("graph_chains") or {},
            "quotes": data_cache.get("passage_quotes") or []
        }
    }
    blob = json.dumps(parts, sort_keys=True)
    return hashlib.md5(blob.encode("utf-8")).hexdigest()

def _verification_signature(question_id, passage, question, opts_dict, llm_letter, llm_rationale, option_evidence, sent_used):
    parts = {
        "id": question_id,
        "passage": passage,
        "question": question,
        "opts": opts_dict,
        "letter": llm_letter,
        "rationale": llm_rationale,
        "ev": option_evidence,
        "sents": sent_used,
    }
    blob = json.dumps(parts, sort_keys=True, ensure_ascii=False)
    return hashlib.md5(blob.encode("utf-8")).hexdigest()

def _build_critique_prompt(passage, question, opts_dict, contradictions: int):
    return f"""Your previous rationale missed option coverage or contains contradictions ({contradictions} found).
Respond with explicit sections covering EACH option A–D and CITE ONLY the passage (quote briefly, then conclude).

Format strictly:
A) (From Passage: "…") therefore …
B) (From Passage: "…") therefore …
C) (From Passage: "…") therefore …
D) (From Passage: "…") therefore …
Answer: <ONE LETTER> — <one sentence reason>

Passage:
{passage}

Question:
{question}

Options:
A) {opts_dict.get("A","")}
B) {opts_dict.get("B","")}
C) {opts_dict.get("C","")}
D) {opts_dict.get("D","")}
"""

# --------- Passage sentence utils (for quoting) ---------
_SENT_SPLIT_RE = re.compile(r'(?<=[\.\?\!])\s+(?=[A-Z0-9"“(])')
def _split_sentences(text: str):
    text = (text or "").strip()
    if not text:
        return []
    try:
        sents = _SENT_SPLIT_RE.split(text)
        return [s.strip() for s in sents if s and s.strip()]
    except Exception:
        return [text]

def _softmax(xs, temp=1.0):
    if not xs:
        return []
    m = max(xs)
    exps = [math.exp((x - m) / max(1e-6, temp)) for x in xs]
    s = sum(exps) or 1.0
    return [v / s for v in exps]

def _norm_soft_dict(d: dict) -> dict:
    if not isinstance(d, dict) or not d:
        return {}
    keys = [k for k in ["A","B","C","D"] if k in d]
    vals = []
    for k in keys:
        try:
            vals.append(float(d[k]))
        except Exception:
            vals.append(0.0)
    if not vals:
        return {}
    sm = sum(vals)
    if sm <= 0:
        return {k: 0.25 for k in keys}
    return {k: float(d.get(k, 0.0)) / sm for k in keys}

# ----------------------------- fusion -----------------------------
def _fuse_build_priors_and_evidence(sim, rel, passage_text, options_dict):
    """
    Combine Similarity+Relation into option priors and evidence bullets.
    """
    sim_map = {}
    for it in (sim or []):
        cid = it.get("concept_id", it.get("concept"))
        if cid:
            sim_map[cid] = it
    rel_map = {}
    for it in (rel or []):
        cid = it.get("concept_id", it.get("concept"))
        if cid:
            rel_map[cid] = it

    cids = list({*sim_map.keys(), *rel_map.keys()})
    if not cids:
        return {}, {}, [], {}

    sents = _split_sentences(passage_text)
    used_sent_indices = set()

    rows = []
    for cid in cids:
        s_item = sim_map.get(cid, {})
        r_item = rel_map.get(cid, {})

        def _num(x, default=0.0):
            try: return float(x)
            except Exception: return default

        sim_p = s_item.get("sim_p_norm")
        if isinstance(sim_p, dict):
            sim_p = _num(sim_p.get("value", 0.0))
        elif isinstance(sim_p, (int, float)):
            sim_p = float(sim_p)
        else:
            sim_p = _num(s_item.get("score", 0.0))

        sim_q = s_item.get("sim_q_norm")
        if isinstance(sim_q, dict):
            sim_q = _num(sim_q.get("value", 0.0))
        elif isinstance(sim_q, (int, float)):
            sim_q = float(sim_q)
        else:
            sim_q = 0.0

        rel_d = r_item.get("rel_density_norm")
        if isinstance(rel_d, (int, float)):
            rel_d = float(rel_d)
        else:
            rel_d = _num(r_item.get("rel_density", 0.0))

        S_c = 0.6*sim_p + 0.2*sim_q + 0.2*rel_d

        sim_o = s_item.get("sim_o_norm") or s_item.get("sim_o") or {}
        sim_o_list = [float(sim_o.get(k, 0.0)) if isinstance(sim_o, dict) else 0.0 for k in ["A","B","C","D"]]
        sim_o_soft = _softmax(sim_o_list, temp=1.0) if any(sim_o_list) else [0.25,0.25,0.25,0.25]

        align = r_item.get("option_alignment") or {}
        align_list = [int(align.get(k, 0)) for k in ["A","B","C","D"]]

        S_c_o = [ S_c * (1 + 0.15*align_list[i] + 0.10*sim_o_soft[i]) for i in range(4) ]

        quotes = []
        for sid in (s_item.get("support_sent_ids") or [])[:2]:
            if isinstance(sid, int) and 0 <= sid < len(sents):
                quotes.append(sents[sid])
                used_sent_indices.add(sid)

        rows.append({
            "concept_id": cid,
            "surface": s_item.get("concept") or r_item.get("concept") or cid,
            "S_c": S_c,
            "S_c_o": S_c_o,
            "quotes": quotes,
            "cn_reason": r_item.get("cn_reason") or "",
        })

    rows.sort(key=lambda x: x["S_c"], reverse=True)
    rows = rows[:FUSE_TOP_M_CONCEPTS]

    prior_raw = [0.0, 0.0, 0.0, 0.0]
    option_evidence = {k: [] for k in ["A","B","C","D"]}

    for row in rows:
        for i, key in enumerate(["A","B","C","D"]):
            prior_raw[i] += row["S_c_o"][i]
            if len(option_evidence[key]) < EVIDENCE_PER_OPT:
                bits = []
                if row["quotes"]:
                    bits.append(f'(From Passage: "{row["quotes"][0]}")')
                if row["cn_reason"]:
                    bits.append(row["cn_reason"])
                if bits:
                    option_evidence[key].append(" ".join(bits))

    prior_soft_list = _softmax(prior_raw, temp=max(1e-6, PRIOR_TEMP))
    prior_soft = {k: float(prior_soft_list[i]) for i, k in enumerate(["A","B","C","D"])}

    passage_sentences_used = [s for idx, s in enumerate(sents) if idx in used_sent_indices]
    return prior_soft, option_evidence, passage_sentences_used, {"concept_rows": rows, "prior_raw": prior_raw}

# --------- graph ingestion helpers ----------
def _extract_graph_probs(payload: dict):
    """
    Accept shapes like:
      {"graph_probs": {"A":0.2,...}}
      {"option_scores": {"A":...}}
      {"scores": {"A":...}}
      {"A":..., "B":..., "C":..., "D":...}
    """
    if not isinstance(payload, dict):
        return None
    if isinstance(payload.get("graph_probs"), dict):
        return payload["graph_probs"]
    if isinstance(payload.get("option_scores"), dict):
        return payload["option_scores"]
    if isinstance(payload.get("scores"), dict):
        s = payload["scores"]
        if all(k in s for k in ("A","B","C","D")):
            return s
    if all(k in payload for k in ("A","B","C","D")):
        return {k: payload.get(k) for k in ("A","B","C","D")}
    return None

def _cov_map_from_verifier(ver_payload: dict):
    """
    Returns {"A":score, ...} from verifier coverage.option_findings[*].coverage_score (0..1).
    If absent, returns {}.
    """
    out = {}
    cov = (ver_payload or {}).get("coverage") or {}
    of = cov.get("option_findings") or []
    try:
        for it in of:
            opt = it.get("option")
            sc = float(it.get("coverage_score", 0.0))
            if opt in {"A","B","C","D"}:
                out[opt] = max(0.0, min(1.0, sc))
    except Exception:
        pass
    return out

def _fuse_pick_answer(llm_votes: dict, graph_probs, cov_map):
    # normalize LLM votes
    v = {k: float(llm_votes.get(k, 0.0)) for k in ("A","B","C","D")}
    s = sum(v.values()) or 1.0
    v = {k: v[k]/s for k in v}

    # normalize graph or fallback zeros
    g = {k: float((graph_probs or {}).get(k, 0.0)) for k in ("A","B","C","D")}
    gs = sum(g.values())
    if gs > 0:
        g = {k: g[k]/gs for k in g}

    # coverage map (already 0..1)
    c = {k: float((cov_map or {}).get(k, 0.0)) for k in ("A","B","C","D")}

    fused = {k: FUSE_ALPHA_LLM*v[k] + FUSE_ALPHA_GRAPH*g[k] + FUSE_ALPHA_COV*c[k] for k in ("A","B","C","D")}
    best = max(fused, key=fused.get)
    return best, fused

# ---------- NLI-aware helpers ----------
def _nli_top(scores: dict):
    if not isinstance(scores, dict): return "", 0.0
    best = sorted(scores.items(), key=lambda kv: float((kv[1] or {}).get("entails", 0.0)), reverse=True)
    if not best: return "", 0.0
    k, v = best[0]
    return k, float((v or {}).get("entails", 0.0))

def _nli_entails_map(scores: dict) -> dict:
    return {k: float((v or {}).get("entails", 0.0)) for k, v in (scores or {}).items() if k in {"A","B","C","D"}}

def _nli_elimination(scores: dict) -> list:
    """Return list of option letters to discourage/eliminate (for prompting)."""
    emap = _nli_entails_map(scores)
    if not emap: return []
    top_k, top_p = _nli_top(scores)
    keep = set()
    for k, p in emap.items():
        if p >= NLI_FILTER_THRESH or (top_k and (top_p - p) <= (1.0 - NLI_FILTER_MARGIN)):
            keep.add(k)
    if not keep:
        ordered = sorted(emap.items(), key=lambda kv: kv[1], reverse=True)[:2]
        keep = {k for k,_ in ordered}
    return [k for k in ["A","B","C","D"] if k not in keep]

def _format_verifier_lines(nli_probs: dict, cov_map: dict) -> list:
    lines = []
    if nli_probs:
        emap = _nli_entails_map(nli_probs)
        rank = sorted(emap.items(), key=lambda kv: kv[1], reverse=True)
        lines.append("Verifier (NLI) ranking by Entailment:")
        for k, p in rank:
            lines.append(f"  - {k}: {p:.2f}")
    if cov_map:
        lines.append("Verifier (Coverage):")
        for k in ["A","B","C","D"]:
            if k in cov_map:
                lines.append(f"  - {k}: coverage={cov_map[k]:.2f}")
    return lines

def _graph_implications_snippets(graph_chains: dict) -> list:
    out = []
    for k in ["A","B","C","D"]:
        ch = (graph_chains or {}).get(k) or []
        if ch:
            prem = ch[0].get("prem","").strip()
            edge = ch[0].get("edge","LINK")
            if prem:
                out.append(f"{k}) {prem} ({edge})")
    return out

def _build_llm_prompt(passage, question, options_list, snippets, graph_chains, nli_probs, cov_map, eliminate):
    # few-shot (optional)
    few = ""
    if LLM_FEWSHOT > 0:
        few = (
            "Example:\n"
            "Passage: \"A is older than B. B is older than C.\"\n"
            "Question: Who is the oldest?\n"
            "Options: A) A  B) B  C) C  D) Cannot be determined\n"
            "Facts: A>B, B>C ⇒ A>C\n"
            "Verifier says: NLI entails A, neutral B/C.\n"
            "Answer: A — A is older than B and B than C, thus A is oldest.\n\n"
        )

    vlines = _format_verifier_lines(nli_probs, cov_map)
    glines = _graph_implications_snippets(graph_chains)

    elim_text = f"Eliminate: {', '.join(eliminate)}\n" if eliminate else ""
    think = "Let's reason step by step.\n" if LLM_COT else ""

    prompt = (
        f"{few}"
        f"Passage:\n{passage}\n\n"
        f"Question:\n{question}\n\n"
        f"Options:\n" + "\n".join(options_list[:4]) + "\n\n"
        "Facts (snippets):\n" + ("\n".join(f"- {s}" for s in snippets[:6]) if snippets else "- (none)") + "\n\n"
        + ("Graph implications:\n" + "\n".join(f"- {g}" for g in glines) + "\n\n" if glines else "")
        + ("Verifier says:\n" + "\n".join(vlines) + "\n\n" if vlines else "")
        + elim_text
        + think
        + "Give your final answer as a single letter (A/B/C/D) followed by a short one-sentence reason.\n"
    )
    return prompt

def _build_nli_challenge_prompt(question, options_dict, nli_probs, llm_letter, top_letter):
    emap = _nli_entails_map(nli_probs)
    rank = sorted(emap.items(), key=lambda kv: kv[1], reverse=True)
    table = ", ".join([f"{k}:{p:.2f}" for k,p in rank])
    return (
        "Your previous answer appears misaligned with the Verifier (NLI).\n"
        f"NLI top option is {top_letter} (entail={emap.get(top_letter,0):.2f}), "
        f"but you chose {llm_letter} (entail={emap.get(llm_letter,0):.2f}).\n"
        f"NLI entailment scores: {table}\n\n"
        "Re-evaluate carefully. If you still prefer your option, justify explicitly against the passage; "
        "otherwise revise to the NLI-supported option. Respond with:\n"
        "Answer: <LETTER> — <one sentence reason>"
    )

# ---------- Publish guard helpers ----------
def _coverage_sig(ver_payload: dict) -> tuple:
    cov = (ver_payload or {}).get("coverage") or {}
    sev = cov.get("severity") or {}
    return (
        round(float(cov.get("option_coverage", 0.0)), 3),
        int(sev.get("contradictions", 0)),
        int(sev.get("neutrals", 0)),
        int(sev.get("entailed", 0)),
    )

def _pub_signature(letter: str, fused: dict, ver_payload: dict) -> tuple:
    fused_key = tuple((k, round(float(v), PUB_ROUND)) for k, v in sorted((fused or {}).items()))
    return (letter or "", fused_key, _coverage_sig(ver_payload))

# ----------------------------- main merge -----------------------------
def merge_and_rank():
    sim = data_cache["similarity"] or []
    rel = data_cache["relation"] or []
    goals = data_cache["goal_predicted"] or {}
    debater_feedback = data_cache["debater"] or []
    verifier_payload = data_cache.get("verification_payload") or {}
    verifier_feedback = (data_cache.get("verifier") or [])
    question_text = data_cache.get("question", "")
    question_id = data_cache.get("id", "")
    options_raw = data_cache.get("options", [])
    options = _normalize_options(options_raw)
    options_dict = data_cache.get("options_dict") or _options_to_dict(options)
    llm_result = data_cache.get("llm_result", {}) or {}
    concept_defs = (data_cache["concept_defs"] or {}) or _load_defs()
    concept_labels = data_cache["concept_labels"] or {}
    concept_ids_from_agent = data_cache.get("concept_ids") or []

    # surface label map
    label_map = dict(concept_labels)
    for item in (sim + rel):
        cid = item.get("concept_id") or item.get("concept") or ""
        lab = item.get("concept") or ""
        if cid and lab and cid not in label_map:
            label_map[cid] = lab

    # concept ids
    raw_from_scores = list({item.get("concept_id", item.get("concept", "")) for item in (sim + rel) if item})
    if raw_from_scores:
        all_concepts = [cid for cid in raw_from_scores if _should_keep_concept(cid, label_map.get(cid, ""))]
    else:
        all_concepts = [cid for cid in concept_ids_from_agent if _should_keep_concept(cid, label_map.get(cid, ""))]

    # diagnostic votes
    concept_votes = {}
    for agent_name, dataset in [("SimilarityAgent", sim), ("RelationAgent", rel)]:
        for item in dataset:
            cid = item.get("concept_id", item.get("concept", "")) or ""
            if not cid:
                continue
            if not _should_keep_concept(cid, label_map.get(cid, "")):
                continue
            concept_votes.setdefault(cid, []).append({
                "agent": agent_name,
                "score": float(item.get("score", 0.0)),
                "goals": goals.get(cid, []),
                "reason": item.get("reason") or item.get("explanation", "") or "",
                "confidence_delta": float(item.get("confidence_delta", 0.0)),
            })

    final_ranked, concept_lines = [], []
    placeholder_needed = (len(concept_votes) == 0 and len(all_concepts) > 0)
    iterable_cids = list(concept_votes.keys()) if not placeholder_needed else list(all_concepts)

    for cid in iterable_cids:
        votes = concept_votes.get(cid, [])
        if votes:
            avg_score = sum(v["score"] for v in votes) / len(votes)
            delta = sum(v["confidence_delta"] for v in votes)
            norm_delta = delta / len(votes) if votes else 0.0
            sim_expls = [v["reason"] for v in votes if v["agent"] == "SimilarityAgent" and v.get("reason")]
            rel_expls = [v["reason"] for v in votes if v["agent"] == "RelationAgent" and v.get("reason")]
            srcs = list({v["agent"] for v in votes})
        else:
            avg_score, delta, norm_delta = 0.0, 0.0, 0.0
            sim_expls, rel_expls, srcs = [], [], []

        goal_raw = goals.get(cid, "")
        goal_text = (
            goal_raw[0] if isinstance(goal_raw, list) and goal_raw else
            goal_raw.get("goal", "") if isinstance(goal_raw, dict) else
            (goal_raw or "")
        )
        goal_boost = 0.1 if goal_text and len(goal_text.strip()) > 4 else 0.0
        composite = round(0.6 * avg_score + 0.2 * norm_delta + goal_boost, 4)

        final_ranked.append({
            "concept_id": cid,
            "surface": label_map.get(cid, cid),
            "avg_score": round(avg_score, 4),
            "goals": [goal_text] if goal_text else [],
            "composite_score": composite,
            "contradiction": False,
            "confidence_delta": round(delta, 4),
            "sources": srcs,
            "justifications": sim_expls + rel_expls,
        })

        lines = [f"- Concept: {label_map.get(cid, cid)} ({cid})"]
        if goal_text:
            lines.append(f"  - Inferred Goal: {goal_text}")
        if sim_expls:
            lines.append(f"  - Similarity Agent: {sim_expls[0]}")
        if rel_expls:
            lines.append(f"  - Relation Agent: {rel_expls[0]}")
        if cid in concept_defs:
            lines.append(f"  - Def: {concept_defs[cid][:160]}")
        concept_lines.append("\n".join(lines))

    final_ranked.sort(key=lambda x: x["composite_score"], reverse=True)

    # ------ fusion (Similarity+Relation) ------
    fusion_prior, fusion_evidence, fusion_sents, fuse_dbg = _fuse_build_priors_and_evidence(
        sim, rel, data_cache.get("passage", "") or question_text, options_dict
    )

    # ------ graph integration ------
    graph_scores = data_cache.get("graph_scores") or {}
    graph_chains = data_cache.get("graph_chains") or {}
    graph_quotes = data_cache.get("passage_quotes") or []

    # Build evidence bullets (prefer graph chains, else fusion)
    option_evidence = {k: [] for k in ["A","B","C","D"]}
    if graph_chains:
        for k in ["A","B","C","D"]:
            bullets = []
            for c in (graph_chains.get(k) or [])[:EVIDENCE_PER_OPT]:
                prem = c.get("prem", "")
                et = c.get("edge", "LINK")
                if prem:
                    bullets.append(f"From Passage: {prem} ({et})")
            option_evidence[k] = bullets
        passage_sentences_used = graph_quotes[:8] if graph_quotes else fusion_sents[:8]
    else:
        option_evidence = {k: v[:EVIDENCE_PER_OPT] for k, v in (fusion_evidence or {}).items()}
        passage_sentences_used = fusion_sents[:8]

    # Blend priors: graph (dominant) vs fusion
    prior_soft = {}
    if graph_scores:
        g_soft = _norm_soft_dict(graph_scores)
        if fusion_prior:
            for k in ["A","B","C","D"]:
                prior_soft[k] = float(FUSE_GRAPH_ALPHA * g_soft.get(k, 0.0)
                                      + (1.0 - FUSE_GRAPH_ALPHA) * fusion_prior.get(k, 0.0))
        else:
            prior_soft = g_soft
    else:
        prior_soft = fusion_prior

    # NLI reweight (soft preferred; fallback to label-only)
    nli_labels = data_cache.get("nli_scores") or {}
    nli_probs  = data_cache.get("nli_probs") or {}
    if nli_probs:
        prior_soft = _apply_nli_reweight_soft(prior_soft, nli_probs)
    elif nli_labels:
        prior_soft = _apply_nli_reweight(prior_soft, nli_labels)

    # LLM results
    llm_answer_letter = (data_cache.get("llm_result", {}) or {}).get("answer_letter", "") or (llm_result.get("answer_letter") or "")
    llm_votes = _safe_votes((data_cache.get("llm_result", {}) or {}).get("votes", {})) or _safe_votes(llm_result.get("votes", {}))
    llm_rationale = _clean_llm_rationale((data_cache.get("llm_result", {}) or {}).get("rationale", "")) or _clean_llm_rationale(llm_result.get("rationale", ""))

    # Optional: NLI override of LLM letter
    did_override = False
    if nli_labels:
        llm_answer_letter, did_override = _nli_override_decision(llm_answer_letter, nli_labels, prior_soft)

    # Optional: Graph confidence override (very confident & clear margin)
    graph_override = False
    g = data_cache.get("graph_scores") or {}
    if g and GRAPH_OVERRIDE_P > 0:
        tops = sorted(g.items(), key=lambda kv: kv[1], reverse=True)
        if tops:
            top_k, top_v = tops[0]
            second_v = tops[1][1] if len(tops) > 1 else 0.0
            if top_v >= GRAPH_OVERRIDE_P and (top_v - second_v) >= GRAPH_MARGIN:
                llm_answer_letter = top_k
                graph_override = True

    # --- Acceptance policy from Verifier coverage ---
    coverage = (verifier_payload.get("coverage") or {})
    cov = float(coverage.get("option_coverage") or 0.0)
    contradictions = int((coverage.get("severity") or {}).get("contradictions", 0))
    accepted = (cov >= MIN_COVERAGE) and (contradictions <= MAX_CONTRADICTIONS)
    if not accepted and DEBUG_ACCEPT and (llm_answer_letter or "").strip():
        accepted = True

    # --- NLI contradiction prune BEFORE fuse ---
    nli_pruned = []
    if nli_probs:
        for k, p in list(nli_probs.items()):
            cprob = float((p or {}).get("contradicts", 0.0))
            eprob = float((p or {}).get("entails", 0.0))
            if cprob >= NLI_CONTRA_DROP and eprob < max(NLI_ENT_ENFORCE, 0.40):
                nli_pruned.append(k)
        if nli_pruned:
            for k in nli_pruned:
                prior_soft[k] = 1e-6
                llm_votes[k] = 0.0
                if data_cache.get("graph_scores"):
                    data_cache["graph_scores"][k] = 0.0

    # --- Final answer fusion: LLM votes + (graph or fused priors) + per-option coverage map ---
    cov_map = _cov_map_from_verifier(verifier_payload)
    graph_for_fuse = data_cache.get("graph_scores") or prior_soft  # fallback to priors if no graph
    final_letter, fused_scores = _fuse_pick_answer(llm_votes, graph_for_fuse, cov_map)
    used_graph = bool(data_cache.get("graph_scores"))

    print(f"[Coordinator] fuse id={question_id} | fused={fused_scores} | picked={final_letter} | used_graph={'yes' if used_graph else 'no'}")

    result = {
        "id": question_id,
        "question": question_text,
        "input_passage": data_cache.get("passage", "") or question_text,
        "options": options,
        "options_dict": options_dict,             # canonical for verifier & regen
        "extracted_concepts": all_concepts,
        "similarity_results": sim,
        "relation_results": rel,
        "goal_predictions": goals,
        "critic_feedback": {},
        "debater_feedback": debater_feedback,
        "verifier_feedback": verifier_feedback,   # legacy list
        "verification": verifier_payload,         # full payload (incl. coverage)
        "final_ranking": final_ranked[:3],
        "answer": final_ranked[0]["concept_id"] if final_ranked else "No valid concepts",
        "concepts_used": [item["concept_id"] for item in final_ranked[:3]],

        # Answers
        "llm_answer_letter": llm_answer_letter,   # raw LLM (possibly NLI/graph overridden)
        "answer_letter": final_letter,            # ← FUSED answer published to harness
        "llm_votes": llm_votes,
        "fused_scores": fused_scores,

        "critique": data_cache.get("critique") or {"challenges": [], "summary": []},
        "llm_rationale": llm_rationale,
        "accepted": accepted,                     # policy decision
        "policy": {"min_coverage": MIN_COVERAGE, "max_contradictions": MAX_CONTRADICTIONS},

        # Diagnostics
        "prior_soft": prior_soft,
        "option_evidence": option_evidence,
        "passage_sentences_used": passage_sentences_used,
        "fusion_debug": fuse_dbg,
        "graph_scores": data_cache.get("graph_scores") or {},
        "graph_chains": data_cache.get("graph_chains") or {},
        "nli_option_scores": data_cache.get("nli_scores") or {},
        "nli_option_probs": nli_probs,
        "nli_override": did_override,
        "graph_override": graph_override,
        "graph_override_params": {"p": GRAPH_OVERRIDE_P, "margin": GRAPH_MARGIN},
        "used_graph_channel": used_graph,
        "nli_pruned": nli_pruned,
    }

    # -------- Publish guard & debounce --------
    pubkey = _pub_signature(final_letter, fused_scores, verifier_payload)
    lastkey = last_pubkey_by_id.get(question_id)
    should_publish = True
    if lastkey is not None:
        same_letter = (pubkey[0] == lastkey[0])
        same_cov    = (pubkey[2] == lastkey[2])
        # compare fused deltas roughly
        prev_fused = dict(lastkey[1])
        max_delta = 0.0
        for k, v in fused_scores.items():
            prev_v = prev_fused.get(k, 0.0)
            max_delta = max(max_delta, abs(float(v) - float(prev_v)))
        if same_letter and same_cov and max_delta < PUB_EPS:
            should_publish = False

    sig = _signature_for_merge()
    now = time.time()
    if sig == data_cache["last_merge_sig"] and (now - data_cache["last_merge_ts"]) < 0.75:
        should_publish = False

    if should_publish:
        data_cache["last_merge_sig"] = sig
        data_cache["last_merge_ts"] = now

        payload_json = json.dumps(result, ensure_ascii=False)
        r.publish(PUBLISH_CHANNEL, payload_json)
        r.publish(FINAL_ANSWER_CHANNEL, payload_json)
        r.set("coordinator_last_output", payload_json)

        last_published_by_id[question_id] = result
        r.set(f"coordinator_last_output_by_id:{question_id}", payload_json)
        last_pubkey_by_id[question_id] = pubkey

        print(f"[Coordinator] publish → {PUBLISH_CHANNEL} | id={question_id} | concepts={len(all_concepts)} | "
              f"accepted={accepted} | cov={cov:.2f} | contra={contradictions} | pruned={nli_pruned}")
    else:
        last_pubkey_by_id[question_id] = pubkey
        print(f"[Coordinator] publish skipped (dup) | id={question_id} | pruned={nli_pruned}")

    # ---- Send verification_input (debounced by content sig) ----
    if question_id and (llm_rationale or llm_answer_letter):
        ver_sig = _verification_signature(
            question_id,
            data_cache.get("passage", "") or question_text,
            question_text,
            options_dict,
            llm_answer_letter,
            llm_rationale,
            {k: v[:EVIDENCE_PER_OPT] for k, v in (option_evidence or {}).items()},
            passage_sentences_used[:8],
        )
        if ver_sig != data_cache.get("last_verif_sig", ""):
            ver_payload = {
                "id": question_id,
                "passage": data_cache.get("passage", "") or question_text,
                "question": question_text,
                "options_dict": options_dict,
                "llm_answer_letter": llm_answer_letter,
                "llm_rationale": llm_rationale,
                "option_evidence": {k: v[:EVIDENCE_PER_OPT] for k, v in (option_evidence or {}).items()},
                "passage_sentences": passage_sentences_used[:8],
            }
            r.publish(VERIFICATION_IN_CHANNEL, json.dumps(ver_payload, ensure_ascii=False))
            data_cache["last_verif_sig"] = ver_sig
            print("[Coordinator] verification_input ← sent")

    # Regen when not accepted
    if not accepted:
        if data_cache.get("regen_sent_for") != question_id:
            prompt = _build_critique_prompt(
                data_cache.get("passage", "") or question_text,
                question_text,
                options_dict,
                contradictions
            )
            r.publish(LLM_REGEN_CHANNEL, json.dumps({"id": question_id, "prompt": prompt}, ensure_ascii=False))
            data_cache["regen_sent_for"] = question_id
            print("[Coordinator] llm_regen_request ← sent")
    else:
        data_cache["regen_sent_for"] = ""

    # Evidence-aware MCQ (debounced per id) — NLI-aware prompt
    if (data_cache.get("task_type") == "logiqa_mcq"
        and question_id
        and data_cache.get("evidence_sent_for") != question_id
        and (prior_soft or option_evidence)):
        cov_map2 = _cov_map_from_verifier(verifier_payload)
        eliminate = _nli_elimination(data_cache.get("nli_probs") or {})
        prompt2 = _build_llm_prompt(
            data_cache.get("passage","") or question_text,
            question_text,
            options[:4],
            passage_sentences_used[:6],
            data_cache.get("graph_chains") or {},
            data_cache.get("nli_probs") or {},
            cov_map2,
            eliminate
        )
        llm_payload = {
            "id": question_id,
            "task_type": "logiqa_mcq",
            "question": question_text,
            "options": options[:4],
            "passage_sentences": passage_sentences_used[:8],
            "option_evidence": {k: v[:EVIDENCE_PER_OPT] for k, v in (option_evidence or {}).items()},
            "prior_soft": prior_soft,
            "self_consistency": True,
            "k": int(os.getenv("EVAL_K", "3")),
            "prompt": prompt2,
            "eliminate": eliminate,
            "nli_probs": data_cache.get("nli_probs") or {},
        }
        r.publish(LLM_INPUT_CHANNEL, json.dumps(llm_payload, ensure_ascii=False))
        data_cache["evidence_sent_for"] = question_id
        print("[Coordinator] llm_input ← MCQ (evidence-aware, NLI-aware)")
    else:
        print("[Coordinator] llm_input skipped (no MCQ or already sent evidence)")

# ----------------------------- event loop -----------------------------
def run():
    pub = r.pubsub(ignore_subscribe_messages=True)
    pub.subscribe(*SUB_CHANNELS)
    print(f"[Coordinator] subscribed: {SUB_CHANNELS}")

    for msg in pub.listen():
        try:
            ch = msg.get("channel")
            data = msg.get("data")
            if isinstance(ch, bytes): ch = ch.decode()
            if isinstance(data, bytes): data = data.decode()

            # ---- task plan (never drop similarity/relation) ----
            if ch == "task_plan":
                plan = []
                try:
                    plan_raw = json.loads(data)
                    plan = list(set(plan_raw.get("planned_agents", []) or []))
                except Exception:
                    plan = []
                if not plan:
                    plan = list(set(DEFAULT_PLAN))
                plan = list(set(plan) | SAFE_CORE)
                data_cache["planned_agents"] = plan
                print(f"[Coordinator] plan: {data_cache['planned_agents']}")
                if _ready_to_merge():
                    merge_and_rank()
                continue

            # ---- concept extraction ----
            if ch == "concept_extracted":
                try:
                    payload = json.loads(data)
                except Exception:
                    payload = {}
                ids = []
                for p in payload.get("concepts") or []:
                    cid = p.get("concept_id") or ""
                    surf = p.get("concept") or ""
                    if cid:
                        ids.append(cid)
                    if cid and surf:
                        data_cache["concept_labels"][cid] = surf
                defs = payload.get("concept_definitions") or {}
                if isinstance(defs, dict):
                    data_cache["concept_defs"].update(defs)
                if ids:
                    data_cache["concept_ids"] = list({*data_cache.get("concept_ids", []), *ids})
                r.set("concept_definitions_last", json.dumps(data_cache["concept_defs"], ensure_ascii=False))
                if _ready_to_merge():
                    merge_and_rank()
                continue

            # ---- similarity / relation streams ----
            if ch in ("similarity_adjusted", "similarity_scored"):
                try:
                    data_cache["similarity"] = json.loads(data)
                except Exception:
                    data_cache["similarity"] = []
                r.set("similarity_last_results", json.dumps(data_cache["similarity"], ensure_ascii=False))
                if _ready_to_merge():
                    merge_and_rank()
                continue

            if ch in ("relation_adjusted", "relation_scored"):
                try:
                    data_cache["relation"] = json.loads(data)
                except Exception:
                    data_cache["relation"] = []
                r.set("relation_last_results", json.dumps(data_cache["relation"], ensure_ascii=False))
                if _ready_to_merge():
                    merge_and_rank()
                continue

            # ---- goal predictions ----
            if ch == "goal_predicted":
                try:
                    items = json.loads(data)
                except Exception:
                    items = []
                goal_map = {
                    it.get("concept_id", it.get("concept")): it.get("goal", it.get("inferred_goals", ""))
                    for it in (items or [])
                }
                data_cache["goal_predicted"] = goal_map
                if data_cache["similarity"] is None and r.get("similarity_last_results"):
                    try:
                        data_cache["similarity"] = json.loads(r.get("similarity_last_results"))
                    except Exception:
                        data_cache["similarity"] = []
                if data_cache["relation"] is None and r.get("relation_last_results"):
                    try:
                        data_cache["relation"] = json.loads(r.get("relation_last_results"))
                    except Exception:
                        data_cache["relation"] = []
                if data_cache["similarity"] and data_cache["relation"] and not data_cache["round2_triggered"]:
                    r.publish("peer_similarity", json.dumps(data_cache["relation"], ensure_ascii=False))
                    r.publish("peer_relation", json.dumps(data_cache["similarity"], ensure_ascii=False))
                    data_cache["round2_triggered"] = True
                if _ready_to_merge():
                    merge_and_rank()
                continue

            # Fallback R2 trigger when both streams are present but no goal_predicted yet
            if (data_cache["similarity"] and data_cache["relation"]
                    and not data_cache["round2_triggered"]):
                r.publish("peer_similarity", json.dumps(data_cache["relation"], ensure_ascii=False))
                r.publish("peer_relation", json.dumps(data_cache["similarity"], ensure_ascii=False))
                data_cache["round2_triggered"] = True

            # ---- debater / verifier / critique ----
            if ch == "debater_challenges":
                try:
                    payload = json.loads(data)
                except Exception:
                    payload = {}
                data_cache["debater"] = payload.get("challenges", [])
                if _ready_to_merge():
                    merge_and_rank()
                continue

            if ch == "verification_result":
                try:
                    payload = json.loads(data)
                except Exception:
                    payload = {}

                vid = str(payload.get("id", "") or "")
                cov_obj = (payload.get("coverage") or {})
                if not vid or not isinstance(cov_obj, dict) or not cov_obj:
                    print("[Coordinator] ignore verification_result with empty/missing id/coverage")
                    continue

                verification_by_id[vid] = payload
                r.set(f"verification_by_id:{vid}", json.dumps(payload, ensure_ascii=False))
                cov_obj = payload.get("coverage") or {}
                new_cov_sig = hashlib.md5(json.dumps(cov_obj, sort_keys=True).encode("utf-8")).hexdigest()

                if _same_id(vid, data_cache.get("id")):
                    last_cov_sig_by_id[vid] = new_cov_sig
                    data_cache["verifier"] = payload.get("challenges", [])
                    data_cache["verification_payload"] = payload
                    if _ready_to_merge():
                        merge_and_rank()
                else:
                    prev = last_published_by_id.get(vid)
                    if prev:
                        prev_cov = ((prev.get("verification") or {}).get("coverage") or {})
                        prev_cov_sig = hashlib.md5(json.dumps(prev_cov, sort_keys=True).encode("utf-8")).hexdigest()
                        if prev_cov_sig == new_cov_sig:
                            print(f"[Coordinator] skip republish (identical coverage) | id={vid}")
                            continue
                    if prev:
                        prev = dict(prev)
                        prev["verification"] = payload
                        try:
                            cov = float((payload.get("coverage") or {}).get("option_coverage") or 0.0)
                            sev = (payload.get("coverage") or {}).get("severity") or {}
                            contra = int(sev.get("contradictions", 0))
                            prev["accepted"] = (cov >= MIN_COVERAGE) and (contra <= MAX_CONTRADICTIONS)
                            print(f"[Coordinator] republish with verifier | id={vid} | cov={cov:.2f} | contra={contra}")
                        except Exception:
                            pass
                        pj = json.dumps(prev, ensure_ascii=False)
                        r.publish(PUBLISH_CHANNEL, pj)
                        r.publish(FINAL_ANSWER_CHANNEL, pj)
                        r.set(f"coordinator_last_output_by_id:{vid}", pj)
                        last_published_by_id[vid] = prev
                    else:
                        print(f"[Coordinator] cached verifier for past id={vid} (no prior publish to update)")
                continue

            if ch == "critique_result":
                try:
                    data_cache["critique"] = json.loads(data)
                except Exception:
                    data_cache["critique"] = {}
                continue

            # ---- Option-level NLI ----
            if ch == "option_nli_scores":
                try:
                    payload = json.loads(data)
                    if _same_id(payload.get("id"), data_cache.get("id")):
                        labs, pr = _normalize_nli_scores(payload.get("scores", {}))
                        data_cache["nli_scores"] = labs
                        data_cache["nli_probs"]  = pr
                        if _ready_to_merge():
                            merge_and_rank()
                except Exception as e:
                    print("[Coordinator] option_nli_scores error:", e)
                continue

            # ---- Graph streams (both names supported) ----
            if ch in ("graph_reasoned", "graph_result"):
                try:
                    payload = json.loads(data)
                except Exception:
                    payload = {}
                pid = payload.get("id")
                # accept for current id only
                if not pid or not _same_id(pid, data_cache.get("id")):
                    continue
                gp = _extract_graph_probs(payload) or payload.get("option_scores") or {}
                if gp:
                    data_cache["graph_scores"] = gp
                data_cache["graph_chains"] = payload.get("support_chains", data_cache.get("graph_chains") or {})
                if not data_cache.get("passage_quotes"):
                    data_cache["passage_quotes"] = payload.get("passage_sentences", [])[:6]
                data_cache["evidence_sent_for"] = ""  # allow one more evidence-aware send
                print(f"[Coordinator] graph_received ch={ch} id={pid} :: {data_cache['graph_scores']}")
                if _ready_to_merge():
                    merge_and_rank()
                continue

            # ---- LLM output ----
            if ch == "llm_output":
                try:
                    payload = json.loads(data)
                except Exception:
                    payload = {}
                pid = payload.get("id")
                if not pid or _same_id(pid, data_cache.get("id")):
                    data_cache["llm_result"] = payload.get("llm_result", payload)
                    try:
                        r.set("llm_last_output", json.dumps(payload, ensure_ascii=False))
                    except Exception:
                        pass

                    # --- Second-pass NLI challenge if LLM letter disagrees with confident NLI top ---
                    try:
                        lr = data_cache.get("llm_result") or {}
                        llm_letter = (lr.get("answer_letter") or "").strip().upper()
                        nli = data_cache.get("nli_probs") or {}
                        top_k, top_p = _nli_top(nli)
                        picked_p = float((nli.get(llm_letter) or {}).get("entails", 0.0))
                        if top_k and llm_letter and top_k != llm_letter and top_p >= NLI_REASK_THRESH and (top_p - picked_p) >= NLI_REASK_MARGIN:
                            opts = data_cache.get("options_dict") or _options_to_dict(data_cache.get("options") or [])
                            challenge = _build_nli_challenge_prompt(data_cache.get("question",""), opts, nli, llm_letter, top_k)
                            r.publish(LLM_REGEN_CHANNEL, json.dumps({"id": data_cache.get("id",""), "prompt": challenge}, ensure_ascii=False))
                            print(f"[Coordinator] llm_regen_request ← NLI-challenge (LLM={llm_letter} vs NLI={top_k})")
                    except Exception as _e:
                        print("[Coordinator] NLI second-pass trigger skipped:", _e)

                    if _ready_to_merge():
                        merge_and_rank()
                continue

            # ---- user input ----
            if ch == "user_input":
                try:
                    payload = json.loads(data) if data and data.strip().startswith("{") else data
                except Exception:
                    payload = data

                try:
                    r.set("last_user_input", data if isinstance(data, str) else json.dumps(payload, ensure_ascii=False))
                except Exception:
                    pass

                if isinstance(payload, dict):
                    data_cache["question"] = payload.get("question") or ""
                    data_cache["passage"]  = payload.get("passage")  or payload.get("raw_passage") or ""
                    incoming_opts = payload.get("options", [])
                    norm_list = _normalize_options(incoming_opts)
                    data_cache["options"] = norm_list
                    data_cache["options_dict"] = _options_to_dict(norm_list)

                    data_cache["id"] = str(payload.get("id", "") or "")
                    data_cache["task_type"] = (payload.get("task_type") or "").lower()

                    # reset per-id flags and caches
                    data_cache["regen_sent_for"] = ""
                    data_cache["evidence_sent_for"] = ""
                    data_cache["graph_scores"] = {}
                    data_cache["graph_chains"] = {}
                    data_cache["passage_quotes"] = []
                    data_cache["nli_scores"] = {}
                    data_cache["nli_probs"]  = {}
                    data_cache["verification_payload"] = {}
                    data_cache["verifier"] = []
                    data_cache["last_verif_sig"] = ""

                    # Attach cached verifier for this id if present
                    vid = data_cache["id"]
                    if vid in verification_by_id:
                        data_cache["verification_payload"] = verification_by_id[vid]
                    else:
                        raw_v = r.get(f"verification_by_id:{vid}")
                        if raw_v:
                            try:
                                data_cache["verification_payload"] = json.loads(raw_v)
                            except Exception:
                                pass

                    if not data_cache["planned_agents"]:
                        data_cache["planned_agents"] = list(set(DEFAULT_PLAN) | SAFE_CORE)

                    # fast first-pass MCQ call (NLI-aware prompt; no evidence yet)
                    if data_cache["task_type"] == "logiqa_mcq" and data_cache["question"]:
                        cov_map = _cov_map_from_verifier(data_cache.get("verification_payload") or {})
                        eliminate = _nli_elimination(data_cache.get("nli_probs") or {})
                        prompt = _build_llm_prompt(
                            data_cache.get("passage","") or data_cache.get("question",""),
                            data_cache.get("question",""),
                            data_cache["options"][:4],
                            [],  # no snippets yet for the quick pass
                            {},  # no graph yet
                            data_cache.get("nli_probs") or {},
                            cov_map,
                            eliminate
                        )
                        llm_payload = {
                            "id": data_cache["id"],
                            "question": data_cache["question"],
                            "options": data_cache["options"][:4],
                            "passage": data_cache["passage"],
                            "task_type": "logiqa_mcq",
                            "self_consistency": True,
                            "k": int(os.getenv("EVAL_K", 3)),
                            "prompt": prompt,
                            "eliminate": eliminate,
                            "nli_probs": data_cache.get("nli_probs") or {},
                        }
                        r.publish(LLM_INPUT_CHANNEL, json.dumps(llm_payload, ensure_ascii=False))
                        print("[Coordinator] llm_input ← MCQ (self-consistency, quick, NLI-aware)")
                else:
                    s = str(payload or "").strip()
                    data_cache["question"] = s
                    data_cache["id"] = ""
                    if not data_cache["planned_agents"]:
                        data_cache["planned_agents"] = list(set(DEFAULT_PLAN) | SAFE_CORE)

                if _ready_to_merge():
                    merge_and_rank()
                continue

            # ---- Merge whenever ready (allows concept-only) ----
            if _ready_to_merge():
                merge_and_rank()
                data_cache["round2_triggered"] = False

        except Exception as e:
            print("[Coordinator] error:", e)

if __name__ == "__main__":
    run()
