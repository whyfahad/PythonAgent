#!/usr/bin/env python3
"""
verifier_nli.py — Verifier + Option-level NLI (evidence-aware), v3.2

Listens on:
  - user_input
  - coordinator_output
  - llm_output
  - verification_input

Publishes:
  - verification_result
  - option_nli_scores     ← NEW: per-option NLI labels/probabilities for Coordinator

What it does:
  • Extracts a clean passage (premise) and an LLM rationale (hypothesis set)
  • Prefers quoted evidence: if a rationale cites a verbatim fragment from the passage,
    treat that claim as highly likely entailed (guarded by simple sanity checks)
  • NLI-check each rationale claim → flag neutrals/contradictions
  • Enforces A–D coverage by splitting rationale by options, yields coverage score 0..1
  • Summarizes contradiction severity for Coordinator gating
  • Auto-mines sentence evidence per option if no rationale exists
  • Aggregates per-option NLI distributions (entails/neutral/contradicts) and publishes them
"""

import os
import re
import json
import time
import hashlib
from dataclasses import dataclass, asdict
from typing import List, Dict, Tuple, Optional

import redis

# =========================
# Optional NLI (transformers)
# =========================
NLI_READY = False
try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import torch
    _NLI_MODEL_NAME = os.environ.get("NLI_MODEL", "facebook/bart-large-mnli")
    _tokenizer = AutoTokenizer.from_pretrained(_NLI_MODEL_NAME)
    _model = AutoModelForSequenceClassification.from_pretrained(_NLI_MODEL_NAME)
    _model.eval()
    NLI_READY = True
except Exception:
    NLI_READY = False

# =========================
# Redis wiring
# =========================
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=0, decode_responses=True)

SUB_CHANNELS = ["user_input", "coordinator_output", "llm_output", "verification_input"]
PUB_VERIFY_CH = "verification_result"
PUB_NLI_CH    = "option_nli_scores"   # ← Coordinator listens to this

# =========================
# Config toggles
# =========================
QUOTE_ENTAIL        = int(os.getenv("VERIFIER_QUOTE_ENTAIL", "1")) == 1
QUOTE_MIN_CHARS     = int(os.getenv("VERIFIER_QUOTE_MIN_CHARS", "6"))
NEUTRAL_WEIGHT      = float(os.getenv("VERIFIER_NEUTRAL_WEIGHT", "0.4"))
AUTO_EVIDENCE       = int(os.getenv("VERIFIER_AUTO_EVIDENCE", "1")) == 1
AUTO_EVIDENCE_TOPK  = int(os.getenv("VERIFIER_AUTO_EVIDENCE_TOPK", "1"))
PUBLISH_OPTION_NLI  = int(os.getenv("VERIFIER_PUBLISH_OPTION_NLI", "1")) == 1
NLI_SMOOTH_EPS      = float(os.getenv("VERIFIER_NLI_SMOOTH_EPS", "0.05"))  # Laplace smoothing for per-option probs
NLI_NEU_SHIFT       = float(os.getenv("VERIFIER_NLI_NEU_SHIFT", "0.0"))    # add to neutral mass ([-0.2..0.2]) if needed

# =========================
# Per-id state & dedupe
# =========================
state: Dict[str, Dict] = {}
last_ver_sig: Dict[str, str] = {}
last_nli_sig: Dict[str, str] = {}

def _sig_for(sample_id: str, passage: str, rationale: str, options: Dict[str, str]) -> str:
    blob = json.dumps({"id": sample_id, "p": passage, "r": rationale, "o": options}, sort_keys=True, ensure_ascii=False)
    return hashlib.md5(blob.encode("utf-8")).hexdigest()

def _sig_for_option_nli(sample_id: str, passage: str, options: Dict[str, str], buckets: Dict[str, List[str]]) -> str:
    blob = json.dumps({"id": sample_id, "p": passage, "o": options, "b": buckets}, sort_keys=True, ensure_ascii=False)
    return hashlib.md5(blob.encode("utf-8")).hexdigest()

# =========================
# Text utilities
# =========================

_SENT_SPLIT = re.compile(r"(?<=[\.\!\?])\s+(?=[A-Z0-9])")
_OPTION_HEAD = re.compile(r"(?im)^\s*([A-D])[\.\)]\s+")
_QUOTE_RX = re.compile(r"[\"“”‘’'][^\"“”‘’']{2,}[\"“”‘’']")  # naive quoted span
_QUOTE_FROM_EVID_RX = re.compile(r'From Passage:\s*["“]?(.+?)["”]?(?:\s*\([^)]*\))?$')

_STOPWORDS = {
    "the","a","an","and","or","but","if","then","than","to","of","in","on","for","with","as",
    "by","at","from","that","this","these","those","is","are","was","were","be","been","being",
    "it","its","their","there","here","which","who","whom","whose","into","over","under","such"
}

def _strip_quotes(s: str) -> str:
    return _QUOTE_RX.sub(" ", s or "").strip()

def _normalize_text(s: str) -> str:
    return (s or "").replace("\r\n", "\n").strip()

def _tokenize_lower(s: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9]+", (s or "").lower())

def _content_tokens(s: str) -> List[str]:
    toks = [t for t in _tokenize_lower(s) if t not in _STOPWORDS and len(t) >= 3]
    toks.sort(key=len, reverse=True)
    return toks[:6]

def _key_token(s: str) -> str:
    toks = _content_tokens(s)
    return toks[0] if toks else ""

def _pull_passage_quote(bit: str) -> str:
    s = str(bit or "").strip()
    m = _QUOTE_FROM_EVID_RX.search(s)
    return m.group(1).strip() if m else s

def _split_passage_into_sents(passage: str) -> List[str]:
    text = _normalize_text(passage)
    if not text:
        return []
    sents = []
    for s in _SENT_SPLIT.split(text):
        s = s.strip()
        if 4 <= len(s) <= 500:
            sents.append(s)
    return sents[:64]

def _best_sentences_for_option(passage: str, snippets: List[str], option_text: str, k: int = 1) -> List[str]:
    """
    Light retrieval: score candidate sentences by content-token overlap + substring bonus.
    Prefer coordinator snippets; fallback to passage sentences.
    """
    candidates = []
    seen = set()
    for s in (snippets or []) + _split_passage_into_sents(passage):
        if s in seen:
            continue
        seen.add(s)
        candidates.append(s)

    if not candidates or not option_text.strip():
        return []

    opt_toks = set(_content_tokens(option_text))
    if not opt_toks:
        return []

    def score(sent: str) -> float:
        stoks = set(_content_tokens(sent))
        if not stoks:
            return 0.0
        inter = len(opt_toks & stoks)
        uni = len(opt_toks | stoks)
        base = inter / max(1, uni)
        bonus = 0.15 if option_text.lower() in sent.lower() else 0.0
        return base + bonus

    scored = sorted(((score(s), s) for s in candidates), key=lambda x: x[0], reverse=True)
    top = [s for sc, s in scored if sc > 0.0][:k]
    return top

def _make_structured_rationale(option_evidence: Dict[str, List[str]]) -> str:
    """
    Build an A–D rationale block from structured evidence (quoted) so coverage works.
    """
    if not isinstance(option_evidence, dict):
        return ""
    lines = []
    for k in ["A", "B", "C", "D"]:
        ev = option_evidence.get(k) or []
        if ev:
            qbits = []
            for s in ev:
                frag = _pull_passage_quote(str(s))
                if frag:
                    qbits.append(f'(From Passage: "{frag}")')
            lines.append(f"{k}) " + " ".join(qbits) if qbits else f"{k})")
        else:
            lines.append(f"{k})")
    return "\n".join(lines).strip()

def _rationale_from_option_texts(option_texts: Dict[str, str]) -> str:
    """Fallback: create empty A–D headers so buckets exist (weak but structured)."""
    lines = []
    for k in ["A","B","C","D"]:
        txt = (option_texts.get(k) or "").strip()
        lines.append(f"{k}) {txt}" if txt else f"{k})")
    return "\n".join(lines)

def _extract_passage(payload: dict) -> str:
    for k in ("passage", "raw_passage", "input_passage"):
        v = payload.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    ev = payload.get("evidence") or {}
    if isinstance(ev, dict):
        v = ev.get("passage")
        if isinstance(v, str) and v.strip():
            return v.strip()

    block = (payload.get("input_passage") or payload.get("question") or payload.get("query") or "").strip()
    if "Passage:" in block:
        after = block.split("Passage:", 1)[1]
        if "Question:" in after:
            after = after.split("Question:", 1)[0]
        return after.strip()
    return block

def _extract_passage_snippets(payload: dict) -> List[str]:
    out = []
    for key in ("passage_sentences", "passage_sentences_used"):
        if isinstance(payload.get(key), list):
            out.extend([str(s).strip() for s in payload[key] if str(s).strip()])
    ev = payload.get("evidence") or {}
    if isinstance(ev, dict) and isinstance(ev.get("passage_sentences"), list):
        out.extend([str(s).strip() for s in ev["passage_sentences"] if str(s).strip()])
    # de-dup
    seen = set(); uniq = []
    for s in out:
        if s not in seen:
            uniq.append(s); seen.add(s)
    return uniq[:8]

def _extract_rationale(payload: dict) -> str:
    # explicit per-option rationales
    for key in ("option_rationales", "rationales_by_option"):
        rmap = payload.get(key)
        if isinstance(rmap, dict):
            try:
                norm = {k.upper(): str(v) for k, v in rmap.items() if k.upper() in {"A","B","C","D"}}
                return _rationale_from_option_texts(norm)
            except Exception:
                pass

    llm_result = payload.get("llm_result") or {}
    if isinstance(llm_result, dict):
        rat = llm_result.get("rationale")
        if isinstance(rat, str) and rat.strip():
            return rat.strip()
    rat2 = payload.get("rationale")
    if isinstance(rat2, str) and rat2.strip():
        return rat2.strip()
    return ""

def _clean_rationale_blob(rationale: str) -> str:
    garbage_markers = [
        "| , B, C or D, then a brief rationale.",
        "then a brief rationale.",
        "Options:\nA.", "Options:\nB.", "Options:\nC.", "Options:\nD.",
        "Options:", "Question:", "Passage:", "Query:", "Answer:"
    ]
    s = rationale or ""
    for g in garbage_markers:
        s = s.replace(g, " ")
    return re.sub(r"\s+", " ", s).strip()

def _split_into_claims(rationale: str, max_len: int = 320) -> List[str]:
    rationale = _clean_rationale_blob(rationale)
    if not rationale:
        return []
    header_like = re.compile(r"(?i)^[A-D]\s*(?:[.)]|—|-)\s*(?:rationale:)?\s*$")
    numbered = re.findall(r"(?:^\s*\d+[\.\)]\s+.+?)(?=(?:\n\s*\d+[\.\)]\s+)|\Z)", rationale, flags=re.S|re.M)
    sents: List[str] = []
    if numbered:
        for chunk in numbered:
            line = re.sub(r"^\s*\d+[\.\)]\s+", "", chunk).strip()
            if 3 <= len(line) <= max_len and not header_like.match(line):
                sents.append(line)
    else:
        for s in _SENT_SPLIT.split(rationale):
            s = s.strip()
            if len(s) < 3 or len(s) > max_len:
                continue
            if re.match(r"^[A-D][\.\)]\s", s):
                continue
            if s.lower().startswith("answer:"):
                continue
            if header_like.match(s):
                continue
            sents.append(s)
    return sents[:25]

# =========================
# NLI / quote-aware scoring
# =========================

def _find_quotes(s: str) -> List[str]:
    spans = []
    for m in _QUOTE_RX.finditer(s or ""):
        txt = m.group(0).strip()
        core = txt[1:-1].strip() if len(txt) >= 2 else ""
        if len(core) >= QUOTE_MIN_CHARS:
            spans.append(core)
    return spans

def _quote_supported(passage: str, snippets: List[str], claim: str) -> bool:
    if not QUOTE_ENTAIL or not claim:
        return False
    qspans = _find_quotes(claim)
    if not qspans:
        return False
    haystacks = [passage] + (snippets or [])
    hay = "\n".join([h for h in haystacks if h])
    for q in qspans:
        if q and q in hay:
            return True
    return False

def _nli_predict(premise: str, hypothesis: str) -> Tuple[str, float, Tuple[float,float,float]]:
    premise = _normalize_text(premise)
    hypothesis = _normalize_text(hypothesis)
    if not premise or not hypothesis:
        return ("neutral", 0.0, (0.0,1.0,0.0))

    if NLI_READY:
        with torch.no_grad():  # type: ignore[name-defined]
            inputs = _tokenizer.encode_plus(  # type: ignore[name-defined]
                premise, hypothesis, return_tensors="pt", truncation=True, max_length=512
            )
            outputs = _model(**inputs)  # type: ignore[name-defined]
            probs = outputs.logits[0].softmax(-1).tolist()
        try:
            prob_contra, prob_neutral, prob_entail = probs
        except Exception:
            prob_contra = prob_neutral = prob_entail = 1/3
        if premise[:80] == hypothesis[:80]:
            return ("entails", 0.99, (prob_contra, prob_neutral, 0.99))
        if prob_entail >= prob_neutral and prob_entail >= prob_contra:
            return ("entails", float(prob_entail), (prob_contra, prob_neutral, prob_entail))
        if prob_contra >= prob_neutral:
            return ("contradicts", float(prob_contra), (prob_contra, prob_neutral, prob_entail))
        return ("neutral", float(prob_neutral), (prob_contra, prob_neutral, prob_entail))
    return _heuristic_entail(premise, hypothesis)

_NEGATION_TOKENS = {
    "no","not","never","none","nobody","nothing","nowhere","neither","nor","without",
    "cannot","can't","won't","doesn't","isn't","aren't","wasn't","weren't","don't",
    "didn't","shouldn't","wouldn't","couldn't"
}

def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)

def _heuristic_entail(premise: str, hypothesis: str) -> Tuple[str, float, Tuple[float,float,float]]:
    p_toks = set(_tokenize_lower(premise))
    h_toks = set(_tokenize_lower(hypothesis))
    overlap = _jaccard(p_toks - _NEGATION_TOKENS, h_toks - _NEGATION_TOKENS)
    p_neg = bool(_NEGATION_TOKENS & p_toks)
    h_neg = bool(_NEGATION_TOKENS & h_toks)
    if overlap < 0.08:
        return ("neutral", 0.35, (0.2, 0.6, 0.2))
    if p_neg != h_neg and overlap > 0.12:
        return ("contradicts", 0.6, (0.6, 0.3, 0.1))
    if overlap > 0.33:
        conf = min(0.9, 0.5 + overlap)
        return ("entails", conf, (0.1, 0.2, conf))
    return ("neutral", 0.45, (0.2, 0.6, 0.2))

# =========================
# Option coverage analysis
# =========================

@dataclass
class OptionFinding:
    option: str
    found: bool
    claims: List[str]
    verdicts: List[str]        # "entails" | "neutral" | "contradicts"
    coverage_score: float      # 0..1

def _coverage_score(verdicts: List[str]) -> float:
    if not verdicts:
        return 0.0
    weights = {"entails": 1.0, "neutral": NEUTRAL_WEIGHT, "contradicts": -1.0}
    raw = sum(weights.get(v, 0.0) for v in verdicts) / len(verdicts)
    return max(0.0, min(1.0, (raw + 1.0) / 2.0))

def _extract_options(payload: dict) -> Dict[str, str]:
    out = {"A":"", "B":"", "C":"", "D":""}
    opts = payload.get("options")
    if isinstance(opts, dict):
        for k in out.keys():
            v = opts.get(k)
            if isinstance(v, str):
                out[k] = v.strip()
        return out
    if isinstance(opts, list):
        for raw in opts:
            if not isinstance(raw, str):
                continue
            m = _OPTION_HEAD.match(raw)
            if m:
                out[m.group(1).upper()] = _OPTION_HEAD.sub("", raw).strip()
        return out
    # Fallback: scrape from blobs
    blob = "\n".join([
        payload.get("question") or "",
        payload.get("rationale") or "",
        (payload.get("llm_result") or {}).get("rationale") or "",
    ])
    buckets = {k: [] for k in out.keys()}
    current = None
    for line in blob.splitlines():
        m = _OPTION_HEAD.match(line)
        if m:
            current = m.group(1).upper()
            buckets[current].append(_OPTION_HEAD.sub("", line).strip()); continue
        if current and line.strip():
            buckets[current].append(line.strip())
    for k in out.keys():
        out[k] = " ".join(buckets[k]).strip()
    return out

def _split_rationale_by_option(rationale: str, options: Dict[str, str]) -> Dict[str, List[str]]:
    buckets = {k: [] for k in ["A", "B", "C", "D"]}
    text = (rationale or "").replace("\r\n", "\n").strip()
    if not text:
        return buckets
    current = None
    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        if re.match(r"(?im)^\s*answer\s*:", line):
            current = None
            continue
        m = _OPTION_HEAD.match(line)
        if m:
            current = m.group(1).upper()
            rest = _OPTION_HEAD.sub("", line).strip()
            if rest:
                buckets[current].append(rest)
            continue
        if current:
            buckets[current].append(line)
    # join multi-line chunks into sentence-ish claims
    for k in buckets:
        if not buckets[k]:
            continue
        joined: List[str] = []
        buf = []
        for chunk in buckets[k]:
            buf.append(chunk)
            if re.search(r"[.!?]$", chunk) or len(" ".join(buf)) > 180:
                joined.append(" ".join(buf).strip()); buf = []
        if buf:
            joined.append(" ".join(buf).strip())
        buckets[k] = [c for c in joined if len(c) > 2]
    return buckets

# =========================
# Core verify logic
# =========================

def _score_claim_with_quotes(passage: str, snippets: List[str], claim: str, require_token: str = "") -> Tuple[str, float, Tuple[float,float,float]]:
    """
    Conservative quote-aware entailment:
    - require some non-quote content in the claim
    - if require_token provided (e.g., a key option token), it must appear in the non-quoted content
    """
    nonq = _strip_quotes(claim)
    if len(nonq) < 6:
        return _nli_predict(passage, claim)
    if require_token:
        tok = require_token.lower().strip()
        if tok and tok not in nonq.lower():
            return _nli_predict(passage, claim)
    if _quote_supported(passage, snippets, claim):
        # high-confidence entailment with a bit of mass moved to entail
        return ("entails", 0.92, (0.03, 0.05, 0.92))
    return _nli_predict(passage, claim)

def _aggregate_option_probs(verdicts: List[str]) -> Dict[str, float]:
    # Laplace-smoothed frequency → probability
    cE = verdicts.count("entails")
    cN = verdicts.count("neutral")
    cC = verdicts.count("contradicts")
    sE = cE + NLI_SMOOTH_EPS
    sN = cN + NLI_SMOOTH_EPS + NLI_NEU_SHIFT
    sC = cC + NLI_SMOOTH_EPS
    Z = max(1e-9, sE + sN + sC)
    return {"entails": float(sE/Z), "neutral": float(sN/Z), "contradicts": float(sC/Z)}

def _maybe_autosynthesize(st: Dict):
    """If we have passage+options but no rationale/evidence, mine sentence evidence per option."""
    if not AUTO_EVIDENCE:
        return
    if st.get("rationale"):
        return
    passage = st.get("passage") or ""
    if not passage:
        return
    options = st.get("options") or {"A":"","B":"","C":"","D":""}
    snippets = st.get("passage_snippets") or []

    option_evidence: Dict[str, List[str]] = {"A":[],"B":[],"C":[],"D":[]}
    any_ev = False
    for k in ["A","B","C","D"]:
        opt_txt = options.get(k, "")
        picks = _best_sentences_for_option(passage, snippets, opt_txt, k=AUTO_EVIDENCE_TOPK)
        if picks:
            option_evidence[k] = picks
            any_ev = True

    if any_ev:
        st["rationale"] = _make_structured_rationale(option_evidence)

def _verify_id(sample_id: str):
    bundle = state.get(sample_id) or {}
    passage = bundle.get("passage", "")
    rationale = bundle.get("rationale", "")
    options = bundle.get("options", {"A":"", "B":"", "C":"", "D":""})
    snippets = bundle.get("passage_snippets", [])
    graph = bundle.get("graph_probs")  # optional passthrough

    # last chance: auto evidence if still empty
    if passage and not rationale:
        _maybe_autosynthesize(bundle)
        rationale = bundle.get("rationale", "")

    sig = _sig_for(sample_id, passage, rationale, options)
    if last_ver_sig.get(sample_id) == sig:
        # even if verification_result is deduped, we may still want to (re)publish option_nli_scores
        pass
    last_ver_sig[sample_id] = sig

    if not passage or not rationale:
        return

    # ---------- Claim-level NLI (not bucketed) ----------
    claims = _split_into_claims(rationale)
    challenges = []
    weak_cnt = strong_cnt = 0
    for i, claim in enumerate(claims, start=1):
        label, conf, _ = _score_claim_with_quotes(passage, snippets, claim)
        if label == "entails":
            continue
        issue = "Reasoning step not entailed" if label == "neutral" else "Reasoning step contradicts passage"
        severity = 0.55 if label == "neutral" else 0.85
        weak_cnt += (label == "neutral")
        strong_cnt += (label == "contradicts")
        has_quote = bool(_find_quotes(claim))
        challenges.append({
            "concept": "LLM",
            "issue": issue,
            "detail": f"Step {i}: \"{claim}\" → {label} (conf={conf:.2f})" + (" [quoted]" if has_quote else ""),
            "severity": severity
        })
    summary = []
    if strong_cnt:
        summary.append({"issue": "Contradictions in rationale", "count": strong_cnt, "avg_severity": 0.85})
    if weak_cnt:
        summary.append({"issue": "Non-entailed (neutral) steps", "count": weak_cnt, "avg_severity": 0.55})

    # ---------- Option coverage + per-option NLI ----------
    by_opt = _split_rationale_by_option(rationale, options)
    findings: List[OptionFinding] = []
    all_verdicts: List[str] = []
    option_probs: Dict[str, Dict[str, float]] = {}

    for opt in ["A", "B", "C", "D"]:
        claims_opt = by_opt.get(opt, [])
        verdicts: List[str] = []
        keytok = _key_token(options.get(opt, ""))
        if claims_opt:
            for c in claims_opt:
                label, _, _ = _score_claim_with_quotes(passage, snippets, c, require_token=keytok)
                verdicts.append(label)
        else:
            # Fallback: directly test the option text against the best sentence(s)
            best = _best_sentences_for_option(passage, snippets, options.get(opt, ""), k=1)
            if best:
                label, _, _ = _nli_predict(best[0], options.get(opt, ""))
                verdicts.append(label)

        findings.append(OptionFinding(
            option=opt,
            found=bool(claims_opt),
            claims=claims_opt,
            verdicts=verdicts,
            coverage_score=_coverage_score(verdicts),
        ))
        all_verdicts.extend(verdicts)
        option_probs[opt] = _aggregate_option_probs(verdicts)

    severity = {
        "contradictions": sum(v == "contradicts" for v in all_verdicts),
        "neutrals":       sum(v == "neutral" for v in all_verdicts),
        "entailed":       sum(v == "entails" for v in all_verdicts),
    }
    option_coverage = round(sum(f.coverage_score for f in findings) / 4.0, 3)

    coverage = {
        "option_findings": [asdict(f) for f in findings],
        "option_coverage": option_coverage,
        "severity": severity,
        "policy": {"min_coverage": 0.55, "max_contradictions": 0}
    }

    # ---------- Publish verification_result ----------
    out = {"id": sample_id, "challenges": challenges, "summary": summary, "coverage": coverage}
    if isinstance(graph, dict):
        out["graph"] = graph
    r.publish(PUB_VERIFY_CH, json.dumps(out, ensure_ascii=False))
    state[sample_id]["last_seen"] = time.time()

    # ---------- Publish option_nli_scores (labels/probabilities) ----------
    if PUBLISH_OPTION_NLI:
        # Choose label = argmax of probs per option
        scores_payload = {k: option_probs.get(k, {"entails":0.0,"neutral":1.0,"contradicts":0.0}) for k in ["A","B","C","D"]}
        nli_sig = _sig_for_option_nli(sample_id, passage, options, by_opt)
        if last_nli_sig.get(sample_id) != nli_sig:
            r.publish(PUB_NLI_CH, json.dumps({"id": sample_id, "scores": scores_payload}, ensure_ascii=False))
            last_nli_sig[sample_id] = nli_sig

# =========================
# Redis event loop
# =========================

def _ingest_common(sample_id: str) -> Dict:
    return state.setdefault(sample_id, {
        "passage": "", "passage_snippets": [], "rationale": "",
        "options": {"A":"","B":"","C":"","D":""}, "graph_probs": None,
        "last_seen": time.time()
    })

def run():
    pub = r.pubsub(ignore_subscribe_messages=True)
    pub.subscribe(*SUB_CHANNELS)
    print(f"[VerifierNLI] subscribed: {SUB_CHANNELS} | NLI_READY={NLI_READY}")

    # one-time catch-up
    try:
        cached_ids = set()
        for key, handler in (
            ("last_user_input", "user_input"),
            ("coordinator_last_output", "coordinator_output"),
            ("llm_last_output", "llm_output"),
        ):
            raw = r.get(key)
            if not raw:
                continue
            try:
                payload = json.loads(raw)
            except Exception:
                continue
            sid = payload.get("id")
            if not sid:
                continue
            st = _ingest_common(sid)

            # shared extraction
            if handler in ("user_input", "coordinator_output"):
                st["passage"] = _extract_passage(payload) or st["passage"]
                snips = _extract_passage_snippets(payload)
                if snips:
                    st["passage_snippets"] = snips
                if payload.get("options_dict") and isinstance(payload["options_dict"], dict):
                    st["options"] = _extract_options({"options": payload["options_dict"]})
                if payload.get("options"):
                    st["options"] = _extract_options(payload)

                # evidence/rationale
                opt_ev = payload.get("option_evidence") or ((payload.get("evidence") or {}).get("option_evidence"))
                if not st["rationale"] and isinstance(opt_ev, dict):
                    st["rationale"] = _make_structured_rationale(opt_ev)

                # passthrough graph
                st["graph_probs"] = payload.get("graph_probs") or ((payload.get("evidence") or {}).get("graph_probs"))

            if handler == "llm_output":
                st["rationale"] = _extract_rationale(payload) or st["rationale"]

            cached_ids.add(sid)

        for sid in list(cached_ids):
            st = state.get(sid) or {}
            if st.get("passage"):
                _maybe_autosynthesize(st)
            if st.get("passage") and st.get("rationale"):
                _verify_id(sid)
    except Exception as _e:
        print("[VerifierNLI] catch-up skipped:", _e)

    # live loop
    for msg in pub.listen():
        try:
            ch = msg.get("channel"); data = msg.get("data")
            if isinstance(ch, bytes): ch = ch.decode()
            if isinstance(data, bytes): data = data.decode()

            if isinstance(data, str):
                try:
                    payload = json.loads(data) if data.strip().startswith("{") else {}
                except Exception:
                    payload = {}
            elif isinstance(data, dict):
                payload = data
            else:
                payload = {}

            # Avoid loops if coordinator already embedded verification object
            if ch == "coordinator_output":
                if isinstance(payload.get("verification"), dict) and payload["verification"].get("coverage"):
                    # Still ingest options & snippets for option_nli downstream in case rationale changes later
                    sid = payload.get("id") or ""
                    if sid:
                        st = _ingest_common(sid)
                        snips = _extract_passage_snippets(payload)
                        if snips:
                            st["passage_snippets"] = snips
                    continue

            sample_id = payload.get("id") or ""
            if not sample_id:
                continue
            st = _ingest_common(sample_id)

            # Capture options early
            if payload.get("options"):
                st["options"] = _extract_options(payload)

            if ch == "user_input":
                st["passage"] = _extract_passage(payload) or st["passage"]

            elif ch == "coordinator_output":
                st["passage"] = _extract_passage(payload) or st["passage"]
                snips = _extract_passage_snippets(payload)
                if snips:
                    st["passage_snippets"] = snips
                if payload.get("options_dict") and isinstance(payload["options_dict"], dict):
                    st["options"] = _extract_options({"options": payload["options_dict"]})
                # evidence/rationale
                opt_ev = payload.get("option_evidence") or ((payload.get("evidence") or {}).get("option_evidence"))
                if not st["rationale"] and isinstance(opt_ev, dict):
                    st["rationale"] = _make_structured_rationale(opt_ev)
                # passthrough graph
                st["graph_probs"] = payload.get("graph_probs") or ((payload.get("evidence") or {}).get("graph_probs"))

            elif ch == "llm_output":
                st["rationale"] = _extract_rationale(payload) or st["rationale"]

            elif ch == "verification_input":
                # Passage
                passage = _extract_passage(payload)
                if not passage:
                    sn = payload.get("passage_sentences") or payload.get("passage_sentences_used") or []
                    passage = " ".join([str(s).strip() for s in sn if str(s).strip()])
                if passage:
                    st["passage"] = passage
                # Snippets
                if isinstance(payload.get("passage_sentences"), list):
                    st["passage_snippets"] = [str(s).strip() for s in payload["passage_sentences"] if str(s).strip()]
                elif isinstance(payload.get("passage_sentences_used"), list):
                    st["passage_snippets"] = [str(s).strip() for s in payload["passage_sentences_used"] if str(s).strip()]
                # Options
                if isinstance(payload.get("options"), (list, dict)):
                    st["options"] = _extract_options(payload)
                elif isinstance(payload.get("options_dict"), dict):
                    st["options"] = _extract_options({"options": payload["options_dict"]})
                # Rationale
                rat = _extract_rationale(payload)
                if not rat:
                    opt_ev = payload.get("option_evidence") or ((payload.get("evidence") or {}).get("option_evidence"))
                    if isinstance(opt_ev, dict):
                        rat = _make_structured_rationale(opt_ev)
                if rat:
                    st["rationale"] = rat
                # Graph
                st["graph_probs"] = payload.get("graph_probs") or ((payload.get("evidence") or {}).get("graph_probs"))
                if st["passage"]:
                    _maybe_autosynthesize(st)
                if st["passage"] and st["rationale"]:
                    _verify_id(sample_id)
                continue

            # verify when ready
            if st["passage"]:
                _maybe_autosynthesize(st)
            if st["passage"] and st["rationale"]:
                _verify_id(sample_id)

            # light GC
            if len(state) > 2000:
                now = time.time()
                doomed = [k for k, v in state.items() if now - v.get("last_seen", now) > 3600]
                for k in doomed[:200]:
                    state.pop(k, None)

        except Exception as e:
            print("[VerifierNLI] error:", e)

if __name__ == "__main__":
    run()
