#!/usr/bin/env python3
# option_nli_agent.py — fast per-option NLI scoring (premise: passage; hypothesis: Q→O claim)
# Listens:  user_input, verification_input (fallback)
# Publishes: option_nli_scores  (payload: {"id": ..., "scores": {"A":{entails,neutral,contradicts}, ...}})

import os, json, re, time
import redis

# === Transformers (optional, falls back to heuristic if HF not available) ===
NLI_READY = False
try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import torch
    MODEL_NAME = os.getenv("NLI_MODEL", "facebook/bart-large-mnli")
    _tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    _mdl = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    _mdl.eval()
    NLI_READY = True
except Exception:
    NLI_READY = False

# === Redis wiring ===
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
SUB_CH     = ["user_input", "verification_input"]
PUB_CH     = "option_nli_scores"
r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=0, decode_responses=True)

# === helpers ===
_OPT_HEAD = re.compile(r"^\s*([A-D])[\.\)]\s*(.*)$")
def _opts_from_payload(p):
    if isinstance(p.get("options_dict"), dict):
        return {k: (p["options_dict"].get(k,"") or "").strip() for k in "ABCD"}
    out = {k:"" for k in "ABCD"}
    for i, raw in enumerate((p.get("options") or [])[:4]):
        k = "ABCD"[i]
        s = str(raw or "")
        m = _OPT_HEAD.match(s)
        out[k] = (m.group(2) if m else s).strip()
    return out

def _clean(s): return (s or "").replace("\r\n","\n").strip()

def _hypothesis(question, opt_text):
    q = _clean(question)
    o = _clean(opt_text)
    # phrase option as a claim/conclusion derived from the passage & question:
    # keeps it generic and works decently for LogiQA
    return f"{q} Therefore, the correct answer is: {o}"

def _hf_nli(premise, hypothesis):
    with torch.no_grad():  # type: ignore
        enc = _tok.encode_plus(premise, hypothesis, return_tensors="pt", truncation=True, max_length=512)
        logits = _mdl(**enc).logits[0]  # type: ignore
        probs = logits.softmax(-1).tolist()
    # BART-MNLI order: [contradiction, neutral, entailment]
    c, n, e = probs
    return {"entails": float(e), "neutral": float(n), "contradicts": float(c)}

def _heuristic_nli(premise, hypothesis):
    # ultra-light fallback: Jaccard overlap on content words + negation mismatch
    import re
    STOP = set("the a an and or but if then than to of in on for with as by at from that this these those be is are was were been being it its their there here which who whom whose into over under such".split())
    NEG  = {"no","not","never","none","cannot","can't","won't","doesn't","isn't","aren't","wasn't","weren't","don't","didn't"}
    def toks(x): return [t for t in re.findall(r"[a-zA-Z0-9]+", (x or "").lower()) if t not in STOP]
    p, h = set(toks(premise)), set(toks(hypothesis))
    inter = len(p & h); uni = len(p | h) or 1
    j = inter/uni
    pneg = bool(p & NEG); hneg = bool(h & NEG)
    if j > 0.35 and pneg == hneg:   return {"entails": 0.75, "neutral": 0.2, "contradicts": 0.05}
    if j < 0.10:                     return {"entails": 0.15, "neutral": 0.7,  "contradicts": 0.15}
    if pneg != hneg and j > 0.12:    return {"entails": 0.1,  "neutral": 0.25, "contradicts": 0.65}
    return {"entails": 0.35, "neutral": 0.5, "contradicts": 0.15}

def _score_all(passage, question, options_map):
    out = {}
    for k in "ABCD":
        hyp = _hypothesis(question, options_map.get(k,""))
        out[k] = _hf_nli(passage, hyp) if NLI_READY else _heuristic_nli(passage, hyp)
    return out

def run():
    pub = r.pubsub(ignore_subscribe_messages=True)
    pub.subscribe(*SUB_CH)
    print(f"[OptionNLI] subscribed: {SUB_CH} | model={'BART-MNLI' if NLI_READY else 'heuristic'}")

    for msg in pub.listen():
        try:
            ch = msg.get("channel"); data = msg.get("data")
            if isinstance(ch, bytes): ch = ch.decode()
            if isinstance(data, bytes): data = data.decode()
            if not isinstance(data, str) or not data.strip().startswith("{"):
                continue
            payload = json.loads(data)
            sid = str(payload.get("id") or "")
            if not sid: continue

            passage = _clean(payload.get("passage") or payload.get("raw_passage") or payload.get("input_passage") or "")
            question = _clean(payload.get("question") or payload.get("raw_question") or "")
            if not passage or not question:
                continue
            options = _opts_from_payload(payload)
            scores = _score_all(passage, question, options)
            out = {"id": sid, "scores": scores, "meta": {"ts": time.time()}}
            r.publish("option_nli_scores", json.dumps(out, ensure_ascii=False))
            print(f"[OptionNLI] published id={sid} :: top={max(scores, key=lambda k: scores[k]['entails'])}")
        except Exception as e:
            print("[OptionNLI] error:", e)

if __name__ == "__main__":
    run()
