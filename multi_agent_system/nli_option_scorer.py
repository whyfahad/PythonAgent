#!/usr/bin/env python3
# nli_option_scorer.py — option-level NLI for A/B/C/D
# Subscribes: user_input, coordinator_output
# Publishes:  option_nli_scores
#
# Payload out:
# {"id":"<qid>","scores":{"A":{"label":"entails","conf":0.91}, ...}}

import os, json, re
import redis

# Optional GPU if available; otherwise CPU is fine
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
IN_CH = ["user_input", "coordinator_output"]
OUT_CH = "option_nli_scores"

NLI_MODEL = os.getenv("NLI_MODEL", "facebook/bart-large-mnli")

r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=0, decode_responses=True)

print("[NLIOption] Loading NLI model:", NLI_MODEL)
tok = AutoTokenizer.from_pretrained(NLI_MODEL)
mdl = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL)
mdl.eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
mdl.to(device)
print("[NLIOption] Ready on", device)

_HEAD = re.compile(r"^\s*([A-D])[\.\)]\s*(.*)$")

def _opts_dict(payload: dict) -> dict:
    # Canonicalize to {"A": "...", "B": "...", "C": "...", "D": "..."}
    if isinstance(payload.get("options_dict"), dict):
        d = {k: (payload["options_dict"].get(k, "") or "").strip() for k in "ABCD"}
        for k in "ABCD": d.setdefault(k, "")
        return d
    out = {k: "" for k in "ABCD"}
    opts = payload.get("options") or []
    for i, raw in enumerate(opts[:4]):
        k = "ABCD"[i]
        s = str(raw or "")
        m = _HEAD.match(s)
        out[k] = (m.group(2).strip() if m else s.strip())
    return out

def _passage(payload: dict) -> str:
    return (payload.get("passage")
            or payload.get("raw_passage")
            or payload.get("input_passage")
            or "").strip()

def _score(premise: str, hypothesis: str) -> dict:
    if not premise or not hypothesis:
        return {"label": "neutral", "conf": 0.0}
    with torch.no_grad():
        x = tok(premise, hypothesis, return_tensors="pt", truncation=True, max_length=512).to(device)
        logits = mdl(**x).logits[0]
        probs = torch.softmax(logits, dim=-1).detach().cpu().tolist()
    # BART-MNLI order: [contradiction, neutral, entailment]
    labels = ["contradicts", "neutral", "entails"]
    idx = max(range(3), key=lambda i: probs[i])
    return {"label": labels[idx], "conf": float(probs[idx])}

def run():
    pub = r.pubsub(ignore_subscribe_messages=True)
    pub.subscribe(*IN_CH)
    print(f"[NLIOption] subscribed: {IN_CH}")
    for msg in pub.listen():
        try:
            ch = msg.get("channel")
            data = msg.get("data")
            if isinstance(ch, bytes): ch = ch.decode()
            if isinstance(data, bytes): data = data.decode()

            payload = {}
            if isinstance(data, str) and data.strip().startswith("{"):
                try:
                    payload = json.loads(data)
                except Exception:
                    payload = {}

            sid = payload.get("id", "")
            if not sid:
                continue

            premise = _passage(payload)
            opts = _opts_dict(payload)
            if not premise or not any(opts.values()):
                continue

            scores = {k: _score(premise, v) for k, v in opts.items() if v}
            out = {"id": sid, "scores": scores}
            r.publish(OUT_CH, json.dumps(out))
            # Optional cache for late joiners
            r.set(f"nli_option_scores:{sid}", json.dumps(out))
            print(f"[NLIOption] published for id={sid}: { {k: v['label'] for k,v in scores.items()} }")
        except Exception as e:
            print("[NLIOption] error:", e)

if __name__ == "__main__":
    run()
