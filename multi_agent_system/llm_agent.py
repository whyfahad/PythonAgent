#!/usr/bin/env python3
# llm_agent.py — LoRA Mistral + Self-Consistency for MCQ + evidence mode + regen hook
# Key safeguards:
# - Never emit angle-bracket placeholders
# - Always produce A–D lines + a single-letter “Answer: X — …”
# - Evidence-aware prompting when coordinator provides snippets/evidence/priors
# - Deterministic forced-choice fallback if no clean letter is found

import os
import json
import re
from collections import Counter
from typing import Optional, List, Dict

import torch
import redis
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# ───────────────────────── Redis wiring ─────────────────────────
REDIS_HOST = os.environ.get("REDIS_HOST", "localhost")
REDIS_PORT = int(os.environ.get("REDIS_PORT", "6379"))
IN_CH      = os.environ.get("LLM_IN_CH", "llm_input")
OUT_CH     = os.environ.get("LLM_OUT_CH", "llm_output")
REGEN_CH   = os.environ.get("LLM_REGEN_CH", "llm_regen_request")

r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=0, decode_responses=True)

# ───────────────────────── Model setup ─────────────────────────
BASE_MODEL = os.environ.get("BASE_MODEL", "mistralai/Mistral-7B-Instruct-v0.1")
LORA_ADAPTER_PATH = os.environ.get("LORA_ADAPTER_PATH", "./mistral_lora_logiqa_bf16/checkpoint-4000")

print("[LLMAgent] Loading tokenizer and base model…")
tok = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True, use_fast=False)
if tok.pad_token_id is None and tok.eos_token_id is not None:
    tok.pad_token = tok.eos_token

# Choose a dtype only if CUDA is available (bfloat16 on GPU); on CPU let HF pick defaults
dtype = torch.bfloat16 if torch.cuda.is_available() else None
mdl = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=dtype, device_map="auto")
if LORA_ADAPTER_PATH and os.path.exists(LORA_ADAPTER_PATH):
    mdl = PeftModel.from_pretrained(mdl, LORA_ADAPTER_PATH)
mdl.eval()
print("[LLMAgent] Model loaded and ready.")

# ───────────────────────── Regex & helpers ─────────────────────────
HEAD_PAT    = re.compile(r"(?m)^\s*([A-D])[\)\.]\s*(.+)")
ANSWER_PAT  = re.compile(r"(?im)^\s*Answer:\s*([A-D])\s*[)\.\-–—:]?\s*(.*)$")
QUOTE_PAT   = re.compile(r'"[^"\n]{10,}"')
BADTOK_PAT  = re.compile(r"[<>]")                     # angle-bracket placeholders
GENERIC_PAT = re.compile(r"\bone sentence\b", re.I)   # literal “one sentence” artifacts

IGNORE_PREFIXES = tuple(s.lower() for s in [
    "question:", "options:", "passage:", "format strictly", "what is the most logical answer?",
    "do not", "explain", "reason:", "rationale:"
])

def _gen(prompt: str, *, max_new_tokens=160, do_sample=True, temperature=0.7, top_p=0.9) -> str:
    """Generate and strip echoed prompt if present."""
    inputs = tok(prompt, return_tensors="pt").to(mdl.device)
    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
    )
    if do_sample:
        gen_kwargs.update(dict(temperature=temperature, top_p=top_p))
    with torch.no_grad():
        out = mdl.generate(**inputs, **gen_kwargs)
    text = tok.decode(out[0], skip_special_tokens=True)
    if text.startswith(prompt):
        text = text[len(prompt):].strip()
    return text.strip()

def _normalize_options(options) -> List[str]:
    lines = []
    for i, opt in enumerate((options or [])[:4]):
        label = "ABCD"[i]
        txt = str(opt or "")
        if not re.match(rf"^\s*{label}[\.\)]\s", txt, flags=re.I):
            txt = f"{label}. {txt}"
        lines.append(txt)
    while len(lines) < 4:
        label = "ABCD"[len(lines)]
        lines.append(f"{label}. …")
    return lines[:4]

def _compose_quick_mcq(passage: str, question: str, options: List[str]) -> str:
    opts = "\n".join(_normalize_options(options))
    pre = []
    if passage and passage.strip():
        pre.append(f"Passage:\n{passage.strip()}\n")
    pre.append(f"Question: {question}")
    # IMPORTANT: no angle brackets in the required format lines
    return (
        "Solve the multiple-choice question. Write exactly 5 lines:\n"
        "A) one concise sentence\n"
        "B) one concise sentence\n"
        "C) one concise sentence\n"
        "D) one concise sentence\n"
        "Answer: X — one concise reason\n\n"
        + "\n".join(pre) + "\n"
        "Options:\n" + opts + "\n"
        "Now write only those 5 lines."
    )

def _compose_evidence_prompt(
    *, question: str, options: List[str], passage_sentences: List[str],
    option_evidence: Dict[str, List[str]], prior_soft: Optional[Dict[str, float]]=None
) -> str:
    opts = "\n".join(_normalize_options(options))
    # Quote the provided sentences to bias grounded outputs
    support = "\n".join(f"- \"{s}\"" for s in (passage_sentences or [])[:8]) or "(no quotes)"
    pri_txt = ", ".join(f"{k}:{float(prior_soft.get(k,0.0)):.2f}" for k in ["A","B","C","D"]) if prior_soft else ""
    ev_lines = []
    for k in ["A","B","C","D"]:
        ev = option_evidence.get(k, []) if isinstance(option_evidence, dict) else []
        if ev:
            ev_lines.append(f"Option {k} evidence:")
            for b in ev[:3]:
                ev_lines.append(f"- {b}")
        else:
            ev_lines.append(f"Option {k} evidence:\n-")
    # Again, no angle brackets in the format!
    return (
        "Use ONLY the quoted Passage snippets and the per-option evidence. No outside facts.\n\n"
        f"Question: {question}\n\n"
        "Passage quotes:\n" + support + "\n\n"
        + (("Soft priors (sum≈1): " + pri_txt + "\n\n") if pri_txt else "")
        + "Options:\n" + opts + "\n\n"
        + "\n".join(ev_lines) + "\n\n"
        "Write exactly these 5 lines:\n"
        "A) one sentence grounded in the quotes/evidence\n"
        "B) one sentence grounded in the quotes/evidence\n"
        "C) one sentence grounded in the quotes/evidence\n"
        "D) one sentence grounded in the quotes/evidence\n"
        "Answer: X — one concise reason grounded in the quotes\n"
        "No extra lines; do not repeat the question or options."
    )

def _forced_choice(question: str, passage: str, options: List[str]) -> str:
    opts = "\n".join(_normalize_options(options))
    prompt = (
        "Answer with ONLY one letter (A, B, C, or D). No words.\n\n"
        + (f"Passage:\n{(passage or '').strip()}\n\n" if passage else "")
        + f"Question: {question}\nOptions:\n{opts}\n\nAnswer: "
    )
    raw = _gen(prompt, do_sample=False, max_new_tokens=2)
    m = re.search(r"\b([A-D])\b", raw)
    return m.group(1).upper() if m else ""

def _sanitize_block(text: str, *, require_quote: bool=False) -> str:
    """
    Return a clean 5-line block:
      A) …
      B) …
      C) …
      D) …
      Answer: <A/B/C/D> — …
    Rejects if any A–D is missing, or if lines contain placeholders/angle-brackets/generic filler.
    If require_quote=True, each A–D line must include a \"…\" fragment.
    """
    if not isinstance(text, str) or not text.strip():
        return ""
    found = {}
    for m in HEAD_PAT.finditer(text):
        k = m.group(1).upper()
        v = (m.group(2) or "").strip()
        low = v.lower()
        if k in found:
            continue
        if any(low.startswith(p) for p in IGNORE_PREFIXES):
            continue
        if BADTOK_PAT.search(v) or GENERIC_PAT.search(v):
            continue
        if require_quote and not QUOTE_PAT.search(v):
            continue
        found[k] = v

    if not all(k in found for k in ["A","B","C","D"]):
        return ""

    # Answer line
    ans_m = ANSWER_PAT.search(text)
    if ans_m:
        ans_letter = ans_m.group(1).upper()
        ans_why = (ans_m.group(2) or "").strip()
        if BADTOK_PAT.search(ans_why) or GENERIC_PAT.search(ans_why):
            ans_why = ""
        if require_quote and not QUOTE_PAT.search(ans_why):
            q_src = found.get(ans_letter, "")
            q = QUOTE_PAT.search(q_src)
            if q:
                ans_why = (q.group(0) + " therefore " + ans_why).strip(" ")
        answer_line = f"Answer: {ans_letter} — {ans_why}".rstrip(" —")
    else:
        answer_line = "Answer: "

    return "\n".join([f"A) {found['A']}",
                      f"B) {found['B']}",
                      f"C) {found['C']}",
                      f"D) {found['D']}",
                      answer_line])

def _self_consistency(prompt: str, *, k: int, temperature=0.7, top_p=0.9) -> Dict:
    k = max(1, int(k))
    votes, rat_texts = [], []
    for _ in range(k):
        txt = _gen(prompt, do_sample=True, temperature=temperature, top_p=top_p, max_new_tokens=160)
        m = ANSWER_PAT.search(txt)
        votes.append(m.group(1).upper() if m else "Unknown")
        rat_texts.append(txt.strip())
    tally = {k: v for k, v in Counter(votes).items() if k in {"A","B","C","D"}}
    letter = max(tally, key=tally.get) if tally else ""
    rationale = rat_texts[-1] if rat_texts else ""
    return {"answer_letter": letter, "votes": tally, "rationale": rationale}

def _publish(ex_id: str, result: Dict):
    out = {"id": ex_id, "agent": "llm_agent", "llm_result": result}
    payload = json.dumps(out, ensure_ascii=False)
    r.publish(OUT_CH, payload)
    try:
        r.set("llm_last_output", payload)
    except Exception:
        pass
    print(f"[LLMAgent] Published llm_result for id={ex_id}: {result}")

# ───────────────────────── Main loop ─────────────────────────
def run():
    pub = r.pubsub(ignore_subscribe_messages=True)
    pub.subscribe(IN_CH, REGEN_CH)
    print(f"[LLMAgent] Listening on '{IN_CH}' and '{REGEN_CH}'")

    for msg in pub.listen():
        try:
            ch = msg.get("channel"); data = msg.get("data")
            if isinstance(ch, bytes): ch = ch.decode()
            if isinstance(data, bytes): data = data.decode()

            payload = {}
            if isinstance(data, str) and data.strip().startswith("{"):
                try: payload = json.loads(data)
                except Exception: payload = {}
            elif isinstance(data, dict):
                payload = data
            if not payload:
                continue

            ex_id = payload.get("id", "unknown")

            # ── Evidence-aware / standard MCQ ──
            if ch == IN_CH and (payload.get("task_type") == "logiqa_mcq") and payload.get("question"):
                q = payload["question"]
                opts = payload.get("options", [])
                pas  = payload.get("passage") or payload.get("raw_passage") or ""

                use_evidence = bool(payload.get("option_evidence") or payload.get("passage_sentences") or payload.get("prior_soft"))
                if use_evidence:
                    prompt = _compose_evidence_prompt(
                        question=q,
                        options=opts,
                        passage_sentences=payload.get("passage_sentences", []),
                        option_evidence=payload.get("option_evidence", {}) or {},
                        prior_soft=payload.get("prior_soft", {}) or {}
                    )
                    k = int(payload.get("k") or os.getenv("EVAL_K", 3))
                    res = _self_consistency(prompt, k=k, temperature=float(payload.get("temperature") or 0.6), top_p=float(payload.get("top_p") or 0.9))
                else:
                    prompt = _compose_quick_mcq(pas, q, opts)
                    k = int(payload.get("k") or os.getenv("EVAL_K", 3))
                    res = _self_consistency(prompt, k=k, temperature=float(payload.get("temperature") or 0.7), top_p=float(payload.get("top_p") or 0.9))

                # Sanitize block (reject placeholders/angle-brackets); if fail, deterministic retry
                clean = _sanitize_block(res.get("rationale",""))
                if not clean:
                    retry_txt = _gen(prompt, do_sample=False, max_new_tokens=160)
                    clean = _sanitize_block(retry_txt)
                if not clean:
                    clean = "A) \nB) \nC) \nD) \nAnswer: "

                # Enforce final answer letter: prefer sanitized, else forced-choice
                m = ANSWER_PAT.search(clean)
                ans_letter = m.group(1).upper() if m else ""
                if not ans_letter:
                    ans_letter = _forced_choice(q, pas, opts) or res.get("answer_letter") or "A"
                    clean = re.sub(r"(?im)^\s*Answer:.*$", f"Answer: {ans_letter} — ", clean)
                    if "Answer:" not in clean:
                        clean += f"\nAnswer: {ans_letter} — "

                res["answer_letter"] = ans_letter
                res["rationale"] = clean
                _publish(ex_id, res)
                continue

            # ── Regen path ──
            if ch == REGEN_CH and payload.get("prompt"):
                regen_q = payload["prompt"]
                strict = (
                    "Rewrite the answer using only the given Passage. Each line must contain a short quoted fragment.\n"
                    "Write exactly these 5 lines:\n"
                    "A) one sentence with a direct Passage quote\n"
                    "B) one sentence with a direct Passage quote\n"
                    "C) one sentence with a direct Passage quote\n"
                    "D) one sentence with a direct Passage quote\n"
                    "Answer: X — one concise reason using a quote\n\n"
                    + regen_q
                )
                txt = _gen(strict, do_sample=False, max_new_tokens=180)
                clean = _sanitize_block(txt, require_quote=True)
                if not clean:
                    txt2 = _gen(strict, do_sample=False, max_new_tokens=180)
                    clean = _sanitize_block(txt2, require_quote=True)
                    if not clean:
                        clean = 'A) ""\nB) ""\nC) ""\nD) ""\nAnswer: '

                m = ANSWER_PAT.search(clean)
                ans = m.group(1).upper() if m else ""
                if not ans:
                    ans = "A"
                    clean = re.sub(r"(?im)^\s*Answer:.*$", f"Answer: {ans} — ", clean)
                    if "Answer:" not in clean:
                        clean += f"\nAnswer: {ans} — "

                _publish(ex_id, {"answer_letter": ans, "votes": {}, "rationale": clean, "regen": True})
                continue

            # ── Free prompt passthrough ──
            if ch == IN_CH and payload.get("prompt"):
                txt = _gen(payload["prompt"], do_sample=False, max_new_tokens=200)
                _publish(ex_id, {"answer_letter": "", "votes": {}, "rationale": txt})
                continue

        except Exception as e:
            print("[LLMAgent] Error:", e)

if __name__ == "__main__":
    run()
