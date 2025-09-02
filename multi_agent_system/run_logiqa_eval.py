#!/usr/bin/env python3
# run_logiqa_eval.py — Push N LogiQA items through the multi-agent pipeline and summarize results.
# Robustly waits for a *useful* final answer (the fused `answer_letter`) instead of the first publish.

import os
import re
import json
import time
import random
import redis
from typing import Dict, List, Tuple, Any

# -------- Paths / Redis --------
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.getenv(
    "LOGIQA_PATH",
    os.path.join(HERE, "LogiQA2.0", "logiqa", "DATA", "LOGIQA", "test_fol.jsonl")
)

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))

# Channels your agents already use
CH_USER_INPUT      = "user_input"
CH_TASK_PLAN       = "task_plan"
CH_FINAL_ANSWER    = "final_answer"        # coordinator mirrors its payload here
CH_VERIFICATION    = "verification_result" # verifier output (optional/mirrored in final)
CH_LLM_OUTPUT      = "llm_output"

TASK_TYPE = "logiqa_mcq"

# Wait behavior (tweakable via env)
EVAL_TIMEOUT_S = float(os.getenv("EVAL_TIMEOUT_S", "75"))
EVAL_LINGER_S  = float(os.getenv("EVAL_LINGER_S",  "3.5"))  # time to keep listening after a valid fused answer arrives

r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=0, decode_responses=True)

# -------- Utilities --------

_OPT_HEAD = re.compile(r"(?im)^\s*([A-D])[\.\)]\s+(.*)$")

def _normalize_options_from_list(lst: List[str]) -> List[str]:
    out = []
    for i, s in enumerate(lst[:4]):
        s = str(s or "").strip()
        label = "ABCD"[i]
        if not s.lower().startswith((f"{label.lower()}.", f"{label.lower()})")):
            s = f"{label}. {s}"
        out.append(s)
    while len(out) < 4:
        label = "ABCD"[len(out)]
        out.append(f"{label}. ...")
    return out[:4]

def _parse_options_from_text_blob(blob: str) -> List[str]:
    if not blob:
        return []
    found: Dict[str, str] = {}
    for m in _OPT_HEAD.finditer(blob):
        k = m.group(1).upper()
        v = m.group(2).strip()
        if k not in found and v:
            found[k] = v
    if all(k in found for k in ["A","B","C","D"]):
        return [f"A. {found['A']}", f"B. {found['B']}", f"C. {found['C']}", f"D. {found['D']}"]
    return []

def _extract_example_fields(rec: Dict[str, Any]) -> Tuple[str, str, List[str], str]:
    passage = str(rec.get("text") or rec.get("passage") or "").strip()
    question = str(rec.get("question") or rec.get("query") or "").strip()

    options = []
    if isinstance(rec.get("options"), list) and rec["options"]:
        options = _normalize_options_from_list(rec["options"])
    else:
        oA, oB, oC, oD = (rec.get("A"), rec.get("B"), rec.get("C"), rec.get("D"))
        if any([oA, oB, oC, oD]):
            options = _normalize_options_from_list([oA, oB, oC, oD])
        if not options:
            blob = "\n".join([passage, question, json.dumps(rec, ensure_ascii=False)]).strip()
            options = _parse_options_from_text_blob(blob)

    gold = ""
    lab = rec.get("label", rec.get("answer", rec.get("gold")))
    if isinstance(lab, int) and lab in [0, 1, 2, 3]:
        gold = "ABCD"[lab]
    elif isinstance(lab, str) and lab.strip().upper() in list("ABCD"):
        gold = lab.strip().upper()

    return passage, question, options[:4], gold

def _publish_task_plan_once():
    # Ensure LLM is included so Coordinator triggers the quick MCQ pass
    plan = {"planned_agents": ["concept_extraction", "similarity", "relation", "llm"]}
    r.publish(CH_TASK_PLAN, json.dumps(plan))
    print("[Harness] Published task plan:", plan)

def _publish_case(sample_id: str, passage: str, question: str, options: List[str]):
    payload = {
        "id": sample_id,
        "passage": passage,
        "question": question,
        "options": options,
        "task_type": TASK_TYPE,
        "self_consistency": True,
    }
    r.publish(CH_USER_INPUT, json.dumps(payload))
    r.set("last_user_input", json.dumps(payload))
    print(f"[Harness] → user_input id={sample_id} (options={len(options)})")

def _extract_fused_answer(payload: Dict[str, Any]) -> str:
    """Prefer the fused Coordinator decision over raw LLM."""
    if not isinstance(payload, dict):
        return ""
    if payload.get("answer_letter"):  # ← fused answer from Coordinator
        return str(payload["answer_letter"]).strip().upper()
    # Often Coordinator also includes raw LLM letter; use as fallback
    if payload.get("llm_answer_letter"):
        return str(payload["llm_answer_letter"]).strip().upper()
    llm_result = payload.get("llm_result")
    if isinstance(llm_result, dict) and llm_result.get("answer_letter"):
        return str(llm_result["answer_letter"]).strip().upper()
    return ""

def _extract_llm_raw(payload: Dict[str, Any]) -> str:
    """Raw LLM answer if available (diagnostics only)."""
    if not isinstance(payload, dict):
        return ""
    if payload.get("llm_answer_letter"):
        return str(payload["llm_answer_letter"]).strip().upper()
    llm_result = payload.get("llm_result")
    if isinstance(llm_result, dict) and llm_result.get("answer_letter"):
        return str(llm_result["answer_letter"]).strip().upper()
    return ""

def _coverage_from_payload(payload: Dict[str, Any]) -> Tuple[float, int, int, int, bool]:
    """Return (coverage, contradictions, neutrals, entailed, accepted) from verification info if present."""
    cov = 0.0; contra = neutr = ent = 0; accepted = bool(payload.get("accepted", False))
    if not isinstance(payload, dict):
        return cov, contra, neutr, ent, accepted
    ver = payload.get("verification") or payload.get("coverage") or {}
    if "coverage" in ver:
        cov = float((ver["coverage"] or {}).get("option_coverage") or 0.0)
        sev = (ver["coverage"] or {}).get("severity") or {}
    else:
        cov = float((payload.get("coverage") or {}).get("option_coverage") or 0.0)
        sev = (payload.get("coverage") or {}).get("severity") or {}
    contra = int(sev.get("contradictions", 0))
    neutr  = int(sev.get("neutrals", 0))
    ent    = int(sev.get("entailed", 0))
    if "accepted" in payload:
        accepted = bool(payload["accepted"])
    return cov, contra, neutr, ent, accepted

def _wait_for_results(sample_id: str, timeout_s: float = EVAL_TIMEOUT_S, linger_s: float = EVAL_LINGER_S) -> Dict[str, Any]:
    """
    Wait until we see a FINAL_ANSWER for this id that has a fused answer letter.
    After the first such payload, keep listening for `linger_s` more seconds,
    resetting the linger clock anytime a *meaningful* update arrives (coverage increases,
    graph/priors appear, or fused_scores change).
    """
    start = time.time()
    best_payload = None
    last_change_at = None

    pub = r.pubsub(ignore_subscribe_messages=True)
    pub.subscribe(CH_FINAL_ANSWER)

    def _maybe_pull_cached():
        try:
            raw = r.get("coordinator_last_output")
            if not raw:
                return None
            p = json.loads(raw)
            return p if str(p.get("id")) == str(sample_id) else None
        except Exception:
            return None

    def _is_meaningful_update(prev: Dict[str,Any], cur: Dict[str,Any]) -> bool:
        if not prev:
            return True
        # change in fused answer or acceptance
        if _extract_fused_answer(prev) != _extract_fused_answer(cur):
            return True
        pc, _, _, _, pa = _coverage_from_payload(prev)
        cc, _, _, _, ca = _coverage_from_payload(cur)
        if cc > pc + 1e-6 or ca != pa:
            return True
        # graph/priors appearance
        if (not prev.get("graph_scores") and cur.get("graph_scores")):
            return True
        # fused_scores vector movement
        if json.dumps(prev.get("fused_scores", {}), sort_keys=True) != json.dumps(cur.get("fused_scores", {}), sort_keys=True):
            return True
        return False

    while time.time() - start < timeout_s:
        msg = pub.get_message(timeout=1.0)

        if not msg:
            cached = _maybe_pull_cached()
            if cached and str(cached.get("id")) == str(sample_id):
                if _extract_fused_answer(cached):
                    if best_payload is None or _is_meaningful_update(best_payload, cached):
                        best_payload = cached
                        last_change_at = time.time()
            if best_payload and last_change_at and (time.time() - last_change_at) >= linger_s:
                break
            continue

        ch, data = msg.get("channel"), msg.get("data")
        if isinstance(ch, bytes): ch = ch.decode()
        if isinstance(data, bytes): data = data.decode()

        try:
            payload = json.loads(data) if isinstance(data, str) and data.strip().startswith("{") else {}
        except Exception:
            payload = {}

        if not payload or str(payload.get("id")) != str(sample_id):
            continue

        if _extract_fused_answer(payload):
            if best_payload is None or _is_meaningful_update(best_payload, payload):
                best_payload = payload
                last_change_at = time.time()

        if best_payload and last_change_at and (time.time() - last_change_at) >= linger_s:
            break

    pub.unsubscribe()

    final_payload = best_payload or {}
    cov, contra, neutr, ent, accepted = _coverage_from_payload(final_payload)
    return {
        "final": final_payload,
        "coverage": cov,
        "contradictions": contra,
        "neutrals": neutr,
        "entailed": ent,
        "accepted": accepted,
        "wait_time": round(time.time() - start, 2),
    }

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                data.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return data

def main(sample_n: int =1000, random_seed: int = 123):
    print(f"[Harness] Using dataset: {DATA_PATH}")
    if not os.path.isfile(DATA_PATH):
        print("❌ Dataset not found. Set LOGIQA_PATH or check the path above.")
        return

    random.seed(random_seed)
    all_rows = load_jsonl(DATA_PATH)
    if not all_rows:
        print(f"❌ No data parsed from {DATA_PATH}")
        return

    _publish_task_plan_once()

    picked = random.sample(all_rows, min(len(all_rows), sample_n * 3))  # oversample to allow skips
    processed = 0
    results = []

    for rec in picked:
        if processed >= sample_n:
            break

        passage, question, options, gold = _extract_example_fields(rec)
        if not question or not options or not passage:
            continue

        sample_id = str(rec.get("id") or f"sample_{processed+1}")
        _publish_case(sample_id, passage, question, options)

        res = _wait_for_results(sample_id)

        final_payload = res.get("final") or {}
        fused_answer = _extract_fused_answer(final_payload)
        raw_llm = _extract_llm_raw(final_payload)

        cov   = float(res.get("coverage") or 0.0)
        contra = int(res.get("contradictions") or 0)
        neutr  = int(res.get("neutrals") or 0)
        ent    = int(res.get("entailed") or 0)
        accepted = bool(res.get("accepted"))

        results.append({
            "id": sample_id,
            "gold": gold,
            "answer": fused_answer,
            "llm_raw": raw_llm,
            "coverage": cov,
            "accepted": accepted,
            "contradictions": contra,
            "neutrals": neutr,
            "entailed": ent,
            "wait_time": res.get("wait_time", 0.0)
        })

        processed += 1
        print(f"[Harness] ✓ id={sample_id}  ans={fused_answer or '-'}  (llm={raw_llm or '-'})  gold={gold or '-'}"
              f"  cov={cov:.2f}  contra={contra}  t={res.get('wait_time',0)}s  accepted={accepted}")

    print("\n========== SUMMARY ({} cases) ==========".format(len(results)))
    ok = 0
    denom = 0
    for row in results:
        has_gold = bool(row["gold"])
        if has_gold:
            denom += 1
            if row["gold"] == row["answer"]:
                ok += 1
        print(f"{row['id']:>8}  ans={row['answer'] or '-'}  gold={row['gold'] or '-'}"
              f"  cov={row['coverage']:.2f}  contra={row['contradictions']}  neutr={row['neutrals']}  ent={row['entailed']}  t={row['wait_time']}s")

    if denom:
        print(f"\nApprox accuracy (where gold present): {ok}/{denom} = {ok/denom:.2%}")
    print("========================================\n")

if __name__ == "__main__":
    # You can also override from env: EVAL_N, EVAL_SEED
    n = int(os.getenv("EVAL_N","1000"))
    seed = int(os.getenv("EVAL_SEED", "123"))
    main(sample_n=n, random_seed=seed)
