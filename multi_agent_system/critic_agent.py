# critique_module.py — unified Verifier + Debater + LLM reasoning checks
import os, json, re, math
import redis
from typing import List, Dict, Any, Tuple
from transformers import pipeline

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
IN_CH  = os.getenv("CRITIQUE_IN", "coordinator_output")
OUT_CH = os.getenv("CRITIQUE_OUT", "critique_result")

# Initialize Redis
r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=0, decode_responses=True)

# NLI pipeline (entailment/contradiction/neutral)
# NOTE: This loads once at process start; keep as a dedicated process for performance.
nli = pipeline("text-classification", model="facebook/bart-large-mnli")

ANS_LETTER_RE = re.compile(r"^[A-D]$", re.IGNORECASE)

def entail(premise: str, hypothesis: str) -> Tuple[str, float]:
    """MNLI-style entailment check with short truncation guards."""
    hyp = (hypothesis or "").strip()
    if not hyp:
        return "EMPTY", 0.0
    try:
        res = nli({"premise": premise[:1800], "hypothesis": hyp[:400]}, truncation=True)[0]
        return res["label"], float(res["score"])
    except Exception:
        return "ERROR", 0.0

def split_steps(text: str) -> List[str]:
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if len(p.strip()) > 4]

# ------------------------- Debater-style heuristics ------------------------- #
def debater_checks(item: Dict[str, Any], options: List[str]) -> List[Dict[str, Any]]:
    issues = []
    concept = item.get("concept_id") or item.get("concept", "")

    goals = item.get("goals", [])
    justification = " ".join(item.get("justifications", []) or [])
    confidence_delta = float(item.get("confidence_delta", 0.0))
    sources = item.get("sources", [])

    weak_goal = (not goals) or (len((goals[0] or "").strip()) < 5)
    weak_just = len(justification.strip()) < 20
    low_delta = confidence_delta < 0.02
    weak_support = len(sources) < 2

    if weak_goal:
        issues.append({"concept": concept, "issue": "Missing/weak goal", "severity": 0.55})
    if low_delta:
        issues.append({"concept": concept, "issue": "Low confidence delta", "severity": 0.45})
    if weak_just:
        issues.append({"concept": concept, "issue": "Short/unclear justification", "severity": 0.60})
    if weak_support:
        issues.append({"concept": concept, "issue": "Only one agent supported", "severity": 0.45})

    # MCQ completeness (mentioning options in reasoning)
    if options:
        mentioned = sum(1 for opt in options if str(opt).lower() in justification.lower())
        if mentioned < max(1, math.ceil(len(options) * 0.5)):
            issues.append({"concept": concept, "issue": "Incomplete option consideration", "severity": 0.50})

    return issues

# ----------------------- Per-concept verification -------------------------- #
def verify_item(passage: str, item: Dict[str, Any], options: List[str]) -> List[Dict[str, Any]]:
    concept = item.get("concept_id") or item.get("concept", "")
    justifications = " ".join(item.get("justifications", []) or [])
    goals = item.get("goals", [])
    problems: List[Dict[str, Any]] = []

    # 1) Goal entailment
    goal_text = goals[0] if goals else ""
    if goal_text:
        lbl, sc = entail(passage, goal_text)
        if lbl != "ENTAILMENT" or sc < 0.60:
            problems.append({
                "concept": concept,
                "issue": "Goal not entailed",
                "detail": f"{lbl} ({sc:.2f}) for goal '{goal_text}'",
                "severity": 0.70
            })
    else:
        problems.append({
            "concept": concept,
            "issue": "Missing/weak goal",
            "detail": "No usable goal string provided.",
            "severity": 0.55
        })

    # 2) Reasoning steps entailment
    for i, step in enumerate(split_steps(justifications)):
        lbl, sc = entail(passage, step)
        if lbl != "ENTAILMENT":
            problems.append({
                "concept": concept,
                "issue": f"Reasoning step {i+1} not entailed",
                "detail": f"{lbl} ({sc:.2f}) :: {step[:120]}",
                "severity": 0.60
            })

    # 3) Conclusion alignment (if an answer was embedded per item)
    final_answer = (item.get("answer") or "").lower()
    if final_answer and final_answer not in justifications.lower():
        problems.append({
            "concept": concept,
            "issue": "Answer not supported in justification",
            "detail": f"Answer '{final_answer}' not found in reasoning",
            "severity": 0.50
        })

    # 4) Debater heuristics
    problems.extend(debater_checks(item, options))
    return problems

# ----------------------- LLM Agent reasoning checks ------------------------ #
def verify_llm_reasoning(passage: str, question: str, options: List[str], llm_answer_letter: str, llm_rationale: str) -> List[Dict[str, Any]]:
    issues: List[Dict[str, Any]] = []

    # Normalize/validate answer letter
    letter = (llm_answer_letter or "").strip().upper()
    if not ANS_LETTER_RE.match(letter):
        issues.append({
            "concept": "LLM",
            "issue": "Invalid LLM answer letter",
            "detail": f"letter='{llm_answer_letter}'",
            "severity": 0.65
        })

    # Rationale entailment against passage/question
    premise = (passage or "").strip()
    if not premise:
        premise = (question or "").strip()

    for i, step in enumerate(split_steps(llm_rationale or "")):
        lbl, sc = entail(premise, step)
        if lbl != "ENTAILMENT":
            issues.append({
                "concept": "LLM",
                "issue": f"LLM rationale step {i+1} not entailed",
                "detail": f"{lbl} ({sc:.2f}) :: {step[:120]}",
                "severity": 0.60
            })

    # Option grounding (ensure rationale references at least one option keyword)
    if options:
        mentioned = sum(1 for opt in options if str(opt).lower() in (llm_rationale or "").lower())
        if mentioned < 1:
            issues.append({
                "concept": "LLM",
                "issue": "LLM rationale lacks option grounding",
                "detail": "Rationale does not mention any option content.",
                "severity": 0.50
            })

    return issues

# ----------------------- Summarization of issues --------------------------- #
def summarize(challenges: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not challenges:
        return []
    buckets: Dict[str, List[float]] = {}
    for ch in challenges:
        key = ch.get("issue", "unspecified")
        buckets.setdefault(key, []).append(float(ch.get("severity", 0.5)))
    scored = sorted(
        ({"issue": k, "avg_severity": sum(v)/len(v), "count": len(v)} for k, v in buckets.items()),
        key=lambda x: x["avg_severity"],
        reverse=True
    )
    return list(scored)[:3]

# ------------------------------ Main loop ---------------------------------- #
def run():
    pub = r.pubsub(ignore_subscribe_messages=True)
    pub.subscribe(IN_CH)
    print(f"[CritiqueModule] Listening on '{IN_CH}', publishing to '{OUT_CH}'")

    for msg in pub.listen():
        try:
            raw = msg.get("data")
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="ignore")
            payload = json.loads(raw) if raw and raw.strip().startswith("{") else {}

            passage = payload.get("input_passage", "") or payload.get("question", "")
            question = payload.get("question", "")
            options  = payload.get("options", [])
            items    = payload.get("final_ranking", []) or []

            # Per-concept + justification checks
            all_challenges: List[Dict[str, Any]] = []
            for it in items:
                all_challenges.extend(verify_item(passage, it, options))

            # LLM reasoning checks (if present in Coordinator payload)
            llm_answer_letter = payload.get("llm_answer_letter", "")
            llm_rationale     = payload.get("llm_rationale", "")
            if llm_answer_letter or llm_rationale:
                all_challenges.extend(
                    verify_llm_reasoning(passage, question, options, llm_answer_letter, llm_rationale)
                )

            result = {
                "id": payload.get("id", ""),
                "challenges": all_challenges,
                "summary": summarize(all_challenges)
            }
            r.publish(OUT_CH, json.dumps(result, ensure_ascii=False))
            print(f"[CritiqueModule] Published {len(all_challenges)} challenge(s) for id={result['id']}")
        except Exception as e:
            print("[CritiqueModule] Error:", e)

if __name__ == "__main__":
    run()
