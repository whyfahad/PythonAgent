# verifier_agent.py
import redis
import json
import re
import time
from typing import Tuple, List, Dict, Any
from transformers import pipeline

r = redis.Redis(host='localhost', port=6379, db=0)
CHANNELS = {
    "coord_in": "coordinator_output",
    "llm_in": "llm_output",            # NEW: evaluate LLM Agent's reasoning
    "verify_out": "verification_result1"
}

nli = pipeline("text-classification", model="facebook/bart-large-mnli")

def nli_entail(premise: str, hypothesis: str, threshold: float = 0.6) -> Tuple[str, float, bool]:
    if not hypothesis or len(hypothesis.strip()) < 3:
        return "SKIP", 0.0, True
    try:
        res = nli({"premise": premise, "hypothesis": hypothesis}, truncation=True)[0]
        label = res["label"]
        score = float(res["score"])
        ok = (label == "ENTAILMENT" and score >= threshold)
        return label, score, ok
    except Exception:
        return "ERROR", 0.0, False

def split_steps(text: str) -> List[str]:
    if not text:
        return []
    parts = re.split(r"(?<=[\.\?\!])\s+", text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 3]

# cache by id so we can combine coordinator_output and llm_output
cache: Dict[str, Dict[str, Any]] = {}

def verify_inference(co_data: Dict[str, Any], llm_meta: Dict[str, Any]) -> List[Dict[str, Any]]:
    challenges = []
    final_inference = co_data.get("final_ranking", [])
    passage = co_data.get("input_passage", co_data.get("question", "")) or ""
    options = co_data.get("options", [])

    # --- A) Concept-level checks (as before) ---
    for item in final_inference:
        concept = item.get("concept_id") or item.get("concept") or "unknown_concept"
        sources = item.get("sources", [])
        confidence_delta = float(item.get("confidence_delta", 0.0))
        justifications = item.get("justifications", [])
        goals = item.get("goals", [])
        goal_text = goals[0] if goals else ""
        combined_just = " ".join(justifications).strip()

        # 1) Confidence change
        if round(confidence_delta, 4) < 0.01:
            challenges.append({
                "concept": concept,
                "issue": "No meaningful confidence adjustment.",
                "comment": f"{concept} delta={confidence_delta:.4f}"
            })

        # 2) Multi-agent support
        if not ("SimilarityAgent" in sources and "RelationAgent" in sources):
            challenges.append({
                "concept": concept,
                "issue": "Single-agent support.",
                "comment": f"{concept} sources: {sources}"
            })

        # 3) Goal entailment
        label, score, ok = nli_entail(passage, goal_text, threshold=0.6)
        if not ok:
            challenges.append({
                "concept": concept,
                "issue": "Goal not entailed.",
                "comment": f"{label} (score={score:.2f}) for goal '{goal_text}'"
            })

        # 4) Reasoning steps
        for i, step in enumerate(split_steps(combined_just)):
            label, score, ok = nli_entail(passage, step, threshold=0.6)
            if not ok:
                challenges.append({
                    "concept": concept,
                    "issue": f"Reasoning step {i+1} not entailed.",
                    "comment": f"Step: '{step[:100]}...' → {label} ({score:.2f})"
                })

        # 5) Option coverage (soft)
        if options:
            mentioned = [opt for opt in options if str(opt).lower() in combined_just.lower()]
            if len(mentioned) < len(options):
                challenges.append({
                    "concept": concept,
                    "issue": "Incomplete option consideration.",
                    "comment": f"Mentioned options: {mentioned}"
                })

    # --- B) LLM reasoning checks (NEW) ---
    if llm_meta:
        rationale = llm_meta.get("rationale", "")
        votes = llm_meta.get("votes", {})
        winner = llm_meta.get("answer_letter") or llm_meta.get("winner")

        # 6) Vote robustness
        total = sum(votes.values()) if votes else 0
        if total > 0:
            win_votes = votes.get(winner, 0)
            margin = win_votes / total
            if margin < 0.4:
                challenges.append({
                    "concept": "LLM_Answer",
                    "issue": "Low voting margin.",
                    "comment": f"Winner {winner} margin {margin:.2f} with votes {votes}"
                })
        else:
            challenges.append({
                "concept": "LLM_Answer",
                "issue": "No vote data.",
                "comment": "Self-consistency votes unavailable."
            })

        # 7) Rationale entailment
        for i, step in enumerate(split_steps(rationale)):
            label, score, ok = nli_entail(passage, step, threshold=0.6)
            if not ok:
                challenges.append({
                    "concept": "LLM_Answer",
                    "issue": f"LLM rationale step {i+1} not entailed.",
                    "comment": f"Step: '{step[:120]}...' → {label} ({score:.2f})"
                })

    return challenges

def handle_and_publish(id_: str):
    co = cache[id_].get("coordinator")
    if not co:
        return
    # Prefer llm_output (direct) if available; else none
    lo = cache[id_].get("llm_output", {})
    # Build llm_meta for evaluation
    llm_meta = None
    if lo:
        llm_meta = {
            "answer_letter": lo.get("answer_letter") or lo.get("winner"),
            "votes": lo.get("votes") or {},
            "rationale": lo.get("rationale", "")
        }
    challenges = verify_inference(co, llm_meta)
    r.publish(CHANNELS["verify_out"], json.dumps({"id": id_, "challenges": challenges}))
    print(f"[VerifierAgent] Published {len(challenges)} challenge(s) for id={id_}")

def run():
    pubsub = r.pubsub(ignore_subscribe_messages=True)
    pubsub.subscribe(CHANNELS["coord_in"], CHANNELS["llm_in"])
    print(f"[VerifierAgent] Subscribed to '{CHANNELS['coord_in']}' and '{CHANNELS['llm_in']}'")

    for m in pubsub.listen():
        if m["type"] != "message":
            continue
        try:
            ch = m["channel"].decode() if isinstance(m["channel"], bytes) else m["channel"]
            data = m["data"].decode() if isinstance(m["data"], bytes) else m["data"]
            payload = json.loads(data) if data.strip().startswith("{") else {}
            id_ = payload.get("id", "no_id")

            if ch == CHANNELS["coord_in"]:
                cache.setdefault(id_, {})["coordinator"] = payload
            elif ch == CHANNELS["llm_in"]:
                cache.setdefault(id_, {})["llm_output"] = payload

            handle_and_publish(id_)
        except Exception as e:
            print(f"[VerifierAgent] Error: {e}")

if __name__ == "__main__":
    run()
