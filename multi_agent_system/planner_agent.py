import redis
import json
import time
import re
import os

# Connect to Redis
r = redis.Redis(host='localhost', port=6379, db=0)

USER_INPUT_CHANNEL = "user_input"
PLANNER_OUTPUT_CHANNEL = "task_plan"

def classify_question_type(question):
    """Basic heuristic classification of question type."""
    q = question.lower()

    if re.search(r"\binfer\b|\binferred\b|\bmost likely\b", q):
        return "inference"
    elif re.search(r"\bnot\b|\bexcept\b|\bfalse\b", q):
        return "negation"
    elif re.search(r"\bmain idea\b|\bsummary\b", q):
        return "summary"
    elif re.search(r"\brelation\b|\bconnected\b", q):
        return "relation"
    else:
        return "general_reasoning"

def determine_plan(question_type):
    """Returns a list of agents to invoke based on question type."""
    plan = {
        "inference": ["concept_extraction", "similarity", "relation", "goal_prediction", "verifier", "llm"],
        "negation": ["concept_extraction", "relation", "verifier", "llm"],
        "summary": ["concept_extraction", "similarity", "llm"],
        "relation": ["concept_extraction", "relation", "goal_prediction", "llm"],
        "general_reasoning": ["concept_extraction", "similarity", "relation", "llm"]
    }
    return plan.get(question_type, plan["general_reasoning"])

def handle_user_input(payload):
    q_id = payload.get("id", f"q_{int(time.time())}")
    question = payload.get("question", "")

    question_type = classify_question_type(question)
    agent_plan = determine_plan(question_type)

    plan_payload = {
        "id": q_id,
        "question": question,
        "question_type": question_type,
        "planned_agents": agent_plan,
        "timestamp": time.time()
    }

    # Log for debugging
    with open(f"planner_logs/{q_id}.json", "w") as f:
        json.dump(plan_payload, f, indent=2)

    r.publish(PLANNER_OUTPUT_CHANNEL, json.dumps(plan_payload))
    print(f"[Planner] Published task plan for '{q_id}': {agent_plan}", flush=True)

def run_planner():
    pubsub = r.pubsub()
    pubsub.subscribe(USER_INPUT_CHANNEL)
    print(f"[Planner] Listening on '{USER_INPUT_CHANNEL}'...", flush=True)

    for msg in pubsub.listen():
        if msg["type"] != "message":
            continue
        try:
            data = json.loads(msg["data"].decode())
            handle_user_input(data)
        except Exception as e:
            print(f"[Planner]  Error: {e}", flush=True)

if __name__ == "__main__":
    os.makedirs("planner_logs", exist_ok=True)
    run_planner()
