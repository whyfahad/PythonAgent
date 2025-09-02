# goal_agent.py — skip MCQ tasks; clean logs

import json
import redis

r = redis.Redis(host='localhost', port=6379, db=0, decode_responses=True)

IN_CH = "concept_extracted"
OUT_CH = "goal_predicted"
USER_IN = "user_input"
TASK_CH = "task_plan"

planner_active = {"goal_prediction": True}
last_task_type = ""

def _parse_task(payload):
    if isinstance(payload, dict):
        return (payload.get("task_type") or "").lower()
    return ""

def _simple_goal_stub(label: str) -> str:
    # very light stub; real impl could call an LLM if you like
    if any(k in label for k in ["win","pass","solve","answer"]): return "to succeed"
    if any(k in label for k in ["study","learn","revise"]): return "to learn"
    if any(k in label for k in ["eat","hungry","food"]): return "to eat"
    return ""

def run():
    global last_task_type
    pub = r.pubsub(ignore_subscribe_messages=True)
    pub.subscribe(IN_CH, USER_IN, TASK_CH)
    print(f"[GoalAgent] subscribed: {IN_CH}, {USER_IN}, {TASK_CH}")

    for msg in pub.listen():
        try:
            ch = msg.get("channel")
            data = msg.get("data")
            if isinstance(ch, bytes): ch = ch.decode()
            if isinstance(data, bytes): data = data.decode()

            if ch == TASK_CH:
                try:
                    plan = json.loads(data)
                    planner_active["goal_prediction"] = ("goal_prediction" in plan.get("planned_agents", [])) if plan.get("planned_agents") else True
                except Exception:
                    pass
                continue

            if ch == USER_IN:
                try:
                    payload = json.loads(data) if data and data.strip().startswith("{") else data
                except Exception:
                    payload = data
                last_task_type = _parse_task(payload)
                continue

            if ch != IN_CH:
                continue

            if not planner_active.get("goal_prediction", True):
                continue
            if last_task_type == "logiqa_mcq":
                # skip to reduce noise
                continue

            payload = json.loads(data)
            items = payload.get("concepts", [])
            out = []
            for it in items:
                label = it.get("concept") if isinstance(it, dict) else it
                cid = it.get("concept_id", label) if isinstance(it, dict) else label
                goal = _simple_goal_stub(label)  # placeholder
                out.append({"concept": label, "concept_id": cid, "goal": goal})

            r.publish(OUT_CH, json.dumps(out))
            print(f"[GoalAgent] publish → {OUT_CH} | items={len(out)}")

        except Exception as e:
            print("[GoalAgent] error:", e)

if __name__ == "__main__":
    run()
