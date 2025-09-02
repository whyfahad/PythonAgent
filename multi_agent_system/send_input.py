import redis
import json

# Redis connection
r = redis.Redis(host='localhost', port=6379, db=0)

# Load first item from test_case_1.jsonl
with open("test_case_1.jsonl", "r", encoding="utf-8") as f:
    line = f.readline()
    sample = json.loads(line)

# Compose question in consistent MCQ format
options_str = "\n".join(f"{chr(65+i)}. {opt}" for i, opt in enumerate(sample["options"]))

full_question = (
    f"Passage: {sample['passage']}\n"
    f"Question: {sample['question']}\n"
    f"Options:\n{options_str}\n"
    f"Query: {sample.get('query', '').strip()}"
)

payload = {
    "id": sample.get("id", "test_case_1"),
    "question": full_question,
    "raw_passage": sample["passage"],
    "raw_question": sample["question"],
    "options": sample["options"],
    "query": sample.get("query", "").strip(),
    "task_type": "logiqa_mcq"  # helps LLM Agent know to do self-consistency voting
}

# Publish to Redis
r.publish("user_input", json.dumps(payload, ensure_ascii=False))
print(f"Sent test input '{payload['id']}' to user_input channel.")
