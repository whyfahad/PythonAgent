# ✅ UPDATED evaluate_agents.py
import redis
import time
import json
import uuid
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
from fuzzywuzzy import fuzz

# Redis
r = redis.Redis(host='localhost', port=6379, db=0)
question_channel = "user_input"
answer_channel = "final_answer"

# Baseline model
HF_MODEL = "google/flan-t5-base"
tokenizer = AutoTokenizer.from_pretrained(HF_MODEL)
model = AutoModelForSeq2SeqLM.from_pretrained(HF_MODEL).to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))

def query_baseline_model(question: str) -> str:
    inputs = tokenizer(question, return_tensors="pt").to(model.device)
    output = model.generate(**inputs, max_new_tokens=32)
    return tokenizer.decode(output[0], skip_special_tokens=True).strip()

def query_multi_agent(question: str, question_id: str, timeout=20):
    pubsub = r.pubsub()
    pubsub.subscribe(answer_channel)
    r.publish(question_channel, json.dumps({"id": question_id, "question": question}))
    print(f" Sent question to multi-agent: {question}")

    start = time.time()
    for msg in pubsub.listen():
        if msg['type'] != 'message':
            continue
        try:
            data = json.loads(msg['data'].decode())
            if data.get("id") == question_id:
                pubsub.unsubscribe()
                return data.get("answer", "N/A")
        except:
            continue
        if time.time() - start > timeout:
            pubsub.unsubscribe()
            return "Timeout"

def fuzzy_match_score(ans1, ans2):
    return fuzz.partial_ratio(ans1.lower(), ans2.lower())

def evaluate(question_list):
    results = []
    for question in question_list:
        qid = str(uuid.uuid4())
        multi_ans = query_multi_agent(question, qid)
        base_ans = query_baseline_model(question)
        score = fuzzy_match_score(multi_ans, base_ans)

        print(f" Q: {question}\n     Multi-agent: {multi_ans}\n     Baseline:    {base_ans}\n    Similarity Score: {score}\n{'-'*60}")

        results.append({
            "question": question,
            "multi_agent_answer": multi_ans,
            "baseline_answer": base_ans,
            "similarity_score": score
        })
        time.sleep(0.5)

    pd.DataFrame(results).to_csv("evaluation_results.csv", index=False)
    print("\n Evaluation completed. Results saved to 'evaluation_results.csv'.")

def load_questions(path):
    if path.endswith(".txt"):
        with open(path, 'r') as f:
            return [line.strip() for line in f if line.strip()]
    elif path.endswith(".csv"):
        return pd.read_csv(path)['question'].dropna().tolist()
    else:
        raise ValueError("Use .txt or .csv")

if __name__ == "__main__":
    evaluate(load_questions("questions.txt"))
