# response_agent.py — Ollama client with retry/backoff; clean logs

import os
import json
import asyncio
import aiohttp
import redis
from typing import Dict, Any

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
IN_CH = "coordinator_output"
OUT_CH = "final_answer"

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral")
TIMEOUT_SECS = 25

r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=0, decode_responses=True)

async def _ollama_generate(session: aiohttp.ClientSession, prompt: str) -> str:
    url = f"{OLLAMA_HOST}/api/generate"
    payload = {"model": OLLAMA_MODEL, "prompt": prompt, "stream": False}
    async with session.post(url, json=payload, timeout=TIMEOUT_SECS) as resp:
        if resp.status != 200:
            raise RuntimeError(f"ollama http {resp.status}")
        data = await resp.json()
        return data.get("response", "").strip()

async def _with_retries(prompt: str, retries: int = 3) -> str:
    backoff = 1.5
    async with aiohttp.ClientSession() as session:
        for attempt in range(1, retries + 1):
            try:
                return await _ollama_generate(session, prompt)
            except Exception as e:
                if attempt >= retries:
                    raise
                await asyncio.sleep(backoff ** attempt)
    return ""

def _compose_response_prompt(payload: Dict[str, Any]) -> str:
    q = payload.get("question", "")
    ranking = payload.get("final_ranking", []) or []
    critique = payload.get("critique", {}) or {}
    summary = critique.get("summary", [])
    options = payload.get("options", [])

    lines = ["You are the ResponseAgent. Produce a concise final answer with 1–2 sentence justification."]
    if q:
        lines.append("\nQuestion/Passage:\n" + q)
    if options:
        lines.append("\nOptions:\n" + "\n".join(str(o) for o in options))
    if ranking:
        lines.append("\nTop concepts used:")
        for it in ranking:
            lines.append(f"- {it.get('concept_id')} (score={it.get('composite_score')})")
    if summary:
        lines.append("\nCritique summary to address:")
        for s in summary:
            lines.append(f"- {s.get('issue')} (avg_severity={s.get('avg_severity'):.2f}, n={s.get('count')})")

    lines.append("\nAnswer format:\nFinal: <one of A/B/C/D or a short span>\nWhy: <short rationale>")
    return "\n".join(lines)

async def run():
    pub = r.pubsub(ignore_subscribe_messages=True)
    pub.subscribe(IN_CH)
    print(f"[ResponseAgent] subscribed: {IN_CH}")

    async for msg in _iter_pubsub(pub):
        try:
            data = msg.get("data")
            if isinstance(data, bytes): data = data.decode()
            payload = json.loads(data)

            # if an MCQ letter already selected by LLM Agent, we can lightly justify
            llm_letter = (payload.get("llm_answer_letter") or "").strip()
            if llm_letter in {"A","B","C","D"}:
                answer = f"Final: {llm_letter}\nWhy: selected by self-consistency voting and supported by top concept scores."
                r.publish(OUT_CH, json.dumps({"id": payload.get("id", ""), "answer": answer}))
                print(f"[ResponseAgent] publish → {OUT_CH} | id={payload.get('id','')}")
                continue

            prompt = _compose_response_prompt(payload)
            try:
                text = await _with_retries(prompt, retries=3)
            except Exception as e:
                # degrade gracefully
                text = "Final: Unknown\nWhy: Generation backend unavailable."
                print("[ResponseAgent] warn: ollama request failed; returned fallback.")

            r.publish(OUT_CH, json.dumps({"id": payload.get("id", ""), "answer": text}))
            print(f"[ResponseAgent] publish → {OUT_CH} | id={payload.get('id','')}")
        except Exception as e:
            print("[ResponseAgent] error:", e)

async def _iter_pubsub(pub):
    loop = asyncio.get_running_loop()
    while True:
        msg = await loop.run_in_executor(None, pub.get_message, True, 1.0)
        if msg and msg.get("type") == "message":
            yield msg

if __name__ == "__main__":
    asyncio.run(run())
