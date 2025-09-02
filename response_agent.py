from fastapi import FastAPI, WebSocket
from starlette.websockets import WebSocketState
import uvicorn
import requests
import json

app = FastAPI()

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "mistral"  # or "phi" or any model you ran

@app.websocket("/generate")
async def response_generation_agent(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            message = await websocket.receive_json()
            concepts = message.get("concepts", [])

            if not concepts:
                await websocket.send_json({"generated_answer": "No concepts provided."})
                continue

            prompt = (
                f"Give a one-word answer using these concepts: {', '.join(concepts)}."
            )

            # Call the Ollama local LLM
            response = requests.post(
                OLLAMA_URL,
                json={
                    "model": MODEL,
                    "prompt": prompt,
                    "stream": False
                }
            )

            if response.status_code == 200:
                data = response.json()
                answer = data.get("response", "Error generating answer.").strip()
            else:
                answer = f"Ollama error: {response.status_code}"

            await websocket.send_json({"generated_answer": answer})

    except Exception as e:
        print("[ResponseGenerationAgent] Error:", str(e))
        if websocket.application_state != WebSocketState.DISCONNECTED:
            await websocket.send_json({"generated_answer": "Error generating answer."})

    finally:
        if websocket.application_state != WebSocketState.DISCONNECTED:
            await websocket.close()
        print("[ResponseGenerationAgent] WebSocket session ended.")

if __name__ == "__main__":
    uvicorn.run("response_agent:app", host="localhost", port=8012, reload=True)
