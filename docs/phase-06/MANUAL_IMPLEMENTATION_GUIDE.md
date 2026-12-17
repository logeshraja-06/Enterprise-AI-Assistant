# Manual Implementation Guide — Phase 6 Local LLM & Streaming

Run every step cleanly in Windows PowerShell (`E:\Enterprise Ai Project\enterprise-ai-assistant`).

## 1. Start Ollama & FastAPI Manually
Terminal 1 (Ollama bound strictly to localhost with `E:` models folder):
```powershell
$env:OLLAMA_MODELS = "E:\Enterprise Ai Project\enterprise-ai-assistant\storage\ollama_models"
$env:OLLAMA_HOST = "127.0.0.1:11434"
& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" serve
```

## 2. Standalone Streaming Generation in Python (`httpx`)
```python
import codecs, json, httpx

payload = {
    "model": "qwen2.5:3b",
    "messages": [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Explain why Q4_K_M fits on 6GB VRAM."}
    ],
    "stream": True,
    "options": {"temperature": 0.2, "top_p": 0.9, "top_k": 40, "num_predict": 128, "num_ctx": 4096},
}

decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
buf = ""
with httpx.Client(base_url="http://127.0.0.1:11434", timeout=60.0) as client:
    with client.stream("POST", "/api/chat", json=payload) as resp:
        for chunk in resp.iter_bytes():
            buf += decoder.decode(chunk, final=False)
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                if line.strip():
                    obj = json.loads(line)
                    print(obj.get("message", {}).get("content", ""), end="", flush=True)
```

## 3. Run All 21 Phase 6 Learning Experiments
```powershell
& "backend\.venv\Scripts\python.exe" "ai\experiments\phase_06\run_all.py"
```

