# Ollama Local Setup & Windows 11 Operations Guide

## 1. Official Installation Verified
- **Package Source:** Official Windows distribution via `winget install --id Ollama.Ollama -e --source winget` (`Ollama v0.40.22`, published by `Ollama`, `https://ollama.com/`).
- **Binary Location:** `C:\Users\sugun\AppData\Local\Programs\Ollama\ollama.exe`
- **Dedicated Model Storage (`E:` Drive):** Set via `OLLAMA_MODELS="E:\Enterprise Ai Project\enterprise-ai-assistant\storage\ollama_models"` (`~1.80 GB` disk footprint for `qwen2.5:3b`, preserving `C:` drive space).
- **Strict Localhost Binding:** `OLLAMA_HOST="127.0.0.1:11434"`. `ai/llm/config.py` (`validate_localhost_url`) explicitly blocks non-loopback hosts.

## 2. Manual Startup & Verification Commands (Windows PowerShell)

```powershell
# 1. Start Ollama bound strictly to localhost with E: model storage
$env:OLLAMA_MODELS = "E:\Enterprise Ai Project\enterprise-ai-assistant\storage\ollama_models"
$env:OLLAMA_HOST = "127.0.0.1:11434"
& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" serve
```

In a second terminal:
```powershell
# 2. Verify server version, installed models, and active VRAM/GPU residency
Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/version"
& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" list
& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" ps
```

## 3. Troubleshooting Common Windows Issues
- **CUDA vs. CPU Fallback:** Ollama `0.40.22` ships its own bundled CUDA runner (`discovering available GPUs...`) independent of `backend/.venv` PyTorch (`2.14.1+cu126`). Do not rely on `torch.cuda.is_available()` as proof Ollama used the GPU—always verify `size_vram == size` in `GET /api/ps` (or `placement: "gpu"` in `GET /api/llm/status`).
- **Port 11434 Already Running:** If Windows tray autostart launched Ollama without your updated `OLLAMA_MODELS`, restart Ollama after setting the user environment variable so it scans `E:\Enterprise Ai Project\enterprise-ai-assistant\storage\ollama_models`.

