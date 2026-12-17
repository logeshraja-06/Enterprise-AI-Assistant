# Phase 6 Implementation Plan — Local Large Language Models, Streaming & AI Assistant

## 1. Objective & Strict Scope
Phase 6 introduces **local open-weight generative AI inference** via **Ollama (`v0.40.22`)** and **`qwen2.5:3b` (`Q4_K_M`)** on the NVIDIA RTX 4050 (`6 GB` VRAM), paired with SSE token streaming, SQLite conversation history, bounded context budgeting, and an activated `NEXORA / INTELLIGENCE` AI Assistant + LLM Studio + LLM Models UI.

- **In Scope:** Ollama localhost runtime (`127.0.0.1:11434`), `ai/llm/` modular provider/prompt/context/streaming/conversation/diagnostics/evaluation layer, FastAPI `/api/llm/*` & `/api/conversations/*` routes, streaming `AssistantPage`, `LLMStudioPage`, `LLMModelsPage`, Phase 6 `ModelEvaluationPage` tab, 21 educational experiments, real GPU/MiniLM coexistence benchmarks, and Playwright UI verification.
- **Out of Scope (Reserved for Phases 7–8):** Automatic ChromaDB-to-LLM RAG injection, automated policy citations, BM25 hybrid search, cross-encoder reranking, fine-tuning/LoRA/RLHF, autonomous tool-calling agents, LangChain/LangGraph, paid cloud APIs, and authentication/RBAC.

## 2. Architecture Layers

| Layer | Modules / Components | Responsibility |
|---|---|---|
| **Runtime** | Ollama `v0.40.22`, `qwen2.5:3b` (`E:\...\storage\ollama_models`) | Localhost GGUF Q4_K_M model runner on CUDA RTX 4050 / CPU |
| **Core `ai/llm/`** | `config`, `models`, `provider`, `ollama_provider`, `model_registry`, `prompt_builder`, `chat_templates`, `context_manager`, `token_accounting`, `generation`, `streaming`, `conversation`, `diagnostics`, `evaluation` | Validation, ChatML roles, turn-preserving context eviction, concurrency lock (`max=1`), incremental UTF-8 SSE parser, SQLite persistence, metrics & eval |
| **FastAPI** | `routes/llm.py`, `routes/conversations.py`, `services/llm_service.py`, `schemas/llm.py` | Bounded REST + SSE streaming endpoints preserving all Phase 1–5 APIs |
| **Frontend** | `AssistantPage.jsx`, `LLMStudioPage.jsx`, `LLMModelsPage.jsx`, `LLMEvaluationPanel.jsx`, `MarkdownMessage.jsx`, `LLMEducationalSimulators.jsx` | Streaming chat with Stop/Regenerate/Copy/Rename/Delete, sampling & quantization education, runtime residency telemetry |

