# Phase 5 Implementation Plan — Vector Database, Semantic Retrieval & `NEXORA / INTELLIGENCE` UI

## 1. Objective & Scope
Phase 5 integrates **ChromaDB (`1.5.9`)** as a local persistent vector search index over the `54` active `384`-dimensional `float32` L2-normalized policy chunk embeddings produced in Phase 4, implements an authoritative semantic search and IR evaluation pipeline, and delivers a complete editorial light/dark UI redesign (`NEXORA / INTELLIGENCE`) for the React + Vite frontend.

Strict Phase 5 boundaries:
- **Included:** Local persistent ChromaDB HNSW cosine index, explicit external MiniLM query & chunk vectors (no default ONNX model download), SQLite-to-Chroma outbox synchronization, exact NumPy vs. approximate HNSW reference comparison, 36-question retrieval evaluation (`Hit@K`, `Precision@K`, `Recall@K`, `MRR`, `nDCG@K`), chunking & input-mode ablation, performance benchmarks, 20 standalone experiments, and a full responsive frontend redesign.
- **Excluded (Future Phases):** LLM answer generation, Gemini/Ollama integration, RAG prompt synthesis, BM25 hybrid retrieval, cross-encoder reranking, training/fine-tuning/LoRA, LangChain/LangGraph agents, OCR, and authentication/authorization.

## 2. Execution Milestones

| Step | Workstream | Primary Files & Deliverables | Verification Criteria |
|---|---|---|---|
| **A** | Baseline Audit & Dependencies | `backend/requirements.txt`, `frontend/package.json` | Pin `chromadb==1.5.9` with `pip check` passing; baseline `44` tests + `npm run build` green; fix Phase 4 `/favicon.ico` 404. |
| **B** | Retrieval Core Package | `ai/retrieval/*.py` (13 modules) | Explicit cosine collection `nexora_policies_structure__2a66614e5ed1`, SQLite outbox sync, exact NumPy parity, IR evaluation, benchmarks. |
| **C** | FastAPI Service & Hooks | `backend/app/api/routes/retrieval.py`, `backend/app/services/retrieval_service.py`, `backend/app/schemas/retrieval.py` | 12 `/api/retrieval/*` endpoints, auto-reconciliation hooks in document/chunk/embedding mutations. |
| **D** | `NEXORA / INTELLIGENCE` UI | `frontend/src/index.css`, `tailwind.config.js`, `ThemeContext.jsx`, 11 pages | Local Space Grotesk / Manrope / IBM Plex Mono fonts, light/dark toggle, lazy route bundles, mobile drawer, 0 JS/HTTP errors. |
| **E** | Automated & Live Verification | `backend/tests/test_retrieval_*.py`, `ai/experiments/phase_05/`, Playwright walkthrough | Complete `pytest` pass, all 20 experiments exit `0`, Playwright exit `0` across desktop & 390px mobile, real screenshots. |
| **F** | Documentation Suite | `docs/phase-05/` (16 markdown reports + screenshots) | Zero fabricated metrics; beginner-friendly explanations paired with measured tables. |

