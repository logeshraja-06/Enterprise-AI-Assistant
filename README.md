# Enterprise AI Company Policy Assistant — NEXORA Intelligence

A full-stack, local-first **Enterprise Retrieval-Augmented Generation (RAG) & AI Engineering Workbench** built for **Nexora Technologies** using **FastAPI**, **React + Vite + Tailwind CSS**, **PyTorch (CUDA)**, **Sentence Transformers**, **Cross-Encoder Reranking**, **Okapi BM25**, **ChromaDB**, **SQLite**, and **Ollama (`qwen2.5:3b` Q4_K_M)** — with zero paid external AI APIs.

> **Current Status:** Phases 1–8 Completed & Verified (`84` passing backend tests • `vite build` clean • Playwright Chrome walkthrough verified)  
> **Synthetic Dataset Notice:** All Nexora Technologies policies inside `datasets/` and `storage/documents/` are fictional learning data, not real company policies.  
> **Security Scope:** Bound to `127.0.0.1` for local development; authentication and multi-tenant RBAC are scoped for Phase 9.

---

## Dashboard Previews

![NEXORA Overview](docs/phase-08/screenshots/01_overview_desktop.png)

| Grounded Policy RAG Assistant | Phase 8 Ablation & Holdout Matrix |
| --- | --- |
| ![AI Assistant](docs/phase-08/screenshots/04_assistant_phase8_rag.png) | ![Phase 8 Evaluation](docs/phase-08/screenshots/03_evaluation_phase8.png) |

---

## Implemented Architecture (Phases 1–8)

1. **Phase 1 — Foundation & Synthetic Knowledge Base**: Modular monorepo, FastAPI diagnostics (`/api/health`, `/api/system/info`), 8 consistent Nexora policy PDFs + Markdown sources, and evaluation suite (`36` primary + `12` unseen holdout questions).
2. **Phase 2 — Document Ingestion & NLP Preprocessing**: PDF (`PyPDF`), DOCX (`python-docx`), TXT, and Markdown parsers with SHA-256 deduplication, path-traversal guards, page-level preservation, and deterministic NFC cleaning.
3. **Phase 3 — Tokenization & Chunking**: Hugging Face `all-MiniLM-L6-v2` WordPiece tokenizer (`30,522` vocab), Tokenization Playground, and Fixed-Size, Recursive, and Structure-Aware (`54` active chunks) strategies persisted in SQLite.
4. **Phase 4 — Embeddings & Transformer Inference**: Local PyTorch CUDA 12.6 `sentence-transformers/all-MiniLM-L6-v2` (`22.7M` params, `384`-d L2-normalized FP32 vectors), attention-mask mean pooling parity, and 2D PCA Explorer.
5. **Phase 5 — Vector DB & Semantic Retrieval**: Persistent ChromaDB cosine HNSW index with durable SQLite outbox sync, exact brute-force NumPy verification, metadata filtering, and IR metrics (`Hit@K`, `MRR`, `nDCG@K`).
6. **Phase 6 — Local LLM Runtime & Streaming**: Local Ollama `qwen2.5:3b` (`Q4_K_M`, `4096` ctx), SSE token streaming with live cancellation, GGUF quantization memory calculator, and persistent SQLite conversation history.
7. **Phase 7 — Grounded RAG Pipeline & Guardrails**: Conversational query rewrite, evidence selection, bounded prompt token budgeting, `[E#]` citation snapshot validation, numeric/negation checks, safe abstention/clarification, and prompt-injection defense.
8. **Phase 8 — Advanced RAG, Hybrid Search, Reranking & Optimization**:
   - **Sparse Lexical Retrieval (`ai/retrieval/sparse/`)**: Policy-aware tokenizer + manual Okapi BM25 (`k1=1.5`, `b=0.75`) preserving `POL-*` codes, currencies (`$75`), windows (`90-day`), and negations.
   - **Hybrid Search & RRF (`ai/retrieval/hybrid/`)**: Scale-invariant Reciprocal Rank Fusion (`k=60`) across dense + sparse top-K candidates.
   - **Cross-Encoder Reranking (`ai/retrieval/reranking/`)**: Pinned `cross-encoder/ms-marco-MiniLM-L6-v2` (`apache-2.0`) running `12.3x` faster on RTX 4050 CUDA (`36.53 ms` vs `451.01 ms` CPU) with `512`-token truncation telemetry.
   - **Decomposition, Multi-Hop & Extractive Compression (`ai/rag/`)**: Conservative compound splitter (`<=3` subqueries), deterministic 2-round cross-reference multi-hop, zero-LLM extractive pruning, and optional MMR diversity.
   - **HNSW Scaling Study & Caches (`ai/retrieval/optimization/`)**: Isolated `1,000`–`10,000` vector HNSW tuning (`m=48 / ef=200 -> 1.000` Recall@5) and corpus-fingerprint auto-invalidated LRU+TTL retrieval caches (`64.6x` hit speedup).

---

## Verified Benchmarks (Measured on RTX 4050 6GB + `qwen2.5:3b` Q4_K_M)

| Metric | Phase 7 Dense Baseline (`A`) | Frozen Phase 8 (`G`: Hybrid + Rerank + Multi-Hop + Compression) |
| --- | --- | --- |
| **Unseen Holdout Answerable (`9` items)** | `8/9` (`88.9%`) | **`9/9` (`100.0%`)** |
| **Primary 36 Citations Valid** | `43/43` (`100%`) | **`44/44` (`100%`)** |
| **Primary 36 Unanswerable Abstention** | `6/6` (`100%`) | **`6/6` (`100%`)** |
| **Primary 36 E2E Median Latency** | `1238.10 ms` | **`1054.66 ms`** |
| **3-Model GPU Coexistence VRAM** | — | **`2682 / 6141 MiB`** (`MiniLM + CrossEncoder + Qwen2.5:3b`) |

> Note: On single-hop exact-term queries over the `54`-chunk corpus, Sparse BM25 (`Hit@1=23/24`, `MRR=0.9583`) and Hybrid RRF (`MRR=0.9375`) also rank competitively against neural reranking (`MRR=0.8889`), so all 5 retrieval modes (`hybrid_reranked`, `hybrid_rrf`, `sparse_only`, `dense_only`, `dense_reranked`) remain selectable in both UI and API.

---

## Repository Structure

```text
enterprise-ai-assistant/
├── ai/                      # Modular AI packages (ingestion, chunking, embeddings, retrieval, llm, rag, experiments)
│   └── experiments/phase_03..08/   # Hands-on runnable educational scripts
├── backend/                 # FastAPI app, Pydantic v2 schemas, services, and 84 pytest tests
├── datasets/                # 8 synthetic Nexora policy Markdown files + rag_eval_v8.json
├── docs/phase-01..08/       # Phase architecture guides, failure audits, ablation reports & screenshots
├── frontend/                # React 18 + Vite + Tailwind CSS dashboard (13 interactive views)
└── storage/                 # Canonical sample PDFs (gitignored runtime DBs, vector indexes & model caches)
```

---

## Quick Start

### Prerequisites
- **Python 3.10+** (CUDA optional; automatic CPU fallback supported)
- **Node.js 18+**
- **Ollama** installed locally with `ollama pull qwen2.5:3b`

### 1. Backend Setup (Port `8000`)

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # optional customization
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

- Swagger API Docs: `http://127.0.0.1:8000/docs`
- Health Check: `http://127.0.0.1:8000/api/health`

### 2. Frontend Setup (Port `5173`)

```powershell
cd frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```

- Dashboard UI: `http://127.0.0.1:5173`

### 3. Run Tests & Educational Experiments

```powershell
# Complete 84-test backend regression + integration suite
.\backend\.venv\Scripts\python.exe -m pytest backend\tests -v

# Run Phase 8 educational experiments
.\backend\.venv\Scripts\python.exe ai\experiments\phase_08\run_all.py
```
