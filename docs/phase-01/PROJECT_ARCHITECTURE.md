# Phase 1 Project Architecture

## 1. System Overview

The **Enterprise AI Company Policy Assistant** is structured as a modular **monorepo**—a single Git repository containing the frontend web dashboard, backend REST API, future AI pipeline modules, synthetic datasets, document storage, and learning documentation.

```text
enterprise-ai-assistant/
├── frontend/               # React + Vite + JavaScript + Tailwind CSS UI (port 5173)
├── backend/                # FastAPI REST API + Pydantic schemas + pytest suite (port 8000)
│   ├── app/
│   │   ├── api/routes/     # Modular HTTP endpoints (/api/health, /api/system/info, /api/policies, ...)
│   │   ├── core/           # Config, logging, structured error handling
│   │   ├── services/       # Business & file-reading logic separated from HTTP routes
│   │   ├── schemas/        # Pydantic v2 response contracts
│   │   └── main.py         # FastAPI app factory, CORS, request-ID middleware
│   └── tests/              # Automated API & dataset consistency tests
├── ai/                     # Phase 2-6 placeholders ONLY (no AI logic yet)
├── datasets/               # Nexora Technologies synthetic Markdown policies & 36 eval questions
├── storage/                # Compiled multi-page policy PDFs & reserved vector_db folder
└── docs/phase-01/          # Beginner-friendly engineering & AI documentation
```

### Key Architectural Decisions (Beginner-Friendly Rationale)

1. **Monorepo over separate repositories:** Keeping `frontend/`, `backend/`, `ai/`, and `datasets/` under one root makes relative paths predictable, keeps Git history unified across phases, and lets backend tests directly validate dataset files.
2. **Separation of Concerns (Routes -> Services -> Schemas):** HTTP route files (`backend/app/api/routes/`) never read files or run subprocesses directly. Instead, they delegate to `services/` and validate responses using `schemas/`. When Phase 2–4 add vector search and LLMs, we only add new service modules without rewriting HTTP boilerplate.
3. **Python 3.10.11 Virtual Environment (`.venv`):** Python 3.11 was preferred, but inspecting the host showed Python 3.10.11 and 3.13.0 installed. To avoid modifying system-wide Python installations, `backend/.venv` uses the existing Python 3.10.11 runtime, which has mature wheel support for FastAPI and upcoming Phase 2+ AI libraries (PyTorch, sentence-transformers, FAISS/Chroma).
4. **JavaScript + React + Vite + Tailwind CSS (no TypeScript):** Keeps Phase 1 lightweight and accessible while still providing a clean enterprise design system (off-white background, slate typography, indigo accents) and fast HMR builds on port `5173`.
5. **Restricted Development CORS:** Instead of `allow_origins=["*"]`, FastAPI only permits `http://localhost:5173` and `http://127.0.0.1:5173` with explicit `GET`, `POST`, and `OPTIONS` methods—mirroring production security habits early.

---

## 2. Implemented Component Breakdown

### Component A: Monorepo & AI Package Placeholders

- **What it is:** The top-level folder hierarchy and Python package stubs inside `ai/` (`embeddings`, `retrieval`, `llm`, `evaluation`, `experiments`).
- **Why it is needed:** Establishes clean module boundaries before writing any complex ML code, preventing circular imports and "spaghetti scripts" in Phases 2–6.
- **How it works:** Each folder under `ai/` holds an `__init__.py` with a placeholder class whose methods raise `NotImplementedError`, explicitly documenting what future phase owns that capability.
- **Implementation files:**
  - `ai/__init__.py`
  - `ai/embeddings/__init__.py`
  - `ai/retrieval/__init__.py`
  - `ai/llm/__init__.py`
  - `ai/evaluation/__init__.py`
  - `ai/experiments/__init__.py`
- **How to implement manually:** Create the `ai/<module>/` directories and add `__init__.py` files defining clear interface classes that raise `NotImplementedError`.
- **How to test independently:** Run Python inside the virtual environment (`python -c "import ai.embeddings; ai.embeddings.EmbeddingPipelinePlaceholder().embed_texts(['test'])"`) and confirm `NotImplementedError` is raised.

---

### Component B: FastAPI Configuration, Logging & Structured Errors

- **What it is:** The core infrastructure layer of the backend (`Settings`, `configure_logging`, and `register_exception_handlers`).
- **Why it is needed:** Hardcoding URLs, ports, or error strings inside routes breaks when moving from local dev to staging/production. Structured logging with a per-request ID makes debugging effortless, and standardized JSON error envelopes let the React frontend display clear messages.
- **How it works:**
  - `Settings` (via `pydantic-settings`) loads values from `backend/.env` (falling back to safe defaults) and parses `CORS_ORIGINS` into a clean list.
  - `request_logging_middleware` generates an 8-character `X-Request-ID`, stores it in a `contextvars.ContextVar`, measures response latency in milliseconds, and logs every request.
  - Custom exception handlers catch `AppException`, `StarletteHTTPException`, `RequestValidationError`, and unexpected `Exception`s to return `{ "status": "error", "error": { "code", "message", "details", "request_id", "timestamp" } }`.
- **Implementation files:**
  - `backend/app/core/config.py`
  - `backend/app/core/logging.py`
  - `backend/app/core/exceptions.py`
  - `backend/.env.example`
- **How to implement manually:** Subclass `BaseSettings` from `pydantic_settings`, attach a custom `logging.Filter` reading a `ContextVar`, and use `@app.exception_handler(...)` decorators to format consistent `JSONResponse` payloads.
- **How to test independently:** Send a request to a non-existent policy (`GET http://127.0.0.1:8000/api/policies/INVALID`) and verify the HTTP `404` JSON matches the `ErrorResponse` format and includes an `X-Request-ID` header.

---

### Component C: Health, Safe Diagnostics & Read-Only Dataset APIs

- **What it is:** Modular FastAPI endpoints exposing service liveness (`GET /api/health`), safe environment diagnostics (`GET /api/system/info`), and read-only inspection of Nexora's synthetic corpus (`GET /api/policies`, `GET /api/policies/{policy_id}`, `GET /api/evaluation/questions`).
- **Why it is needed:** Allows the frontend to verify backend connectivity, lets developers inspect GPU/Python/CORS status without leaking secrets, and serves real dataset records to the dashboard without hardcoding fake data in React.
- **How it works:**
  - `system_service.py` tracks process uptime via `time.monotonic()`, checks `nvidia-smi` safely with a 2-second timeout (returning only GPU name and total VRAM MiB), and counts files on disk.
  - `knowledge_base_service.py` reads `datasets/company_policies/manifest.json`, `.md` files, `.pdf` file sizes in `storage/documents/`, and `datasets/evaluation/eval_questions.json`.
- **Implementation files:**
  - `backend/app/main.py`
  - `backend/app/api/router.py`
  - `backend/app/api/routes/health.py`, `system.py`, `knowledge_base.py`
  - `backend/app/services/system_service.py`, `knowledge_base_service.py`
  - `backend/app/schemas/common.py`, `health.py`, `system.py`, `knowledge_base.py`
- **How to implement manually:** Define Pydantic `BaseModel` schemas first, write pure Python service functions returning those models, wire `APIRouter` modules into `/api`, and add `CORSMiddleware` in `create_app()`.
- **How to test independently:** Start Uvicorn (`uvicorn app.main:app --port 8000`) and open `http://127.0.0.1:8000/docs` (Swagger UI), or run `pytest -v` in `backend/`.

---

### Component D: React + Vite + Tailwind Enterprise Dashboard

- **What it is:** An 8-page single-page dashboard (`Overview`, `AI Assistant`, `Knowledge Base`, `Document Management`, `Retrieval Playground`, `Model Evaluation`, `AI Pipeline`, `Settings`) running on `http://localhost:5173`.
- **Why it is needed:** Provides the operational console where engineers and users will browse policies, inspect vector chunks, chat with the RAG assistant, and review benchmark scores across Phases 1–6.
- **How it works:**
  - `src/api/client.js` wraps `fetch()` with a 5-second `AbortController` timeout and reads `VITE_API_BASE_URL` (default `http://127.0.0.1:8000`).
  - `App.jsx` polls `/api/health` on load (and every 30s) to update the live `API Connected (X ms)` / `Backend Disconnected` pill in `TopHeader.jsx`.
  - Reusable components (`Card`, `Badge`, `LoadingSpinner`, `EmptyState`, `ErrorBanner`, `UpcomingFeatureBanner`) ensure uniform spacing, off-white/slate/indigo colors, and honest empty/upcoming states for Phases 2–6.
- **Implementation files:**
  - `frontend/src/App.jsx`, `frontend/src/main.jsx`, `frontend/src/index.css`
  - `frontend/src/api/client.js`, `frontend/src/data/navigation.js`
  - `frontend/src/components/layout/Sidebar.jsx`, `TopHeader.jsx`
  - `frontend/src/components/ui/Badge.jsx`, `Card.jsx`, `StateViews.jsx`
  - `frontend/src/components/policies/PolicyDetailModal.jsx`
  - `frontend/src/pages/*.jsx` (all 8 pages)
- **How to implement manually:** Initialize a Vite React JS app, install `tailwindcss`, `postcss`, `autoprefixer`, and `lucide-react`, build layout + reusable state components, and fetch `/api/health` in `useEffect`.
- **How to test independently:** Run `npm run build` to verify zero bundling errors, then start `npm run dev` on port `5173` and toggle the FastAPI server on/off to observe live `API Connected` vs `ErrorBanner` states.

---

### Component E: Synthetic Policy Corpus, PDFs & Evaluation Benchmark

- **What it is:** 8 consistent Nexora Technologies policy documents (Markdown + 2-page PDFs) and 36 labeled evaluation questions.
- **Why it is needed:** RAG systems fail silently when source documents contradict each other or lack ground-truth benchmarks. Building clean data in Phase 1 gives us reliable ground truth for Phase 2–5 experiments.
- **How it works:** `datasets/generate_pdfs.py` converts each `.md` policy in `datasets/company_policies/` into an A4 PDF in `storage/documents/` using `fpdf2` (with policy ID, version, `SYNTHETIC LEARNING DATA` banner, and `Page X of 2` footer) and writes `manifest.json`.
- **Implementation files:**
  - `datasets/company_policies/*.md` & `manifest.json`
  - `datasets/generate_pdfs.py`
  - `storage/documents/*.pdf`
  - `datasets/evaluation/eval_questions.json`
  - `backend/tests/test_dataset_consistency.py`
- **How to implement manually:** Author Markdown files with consistent cross-referenced facts, write an `fpdf2` script to render PDFs with page numbers, and create a JSON benchmark covering answerable, unanswerable, and ambiguous cases.
- **How to test independently:** Run `pytest tests/test_dataset_consistency.py -v` to verify every PDF page header/footer, cross-policy fact, and evaluation question citation.

