# Phase 1 Implementation Log

Chronological engineering log of decisions, setup steps, issues discovered, and resolutions during Phase 1.

---

## Step 1: Environment Audit & Constraints Check

- **Host OS:** Windows 11
- **GPU:** NVIDIA GeForce RTX 4050 Laptop GPU (`6141 MiB` VRAM, driver `610.91`)
- **Python Runtimes Found:** `Python 3.10.11` and `Python 3.13.0` (`py -0p`). Python 3.11 was not installed on the machine.
  - **Decision:** Rather than altering system-wide Python installations, we created an isolated virtual environment `backend/.venv` using **Python 3.10.11** (`py -3.10 -m venv .venv`), which has full compatibility with FastAPI, Pydantic v2, and upcoming Phase 2+ PyTorch/RAG packages.
- **Node.js & npm:** `Node v24.6.0` and `npm 11.5.1`.
- **Git:** `git version 2.52.0.windows.1`.

## Step 2: Monorepo & Placeholder Scaffolding

- Initialized Git repository inside `e:\Enterprise Ai Project\enterprise-ai-assistant\`.
- Created `frontend/`, `backend/`, `ai/`, `datasets/`, `storage/`, `docs/phase-01/`, `.gitignore`, and root `README.md`.
- Added interface-only placeholders (`NotImplementedError` stubs) under `ai/embeddings/`, `ai/retrieval/`, `ai/llm/`, `ai/evaluation/`, and `ai/experiments/`.

## Step 3: FastAPI Backend Foundation (`backend/`)

- Installed open-source dependencies in `backend/.venv`: `fastapi`, `uvicorn[standard]`, `pydantic`, `pydantic-settings`, `python-dotenv`, `fpdf2`, `pypdf`, `pytest`, `httpx`.
- Implemented:
  - Typed configuration (`app/core/config.py`) loading `backend/.env`.
  - Context-aware request ID logging (`app/core/logging.py`).
  - Standardized JSON error handling (`app/core/exceptions.py`).
  - Restricted development CORS (`http://localhost:5173`, `http://127.0.0.1:5173`).
  - Endpoints: `GET /api/health`, `GET /api/system/info`, `GET /api/policies`, `GET /api/policies/{policy_id}`, `GET /api/evaluation/questions`, plus Swagger UI (`/docs`) and ReDoc (`/redoc`).

## Step 4: Synthetic Enterprise Corpus & PDFs (`datasets/` & `storage/`)

- Authored 8 internally consistent Markdown policies for fictional **Nexora Technologies** covering Leave, HR/Attendance, IT Security, Expenses, Work From Home, Onboarding, Salary/Benefits, and Code of Conduct.
- Built `datasets/generate_pdfs.py` using `fpdf2` to render 2-page A4 PDFs into `storage/documents/` with Policy IDs, versions, `SYNTHETIC LEARNING DATA` notices, and `Page X of 2` footers, plus `manifest.json`.
- **Issue Caught & Fixed:** Removed `fpdf2` `ln=` deprecation warnings by switching to `XPos`/`YPos` enums, and normalized an en-dash (`1–2` vs `1-2`) in `POL-HR-004` section 3 caught by our automated consistency test.

## Step 5: Evaluation Benchmark (`datasets/evaluation/`)

- Created `eval_questions.json` containing **36 questions**: 24 `answerable`, 6 `unanswerable`, and 6 `ambiguous`, each annotated with ground-truth reference answers and exact policy/section/page citations.
- Zero model evaluation results were fabricated.

## Step 6: React + Vite + Tailwind Dashboard (`frontend/`)

- Configured Vite (`port: 5173`, `strictPort: true`), JavaScript-only React 18, Tailwind CSS v3, and `lucide-react` icons.
- Built responsive sidebar + top header with live backend health check pill and latency indicator.
- Implemented all 8 pages (`Overview`, `AI Assistant`, `Knowledge Base`, `Document Management`, `Retrieval Playground`, `Model Evaluation`, `AI Pipeline`, `Settings`), marking all AI/RAG features clearly as upcoming in Phases 2–6.

## Step 7: Verification & Documentation

- Executed `pytest -v` (API + dataset consistency tests) and `npm run build` (Vite production bundle), plus live HTTP endpoint and frontend integration checks. Recorded exact results in `docs/phase-01/TEST_REPORT.md`.

