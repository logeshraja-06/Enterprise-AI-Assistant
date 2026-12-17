# Phase 3 Backend API Documentation

> **Local Development Security Note:** Management endpoints (`/api/documents/*`, `/api/chunks/generate`, `/api/documents/{id}/chunks/regenerate`) remain unauthenticated and restricted to local development until authentication/authorization are added in a later security phase.

---

## Tokenization Endpoints (`/api/nlp`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/nlp/tokenizer/info` | Returns MiniLM model ID, resolved revision, `BertTokenizerFast` class, `WordPiece` algorithm, vocab size (`30,522`), special tokens, advertised max (`512`) vs. effective max (`256`), cache bytes, and cold load time. |
| `POST` | `/api/nlp/tokenize` | Tokenizes input (`max 50,000 chars`) returning tokens, IDs, character offsets, decoded text, latency, and optional padding/truncation educational demo. |

## Chunking & Strategy Endpoints (`/api/chunks` & `/api/documents/{id}/chunks`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/chunks/preview` | Stateless preview for playground experimentation (`preview_only: true`, `persisted: false`). |
| `POST` | `/api/chunks/generate` | Idempotently generates and persists chunks for processed documents (skips unchanged doc hash + config + tokenizer revision unless `force_regenerate=true`). |
| `POST` | `/api/chunks/compare-strategies` | Benchmarks `fixed_size`, `recursive`, and `structure_aware` across one document or the entire processed corpus without mutating active DB chunks. |
| `GET` | `/api/chunks/stats` | Returns active/stale chunk counts, min/avg/max tokens, overlap duplicated tokens, average source coverage, and active config. |
| `GET` | `/api/chunks` | Paginated chunk listing (`page`, `page_size`, `document_id`, `policy_id`, `strategy`, `active_only`, `search`). |
| `GET` | `/api/chunks/{chunk_id}` | Returns full metadata, offsets, and text for a single chunk. |
| `GET` | `/api/documents/{document_id}/chunks` | Returns chunk lifecycle status (`CHUNKED`, `STALE`, `NOT_CHUNKED`), active run metadata, and all chunks for a document. |
| `POST` | `/api/documents/{document_id}/chunks/regenerate` | Regenerates chunks for a single document using the chosen strategy/config. |

