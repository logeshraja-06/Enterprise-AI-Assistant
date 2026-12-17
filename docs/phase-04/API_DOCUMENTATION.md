# Phase 4 API Documentation — Embeddings & Transformer Inference

All Phase 1–3 endpoints remain preserved. Phase 4 endpoints run heavy PyTorch inference in FastAPI threadpools (`run_in_threadpool`) so health checks stay responsive, log `X-Request-ID`, and return structured JSON errors.

> [!IMPORTANT]
> Management, encoding, and benchmarking endpoints are intended for local development only until authentication and authorization are added. CORS does not substitute for authentication.

## 1. Model Lifecycle & Hardware Status
### `GET /api/embeddings/model/status`
Returns non-blocking PyTorch readiness, CUDA availability, device selection, and cold-load state without triggering model download.

### `GET /api/embeddings/model/info?load=false`
Returns verified architecture metadata (`num_hidden_layers: 6`, `num_attention_heads: 12`, `hidden_size: 384`, `total_parameters: 22713216`, `effective_max_seq_length: 256`, `pooling.pooling_mode: "mean"`, `cache_size_bytes`, `license`). Pass `?load=true` to force initialization if unloaded.

### `POST /api/embeddings/model/load`
Request body: `{ "device_preference": "auto" | "cpu" | "cuda" }`. Loads/moves the singleton model cleanly; returns `503 CUDA_UNAVAILABLE` if `"cuda"` is forced on a CPU-only machine.

## 2. Educational Playgrounds (Preview-Only, Never Mutate DB)
### `POST /api/embeddings/encode`
Encodes up to 32 user texts (each validated `<= 256` tokens with no silent truncation).
- **Body**: `{ "texts": ["..."], "device_preference": "auto", "batch_size": 16, "normalize_embeddings": true, "include_full_vectors": true }`
- **Response**: vectors, norms, actual token counts, device used, dtype (`float32`), inference latency (`ms`).

### `POST /api/embeddings/inspect`
Executes one bounded forward pass on Hugging Face `AutoModel` exposing tokens, token IDs, attention mask, input tensor shape, initial embedding shape, per-layer hidden state shapes, pooled shape, final norm, and layer-6 head-0 attention preview (`12x12` cap).

### `POST /api/embeddings/compare`
Computes pairwise **cosine similarity**, **dot product**, **Euclidean L2 distance**, and both normalized and unnormalized vector magnitudes for `{ "text_a": "...", "text_b": "...", "device_preference": "auto" }`. Includes educational notice that high similarity is not factual equivalence.

## 3. Corpus Persistence, Stats & Diagnostics
### `POST /api/embeddings/generate`
Generates (or idempotently reuses) FP32 embeddings for all active, non-stale chunks across the knowledge base.
- **Body**: `{ "device_preference": "auto", "batch_size": 16, "input_mode": "heading_plus_text" | "text_only", "normalize_embeddings": true, "force_regenerate": false }`

### `GET /api/embeddings/stats`
Returns active vs. stale counts, min/max/avg vector norms, min/max/avg encoded token counts, raw byte payload vs. `.npy` artifact size vs. SQLite file bytes, per-document counts, and active run metadata.

### `GET /api/embeddings?page=1&page_size=20&document_id=&policy_id=&active_only=true`
Paginated inspection listing for persisted chunk embeddings (omits full 384-d arrays by default to keep UI payloads lightweight).

### `GET /api/embeddings/{embedding_id}?include_full_vector=true`
Fetches complete metadata, source chunk/page/section context, and optionally all 384 float32 coordinates for one embedding.

### `GET /api/chunks/{chunk_id}/embedding`
Retrieves the currently active embedding associated with `chunk_id`.

### `GET /api/documents/{document_id}/embeddings` & `POST /api/documents/{document_id}/embeddings/regenerate`
Inspects all active embeddings belonging to one document or regenerates embeddings for that document alone.

### `GET /api/embeddings/visualization`
Fits 2D PCA via NumPy SVD on active corpus vectors and returns `(x, y)` coordinates, policy metadata, and exact `explained_variance_ratio`. Safely returns `available: false` when `< 3` vectors exist.

### `POST /api/embeddings/benchmark`
Runs live CPU vs. CUDA (`float32`, plus optional `float16` CUDA comparison) across single-text and batch sizes `1, 8, 16, 32`, returning median/p95 latencies, embeddings/sec, peak VRAM MiB, and CPU-vs-GPU numerical agreement.

