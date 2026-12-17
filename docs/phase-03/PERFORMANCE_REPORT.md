# Phase 3 Performance Report (Measured CPU Execution)

All measurements were recorded on **Windows 11**, **Python 3.10.11**, **CPU-only execution** (no PyTorch, no CUDA, no GPU acceleration claimed for tokenization or chunking).

---

## 1. Tokenizer Performance (`sentence-transformers/all-MiniLM-L6-v2`)

| Measurement | Observed Value | Notes |
| :--- | :--- | :--- |
| **Cold Initialization (Initial HF Hub Download + Load)** | `83,658.971 ms` (`~83.66 s`) | One-time download of tokenizer & config JSONs only (no model weights) |
| **Cold Initialization (Warm Local Cache / Offline)** | `9,380.77 ms` (`~9.38 s`) in standalone script; `9,701.873 ms` in Uvicorn | Includes cold Python import of `transformers` + loading cached `tokenizer.json` |
| **Warm Tokenization Latency** | `1.844 ms` (direct Python) / `6.715 ms` – `8.453 ms` (via API / first warm call) | Tokenizer loaded once as singleton & reused |
| **Local Tokenizer Cache Size (`storage/tokenizer_cache/`)** | `1,397,804 bytes` (`~1.33 MB`) | Contains `config.json`, `sentence_bert_config.json`, `special_tokens_map.json`, `tokenizer.json`, `tokenizer_config.json`, `vocab.txt` only |
| **Application Memory RSS Delta (`psutil`)** | `18.21 MB -> 66.75 MB` (`+48.54 MB`) standalone; `40.94 MB -> 87.03 MB` (`+46.09 MB`) with app imports | Lightweight footprint without PyTorch (~2+ GB saved) |

---

## 2. Chunk Generation & Storage Timings (8 Policies, 16 Pages)

- **Active Strategy (`structure_aware`, 54 chunks) Full Corpus Generation + SQLite Storage:** `1,167.543 ms` (`~1.17 s` total across all 8 PDFs)
- **Idempotent 2nd Corpus Run (0 newly chunked, 8 skipped):** Skips chunking & DB writes via `chunk_runs` config/content hash match
- **Three-Strategy Full Corpus Comparison (`fixed_size` + `recursive` + `structure_aware`):**
  - `fixed_size`: `609.124 ms` (`63.6 ms` – `90.2 ms` per PDF)
  - `recursive`: `1,304.772 ms` (`99.6 ms` – `207.2 ms` per PDF)
  - `structure_aware`: `427.192 ms` (`47.2 ms` – `58.4 ms` per PDF)
  - Total comparison runtime: **`2,341.531 ms`**

