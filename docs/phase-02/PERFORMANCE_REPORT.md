# Phase 2 Performance Report (Measured CPU Execution)

All measurements below were recorded directly on the local laptop (**Windows 11**, **Python 3.10.11**, **CPU-only processing**, no CUDA or neural models used).

---

## 1. Per-Document Measured Processing Timings (8 Nexora Policy PDFs)

| Policy ID | Document ID | Pages | Raw Chars | Cleaned Chars | Words | Extraction Time (ms) | Preprocessing Time (ms) | Total Pipeline Time (ms) | Warnings | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `POL-FIN-001` | `doc_c6bbe40af7e1` | 2 | 2,920 | 2,591 | 375 | 16.897 | 0.502 | 19.079 | 0 | `PROCESSED` |
| `POL-GOV-001` | `doc_446a2d313427` | 2 | 2,736 | 2,409 | 335 | 16.170 | 0.347 | 17.694 | 0 | `PROCESSED` |
| `POL-HR-001` | `doc_d78fb6585db2` | 2 | 3,354 | 3,021 | 456 | 18.525 | 0.475 | 20.728 | 0 | `PROCESSED` |
| `POL-HR-002` | `doc_5a13fa752d49` | 2 | 2,819 | 2,493 | 377 | 12.226 | 0.298 | 13.550 | 0 | `PROCESSED` |
| `POL-HR-003` | `doc_cd3f8b535de7` | 2 | 2,863 | 2,537 | 365 | 16.759 | 0.532 | 19.096 | 0 | `PROCESSED` |
| `POL-HR-004` | `doc_8dcbbee021c9` | 2 | 2,468 | 2,139 | 309 | 15.076 | 0.353 | 16.609 | 0 | `PROCESSED` |
| `POL-HR-005` | `doc_0e08b483aca3` | 2 | 2,646 | 2,321 | 335 | 9.265 | 0.344 | 10.641 | 0 | `PROCESSED` |
| `POL-SEC-001` | `doc_d27861916bb8` | 2 | 3,507 | 3,175 | 429 | 10.532 | 0.356 | 11.988 | 0 | `PROCESSED` |

## 2. Aggregate Corpus Totals

- **Total Sample PDFs Processed:** `8`
- **Total Pages Extracted:** `16`
- **Total Raw Characters:** `23,313`
- **Total Cleaned Characters:** `20,686` (`2,627` characters of repeated running headers/footers and extra whitespace removed = `11.27%` noise reduction)
- **Total Cleaned Words:** `2,981`
- **Sum of Extraction Times:** `115.45 ms` (`~14.43 ms` average per 2-page PDF)
- **Sum of Preprocessing Times:** `3.21 ms` (`~0.40 ms` average per PDF)
- **Sum of Total Pipeline Times (incl. metadata, quality, atomic JSON + SQLite):** `129.39 ms` (`~16.17 ms` average per PDF)
- **Duplicate Detection (2nd Run):** `0` newly ingested, `8` duplicates skipped via SHA-256 lookup
- **Failed Documents:** `0`

