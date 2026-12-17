# Chunking Strategy & Input-Mode Ablation Report

## 1. Experimental Setup (`ai/retrieval/evaluation.py`)

Using isolated temporary ChromaDB HNSW collections (without modifying production `storage/database/enterprise_ai.db` chunks or the main `nexora_policies_structure__2a66614e5ed1` index), we evaluated all three Phase 3 chunking strategies under comparable `~200`-token budgets (`overlap = 30` tokens) plus a `text_only` vs. `heading_plus_text` ablation over the `24` answerable Nexora questions.

## 2. Measured Ablation Matrix

| Strategy | Input Format Mode | Chunks | Embed Time (ms) | Index Time (ms) | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR | Avg Tokens | Search Median (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `structure_aware` | `heading_plus_text` | 54 | 331.878 | 190.906 | **0.9167** | 0.9167 | **1.0000** | **1.0000** | **0.9354** | 98.4 | 3.569 |
| `structure_aware` | `text_only` | 54 | 144.581 | 199.240 | 0.8750 | 0.9583 | 0.9583 | 0.9583 | 0.9097 | 96.6 | 3.428 |
| `fixed_size` | `heading_plus_text` | 27 | 123.588 | 137.093 | 0.8750 | **1.0000** | **1.0000** | 0.9583 | 0.9236 | 187.5 | 3.471 |
| `recursive` | `heading_plus_text` | 27 | 114.376 | 156.739 | 0.7917 | **1.0000** | **1.0000** | 0.9792 | 0.8819 | 180.7 | 3.439 |

## 3. Analysis & Active Default Recommendation

1. **Prepending Contextual Headings Improves Retrieval (`+2.57 pp` MRR, `+4.17 pp` Recall@5):** Comparing `structure_aware (heading_plus_text)` vs. `structure_aware (text_only)` shows MRR increases from `0.9097` → **`0.9354`** and Recall@5 reaches **`1.0000`** because section context (`POL-HR-001 | Employee Leave Policy | Sick and Wellness Leave`) disambiguates short rule paragraphs.
2. **Tighter Evidence Granularity (`98.4` vs. `187.5` tokens):** `structure_aware` uses ~47% fewer tokens per retrieved chunk than `fixed_size`, meaning future Phase 6 RAG prompts fit Top-5 evidence passages within smaller LLM context windows with less noise.
3. **Dataset Limitations:** Because this corpus consists of `8` synthetic policy PDFs (`54` structure-aware chunks, `24` answerable queries), differences of `1–2` queries represent ~4–8% metric swings. `fixed_size` actually hit `100%` slightly earlier at `K=3` (`1.0000` vs `0.9167`) simply because coarser `~188`-token blocks cover larger policy spans per chunk.

**Decision:** Retain **`structure_aware` + `heading_plus_text`** as the active default based on verified highest **MRR (`0.9354`)**, **`1.0000` Recall@5**, clean section boundaries preserving policy rule/exception pairs, and lower per-chunk token footprint.

