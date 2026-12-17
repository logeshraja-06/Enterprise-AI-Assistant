# RAG Concepts Explained — Student-Friendly Engineering Guide

## 1. What Is Retrieval-Augmented Generation (RAG)?

Large Language Models store general linguistic and world knowledge inside frozen parametric weights (`qwen2.5:3b`, 3.09B parameters). When asked about private, synthetic, or rapidly changing Nexora Technologies policy thresholds (e.g., `$50` domestic meals vs. `$75` international meals), parametric weights either admit ignorance or hallucinate plausible-sounding guesses.

**RAG** pairs a **non-parametric retrieval engine** (MiniLM + ChromaDB + SQLite) with a **parametric generative decoder** (`qwen2.5:3b`). Instead of baking company policies into model weights, RAG searches active policy chunks at query time and injects only verified excerpts into the model's context window.

---

## 2. Parametric Memory vs. Non-Parametric Grounding

| Dimension | Parametric Only (Phase 6) | Retrieval-Augmented (Phase 7) |
| :--- | :--- | :--- |
| **Knowledge Source** | Pre-trained weights frozen at release | Live SQLite chunks & ChromaDB cosine index |
| **Policy Updates** | Requires retraining / fine-tuning | Updating PDF + syncing SQLite/Chroma updates answers cleanly |
| **Traceability** | Cannot prove origin or page number | Every claim cites `[E1]..[En]` resolved to `policy_id` + page |
| **Hallucination Risk** | High on private company rules | Reduced significantly, though never zero — requires validation |

---

## 3. Why Similarity Search Alone Is Not Enough

Phase 5 demonstrated that semantic search returns nearest neighbors *even for topics missing from the corpus* (e.g., *"pet bereavement leave"* achieved `0.5764` cosine similarity against bereavement leave chunks). Because cosine similarity measures embedding angle rather than factual entailment, Phase 7 adds **Evidence Selection**, **Grounded Prompting**, **Citation Validation**, and **Safe Abstention**.

