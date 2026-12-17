# RAG SQLite Storage Architecture (`ai/rag/storage.py`)

## 1. Schema Extensions (`storage/database/enterprise_ai.db`)

Five migration-safe tables were added alongside Phases 1–6 (`documents`, `document_units`, `chunk_runs`, `document_chunks`, `embedding_models`, `embedding_runs`, `chunk_embeddings`, `vector_sync_jobs`, `vector_index_registry`, `conversations`, `conversation_messages`, `generation_runs`):

1. **`rag_runs`**: Stores `run_id`, `conversation_id`, `user_message_id`, `assistant_message_id`, `original_query`, `processed_query`, `retrieval_query`, `was_rewritten`, `status`, `verified`, `answer_text`, `model_id`, `prompt_version`, JSON snapshots for retrieval config, generation params, query analysis, selection summary, context budget, validation, and latency breakdown.
2. **`rag_retrieved_evidence`**: Foreign-keyed (`ON DELETE CASCADE`) to `rag_runs`; records every selected and rejected chunk (`chunk_id`, `retrieval_rank`, `cosine_similarity`, `lexical_overlap`, `chunk_content_hash`, `selected`, `rejection_reason`).
3. **`rag_citations`**: Foreign-keyed (`ON DELETE CASCADE`); records resolved `evidence_id`, `document_id`, `policy_id`, `policy_version`, `chunk_id`, `source_pages_json`, `excerpt`, `chunk_content_hash`, and `source_status`.
4. **`rag_evaluation_runs`** & **`rag_evaluation_results`**: Persists evaluation metrics, 3-way ablation snapshots, and per-question outcomes.

---

## 2. Compactness & Retention (`prune_old_runs`)

`rag_retrieved_evidence` references authoritative `chunk_id` and hashes without duplicating large document PDFs, and `RAGStorageRepository.prune_old_runs(keep_latest=200)` supports clean local retention bounds. All execution traces remain strictly local on disk.

