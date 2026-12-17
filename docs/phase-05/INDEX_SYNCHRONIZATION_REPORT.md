# SQLite ↔ ChromaDB Index Synchronization Report

## 1. Consistency Architecture

Because SQLite and ChromaDB operate separate storage files (`storage/database/enterprise_ai.db` vs. `storage/vector_db/chroma/chroma.sqlite3`), they **do not share a single atomic distributed transaction**. Instead, `ai/retrieval/synchronization.py` enforces durable eventual consistency via three mechanisms:

1. **`vector_sync_jobs` Outbox Table:** Every index mutation inserts a durable job record (`pending` → `completed` or `failed`) with attempt count, upserted/deleted/skipped counts, error diagnostics, and timestamps.
2. **`vector_index_registry` State Table:** Tracks `(embedding_id, collection_name, chunk_content_hash, embedding_input_hash, model_revision, synced_at)` so repeated runs idempotently skip unchanged vectors and precisely detect modified/new/orphaned embeddings.
3. **Search-Time SQLite Authority Validation:** `SemanticSearchPipeline` cross-checks every ChromaDB returned candidate ID against active non-stale SQLite records before returning evidence (`unvalidated_stale_filtered` metric).

## 2. Lifecycle Triggers Integrated

Hooks added via `retrieval_service.try_reconcile_on_lifecycle_change()` across:
- `document_service.py`: Sample ingestion, file upload, document reprocessing, safe document deletion.
- `chunk_service.py`: Corpus chunk generation & single-document chunk regeneration.
- `embedding_service.py`: Corpus embedding generation & single-document embedding regeneration.

## 3. Measured Sync & Recovery Verification

| Check | Measured Output |
|---|---|
| Initial corpus sync (`sync_6f31bebf8ddaf6`) | `upserted=54`, `deleted=0`, `skipped=0`, `chroma_vector_count=54`, latency **`2018.497 ms`** |
| Repeat sync idempotency (`sync_27ee40062f59b8`) | `upserted=0`, `deleted=0`, `skipped=54`, latency **`46.312 ms`** |
| Vector float32 round-trip check | `54 / 54` vectors matched SQLite, `missing_in_sqlite=0`, `max_abs_difference = 1.49e-08` |
| Persistence across `reset_client()` | Reopened `PersistentClient` verified `54` indexed vectors in `nexora_policies_structure__2a66614e5ed1` |
| Failure & Rebuild Recovery | Tested via `test_outbox_failure_recovery_and_rebuild`: mid-sync failure logged `status='failed'` in `vector_sync_jobs`; `rebuild()` dropped & restored all active vectors cleanly |

