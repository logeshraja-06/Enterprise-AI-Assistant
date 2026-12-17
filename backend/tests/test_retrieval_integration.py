"""Isolated ChromaDB persistence, cosine space, sync recovery, and exact-vs-HNSW integration tests."""

from pathlib import Path
import sqlite3
import numpy as np
import pytest

from ai.embeddings.config import EmbeddingConfig
from ai.embeddings.model_loader import MiniLMEmbeddingModelManager
from ai.embeddings.pipeline import EmbeddingPipeline
from ai.embeddings.storage import EmbeddingStorageRepository
from ai.chunking.models import ChunkConfig
from ai.chunking.pipeline import DocumentChunkingPipeline
from ai.chunking.storage import ChunkStorageRepository
from ai.chunking.tokenizer import MiniLMTokenizerManager
from ai.ingestion.pipeline import DocumentIngestionPipeline
from ai.ingestion.storage import DocumentStorageRepository
from ai.retrieval.collection_manager import EmbeddingSpaceMismatchError
from ai.retrieval.config import RetrievalConfig
from ai.retrieval.diagnostics import compare_chroma_vs_exact
from ai.retrieval.exact_search import AuthoritativeSQLiteStore, ExactNumpySearcher
from ai.retrieval.index_manager import VectorIndexManager
from ai.retrieval.query_encoder import QueryValidationError, encode_search_query
from ai.retrieval.semantic_search import SemanticSearchPipeline
from app.core.config import PROJECT_ROOT


@pytest.fixture(scope="module")
def shared_emb_mgr():
    mgr = MiniLMEmbeddingModelManager(
        cache_dir=PROJECT_ROOT / "storage" / "model_cache",
        device_preference="auto",
    )
    mgr.get_model()
    return mgr


@pytest.fixture()
def isolated_retrieval_env(tmp_path: Path, shared_emb_mgr):
    storage_dir = tmp_path / "storage"
    db_path = storage_dir / "database" / "test.db"
    chroma_dir = storage_dir / "vector_db" / "chroma"
    (storage_dir / "documents").mkdir(parents=True)
    (storage_dir / "processed").mkdir(parents=True)
    (storage_dir / "embeddings").mkdir(parents=True)

    doc_repo = DocumentStorageRepository(
        db_path=db_path,
        documents_dir=storage_dir / "documents",
        processed_dir=storage_dir / "processed",
    )
    chunk_repo = ChunkStorageRepository(db_path=db_path)
    emb_repo = EmbeddingStorageRepository(db_path=db_path, embeddings_dir=storage_dir / "embeddings")
    tok_mgr = MiniLMTokenizerManager(cache_dir=PROJECT_ROOT / "storage" / "tokenizer_cache")

    ing = DocumentIngestionPipeline(repository=doc_repo)
    sample_pdfs = sorted((PROJECT_ROOT / "storage" / "documents").glob("*.pdf"))[:2]
    for pdf in sample_pdfs:
        ing.ingest_uploaded_bytes(pdf.name, pdf.read_bytes(), source_type="sample_policy")

    chk_pipe = DocumentChunkingPipeline(doc_repo=doc_repo, chunk_repo=chunk_repo, tokenizer_manager=tok_mgr)
    chk_pipe.generate_for_corpus(ChunkConfig())

    emb_pipe = EmbeddingPipeline(
        doc_repo=doc_repo,
        chunk_repo=chunk_repo,
        emb_repo=emb_repo,
        model_manager=shared_emb_mgr,
    )
    emb_res = emb_pipe.generate_embeddings(EmbeddingConfig(batch_size=16))
    expected_count = emb_res["total_eligible_chunks"]
    assert expected_count > 0

    cfg = RetrievalConfig()
    idx_mgr = VectorIndexManager(db_path=db_path, chroma_dir=chroma_dir, config=cfg)

    try:
        yield idx_mgr, expected_count, db_path, chroma_dir, cfg
    finally:
        idx_mgr.client_manager.reset_client()


def test_chroma_explicit_indexing_idempotency_roundtrip_and_restart(isolated_retrieval_env, shared_emb_mgr):
    idx_mgr, expected_count, db_path, chroma_dir, cfg = isolated_retrieval_env

    # 1. Explicit upsert without downloading Chroma's default embedding model
    sync1 = idx_mgr.sync(job_type="initial_sync")
    assert sync1["status"] == "completed"
    assert sync1["upserted_count"] == expected_count
    assert sync1["chroma_vector_count"] == expected_count

    # 2. Idempotency: second sync skips all unchanged vectors
    sync2 = idx_mgr.sync(job_type="repeat_sync")
    assert sync2["status"] == "completed"
    assert sync2["upserted_count"] == 0
    assert sync2["skipped_count"] == expected_count

    # 3. Round-trip float32 parity
    rt = idx_mgr.verify_roundtrip_consistency()
    assert rt["consistent"] is True
    assert rt["checked_vectors"] == expected_count
    assert rt["max_abs_difference"] < 1e-5

    # 4. Persistence across fresh client instance (simulated process restart)
    idx_mgr.client_manager.reset_client()
    reloaded = VectorIndexManager(db_path=db_path, chroma_dir=chroma_dir, config=cfg)
    try:
        st = reloaded.get_index_stats()
        assert st["chroma_indexed_vectors"] == expected_count
        assert st["in_sync"] is True
    finally:
        reloaded.client_manager.reset_client()


def test_embedding_space_mismatch_and_query_guardrails(isolated_retrieval_env, shared_emb_mgr):
    idx_mgr, _, _, _, cfg = isolated_retrieval_env
    idx_mgr.sync()

    # Incompatible dimension/revision on same collection name must raise 409 EmbeddingSpaceMismatchError
    bad_cfg = RetrievalConfig(embedding_dimension=768, model_revision="other_rev")
    with pytest.raises(EmbeddingSpaceMismatchError) as exc:
        idx_mgr.collection_manager.get_or_create_collection(
            collection_name=cfg.collection_name(),
            config=bad_cfg,
        )
    assert exc.value.code == "EMBEDDING_SPACE_MISMATCH"
    assert exc.value.status_code == 409

    # Empty, char-oversized (>1500 chars), and token-oversized (>256 tokens) queries fail cleanly without truncation
    with pytest.raises(QueryValidationError) as q_empty:
        encode_search_query("   ", shared_emb_mgr, cfg)
    assert q_empty.value.code == "EMPTY_QUERY"

    with pytest.raises(QueryValidationError) as q_chars:
        encode_search_query("policy annual paid leave entitlement " * 90, shared_emb_mgr, cfg)
    assert q_chars.value.code == "QUERY_TOO_LONG"

    with pytest.raises(QueryValidationError) as q_tokens:
        encode_search_query("rule " * 280, shared_emb_mgr, cfg)
    assert q_tokens.value.code == "INPUT_EXCEEDS_MAX_SEQ_LENGTH"


def test_semantic_search_matches_exact_numpy_and_blocks_stale_vectors(isolated_retrieval_env, shared_emb_mgr):
    idx_mgr, expected_count, db_path, chroma_dir, cfg = isolated_retrieval_env
    idx_mgr.sync()

    sem = SemanticSearchPipeline(idx_mgr, shared_emb_mgr, cfg)
    exact = ExactNumpySearcher(AuthoritativeSQLiteStore(db_path), shared_emb_mgr, cfg)

    cmp_res = compare_chroma_vs_exact("paid time off leave policy", sem, exact, top_k=5)
    assert cmp_res["agreement"]["topk_recall_agreement"] == pytest.approx(1.0)
    assert cmp_res["agreement"]["exact_rank_order_match"] is True
    assert cmp_res["agreement"]["max_similarity_diff"] < 1e-4

    # Simulate stale state directly in SQLite before Chroma is cleaned up -> SemanticSearch excludes stale hit!
    first_chunk_id = cmp_res["chroma"]["results"][0].chunk_id
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("UPDATE chunk_embeddings SET is_stale = 1, is_active = 0 WHERE chunk_id = ?", (first_chunk_id,))
        conn.commit()

    after_stale = sem.search("paid time off leave policy", top_k=5)
    returned_cids = {r.chunk_id for r in after_stale["results"]}
    assert first_chunk_id not in returned_cids
    assert after_stale["unvalidated_stale_filtered"] >= 1

    # Sync reconciles the stale vector out of ChromaDB
    cleanup = idx_mgr.sync(job_type="stale_cleanup")
    assert cleanup["deleted_count"] == 1
    assert cleanup["chroma_vector_count"] == expected_count - 1


def test_outbox_failure_recovery_and_rebuild(isolated_retrieval_env, shared_emb_mgr, monkeypatch):
    idx_mgr, expected_count, _, _, _ = isolated_retrieval_env

    # Force upsert failure mid-sync
    col = idx_mgr.collection_manager.get_or_create_collection()

    def boom(*args, **kwargs):
        raise RuntimeError("Simulated Chroma write failure")

    monkeypatch.setattr(col, "upsert", boom)
    monkeypatch.setattr(idx_mgr.collection_manager, "get_or_create_collection", lambda *a, **kw: col)

    with pytest.raises(RuntimeError, match="Simulated Chroma write failure"):
        idx_mgr.sync(job_type="failing_sync")

    # Job table must record failed status cleanly
    with sqlite3.connect(str(idx_mgr.db_path)) as conn:
        row = conn.execute(
            "SELECT status, error_message FROM vector_sync_jobs ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
        assert row is not None
        assert row[0] == "failed"
        assert "Simulated Chroma write failure" in row[1]

    # Clear mock via fresh rebuild and verify full recovery
    monkeypatch.undo()
    rebuilt = idx_mgr.rebuild()
    assert rebuilt["status"] == "completed"
    assert rebuilt["chroma_vector_count"] == expected_count
