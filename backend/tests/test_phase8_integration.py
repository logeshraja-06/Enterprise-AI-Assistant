"""Phase 8 integration tests using isolated temp SQLite/Chroma/Sparse stores & mocked LLM."""

import sqlite3
from pathlib import Path

from ai.llm.generation import ActiveGenerationRegistry
from ai.rag.advanced_pipeline import execute_advanced_rag_query
from ai.rag.config import RAGConfig
from ai.retrieval.optimization.cache import RetrievalCacheManager
from ai.retrieval.optimization.hnsw_tuning import run_hnsw_tuning_study
from ai.retrieval.sparse.index import SparseIndexManager


def _create_isolated_chunk_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(db_path)) as conn:
        conn.executescript(
            """
            CREATE TABLE documents (
                document_id TEXT PRIMARY KEY,
                policy_id TEXT,
                policy_title TEXT,
                policy_version TEXT,
                category TEXT
            );
            CREATE TABLE document_chunks (
                chunk_id TEXT PRIMARY KEY,
                document_id TEXT,
                policy_id TEXT,
                policy_title TEXT,
                policy_version TEXT,
                section_heading TEXT,
                source_page_numbers_json TEXT,
                chunk_index INTEGER,
                chunk_text TEXT,
                chunk_content_hash TEXT,
                is_active INTEGER,
                is_stale INTEGER
            );
            INSERT INTO documents VALUES ('doc1', 'POL-HR-001', 'Leave Policy', 'v2.1', 'HR');
            INSERT INTO documents VALUES ('doc_temp', 'POL-TMP-999', 'Temp Note', 'v1.0', 'Other');
            INSERT INTO document_chunks VALUES (
                'chk_active', 'doc1', 'POL-HR-001', 'Leave Policy', 'v2.1',
                '2. PTO', '[1]', 1, 'Full-time employees receive 20 PTO days per year.',
                'hash_a1', 1, 0
            );
            INSERT INTO document_chunks VALUES (
                'chk_temp', 'doc_temp', 'POL-TMP-999', 'Temp Note', 'v1.0',
                '1. Temp Bonus', '[1]', 0, 'Temporary quantum banana stipend is $999.',
                'hash_t1', 1, 0
            );
            """
        )


def test_sparse_index_and_cache_lifecycle_never_returns_deleted_chunks(tmp_path):
    db_path = tmp_path / "db.sqlite"
    sparse_dir = tmp_path / "sparse"
    _create_isolated_chunk_db(db_path)

    sparse_mgr = SparseIndexManager(db_path=db_path, sparse_dir=sparse_dir)
    cache_mgr = RetrievalCacheManager()

    # Initially quantum banana exists
    res1 = sparse_mgr.search("quantum banana stipend", top_k=5)
    assert len(res1["results"]) == 1
    assert res1["results"][0]["chunk_id"] == "chk_temp"

    # Cache hit before deletion
    cache_mgr.sync_corpus_fingerprint(res1["corpus_fingerprint"])
    cache_mgr.put("sparse_results", "k1", res1["results"])
    assert cache_mgr.get("sparse_results", "k1") is not None

    # Simulate deleting / deactivating doc_temp in SQLite
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("UPDATE document_chunks SET is_active = 0 WHERE chunk_id = 'chk_temp'")
        conn.commit()

    new_fp = sparse_mgr.get_corpus_fingerprint()
    invalidated = cache_mgr.sync_corpus_fingerprint(new_fp)
    assert invalidated is True

    res2 = sparse_mgr.search("quantum banana stipend", top_k=5)
    assert res2["results"] == []


def test_isolated_hnsw_benchmark_runs_cleanly_on_temp_dir(tmp_path):
    res = run_hnsw_tuning_study(
        experimental_dir=tmp_path / "hnsw_tmp",
        db_path=None,
        sizes=[120],
        n_queries=3,
        top_k=5,
        seed=7,
    )
    assert len(res["synthetic_scaling_benchmarks"]) == 6
    assert all(0.0 <= row["recall_at_k"] <= 1.0 for row in res["synthetic_scaling_benchmarks"])


def test_execute_advanced_rag_query_with_mocked_provider():
    class _FakeAdvPipeline:
        def search(self, query, mode="hybrid_reranked", top_k=5, **kwargs):
            return {
                "results": [
                    {
                        "rank": 1,
                        "embedding_id": "emb1",
                        "chunk_id": "chk_1",
                        "document_id": "doc_1",
                        "policy_id": "POL-HR-001",
                        "policy_title": "Leave Policy",
                        "policy_version": "v2.1",
                        "category": "HR",
                        "section_heading": "2. PTO",
                        "source_page_numbers": [1],
                        "chunk_index": 1,
                        "chunk_text": "Full-time employees receive 20 business days of PTO per year.",
                        "cosine_similarity": 0.72,
                        "chunk_content_hash": "h1",
                        "embedding_input_hash": "eh1",
                        "model_revision": "rev",
                        "input_format_version": "1.0",
                        "validated_against_sqlite": True,
                    }
                ],
                "cache_hit": False,
                "latencies": {"end_to_end_ms": 2.0},
            }

    class _FakeProvider:
        def chat(self, model_id, messages, params, cancel_event=None):
            return {"content": "Full-time employees receive 20 business days of PTO per year [E1].", "prompt_eval_count": 40, "eval_count": 15}

    out = execute_advanced_rag_query(
        question="How many PTO days do full-time employees get?",
        config=RAGConfig(),
        advanced_retrieval=_FakeAdvPipeline(),
        provider=_FakeProvider(),
        registry=ActiveGenerationRegistry(),
        retrieval_mode="hybrid_reranked",
        enable_decomposition=True,
        enable_multi_hop=True,
        enable_compression=True,
    )
    assert out["status"] == "answered"
    assert out["verified"] is True
    assert out["phase8_trace"]["mode"] == "hybrid_reranked"
    assert out["citations"][0]["policy_id"] == "POL-HR-001"

