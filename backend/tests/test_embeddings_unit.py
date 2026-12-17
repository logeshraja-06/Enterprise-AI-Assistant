"""Deterministic unit tests for Phase 4 embedding utilities, quality checks, and storage."""

from pathlib import Path
import sqlite3
from unittest.mock import patch

import numpy as np
import pytest
import torch

from ai.embeddings.config import EXPECTED_EMBEDDING_DIM, EmbeddingConfig
from ai.embeddings.encoder import build_embedding_input
from ai.embeddings.models import ChunkEmbeddingRecord
from ai.embeddings.normalization import compute_vector_norms, l2_normalize_numpy, l2_normalize_pytorch
from ai.embeddings.pooling import mean_pool_numpy, mean_pool_pytorch
from ai.embeddings.quality import validate_embedding_matrix
from ai.embeddings.similarity import (
    compute_pairwise_metrics,
    cosine_similarity,
    dot_product,
    euclidean_distance,
)
from ai.embeddings.storage import (
    EmbeddingStorageRepository,
    decode_vector_le_f32,
    encode_vector_le_f32,
)


def test_embedding_config_validation():
    EmbeddingConfig().validate()
    with pytest.raises(ValueError):
        EmbeddingConfig(batch_size=0).validate()
    with pytest.raises(ValueError):
        EmbeddingConfig(device_preference="tpu").validate()
    with pytest.raises(ValueError):
        EmbeddingConfig(input_mode="invalid_mode").validate()
    with pytest.raises(ValueError):
        EmbeddingConfig(precision="bfloat16").validate()


def test_build_embedding_input_preserves_chunk_text():
    raw_chunk = "Full-time employees receive 20 days of PTO."
    heading = "POL-HR-001 | Employee Leave Policy | Paid Time Off"
    combined = build_embedding_input(raw_chunk, heading, "heading_plus_text")
    assert combined == f"{heading}\n\n{raw_chunk}"
    assert build_embedding_input(raw_chunk, heading, "text_only") == raw_chunk
    assert build_embedding_input(raw_chunk, None, "heading_plus_text") == raw_chunk


def test_attention_mask_mean_pooling_ignores_padding():
    hidden_pt = torch.tensor(
        [
            [[2.0, 4.0], [4.0, 8.0], [9999.0, -9999.0], [5000.0, 5000.0]],
            [[1.0, 3.0], [3.0, 5.0], [5.0, 7.0], [-1000.0, 1000.0]],
        ],
        dtype=torch.float32,
    )
    mask_pt = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]], dtype=torch.long)

    pooled_pt = mean_pool_pytorch(hidden_pt, mask_pt)
    expected = torch.tensor([[3.0, 6.0], [3.0, 5.0]], dtype=torch.float32)
    assert torch.allclose(pooled_pt, expected, atol=1e-6)

    pooled_np = mean_pool_numpy(hidden_pt.numpy(), mask_pt.numpy())
    assert np.allclose(pooled_np, expected.numpy(), atol=1e-6)


def test_l2_normalization_and_zero_guard():
    arr = np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    normed = l2_normalize_numpy(arr)
    assert normed.dtype == np.float32
    assert np.isclose(np.linalg.norm(normed[0]), 1.0, atol=1e-6)
    assert np.all(np.isfinite(normed))

    pt = torch.tensor([[3.0, 4.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float32)
    pt_normed = l2_normalize_pytorch(pt)
    assert torch.isclose(torch.linalg.norm(pt_normed[0]), torch.tensor(1.0), atol=1e-6)
    assert torch.all(torch.isfinite(pt_normed))
    assert np.allclose(compute_vector_norms(normed[:1]), [1.0], atol=1e-6)


def test_similarity_metrics_math():
    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    c = np.array([-1.0, 0.0, 0.0], dtype=np.float32)

    assert pytest.approx(cosine_similarity(a, a), abs=1e-6) == 1.0
    assert pytest.approx(cosine_similarity(a, b), abs=1e-6) == 0.0
    assert pytest.approx(cosine_similarity(a, c), abs=1e-6) == -1.0
    assert pytest.approx(dot_product(a, b), abs=1e-6) == 0.0
    assert pytest.approx(euclidean_distance(a, a), abs=1e-6) == 0.0
    assert pytest.approx(euclidean_distance(a, b), abs=1e-5) == np.sqrt(2.0)
    assert pytest.approx(euclidean_distance(a, c), abs=1e-6) == 2.0

    # Unnormalized vs normalized comparison check
    u_a = np.array([3.0, 0.0], dtype=np.float32)
    u_b = np.array([5.0, 0.0], dtype=np.float32)
    n_a = l2_normalize_numpy(u_a[None, :])[0]
    n_b = l2_normalize_numpy(u_b[None, :])[0]
    metrics = compute_pairwise_metrics(n_a, n_b, raw_vec_a=u_a, raw_vec_b=u_b)
    assert metrics["cosine_similarity"] == pytest.approx(1.0, abs=1e-6)
    assert metrics["dot_product"] == pytest.approx(1.0, abs=1e-6)
    assert metrics["unnormalized_dot_product"] == pytest.approx(15.0, abs=1e-4)
    assert metrics["unnormalized_euclidean_distance"] == pytest.approx(2.0, abs=1e-4)


def test_validate_embedding_matrix_passes_and_catches_faults():
    rng = np.random.default_rng(42)
    valid = l2_normalize_numpy(rng.normal(size=(4, EXPECTED_EMBEDDING_DIM)).astype(np.float32))
    rep_ok = validate_embedding_matrix(valid, expected_count=4, normalized=True)
    assert rep_ok.passed is True
    assert rep_ok.nan_count == 0
    assert rep_ok.zero_vector_count == 0
    assert rep_ok.oversized_input_count == 0

    # NaN corruption
    bad_nan = valid.copy()
    bad_nan[0, 5] = np.nan
    assert validate_embedding_matrix(bad_nan, expected_count=4).passed is False

    # Wrong dimension
    wrong_dim = valid[:, :128].copy()
    assert validate_embedding_matrix(wrong_dim, expected_count=4).passed is False

    # Oversized token count flagged
    assert validate_embedding_matrix(valid, expected_count=4, oversized_input_count=1).passed is False


def test_storage_blob_roundtrip_and_failure_rollback(tmp_path: Path):
    vec = l2_normalize_numpy(np.arange(EXPECTED_EMBEDDING_DIM, dtype=np.float32)[None, :])[0]
    blob = encode_vector_le_f32(vec)
    assert len(blob) == EXPECTED_EMBEDDING_DIM * 4
    restored = decode_vector_le_f32(blob, EXPECTED_EMBEDDING_DIM)
    assert np.allclose(vec, restored, atol=1e-7)

    with pytest.raises(ValueError):
        decode_vector_le_f32(b"short", EXPECTED_EMBEDDING_DIM)

    db_path = tmp_path / "db" / "test.db"
    emb_dir = tmp_path / "embeddings"
    repo = EmbeddingStorageRepository(db_path=db_path, embeddings_dir=emb_dir)

    # Create parent FK tables (minimal stub matching Phase 2/3 schema)
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("CREATE TABLE documents (document_id TEXT PRIMARY KEY)")
        conn.execute(
            "CREATE TABLE document_chunks (chunk_id TEXT PRIMARY KEY, document_id TEXT, chunk_index INTEGER, section_heading TEXT, chunk_text TEXT, source_page_numbers_json TEXT, is_active INTEGER NOT NULL DEFAULT 1, is_stale INTEGER NOT NULL DEFAULT 0)"
        )
        conn.execute("INSERT INTO documents VALUES ('doc_1')")
        conn.execute("INSERT INTO document_chunks VALUES ('chk_1', 'doc_1', 0, 'Sec 1', 'Hello', '[1]', 1, 0)")

    run_record = {
        "run_id": "erun_fail_test",
        "model_identifier": "sentence-transformers/all-MiniLM-L6-v2",
        "model_revision": "rev1",
        "tokenizer_revision": "rev1",
        "input_mode": "heading_plus_text",
        "input_format_version": "1.0.0",
        "normalization_method": "l2",
        "embedding_dtype": "float32",
        "embedding_dimension": EXPECTED_EMBEDDING_DIM,
        "batch_size": 16,
        "inference_device": "cpu",
        "total_chunks": 1,
        "newly_encoded_chunks": 1,
        "reused_chunks": 0,
        "quality_passed": True,
        "quality_report": {},
        "generation_latency_ms": 1.0,
        "storage_latency_ms": 1.0,
        "created_at": "2026-01-01T00:00:00Z",
    }
    rec = ChunkEmbeddingRecord(
        embedding_id="emb_1",
        run_id="erun_fail_test",
        chunk_id="chk_nonexistent_fk",
        document_id="doc_1",
        policy_id="POL-TEST",
        model_identifier="sentence-transformers/all-MiniLM-L6-v2",
        model_revision="rev1",
        tokenizer_revision="rev1",
        embedding_dimension=EXPECTED_EMBEDDING_DIM,
        embedding_dtype="float32",
        embedding_vector_bytes=blob,
        embedding_input_hash="h1",
        chunk_content_hash="ch1",
        input_format_version="1.0.0",
        input_mode="heading_plus_text",
        normalization_method="l2",
        vector_norm=1.0,
        encoded_token_count=10,
        inference_device="cpu",
        inference_latency=1.0,
        embedding_version="4.0.0",
        artifact_rel_path="runs/erun_fail_test.npy",
        row_index=0,
        is_active=True,
        is_stale=False,
        created_at="2026-01-01T00:00:00Z",
    )
    # Foreign key failure on chunk_id must roll back BOTH sqlite and disk .npy/manifest
    with pytest.raises(sqlite3.IntegrityError):
        repo.save_embedding_run(run_record, [rec], vec[None, :], ["chk_nonexistent_fk"])

    assert not (emb_dir / "runs" / "erun_fail_test.npy").exists()
    assert not (emb_dir / "manifests" / "erun_fail_test.json").exists()
    assert repo.get_stats()["active_embeddings"] == 0

