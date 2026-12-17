"""Unit tests for Phase 5 retrieval configuration, similarity math, filters, and IR metrics."""

import numpy as np
import pytest

from ai.retrieval.config import (
    INDEX_SCHEMA_VERSION,
    MAX_TOP_K,
    RetrievalConfig,
    validate_similarity_threshold,
    validate_top_k,
)
from ai.retrieval.evaluation import _ndcg_at_k
from ai.retrieval.filters import (
    MetadataFilterError,
    build_chroma_where_filter,
    record_matches_filters,
    serialize_page_numbers,
    validate_filters,
)
from ai.retrieval.similarity import (
    compute_pair_metrics,
    cosine_distance,
    cosine_distance_to_similarity,
    cosine_similarity,
    dot_product,
    euclidean_distance,
    l2_normalize_vector,
)


def test_retrieval_config_and_validation_bounds():
    cfg = RetrievalConfig()
    name = cfg.collection_name()
    assert name.startswith("nexora_policies_structure_")
    assert len(name) <= 63
    meta = cfg.space_metadata()
    assert meta["embedding_dimension"] == 384
    assert meta["distance_space"] == "cosine"
    assert meta["index_schema_version"] == INDEX_SCHEMA_VERSION

    assert validate_top_k(1) == 1
    assert validate_top_k(MAX_TOP_K) == MAX_TOP_K
    for bad in (0, -3, MAX_TOP_K + 1, "5"):
        with pytest.raises(ValueError):
            validate_top_k(bad)  # type: ignore[arg-type]

    assert validate_similarity_threshold(None) is None
    assert validate_similarity_threshold(0.35) == pytest.approx(0.35)
    with pytest.raises(ValueError):
        validate_similarity_threshold(1.5)
    with pytest.raises(ValueError):
        validate_similarity_threshold(-1.1)


def test_cosine_similarity_distance_dot_and_euclidean_math():
    v1 = l2_normalize_vector(np.array([3.0, 4.0, 0.0], dtype=np.float32))
    v2 = l2_normalize_vector(np.array([4.0, 3.0, 0.0], dtype=np.float32))

    assert np.linalg.norm(v1) == pytest.approx(1.0, abs=1e-6)
    sim = cosine_similarity(v1, v2)
    dist = cosine_distance(v1, v2)
    dp = dot_product(v1, v2)
    l2 = euclidean_distance(v1, v2)

    assert sim == pytest.approx(0.96, abs=1e-6)
    assert dist == pytest.approx(1.0 - 0.96, abs=1e-6)
    assert cosine_distance_to_similarity(dist) == pytest.approx(0.96, abs=1e-6)
    assert dp == pytest.approx(sim, abs=1e-6)
    assert l2 == pytest.approx(np.sqrt(2.0 * dist), abs=1e-6)

    p_sim, p_dist, p_dp, p_l2 = compute_pair_metrics(v1, v2)
    assert p_sim == pytest.approx(0.96, abs=1e-6)
    assert p_dist == pytest.approx(0.04, abs=1e-6)
    assert p_dp == pytest.approx(0.96, abs=1e-6)
    assert p_l2 == pytest.approx(l2, abs=1e-5)

    # Zero vector edge case returns 0 similarity safely without NaN
    zero = np.zeros(3, dtype=np.float32)
    assert cosine_similarity(v1, zero) == 0.0


def test_metadata_filter_validation_and_chroma_where_translation():
    assert validate_filters(None) == {}
    cleaned = validate_filters({"policy_id": " POL-HR-001 ", "category": None, "policy_version": "v2.1"})
    assert cleaned == {"policy_id": "POL-HR-001", "policy_version": "v2.1"}

    where = build_chroma_where_filter(cleaned)
    assert where == {"$and": [{"policy_id": {"$eq": "POL-HR-001"}}, {"policy_version": {"$eq": "v2.1"}}]}
    assert build_chroma_where_filter({"policy_id": "POL-SEC-001"}) == {"policy_id": {"$eq": "POL-SEC-001"}}
    assert build_chroma_where_filter({}) is None

    assert record_matches_filters({"policy_id": "POL-HR-001", "policy_version": "v2.1"}, cleaned) is True
    assert record_matches_filters({"policy_id": "POL-HR-001", "policy_version": "v1.0"}, cleaned) is False
    assert serialize_page_numbers([1, 2]) == "[1, 2]"

    with pytest.raises(MetadataFilterError) as bad_field:
        validate_filters({"unauthorized_role": "admin"})
    assert bad_field.value.code == "UNSUPPORTED_FILTER_FIELD"


def test_ndcg_at_k_math():
    relevant = {"c1", "c3"}
    assert _ndcg_at_k(["c1", "c2", "c3"], relevant, k=3) < 1.0
    assert _ndcg_at_k(["c1", "c3", "c2"], relevant, k=3) == pytest.approx(1.0, abs=1e-6)
    assert _ndcg_at_k(["x1", "x2"], relevant, k=2) == 0.0

