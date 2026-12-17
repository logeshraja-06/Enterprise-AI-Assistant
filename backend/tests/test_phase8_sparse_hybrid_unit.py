"""Phase 8 unit tests for Lexical Tokenization, Okapi BM25 parity, RRF, MMR, Decomposition, Multi-Hop, Compression & Cache."""

import math
from ai.rag.answer_validator import _detect_exception_inversion, validate_generated_answer
from ai.rag.context_compression import compress_evidence_extractive
from ai.rag.models import EvidenceItem
from ai.rag.multi_hop import execute_bounded_multi_hop
from ai.rag.query_decomposition import decompose_query
from ai.retrieval.hybrid.fusion import reciprocal_rank_fusion
from ai.retrieval.optimization.cache import RetrievalCacheManager
from ai.retrieval.optimization.coverage import compute_required_evidence_coverage
from ai.retrieval.optimization.diversity import select_with_mmr
from ai.retrieval.sparse.bm25 import BM25Config, BM25Scorer
from ai.retrieval.sparse.tokenizer import tokenize_lexical


def test_lexical_tokenizer_preserves_policy_ids_currency_and_negations():
    toks = tokenize_lexical("POL-SEC-001 does not enforce 90-day rotation; min length is 14 & gift cards under $75 prohibited.")
    joined = " ".join(toks)
    assert "pol-sec-001" in toks
    assert "not" in toks
    assert "90-day" in joined or "90" in toks
    assert "$75" in toks or "75" in toks
    assert "14" in toks


def test_bm25_scorer_matches_manual_okapi_math():
    records = [
        {"chunk_id": "d1", "chunk_text": "pto 20 days year policy"},
        {"chunk_id": "d2", "chunk_text": "pto carryover 5 days unused"},
    ]
    scorer = BM25Scorer(BM25Config(k1=1.5, b=0.75, exact_phrase_boost=0.0, policy_id_boost=0.0)).fit(records)
    hits = {h["record"]["chunk_id"]: h["bm25_score"] for h in scorer.search("pto carryover", top_k=2)}

    # Manual calculation for d2
    t1, t2 = tokenize_lexical(records[0]["chunk_text"]), tokenize_lexical(records[1]["chunk_text"])
    N, avgdl, k1, b = 2, (len(t1) + len(t2)) / 2.0, 1.5, 0.75
    expected_d2 = 0.0
    for term, df in (("pto", 2), ("carryover", 1)):
        idf = math.log(1.0 + (N - df + 0.5) / (df + 0.5))
        tf = t2.count(term)
        expected_d2 += idf * ((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (len(t2) / avgdl))))
    assert abs(hits["d2"] - expected_d2) < 1e-5
    assert hits["d2"] > hits["d1"]


def test_reciprocal_rank_fusion_combines_heterogeneous_lists_and_handles_edge_cases():
    dense = [{"chunk_id": "A"}, {"chunk_id": "B"}, {"chunk_id": "A"}]  # Duplicate A ignored cleanly
    sparse = [{"chunk_id": "B"}, {"chunk_id": "C"}]
    fused, _ = reciprocal_rank_fusion(dense, sparse, k=60, fused_limit=5)
    assert [f["chunk_id"] for f in fused] == ["B", "A", "C"]
    assert abs(fused[0]["rrf_score"] - (1 / 62 + 1 / 61)) < 1e-8
    empty_fused, _ = reciprocal_rank_fusion([], [], k=60, fused_limit=5)
    assert empty_fused == []


def test_mmr_diversity_and_multi_doc_coverage():
    cands = [
        {"chunk_id": "c1", "policy_id": "POL-HR-001", "reranker_score": 0.9, "chunk_text": "Full time employees receive 20 PTO days per year."},
        {"chunk_id": "c2", "policy_id": "POL-HR-001", "reranker_score": 0.89, "chunk_text": "Full time employees receive 20 PTO days per year duplicate."},
        {"chunk_id": "c3", "policy_id": "POL-HR-003", "reranker_score": 0.85, "chunk_text": "WFH requires completing 90-day probation first."},
    ]
    sel, diag = select_with_mmr(cands, top_k=2, lambda_mult=0.5)
    assert len(sel) == 2
    assert {s["chunk_id"] for s in sel} == {"c1", "c3"}
    assert diag["selected_count"] == 2
    assert diag["rejected_count"] == 1
    assert diag["unique_policies_covered"] == 2

    cov = compute_required_evidence_coverage(
        ["c1", "c3"], ["c1", "c3"], ["POL-HR-001", "POL-HR-003"], ["POL-HR-001", "POL-HR-003"]
    )
    assert cov["complete_chunk_coverage"] is True
    assert cov["complete_policy_coverage"] is True


def test_conservative_query_decomposition_and_entity_preservation():
    simple = decompose_query("What is the minimum password length?")
    assert simple["was_decomposed"] is False
    assert simple["subqueries"] == ["What is the minimum password length?"]

    compound = decompose_query(
        "A new hire starts on March 10 and asks if they can take 4 PTO days and work from home 2 days a week immediately. What do Nexora policies say?"
    )
    assert compound["was_decomposed"] is True
    assert 2 <= len(compound["subqueries"]) <= 3
    joined = " ".join(compound["subqueries"]).lower()
    assert "4" in joined and "2" in joined
    assert not any(sq.strip() == "A new hire starts on March 10?" for sq in compound["subqueries"])


def test_bounded_multi_hop_respects_round_limit_and_guarantees_subquery_hits():
    class _StubPipe:
        def search(self, query, mode="hybrid_reranked", top_k=4, filters=None, **kwargs):
            qlow = query.lower()
            if filters and filters.get("policy_id") == "POL-HR-004":
                return {"results": [{"chunk_id": "chk_hr4", "policy_id": "POL-HR-004", "chunk_text": "90-day probation milestones", "reranker_score": 5.0}]}
            if "pto" in qlow:
                return {"results": [{"chunk_id": "chk_pto", "policy_id": "POL-HR-001", "chunk_text": "Accrues monthly (see POL-HR-004).", "reranker_score": 4.0}]}
            return {"results": [{"chunk_id": "chk_wfh", "policy_id": "POL-HR-003", "chunk_text": "Eligible after 90-day probation.", "reranker_score": 4.5}]}

    mh = execute_bounded_multi_hop(
        subqueries=["PTO allowance", "WFH eligibility"],
        retrieval_pipeline=_StubPipe(),
        max_rounds=2,
        final_top_k=5,
    )
    assert len(mh["hop_rounds"]) == 2
    ids = {c["chunk_id"] for c in mh["candidates"]}
    assert {"chk_pto", "chk_wfh", "chk_hr4"}.issubset(ids)


def test_extractive_compression_preserves_numeric_and_prohibition_sentences():
    ev = EvidenceItem(
        evidence_id="E1", chunk_id="chk1", document_id="doc1",
        policy_id="POL-GOV-001", policy_title="Code", policy_version="v1.0",
        category="Governance", section_heading="4. Gifts",
        source_page_numbers=[2], chunk_index=1,
        chunk_text=(
            "Purpose and Scope\n"
            "Welcome to our global ethics culture guide for all team members across offices.\n"
            "Cash, gift cards, or cash equivalents of any amount are strictly prohibited.\n"
            "Annual compliance events happen in October every single calendar season."
        ),
        cosine_similarity=0.65, retrieval_rank=1, chunk_content_hash="h", embedding_input_hash="eh",
        model_revision="r", input_format_version="1.0",
    )
    compressed, diag = compress_evidence_extractive([ev], "Can employees accept gift cards under $75?", target_max_tokens_per_chunk=25)
    assert diag["compression_applied"] is True
    assert "gift cards" in compressed[0].chunk_text.lower()
    assert "prohibited" in compressed[0].chunk_text.lower()


def test_exception_polarity_inversion_detector_blocks_gift_card_flips():
    ev = "Nominal business gifts under $75 USD. Cash, gift cards, or cash equivalents of any amount are strictly prohibited."
    bad1 = "Employees are allowed to accept gift cards under $75 [E1]."
    bad2 = "Gift cards under $75 may be accepted per vendor [E1]."
    good = "No, employees are not allowed to accept gift cards of any amount [E1]."
    assert _detect_exception_inversion(bad1, ev) is not None
    assert _detect_exception_inversion(bad2, ev) is not None
    assert _detect_exception_inversion(good, ev) is None


def test_retrieval_cache_hit_and_corpus_fingerprint_invalidation():
    mgr = RetrievalCacheManager(max_entries=16, ttl_seconds=60.0)
    mgr.sync_corpus_fingerprint("fp_v1")
    key = RetrievalCacheManager.build_key(mode="hybrid_rrf", query="pto rules", top_k=5, corpus_fp="fp_v1")
    assert mgr.get("hybrid_results", key) is None
    mgr.put("hybrid_results", key, {"ok": True})
    assert mgr.get("hybrid_results", key) == {"ok": True}
    invalidated = mgr.sync_corpus_fingerprint("fp_v2")
    assert invalidated is True
    assert mgr.get("hybrid_results", key) is None
