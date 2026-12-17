"""Deterministic unit tests for chunk configuration, strategies, and quality validation."""

import pytest

from ai.chunking.models import ChunkConfig
from ai.chunking.quality import validate_chunk_set
from ai.chunking.strategies.base import build_canonical_unit_spans
from ai.chunking.strategies.fixed_size import chunk_fixed_size
from ai.chunking.strategies.recursive import chunk_recursive
from ai.chunking.strategies.structure_aware import chunk_structure_aware


class DeterministicWordTokenizer:
    """Fast deterministic mock tokenizer for pure unit tests (separate from HF integration)."""

    def get_info(self):
        return {
            "model_identifier": "unit-mock-tokenizer",
            "tokenizer_revision": "unit-v1",
            "vocab_size": 1000,
            "embedding_effective_max_length": 256,
        }

    def encode_with_offsets(self, text: str, add_special_tokens: bool = False):
        import re

        offsets = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        tokens = [text[s:e] for s, e in offsets]
        ids = [abs(hash(t)) % 900 + 10 for t in tokens]
        return ids, tokens, offsets

    def count_tokens(self, text: str, add_special_tokens: bool = False) -> int:
        ids, _, _ = self.encode_with_offsets(text, add_special_tokens=add_special_tokens)
        return len(ids) + (2 if add_special_tokens else 0)


def test_invalid_chunk_config_raises_clear_errors():
    with pytest.raises(ValueError, match="Unsupported chunking strategy"):
        ChunkConfig(strategy="magic_semantic").validate()

    with pytest.raises(ValueError, match="strictly smaller"):
        ChunkConfig(chunk_size_tokens=50, chunk_overlap_tokens=50).validate()

    with pytest.raises(ValueError, match="strictly smaller"):
        ChunkConfig(chunk_size_tokens=50, chunk_overlap_tokens=60).validate()

    with pytest.raises(ValueError, match="cannot be negative"):
        ChunkConfig(chunk_overlap_tokens=-1).validate()

    with pytest.raises(ValueError, match="at least 10"):
        ChunkConfig(chunk_size_tokens=5, chunk_overlap_tokens=1).validate()

    with pytest.raises(ValueError, match="min_chunk_tokens"):
        ChunkConfig(chunk_size_tokens=50, min_chunk_tokens=60).validate()

    with pytest.raises(ValueError, match="exceeds maximum content budget"):
        ChunkConfig(chunk_size_tokens=255, max_encoded_sequence_length=256).validate()


def test_zero_and_nonzero_overlap_fixed_size_and_recursive():
    tok = DeterministicWordTokenizer()
    units = [
        {
            "unit_index": 0,
            "unit_type": "page",
            "page_number": 1,
            "section_title": "Page 1",
            "cleaned_text": " ".join([f"word{i}" for i in range(45)]),
        }
    ]
    full_text, spans = build_canonical_unit_spans(units)

    cfg_zero = ChunkConfig(
        strategy="fixed_size", chunk_size_tokens=20, chunk_overlap_tokens=0, min_chunk_tokens=5
    )
    chunks_zero = chunk_fixed_size(full_text, spans, cfg_zero, tok)
    assert len(chunks_zero) == 3
    assert all(c.overlap_token_count == 0 for c in chunks_zero)

    cfg_ov = ChunkConfig(
        strategy="fixed_size", chunk_size_tokens=20, chunk_overlap_tokens=5, min_chunk_tokens=5
    )
    chunks_ov = chunk_fixed_size(full_text, spans, cfg_ov, tok)
    assert chunks_ov[1].overlap_token_count == 5

    # Recursive with paragraph & sentence boundaries
    para_units = [
        {
            "unit_index": 0,
            "unit_type": "paragraph",
            "page_number": None,
            "section_title": "Section A",
            "cleaned_text": (
                "First sentence has five words. Second sentence also has five.\n\n"
                "Third paragraph mentions $50 limit. Fourth sentence cannot fail."
            ),
        }
    ]
    p_text, p_spans = build_canonical_unit_spans(para_units)
    rec_cfg = ChunkConfig(
        strategy="recursive", chunk_size_tokens=15, chunk_overlap_tokens=4, min_chunk_tokens=5
    )
    rec_chunks = chunk_recursive(p_text, p_spans, rec_cfg, tok)
    assert len(rec_chunks) >= 2
    assert all(c.source_page_numbers == [] for c in rec_chunks)


def test_structure_aware_preserves_headings_pages_and_standalone_sections():
    tok = DeterministicWordTokenizer()
    units = [
        {
            "unit_index": 0,
            "unit_type": "page",
            "page_number": 1,
            "section_title": "Page 1",
            "cleaned_text": "1. Leave Allowance\nEmployees receive 20 PTO days.",
        },
        {
            "unit_index": 1,
            "unit_type": "page",
            "page_number": 2,
            "section_title": "Page 2",
            "cleaned_text": "2. Security Rules\nPOL-SEC-001: Passwords must NOT be shared.",
        },
    ]
    full_text, spans = build_canonical_unit_spans(units)
    cfg = ChunkConfig(
        strategy="structure_aware",
        chunk_size_tokens=200,
        chunk_overlap_tokens=30,
        min_chunk_tokens=40,
    )
    chunks = chunk_structure_aware(
        full_text, spans, cfg, tok, policy_id="POL-HR-001", policy_title="Test Policy"
    )
    assert len(chunks) == 2
    assert chunks[0].section_heading == "1. Leave Allowance"
    assert chunks[0].source_page_numbers == [1]
    assert chunks[1].section_heading == "2. Security Rules"
    assert chunks[1].source_page_numbers == [2]
    assert chunks[0].contextual_heading == "POL-HR-001 | Test Policy | 1. Leave Allowance"
    # Contextual heading must NOT pollute chunk_text itself
    assert "Test Policy |" not in chunks[0].chunk_text


def test_quality_validation_detects_missing_spans_and_checks_entities():
    from ai.chunking.models import ChunkRecord

    tok = DeterministicWordTokenizer()
    units = [
        {
            "unit_index": 0,
            "unit_type": "page",
            "page_number": 1,
            "section_title": "Page 1",
            "cleaned_text": "POL-FIN-001: Meals cannot exceed $50.00 (100% cap) effective 2026-01-01.",
        }
    ]
    full_text, spans = build_canonical_unit_spans(units)
    cfg = ChunkConfig(strategy="structure_aware")
    incomplete_chunk = ChunkRecord(
        chunk_id="chk_1",
        document_id="doc_1",
        policy_id="POL-FIN-001",
        policy_title="Expenses",
        policy_version="v1.0",
        chunk_index=0,
        chunking_strategy="structure_aware",
        chunking_version="3.0.0",
        tokenizer_identifier="mock",
        tokenizer_revision="v1",
        preprocessing_version="2.0.0",
        document_content_hash="abc",
        chunk_content_hash="def",
        chunk_text="POL-FIN-001: Meals",
        contextual_heading=None,
        section_heading="Page 1",
        source_unit_ids=[0],
        source_page_numbers=[1],
        source_character_offsets=[
            {"global_char_start": 0, "global_char_end": 18}
        ],
        character_count=18,
        word_count=3,
        token_count=3,
        encoded_token_count=5,
        overlap_token_count=0,
        previous_chunk_id=None,
        next_chunk_id=None,
        quality_warnings=[],
        is_active=True,
        created_at="2026-01-01T00:00:00Z",
    )
    report = validate_chunk_set("doc_1", full_text, spans, [incomplete_chunk], cfg)
    assert report.passed is False
    assert len(report.missing_source_spans) == 1
    assert report.source_coverage_ratio < 0.5

