"""Integration tests against the real Hugging Face MiniLM WordPiece tokenizer."""

from ai.chunking.models import ChunkConfig
from ai.chunking.strategies.base import build_canonical_unit_spans
from ai.chunking.strategies.structure_aware import chunk_structure_aware
from ai.chunking.tokenizer import get_tokenizer_manager
from app.core.config import get_settings


def test_real_minilm_tokenizer_init_ids_offsets_and_special_tokens():
    settings = get_settings()
    mgr = get_tokenizer_manager(cache_dir=settings.storage_tokenizer_cache_dir)
    info = mgr.get_info()

    assert info["model_identifier"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert info["tokenizer_algorithm"] == "WordPiece"
    assert info["is_fast"] is True
    assert info["vocab_size"] == 30522
    assert info["embedding_effective_max_length"] == 256
    assert info["tokenizer_advertised_max_length"] == 512
    assert info["special_tokens"]["cls"]["token"] == "[CLS]"
    assert info["special_tokens"]["sep"]["token"] == "[SEP]"

    sample = "POL-HR-001 (v2.1): Employees must NOT exceed $50.00!"
    res = mgr.inspect_text(sample, include_special_tokens=True)
    assert res.tokens[0] == "[CLS]"
    assert res.tokens[-1] == "[SEP]"
    assert res.token_count == len(res.token_ids) == len(res.offsets)
    assert "pol" in res.tokens
    assert "not" in res.tokens
    assert mgr.count_tokens(sample, add_special_tokens=False) == res.token_count - 2


def test_real_tokenizer_empty_unicode_and_long_text_without_truncation():
    settings = get_settings()
    mgr = get_tokenizer_manager(cache_dir=settings.storage_tokenizer_cache_dir)

    empty_res = mgr.inspect_text("", include_special_tokens=False)
    assert empty_res.token_count == 0
    assert empty_res.tokens == []

    uni_res = mgr.inspect_text("Café résumé naïve — ₹500")
    assert uni_res.token_count >= 5
    assert "cafe" in uni_res.tokens

    # Long text (> 550 tokens) must NOT be silently truncated during tokenization or chunking
    long_sentences = " ".join(
        [f"Section {i}: Employees must follow rule {i} with $50 limit." for i in range(1, 55)]
    )
    total_tokens = mgr.count_tokens(long_sentences, add_special_tokens=False)
    assert total_tokens > 512

    units = [
        {
            "unit_index": 0,
            "unit_type": "page",
            "page_number": 1,
            "section_title": "Page 1",
            "cleaned_text": long_sentences,
        }
    ]
    full_text, spans = build_canonical_unit_spans(units)
    cfg = ChunkConfig(
        strategy="structure_aware",
        chunk_size_tokens=200,
        chunk_overlap_tokens=30,
        min_chunk_tokens=40,
        max_encoded_sequence_length=256,
    )
    chunks = chunk_structure_aware(full_text, spans, cfg, mgr, "POL-LONG-001", "Long Policy")
    assert len(chunks) >= 3
    joined = " ".join(c.chunk_text for c in chunks)
    assert "rule 1 " in joined
    assert "rule 54 " in joined
    for c in chunks:
        enc_input = f"{c.contextual_heading}\n{c.chunk_text}"
        assert mgr.count_tokens(enc_input, add_special_tokens=True) <= 256

