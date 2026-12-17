"""Qwen2.5-compatible token counting & RAG context budget tracking (never uses MiniLM counts)."""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ai.llm.token_accounting import CHAT_MESSAGE_FRAMING_TOKENS, estimate_messages_tokens, estimate_text_tokens

logger = logging.getLogger(__name__)

DEFAULT_QWEN_TOKENIZER_ID = "Qwen/Qwen2.5-3B-Instruct"

_CACHED_QWEN_TOKENIZER: Any = None
_TOKENIZER_LOAD_ATTEMPTED: bool = False
_TOKENIZER_MODE: str = "estimated_bpe"


def reset_qwen_tokenizer_cache() -> None:
    """Reset process cache (mainly used in isolated unit tests)."""
    global _CACHED_QWEN_TOKENIZER, _TOKENIZER_LOAD_ATTEMPTED, _TOKENIZER_MODE
    _CACHED_QWEN_TOKENIZER = None
    _TOKENIZER_LOAD_ATTEMPTED = False
    _TOKENIZER_MODE = "estimated_bpe"


def _load_qwen_tokenizer_offline(tokenizer_cache_dir: Optional[Path]) -> Optional[Any]:
    """Load locally cached Qwen2.5 BPE tokenizer without network access."""
    global _CACHED_QWEN_TOKENIZER, _TOKENIZER_LOAD_ATTEMPTED, _TOKENIZER_MODE
    if _TOKENIZER_LOAD_ATTEMPTED:
        return _CACHED_QWEN_TOKENIZER

    _TOKENIZER_LOAD_ATTEMPTED = True
    if tokenizer_cache_dir is None or not Path(tokenizer_cache_dir).exists():
        _TOKENIZER_MODE = "estimated_bpe"
        return None

    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            DEFAULT_QWEN_TOKENIZER_ID,
            cache_dir=str(tokenizer_cache_dir),
            local_files_only=True,
            trust_remote_code=False,
        )
        _CACHED_QWEN_TOKENIZER = tok
        _TOKENIZER_MODE = "exact_qwen_tokenizer"
        return tok
    except Exception as exc:
        logger.debug("Exact Qwen tokenizer unavailable offline (%s); using labeled BPE estimate.", exc)
        _CACHED_QWEN_TOKENIZER = None
        _TOKENIZER_MODE = "estimated_bpe"
        return None


def count_llm_tokens(text: str, tokenizer_cache_dir: Optional[Path] = None) -> Tuple[int, str]:
    """
    Count tokens for Qwen2.5 prompts/evidence. Returns (token_count, mode_label) where mode_label
    is 'exact_qwen_tokenizer' if Qwen2.5-3B-Instruct BPE files are cached, else 'estimated_bpe'.
    """
    if not text:
        return 0, _TOKENIZER_MODE if _TOKENIZER_LOAD_ATTEMPTED else "estimated_bpe"
    tok = _load_qwen_tokenizer_offline(tokenizer_cache_dir)
    if tok is not None:
        return len(tok.encode(text, add_special_tokens=False)), "exact_qwen_tokenizer"
    return estimate_text_tokens(text), "estimated_bpe"


def count_chat_messages_tokens(messages: List[Dict[str, str]], tokenizer_cache_dir: Optional[Path] = None) -> Tuple[int, str, str]:
    """Return (total_tokens, mode_label, tokenizer_identifier) for structured chat payload."""
    tok = _load_qwen_tokenizer_offline(tokenizer_cache_dir)
    if tok is not None:
        total = 3  # ChatML priming overhead
        for msg in messages:
            content_toks = len(tok.encode(msg.get("content", ""), add_special_tokens=False))
            total += CHAT_MESSAGE_FRAMING_TOKENS + content_toks
        return total, "exact_qwen_tokenizer", DEFAULT_QWEN_TOKENIZER_ID
    return estimate_messages_tokens(messages), "estimated_bpe", "estimated_bpe_pre_flight_heuristic"

