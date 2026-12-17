"""Conservative pre-flight LLM token accounting & post-flight runtime reconciliation.

IMPORTANT:
Pre-flight token counts are labeled estimates (`estimated_pre_flight`) calibrated for
Qwen/Llama byte-level BPE (~3.5 chars/token + chat framing overhead). They intentionally
do NOT reuse Phase 3 MiniLM WordPiece token counts because WordPiece (30k vocab) and
Qwen2.5 BPE (151k vocab) tokenize identically phrased strings into different token IDs.
Exact post-generation token counts come from Ollama's runtime (`prompt_eval_count`, `eval_count`).
"""

import math
from typing import Dict, List


ESTIMATOR_LABEL = "estimated_bpe_pre_flight_heuristic"
CHAT_MESSAGE_FRAMING_TOKENS = 6  # Role header + ChatML im_start / im_end markers


def estimate_text_tokens(text: str) -> int:
    """Conservative token estimate preventing silent context-window overflows before inference."""
    if not text:
        return 0
    chars_est = math.ceil(len(text) / 3.4)
    words_est = math.ceil(len(text.split()) * 1.38)
    return max(1, chars_est, words_est)


def estimate_messages_tokens(messages: List[Dict[str, str]]) -> int:
    """Estimate prompt tokens for structured multi-turn chat messages including framing."""
    if not messages:
        return 0
    total = 3  # Assistant reply priming tokens
    for msg in messages:
        total += CHAT_MESSAGE_FRAMING_TOKENS + estimate_text_tokens(msg.get("content", ""))
    return total


def calculate_theoretical_kv_cache_mb(
    context_length: int,
    num_layers: int = 36,
    num_kv_heads: int = 2,
    head_dim: int = 128,
    bytes_per_element: int = 2,
) -> float:
    """
    Theoretical KV cache formula for GQA decoder Transformers (e.g., Qwen2.5-3B: 36 layers,
    2 KV heads, head_dim=128, FP16=2 bytes):
      2 (K & V) * num_layers * num_kv_heads * head_dim * context_length * bytes_per_element
    """
    total_bytes = 2 * num_layers * num_kv_heads * head_dim * context_length * bytes_per_element
    return round(total_bytes / (1024 * 1024), 2)

