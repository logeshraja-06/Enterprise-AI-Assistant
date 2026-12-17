"""
Experiment 06: Special Tokens, Vocabulary Size, and Sequence Limits

Purpose:
    Inspect MiniLM's special tokens ([CLS], [SEP], [PAD], [UNK], [MASK]), vocabulary
    size (30,522), and advertised (512) vs effective embedding limit (256).
Common mistakes:
    Using the tokenizer's advertised 512 limit when the SentenceTransformers model
    truncates inputs beyond 256 tokens.
"""

from pathlib import Path
from transformers import AutoTokenizer

cache_dir = Path(__file__).resolve().parents[3] / "storage" / "tokenizer_cache"
tokenizer = AutoTokenizer.from_pretrained(
    "sentence-transformers/all-MiniLM-L6-v2", use_fast=True, cache_dir=str(cache_dir)
)

print("Vocab size:", tokenizer.vocab_size)
print("Advertised tokenizer model_max_length:", tokenizer.model_max_length)
print("Special tokens:", tokenizer.special_tokens_map)
print("Special token IDs:", {t: tokenizer.convert_tokens_to_ids(t) for t in tokenizer.all_special_tokens})

