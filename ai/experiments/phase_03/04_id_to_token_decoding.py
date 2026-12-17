"""
Experiment 04: ID-to-Token and ID-to-Text Decoding

Purpose:
    Convert integer token IDs back into subword tokens and reconstructed human text.
Input:
    Token IDs generated from a policy sentence.
Parameter effects:
    `skip_special_tokens=True` hides [CLS] and [SEP] from the decoded string.
Common mistakes:
    Calling `convert_ids_to_tokens` expecting readable prose instead of `decode()`.
"""

from pathlib import Path
from transformers import AutoTokenizer

cache_dir = Path(__file__).resolve().parents[3] / "storage" / "tokenizer_cache"
tokenizer = AutoTokenizer.from_pretrained(
    "sentence-transformers/all-MiniLM-L6-v2", use_fast=True, cache_dir=str(cache_dir)
)

ids = tokenizer.encode("Reimbursement cannot exceed $75.", add_special_tokens=True)
print("IDs:", ids)
print("Tokens:", tokenizer.convert_ids_to_tokens(ids))
print("Decoded (with special):", tokenizer.decode(ids, skip_special_tokens=False))
print("Decoded (clean):", tokenizer.decode(ids, skip_special_tokens=True))

