"""
Experiment 03: Token-to-ID Conversion

Purpose:
    Show how neural models map string subword tokens into integer vocabulary IDs.
Input:
    A sample Nexora security rule.
Parameter effects:
    `add_special_tokens=True` wraps the sequence with [CLS] (101) and [SEP] (102).
Common mistakes:
    Forgetting to account for [CLS] and [SEP] when checking the 256-token model budget.
"""

from pathlib import Path
from transformers import AutoTokenizer

cache_dir = Path(__file__).resolve().parents[3] / "storage" / "tokenizer_cache"
tokenizer = AutoTokenizer.from_pretrained(
    "sentence-transformers/all-MiniLM-L6-v2", use_fast=True, cache_dir=str(cache_dir)
)

text = "BitLocker encryption is mandatory."
raw_ids = tokenizer.encode(text, add_special_tokens=False)
full_ids = tokenizer.encode(text, add_special_tokens=True)

print("Without special tokens:", raw_ids)
print("With [CLS] and [SEP]:", full_ids)

