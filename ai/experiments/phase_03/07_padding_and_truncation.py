"""
Experiment 07: Padding and Truncation Demonstrations

Purpose:
    Demonstrate how batch inference pads short sequences with [PAD] (0) and
    truncates sequences exceeding `max_length` (and why primary corpus text
    must NEVER be silently truncated!).
Parameter effects:
    `max_length=10` forces truncation on longer sentences; `padding='max_length'`
    pads shorter sentences with attention_mask=0.
"""

from pathlib import Path
from transformers import AutoTokenizer

cache_dir = Path(__file__).resolve().parents[3] / "storage" / "tokenizer_cache"
tokenizer = AutoTokenizer.from_pretrained(
    "sentence-transformers/all-MiniLM-L6-v2", use_fast=True, cache_dir=str(cache_dir)
)

batch = [
    "Short rule.",
    "Employees must NOT exceed $50.00 domestic meal allowance without prior VP approval.",
]

encoded = tokenizer(
    batch,
    padding="max_length",
    truncation=True,
    max_length=10,
)

for idx, text in enumerate(batch):
    print(f"Input {idx}: {text}")
    print("  Tokens:", tokenizer.convert_ids_to_tokens(encoded["input_ids"][idx]))
    print("  Mask:  ", encoded["attention_mask"][idx])
    print("  Decoded:", tokenizer.decode(encoded["input_ids"][idx], skip_special_tokens=True))

