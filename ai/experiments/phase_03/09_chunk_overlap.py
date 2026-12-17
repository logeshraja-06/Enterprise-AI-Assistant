"""
Experiment 09: Chunk Overlap Implementation

Purpose:
    Demonstrate how sliding-window overlap retains boundary context across
    consecutive chunks while guaranteeing `step = chunk_size - overlap >= 1`.
Common mistakes:
    Setting `overlap >= chunk_size`, causing an infinite loop!
"""

from pathlib import Path
from transformers import AutoTokenizer

cache_dir = Path(__file__).resolve().parents[3] / "storage" / "tokenizer_cache"
tokenizer = AutoTokenizer.from_pretrained(
    "sentence-transformers/all-MiniLM-L6-v2", use_fast=True, cache_dir=str(cache_dir)
)

text = (
    "Employees must submit receipts in SpendFlow within 30 calendar days. "
    "Claims older than 60 calendar days require CFO exception. "
    "Domestic meal limit is $50 USD per day."
)
enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
offsets = enc["offset_mapping"]

chunk_size = 16
overlap = 5
step = chunk_size - overlap  # Must be >= 1!

for idx, start in enumerate(range(0, len(offsets), step)):
    end = min(len(offsets), start + chunk_size)
    c_start, c_end = offsets[start][0], offsets[end - 1][1]
    print(f"Chunk {idx} [tok {start}:{end}]: {text[c_start:c_end]!r}")
    if end == len(offsets):
        break

