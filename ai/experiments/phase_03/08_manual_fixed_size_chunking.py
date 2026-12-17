"""
Experiment 08: Manual Fixed-Size Token Chunking (Educational Baseline)

Purpose:
    Manually split token IDs into fixed windows using character offset mappings
    so original source text is preserved cleanly.
Common mistakes:
    Decoding token IDs back with `tokenizer.decode()`, which can alter casing
    (uncased models lowercase everything!) instead of slicing `text[c_start:c_end]`.
"""

from pathlib import Path
from transformers import AutoTokenizer

cache_dir = Path(__file__).resolve().parents[3] / "storage" / "tokenizer_cache"
tokenizer = AutoTokenizer.from_pretrained(
    "sentence-transformers/all-MiniLM-L6-v2", use_fast=True, cache_dir=str(cache_dir)
)

text = (
    "POL-HR-001 (v2.1): Full-time employees receive 20 PTO days per year. "
    "Up to 5 unused days carry over until March 31. Sick leave is 10 days from Day 1."
)
enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
offsets = enc["offset_mapping"]

chunk_size = 15
i = 0
chunk_num = 0
while i < len(offsets):
    j = min(len(offsets), i + chunk_size)
    c_start, c_end = offsets[i][0], offsets[j - 1][1]
    print(f"Chunk {chunk_num} ({j - i} tokens): {text[c_start:c_end]!r}")
    i = j
    chunk_num += 1

