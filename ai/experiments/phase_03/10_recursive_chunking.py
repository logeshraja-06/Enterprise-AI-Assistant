"""
Experiment 10: Recursive Chunking Demonstration

Purpose:
    Run the project's manual hierarchical recursive splitter (paragraphs -> lines ->
    sentences -> words -> tokens) on a multi-paragraph policy sample.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from ai.chunking.models import ChunkConfig
from ai.chunking.strategies.base import build_canonical_unit_spans
from ai.chunking.strategies.recursive import chunk_recursive
from ai.chunking.tokenizer import get_tokenizer_manager

sample_units = [
    {
        "unit_index": 0,
        "unit_type": "paragraph",
        "page_number": 1,
        "section_title": "Page 1",
        "cleaned_text": (
            "1. Standard Hours\nOffice hours are 9:00 AM to 6:00 PM.\n\n"
            "2. Core Collaboration Hours\nAll employees must be reachable from 10:00 AM to 4:00 PM local time.\n\n"
            "3. Unplanned Absence\nNotify your manager before 9:30 AM and no later than 11:00 AM."
        ),
    }
]

full_text, spans = build_canonical_unit_spans(sample_units)
tok = get_tokenizer_manager(PROJECT_ROOT / "storage" / "tokenizer_cache")
cfg = ChunkConfig(strategy="recursive", chunk_size_tokens=30, chunk_overlap_tokens=6, min_chunk_tokens=10)
chunks = chunk_recursive(full_text, spans, cfg, tok)

for c in chunks:
    print(f"Recursive Chunk {c.chunk_index} (overlap={c.overlap_token_count}): {c.chunk_text!r}")

