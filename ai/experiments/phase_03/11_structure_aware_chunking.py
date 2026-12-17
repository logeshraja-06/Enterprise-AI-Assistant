"""
Experiment 11: Structure-Aware Policy Chunking Demonstration

Purpose:
    Demonstrate keeping policy section headings and conditions grouped together
    instead of splitting blindly by token count.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from ai.chunking.models import ChunkConfig
from ai.chunking.strategies.base import build_canonical_unit_spans
from ai.chunking.strategies.structure_aware import chunk_structure_aware
from ai.chunking.tokenizer import get_tokenizer_manager

sample_units = [
    {
        "unit_index": 0,
        "unit_type": "page",
        "page_number": 1,
        "section_title": "Page 1",
        "cleaned_text": (
            "1. Gift Cap\nBusiness gifts cannot exceed $75 USD per vendor per year.\n\n"
            "2. Prohibited Items\nCash and gift cards of ANY amount are strictly prohibited."
        ),
    }
]

full_text, spans = build_canonical_unit_spans(sample_units)
tok = get_tokenizer_manager(PROJECT_ROOT / "storage" / "tokenizer_cache")
cfg = ChunkConfig(strategy="structure_aware", chunk_size_tokens=100, chunk_overlap_tokens=15, min_chunk_tokens=20)
chunks = chunk_structure_aware(full_text, spans, cfg, tok, policy_id="POL-GOV-001", policy_title="Code of Conduct")

for c in chunks:
    print(f"Chunk {c.chunk_index} | Heading={c.section_heading!r} | Pages={c.source_page_numbers}")
    print("  Contextual:", c.contextual_heading)
    print("  Text:      ", repr(c.chunk_text))

