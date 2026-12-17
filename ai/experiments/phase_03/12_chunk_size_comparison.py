"""
Experiment 12: Chunk-Size Parameter Comparison on POL-HR-001

Purpose:
    Compare how changing chunk_size_tokens (80 vs 150 vs 200) changes chunk
    counts and average token length on the real Employee Leave Policy.
"""

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from ai.chunking.models import ChunkConfig
from ai.chunking.strategies.base import build_canonical_unit_spans
from ai.chunking.strategies.recursive import chunk_recursive
from ai.chunking.tokenizer import get_tokenizer_manager

cleaned_files = list((PROJECT_ROOT / "storage" / "processed" / "cleaned").glob("*.json"))
target_doc = None
for fp in cleaned_files:
    data = json.loads(fp.read_text(encoding="utf-8"))
    if data.get("metadata", {}).get("policy_id") == "POL-HR-001":
        target_doc = data
        break

if not target_doc:
    print("POL-HR-001 cleaned JSON not found; run Phase 2 ingestion first.")
else:
    full_text, spans = build_canonical_unit_spans(target_doc["units"])
    tok = get_tokenizer_manager(PROJECT_ROOT / "storage" / "tokenizer_cache")
    for size in (80, 150, 200):
        cfg = ChunkConfig(strategy="recursive", chunk_size_tokens=size, chunk_overlap_tokens=20, min_chunk_tokens=20)
        chunks = chunk_recursive(full_text, spans, cfg, tok)
        tok_counts = [tok.count_tokens(c.chunk_text) for c in chunks]
        print(
            f"chunk_size={size:3d} -> {len(chunks):2d} chunks | min={min(tok_counts)} "
            f"avg={round(sum(tok_counts)/len(tok_counts), 1)} max={max(tok_counts)}"
        )

