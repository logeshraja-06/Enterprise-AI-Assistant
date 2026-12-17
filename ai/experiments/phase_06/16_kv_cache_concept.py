"""
Experiment 16: KV Cache Conceptual Compute vs. Memory Trade-off

Concept:
Without a KV cache, decoding T tokens recomputes K/V projections over O(T^2) tokens.
With KV cache enabled, each step computes only the new token O(T) while trading VRAM for speed.
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.llm.token_accounting import calculate_theoretical_kv_cache_mb


def main() -> None:
    print("=== Experiment 16: KV Cache Conceptual Trade-off ===")
    t = 128
    ops_no_cache = sum(range(1, t + 1))
    ops_with_cache = t
    print(f"Attention key/value projections over {t} tokens: no_cache={ops_no_cache}, with_kv_cache={ops_with_cache}")
    for ctx in (1024, 2048, 4096, 8192):
        mb = calculate_theoretical_kv_cache_mb(ctx)
        print(f"Qwen2.5-3B (36 layers, 2 GQA KV heads, FP16) ctx={ctx:4d} -> {mb:6.2f} MiB KV cache")


if __name__ == "__main__":
    main()

