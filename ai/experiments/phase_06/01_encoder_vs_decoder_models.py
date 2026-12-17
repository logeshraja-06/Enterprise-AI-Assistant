"""
Experiment 01: Encoder-Only (MiniLM) vs. Decoder-Only (Qwen2.5) Transformers

Concept:
Encoder models (Phase 4 MiniLM) attend bidirectionally across all tokens to output one dense
semantic embedding vector; decoder models (Phase 6 Qwen2.5) use causal masking to predict tokens one by one.
"""


def main() -> None:
    print("=== Experiment 01: Encoder vs. Decoder Models ===")
    comparison = [
        ("all-MiniLM-L6-v2", "Encoder-Only", "Bidirectional (sees full sentence)", "384-d vector for search", "22.7M FP32"),
        ("qwen2.5:3b", "Decoder-Only", "Causal (attends left/past only)", "Autoregressive text tokens", "3.09B Q4_K_M"),
    ]
    for name, arch, attn, out, scale in comparison:
        print(f"{name:18s} | {arch:12s} | {attn:34s} | {out:26s} | {scale}")


if __name__ == "__main__":
    main()

