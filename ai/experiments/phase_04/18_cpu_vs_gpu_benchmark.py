"""
Experiment 18: CPU vs. GPU Benchmarking (with Warmup & CUDA Sync)

Concept:
GPU kernel launches are asynchronous on the host CPU. Measuring latency honestly requires:
1. Warm-up runs so CUDA initialization/kernels aren't mixed into steady-state timing.
2. `torch.cuda.synchronize()` before stopping the timer.

Why Needed:
Reveals when CPU wins (single-text / tiny batch due to PCIe transfer + kernel launch overhead)
vs. when RTX 4050 CUDA excels (larger batches / full 54-chunk corpus).

Common Mistakes:
- Timing CUDA without `torch.cuda.synchronize()` (reports artificially tiny microsecond times!).
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.embeddings.diagnostics import run_cpu_vs_gpu_benchmark
from ai.embeddings.model_loader import MiniLMEmbeddingModelManager


def main() -> None:
    print("=== Experiment 18: CPU vs. GPU Benchmarking ===")
    mgr = MiniLMEmbeddingModelManager(device_preference="auto")
    sample_corpus = [
        f"Policy clause {i}: Nexora employees must follow approved security and leave procedures."
        for i in range(16)
    ]
    report = run_cpu_vs_gpu_benchmark(
        mgr,
        sample_corpus,
        batch_sizes=[1, 8, 16],
        repetitions=3,
        include_fp16_cuda=False,
    )
    print(
        f"Hardware: CUDA={report['hardware']['cuda_available']} "
        f"GPU={report['hardware'].get('gpu_name')}"
    )
    agree = report.get("cpu_vs_cuda_fp32_agreement") or {}
    print(f"CPU vs GPU mean cosine agreement: {agree.get('mean_cosine_agreement')}")
    for dev, stats in report["devices"].items():
        print(f"Device={dev}, single_text median={stats['single_text_median_ms']} ms")
        for b in stats["batch_benchmarks"]:
            print(f"  bs={b['batch_size']}: median={b['median_latency_ms']} ms, {b['embeddings_per_second']} emb/s")


if __name__ == "__main__":
    main()

