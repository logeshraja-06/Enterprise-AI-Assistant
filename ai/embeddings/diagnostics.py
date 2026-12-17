"""CPU vs. CUDA inference benchmarking and memory diagnostics (Phase 4)."""

import os
import statistics
import time
from typing import Any, Dict, List

import numpy as np
import psutil

from ai.embeddings.encoder import encode_texts
from ai.embeddings.model_loader import MiniLMEmbeddingModelManager, resolve_device
from ai.embeddings.similarity import cosine_similarity


def _percentile_95(values: List[float]) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return round(values[0], 3)
    sorted_vals = sorted(values)
    idx = min(len(sorted_vals) - 1, int(round(0.95 * (len(sorted_vals) - 1))))
    return round(sorted_vals[idx], 3)


def run_cpu_vs_gpu_benchmark(
    manager: MiniLMEmbeddingModelManager,
    corpus_texts: List[str],
    batch_sizes: List[int] = (1, 8, 16, 32),
    repetitions: int = 5,
    include_fp16_cuda: bool = True,
) -> Dict[str, Any]:
    """
    Benchmark CPU vs. CUDA (RTX 4050) across single-text, batch sizes 1/8/16/32,
    and full corpus inference with warm-up runs and proper CUDA synchronization.
    """
    import torch

    proc = psutil.Process(os.getpid())
    cuda_info = resolve_device("auto")
    devices_to_test = ["cpu", "cuda"] if cuda_info["cuda_available"] else ["cpu"]

    single_text = corpus_texts[0] if corpus_texts else "Employees receive 20 PTO days per year."
    results_by_device: Dict[str, Any] = {}
    outputs_for_agreement: Dict[str, np.ndarray] = {}

    for dev in devices_to_test:
        load_start = time.perf_counter()
        manager.get_model(requested_device=dev)
        switch_or_load_ms = round((time.perf_counter() - load_start) * 1000, 3)

        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()

        # Warm-up runs (not counted)
        for _ in range(2):
            encode_texts(manager, [single_text], batch_size=1, device_preference=dev)

        # Single-text latency over `repetitions`
        single_latencies: List[float] = []
        for _ in range(repetitions):
            _, meta = encode_texts(
                manager, [single_text], batch_size=1, device_preference=dev
            )
            single_latencies.append(meta["latency_ms"])

        # Batch-size sweep on full corpus
        batch_results: List[Dict[str, Any]] = []
        for bs in batch_sizes:
            run_latencies: List[float] = []
            last_vecs = None
            for _ in range(repetitions):
                vecs, meta = encode_texts(
                    manager, corpus_texts, batch_size=bs, device_preference=dev
                )
                run_latencies.append(meta["latency_ms"])
                last_vecs = vecs
            med_ms = round(float(statistics.median(run_latencies)), 3)
            p95_ms = _percentile_95(run_latencies)
            eps = round(len(corpus_texts) / max(med_ms / 1000.0, 1e-6), 2)
            batch_results.append(
                {
                    "batch_size": bs,
                    "corpus_count": len(corpus_texts),
                    "median_latency_ms": med_ms,
                    "p95_latency_ms": p95_ms,
                    "embeddings_per_second": eps,
                }
            )
            if bs == 16 and last_vecs is not None:
                outputs_for_agreement[f"{dev}_fp32"] = last_vecs

        fp16_benchmark = None
        if dev == "cuda" and include_fp16_cuda:
            fp16_lats: List[float] = []
            fp16_vecs = None
            # Warm-up FP16
            encode_texts(
                manager, [single_text], batch_size=1, device_preference="cuda", precision="float16"
            )
            for _ in range(repetitions):
                vecs16, meta16 = encode_texts(
                    manager,
                    corpus_texts,
                    batch_size=16,
                    device_preference="cuda",
                    precision="float16",
                )
                fp16_lats.append(meta16["latency_ms"])
                fp16_vecs = vecs16
            fp16_med = round(float(statistics.median(fp16_lats)), 3)
            fp16_cos = (
                round(
                    float(
                        np.mean(
                            [
                                cosine_similarity(outputs_for_agreement["cuda_fp32"][i], fp16_vecs[i])
                                for i in range(len(corpus_texts))
                            ]
                        )
                    ),
                    7,
                )
                if "cuda_fp32" in outputs_for_agreement and fp16_vecs is not None
                else None
            )
            fp16_benchmark = {
                "batch_size": 16,
                "median_latency_ms": fp16_med,
                "p95_latency_ms": _percentile_95(fp16_lats),
                "embeddings_per_second": round(
                    len(corpus_texts) / max(fp16_med / 1000.0, 1e-6), 2
                ),
                "mean_cosine_agreement_vs_fp32": fp16_cos,
            }

        gpu_mem = None
        if dev == "cuda":
            gpu_mem = {
                "allocated_mib": round(torch.cuda.memory_allocated() / (1024 * 1024), 2),
                "reserved_mib": round(torch.cuda.memory_reserved() / (1024 * 1024), 2),
                "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2),
                "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / (1024 * 1024), 2),
            }

        results_by_device[dev] = {
            "device": dev,
            "model_switch_or_load_ms": switch_or_load_ms,
            "cpu_process_rss_mib": round(proc.memory_info().rss / (1024 * 1024), 2),
            "gpu_memory": gpu_mem,
            "single_text_median_ms": round(float(statistics.median(single_latencies)), 3),
            "single_text_p95_ms": _percentile_95(single_latencies),
            "batch_benchmarks": batch_results,
            "fp16_cuda_benchmark": fp16_benchmark,
        }

    # CPU vs CUDA FP32 numerical agreement
    cpu_gpu_agreement = None
    if "cpu_fp32" in outputs_for_agreement and "cuda_fp32" in outputs_for_agreement:
        a = outputs_for_agreement["cpu_fp32"]
        b = outputs_for_agreement["cuda_fp32"]
        abs_diff = np.abs(a - b)
        cos_list = [cosine_similarity(a[i], b[i]) for i in range(len(corpus_texts))]
        cpu_gpu_agreement = {
            "corpus_count": len(corpus_texts),
            "max_abs_difference": float(np.max(abs_diff)),
            "mean_abs_difference": float(np.mean(abs_diff)),
            "min_cosine_agreement": round(min(cos_list), 8),
            "mean_cosine_agreement": round(float(np.mean(cos_list)), 8),
        }

    return {
        "methodology": {
            "repetitions": repetitions,
            "warmup_runs": 2,
            "precision_baseline": "float32",
            "corpus_size": len(corpus_texts),
            "cuda_synchronized": cuda_info["cuda_available"],
        },
        "hardware": cuda_info,
        "devices": results_by_device,
        "cpu_vs_cuda_fp32_agreement": cpu_gpu_agreement,
    }

