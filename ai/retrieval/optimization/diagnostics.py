"""CPU vs. CUDA Cross-Encoder reranking & GPU coexistence diagnostics on RTX 4050."""

import time
from typing import Any, Dict, List

from ai.llm.diagnostics import probe_system_memory
from ai.retrieval.reranking.cross_encoder import CrossEncoderReranker
from ai.retrieval.reranking.model_registry import CrossEncoderModelManager


def benchmark_reranker_cpu_vs_cuda(
    reranker_manager: CrossEncoderModelManager,
    query: str,
    candidates: List[Dict[str, Any]],
    repetitions: int = 3,
) -> Dict[str, Any]:
    """Measure real CPU vs. CUDA reranker latency & VRAM delta cleanly."""
    reranker = CrossEncoderReranker(model_manager=reranker_manager)
    results: Dict[str, Any] = {}

    for dev in ("cpu", "cuda"):
        try:
            # Cold / first load on device
            t0 = time.perf_counter()
            ranked_cold, diag_cold = reranker.rerank(query=query, candidates=candidates, top_k=5, device_override=dev)
            cold_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            mem_snap = probe_system_memory()

            warm_lats: List[float] = []
            for _ in range(max(1, repetitions)):
                tw = time.perf_counter()
                _, diag_w = reranker.rerank(query=query, candidates=candidates, top_k=5, device_override=dev)
                warm_lats.append(round((time.perf_counter() - tw) * 1000.0, 2))

            warm_sorted = sorted(warm_lats)
            results[dev] = {
                "available": not diag_cold.get("fallback_used", False),
                "cold_including_load_ms": cold_ms,
                "warm_median_ms": warm_sorted[len(warm_sorted) // 2],
                "warm_runs_ms": warm_lats,
                "vram_used_mib": (mem_snap.get("gpu") or {}).get("vram_used_mib"),
                "vram_free_mib": (mem_snap.get("gpu") or {}).get("vram_free_mib"),
                "process_rss_mib": mem_snap.get("process_rss_mib"),
                "top_candidate": ranked_cold[0]["chunk_id"] if ranked_cold else None,
                "top_score": ranked_cold[0].get("reranker_score") if ranked_cold else None,
            }
        except Exception as exc:
            results[dev] = {"available": False, "error": str(exc)}

    # Restore configured default device after benchmark
    try:
        reranker_manager.ensure_loaded(device_override=reranker_manager.device_preference)
    except Exception:
        pass

    return results

