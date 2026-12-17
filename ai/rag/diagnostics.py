"""GPU VRAM, RAM, Cold/Warm stage latency & context-size diagnostics for Phase 7 RAG."""

import math
from pathlib import Path
from typing import Any, Dict, List, Optional

from ai.llm.diagnostics import probe_system_memory
from ai.llm.generation import ActiveGenerationRegistry
from ai.llm.provider import BaseLLMProvider
from ai.rag.config import RAGConfig
from ai.rag.pipeline import execute_rag_query
from ai.retrieval.exact_search import AuthoritativeSQLiteStore
from ai.retrieval.semantic_search import SemanticSearchPipeline


def probe_gpu_vram_snapshot() -> Dict[str, Any]:
    """Reuse ai.llm.diagnostics.probe_system_memory for host RSS + NVIDIA GPU telemetry."""
    mem = probe_system_memory()
    gpu = mem.get("gpu", {})
    return {
        "available": bool(gpu.get("gpu_available", False)),
        "gpu_name": gpu.get("gpu_name"),
        "total_mib": gpu.get("vram_total_mib"),
        "used_mib": gpu.get("vram_used_mib"),
        "free_mib": gpu.get("vram_free_mib"),
        "process_rss_mib": mem.get("process_rss_mib"),
        "system_ram_used_gb": mem.get("system_ram_used_gb"),
        "system_ram_total_gb": mem.get("system_ram_total_gb"),
    }


def _median_p95(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"median": 0.0, "p95": 0.0}
    s = sorted(values)
    n = len(s)
    med = s[n // 2] if n % 2 == 1 else (s[n // 2 - 1] + s[n // 2]) / 2.0
    idx = (0.95) * (n - 1)
    lo, hi = math.floor(idx), math.ceil(idx)
    p95 = s[lo] if lo == hi else (s[lo] * (1 - (idx - lo)) + s[hi] * (idx - lo))
    return {"median": round(med, 2), "p95": round(p95, 2)}


def run_rag_latency_benchmark(
    config: RAGConfig,
    semantic_pipeline: SemanticSearchPipeline,
    provider: BaseLLMProvider,
    registry: ActiveGenerationRegistry,
    sqlite_store: AuthoritativeSQLiteStore,
    tokenizer_cache_dir: Optional[Path] = None,
    warm_iterations: int = 5,
    test_context_2048: bool = True,
) -> Dict[str, Any]:
    """
    Measure cold vs. warm RAG stage timings (query processing, MiniLM embedding, ChromaDB search,
    evidence selection, context assembly, Qwen TTFT/decode, validation, E2E) plus VRAM & RAM usage.
    """
    benchmark_queries = [
        "How many Paid Time Off (PTO) days do full-time Nexora employees receive per calendar year?",
        "What is the maximum daily domestic meal reimbursement limit?",
        "What is the minimum password length required by IT Security?",
        "How many days after starting are benefits effective if hired mid-month?",
        "How much notice is required for taking 3+ consecutive PTO days?",
    ]

    vram_before = probe_gpu_vram_snapshot()
    rss_before = vram_before.get("process_rss_mib")

    # 1. Cold-or-first pass
    cold_res = execute_rag_query(
        question=benchmark_queries[0],
        config=config,
        semantic_pipeline=semantic_pipeline,
        provider=provider,
        registry=registry,
        sqlite_store=sqlite_store,
        tokenizer_cache_dir=tokenizer_cache_dir,
    )

    # 2. Repeated warm runs
    warm_runs: List[Dict[str, float]] = []
    iters = max(1, min(warm_iterations, 10))
    for i in range(iters):
        q = benchmark_queries[i % len(benchmark_queries)]
        r = execute_rag_query(
            question=q,
            config=config,
            semantic_pipeline=semantic_pipeline,
            provider=provider,
            registry=registry,
            sqlite_store=sqlite_store,
            tokenizer_cache_dir=tokenizer_cache_dir,
        )
        warm_runs.append(r.latency_breakdown_ms)

    stage_keys = [
        "query_processing_ms",
        "retrieval_end_to_end_ms",
        "evidence_selection_ms",
        "context_assembly_ms",
        "prompt_prefill_ms",
        "generation_ms",
        "validation_ms",
        "end_to_end_ms",
    ]
    warm_summary = {
        k: _median_p95([float(run.get(k, 0.0)) for run in warm_runs if k in run])
        for k in stage_keys
    }

    context_comparison: Optional[Dict[str, Any]] = None
    if test_context_2048:
        cfg_2048 = RAGConfig(
            ollama_base_url=config.ollama_base_url,
            model_id=config.model_id,
            top_k=config.top_k,
            temperature=config.temperature,
            top_p=config.top_p,
            top_k_sampling=config.top_k_sampling,
            max_output_tokens=config.max_output_tokens,
            context_length=2048,
        ).validate()
        r_2048 = execute_rag_query(
            question=benchmark_queries[0],
            config=cfg_2048,
            semantic_pipeline=semantic_pipeline,
            provider=provider,
            registry=registry,
            sqlite_store=sqlite_store,
            tokenizer_cache_dir=tokenizer_cache_dir,
        )
        vram_2048 = probe_gpu_vram_snapshot()
        # Restore 4096 context run
        r_4096 = execute_rag_query(
            question=benchmark_queries[0],
            config=config,
            semantic_pipeline=semantic_pipeline,
            provider=provider,
            registry=registry,
            sqlite_store=sqlite_store,
            tokenizer_cache_dir=tokenizer_cache_dir,
        )
        vram_4096 = probe_gpu_vram_snapshot()
        context_comparison = {
            "num_ctx_2048": {
                "end_to_end_ms": round(r_2048.latency_breakdown_ms.get("end_to_end_ms", 0.0), 2),
                "generation_ms": round(r_2048.latency_breakdown_ms.get("generation_ms", 0.0), 2),
                "vram": vram_2048,
            },
            "num_ctx_4096": {
                "end_to_end_ms": round(r_4096.latency_breakdown_ms.get("end_to_end_ms", 0.0), 2),
                "generation_ms": round(r_4096.latency_breakdown_ms.get("generation_ms", 0.0), 2),
                "vram": vram_4096,
            },
        }

    vram_after = probe_gpu_vram_snapshot()
    rss_after = vram_after.get("process_rss_mib")

    return {
        "model_id": config.model_id,
        "context_length": config.context_length,
        "warm_sample_count": iters,
        "first_run_latencies_ms": {k: round(float(v), 2) for k, v in cold_res.latency_breakdown_ms.items()},
        "warm_stage_summary_ms": warm_summary,
        "raw_warm_runs_ms": warm_runs,
        "context_size_impact": context_comparison,
        "hardware_telemetry": {
            "vram_before": vram_before,
            "vram_after": vram_after,
            "backend_rss_mb_before": rss_before,
            "backend_rss_mb_after": rss_after,
        },
    }
