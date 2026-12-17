"""Real local LLM runtime diagnostics, MiniLM coexistence & latency/VRAM benchmarking."""

import subprocess
import statistics
import time
from typing import Any, Dict, List, Optional

import psutil

from ai.llm.config import GenerationParameters, LLMConfig
from ai.llm.generation import ActiveGenerationRegistry
from ai.llm.provider import BaseLLMProvider


def probe_system_memory() -> Dict[str, Any]:
    """Read actual host RAM RSS + NVIDIA GPU telemetry via nvidia-smi."""
    proc = psutil.Process()
    vm = psutil.virtual_memory()
    gpu_info: Dict[str, Any] = {"gpu_available": False}
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if out.returncode == 0 and out.stdout.strip():
            parts = [p.strip() for p in out.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 5:
                gpu_info = {
                    "gpu_available": True,
                    "gpu_name": parts[0],
                    "driver_version": parts[1],
                    "vram_total_mib": int(parts[2]),
                    "vram_used_mib": int(parts[3]),
                    "vram_free_mib": int(parts[4]),
                }
    except Exception:
        pass

    return {
        "process_rss_mib": round(proc.memory_info().rss / (1024**2), 2),
        "system_ram_used_gb": round((vm.total - vm.available) / (1024**3), 2),
        "system_ram_total_gb": round(vm.total / (1024**3), 2),
        "gpu": gpu_info,
    }


def collect_llm_diagnostics(
    provider: BaseLLMProvider,
    registry: ActiveGenerationRegistry,
    config: LLMConfig,
    recent_runs: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    health = provider.health_check()
    running = provider.list_running_models() if health["available"] else []
    return {
        "runtime_health": health,
        "running_models": running,
        "concurrency_status": registry.status(),
        "system_memory": probe_system_memory(),
        "default_model": config.default_model,
        "recent_runs": recent_runs or [],
    }


def _median_or_none(vals: List[float]) -> Optional[float]:
    return round(float(statistics.median(vals)), 3) if vals else None


def run_llm_benchmarks(
    provider: BaseLLMProvider,
    model_id: str,
    test_minilm_coexistence: bool = True,
    minilm_cache_dir: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Execute real Ollama cold/warm load, streaming TTFT, output-length scaling (64/128/256),
    context 2048 vs 4096 checks, unload release, and optional MiniLM CUDA coexistence verification.
    """
    # 1. Start from cleanly unloaded state for real cold load telemetry
    try:
        provider.unload_model(model_id)
        time.sleep(0.6)
    except Exception:
        pass

    mem_before = probe_system_memory()
    cold_load = provider.load_model(model_id, keep_alive="5m", num_ctx=4096)
    mem_after_load = probe_system_memory()

    # 2. Warm streaming single-turn measurement (captures real TTFT + tok/s across 3 reps)
    ttfts: List[float] = []
    gen_tps: List[float] = []
    prompt_tps: List[float] = []
    total_ms_list: List[float] = []

    warm_msgs = [
        {"role": "system", "content": "Answer concisely in 2 sentences."},
        {"role": "user", "content": "Explain why 4-bit quantization reduces GPU VRAM usage for local LLMs."},
    ]
    warm_params = GenerationParameters(temperature=0.2, max_tokens=128, context_length=4096).validate()

    for _ in range(3):
        t0 = time.perf_counter()
        first_tok: Optional[float] = None
        last_chunk: Dict[str, Any] = {}
        for ch in provider.stream_chat(model_id, warm_msgs, warm_params):
            txt = (ch.get("message") or {}).get("content", "")
            if txt and first_tok is None:
                first_tok = round((time.perf_counter() - t0) * 1000, 3)
            if ch.get("done"):
                last_chunk = ch
        if first_tok is not None:
            ttfts.append(first_tok)
        if last_chunk.get("eval_count") and last_chunk.get("eval_duration"):
            gen_tps.append(round(last_chunk["eval_count"] / (last_chunk["eval_duration"] / 1e9), 2))
        if last_chunk.get("prompt_eval_count") and last_chunk.get("prompt_eval_duration"):
            prompt_tps.append(round(last_chunk["prompt_eval_count"] / (last_chunk["prompt_eval_duration"] / 1e9), 2))
        if last_chunk.get("total_duration"):
            total_ms_list.append(round(last_chunk["total_duration"] / 1e6, 2))

    # 3. Output-length scaling (64, 128, 256 max_tokens)
    length_scaling = []
    for max_tok in (64, 128, 256):
        p = GenerationParameters(temperature=0.2, max_tokens=max_tok, context_length=4096).validate()
        res = provider.chat(
            model_id,
            [{"role": "user", "content": "List key considerations when deploying a local Transformer model on a 6GB laptop GPU."}],
            p,
        )
        length_scaling.append(
            {
                "max_tokens": max_tok,
                "eval_count": res.get("eval_count"),
                "prompt_eval_count": res.get("prompt_eval_count"),
                "total_duration_ms": res.get("total_duration_ms"),
                "generation_tokens_per_sec": res.get("generation_tokens_per_sec"),
            }
        )

    # 4. Context window config check (2048 vs 4096)
    ctx_comparison = []
    long_filler = "Enterprise policy governance verifies clear documentation standards. " * 25
    for ctx_sz in (2048, 4096):
        p = GenerationParameters(temperature=0.2, max_tokens=64, context_length=ctx_sz).validate()
        res = provider.chat(
            model_id,
            [{"role": "user", "content": f"{long_filler}\nSummarize the rule above in one sentence."}],
            p,
        )
        running_now = {r["name"]: r for r in provider.list_running_models()}.get(model_id)
        ctx_comparison.append(
            {
                "context_length": ctx_sz,
                "prompt_eval_count": res.get("prompt_eval_count"),
                "eval_count": res.get("eval_count"),
                "prompt_tokens_per_sec": res.get("prompt_tokens_per_sec"),
                "generation_tokens_per_sec": res.get("generation_tokens_per_sec"),
                "runtime_vram_bytes": running_now["size_vram_bytes"] if running_now else None,
            }
        )

    # 5. Coexistence check: MiniLM embedding inference while Ollama model stays warm in VRAM
    coexistence_res: Dict[str, Any] = {"tested": False}
    if test_minilm_coexistence:
        try:
            from ai.embeddings.model_loader import MiniLMEmbeddingModelManager
            from ai.embeddings.encoder import encode_texts

            emb_mgr = MiniLMEmbeddingModelManager(cache_dir=minilm_cache_dir, device_preference="auto")
            vecs, emb_meta = encode_texts(
                emb_mgr,
                ["Employees receive 20 business days of Paid Time Off per calendar year."],
                batch_size=1,
                normalize_embeddings=True,
            )
            post_coex_chat = provider.chat(
                model_id,
                [{"role": "user", "content": "Say OK if you can respond while MiniLM is loaded."}],
                GenerationParameters(temperature=0.0, max_tokens=16, context_length=2048).validate(),
            )
            coexistence_res = {
                "tested": True,
                "minilm_device_used": emb_meta["device_used"],
                "minilm_vector_norm": round(float((vecs[0] ** 2).sum() ** 0.5), 6),
                "ollama_reply_ok": bool(post_coex_chat["content"].strip()),
                "system_memory_during_coexistence": probe_system_memory(),
            }
        except Exception as exc:
            coexistence_res = {"tested": True, "error": str(exc)}

    residency = provider.list_running_models()
    return {
        "model_id": model_id,
        "repetitions_warm": 3,
        "memory_before_load": mem_before,
        "cold_load": cold_load,
        "memory_after_load": mem_after_load,
        "running_residency": residency,
        "warm_streaming_summary": {
            "ttft_median_ms": _median_or_none(ttfts),
            "generation_tok_per_sec_median": _median_or_none(gen_tps),
            "prompt_tok_per_sec_median": _median_or_none(prompt_tps),
            "total_duration_median_ms": _median_or_none(total_ms_list),
            "samples_ttft_ms": ttfts,
            "samples_gen_tps": gen_tps,
        },
        "output_length_scaling": length_scaling,
        "context_comparison": ctx_comparison,
        "minilm_coexistence": coexistence_res,
    }

