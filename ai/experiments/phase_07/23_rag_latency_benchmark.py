"""Experiment 23: End-to-End Stage Latency Benchmark & Hardware Residency Snapshot."""

from _shared import PROJECT_ROOT, print_concept_guide
from ai.llm.generation import ActiveGenerationRegistry
from ai.llm.ollama_provider import OllamaProvider
from ai.rag.config import RAGConfig
from ai.rag.diagnostics import run_rag_latency_benchmark
from ai.rag.retriever import build_rag_retrieval_dependencies


def main() -> None:
    print_concept_guide(
        "23",
        "RAG Stage Latency & GPU Coexistence Benchmark",
        meaning="Measuring millisecond breakdown across retrieval, selection, assembly, generation & validation.",
        why_needed="Confirms MiniLM (384-d CUDA) and Qwen2.5-3B (Q4_K_M GPU) coexist within 6GB RTX 4050 VRAM.",
        how_it_works="Runs warm iterations + nvidia-smi telemetry snapshot across end-to-end RAG execution.",
        manual_impl="run_rag_latency_benchmark(warm_iterations=2, test_context_2048=False).",
        common_mistakes="Optimizing 40ms vector search while overlooking 700ms LLM generation or cold model loads.",
        limitations="First call reflects MiniLM + Ollama warm-up if unloaded; steady-state interactive UX stays ~0.6-1.3s.",
        execution_mode="REAL_MODEL_EXECUTION (RTX 4050 Benchmark)",
    )
    sem, store = build_rag_retrieval_dependencies(
        PROJECT_ROOT / "storage/database/enterprise_ai.db",
        PROJECT_ROOT / "storage/vector_db/chroma",
        PROJECT_ROOT / "storage/model_cache",
    )
    out = run_rag_latency_benchmark(
        config=RAGConfig().validate(),
        semantic_pipeline=sem,
        provider=OllamaProvider(),
        registry=ActiveGenerationRegistry(1),
        sqlite_store=store,
        tokenizer_cache_dir=PROJECT_ROOT / "storage/tokenizer_cache",
        warm_iterations=2,
        test_context_2048=False,
    )
    print("Warm Summary:", out["warm_stage_summary_ms"])
    print("VRAM After  :", out["hardware_telemetry"]["vram_after"])
    assert out["warm_stage_summary_ms"]["end_to_end_ms"]["median"] > 0


if __name__ == "__main__":
    main()

