"""Experiment 20: Streaming RAG Stages, Provisional Deltas & Post-Stream Validation."""

import json
from _shared import PROJECT_ROOT, print_concept_guide
from ai.llm.generation import ActiveGenerationRegistry
from ai.llm.ollama_provider import OllamaProvider
from ai.rag.config import RAGConfig
from ai.rag.retriever import build_rag_retrieval_dependencies
from ai.rag.streaming import stream_rag_events


def main() -> None:
    print_concept_guide(
        "20",
        "Streaming RAG & Provisional Verification",
        meaning="Streaming pipeline stage events & provisional token deltas while withholding verified badge until final audit.",
        why_needed="Keeps UI latency responsive (~100ms TTFT) without endorsing unverified streamed tokens.",
        how_it_works="Yields SSE stage -> evidence -> delta(provisional=True) -> stage(validating) -> completed(verified=True).",
        manual_impl="Collect delta chunks in generator -> run validate_generated_answer at EOF -> emit completed payload.",
        common_mistakes="Showing 'Verified Policy Answer' while the first unvalidated token is still streaming.",
        limitations="If validation fails at EOF, the client replaces the provisional stream with the safe final result.",
        execution_mode="REAL_MODEL_EXECUTION (SSE Generator over Ollama)",
    )
    sem, store = build_rag_retrieval_dependencies(
        PROJECT_ROOT / "storage/database/enterprise_ai.db",
        PROJECT_ROOT / "storage/vector_db/chroma",
        PROJECT_ROOT / "storage/model_cache",
    )
    events = list(
        stream_rag_events(
            question="What disk encryption tools are mandatory on Nexora company laptops?",
            config=RAGConfig().validate(),
            semantic_pipeline=sem,
            provider=OllamaProvider(),
            registry=ActiveGenerationRegistry(1),
            sqlite_store=store,
            tokenizer_cache_dir=PROJECT_ROOT / "storage/tokenizer_cache",
        )
    )
    stages = []
    delta_count = 0
    final_status = None
    for raw in events:
        if raw.startswith("event: stage"):
            data = json.loads(raw.split("data:", 1)[1])
            stages.append(data["stage"])
        elif raw.startswith("event: delta"):
            delta_count += 1
        elif raw.startswith("event: completed"):
            data = json.loads(raw.split("data:", 1)[1])
            final_status = (data["status"], data["verified"])
    print("Observed Stages :", stages)
    print("Stream Deltas   :", delta_count, "| Terminal State:", final_status)
    assert "validating" in stages and delta_count >= 1 and final_status[0] == "answered"


if __name__ == "__main__":
    main()

