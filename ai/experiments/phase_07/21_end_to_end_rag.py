"""Experiment 21: Complete End-to-End Multi-Policy Synthesis Trace."""

from _shared import PROJECT_ROOT, print_concept_guide
from ai.llm.generation import ActiveGenerationRegistry
from ai.llm.ollama_provider import OllamaProvider
from ai.rag.config import RAGConfig
from ai.rag.pipeline import execute_rag_query
from ai.rag.retriever import build_rag_retrieval_dependencies


def main() -> None:
    print_concept_guide(
        "21",
        "End-to-End Multi-Document RAG Execution Trace",
        meaning="Running the full 12-step RAG chain across multiple Nexora documents with stage timing & trace inspection.",
        why_needed="Onboarding/probation questions combine POL-HR-003 (WFH), POL-HR-004 (Onboarding) & POL-HR-005 (L&D).",
        how_it_works="Retrieves Top-5 cross-policy chunks, budgets Qwen tokens, synthesizes cited answer & logs trace.",
        manual_impl="execute_rag_query(...) inspecting latency_breakdown_ms and context_budget.",
        common_mistakes="Restricting retrieval to single-document Top-1 when answers span multiple policies.",
        limitations="3B models prioritize most salient chunks; complex 4-part checklists occasionally omit minor clauses.",
        execution_mode="REAL_MODEL_EXECUTION (Multi-Document RAG)",
    )
    sem, store = build_rag_retrieval_dependencies(
        PROJECT_ROOT / "storage/database/enterprise_ai.db",
        PROJECT_ROOT / "storage/vector_db/chroma",
        PROJECT_ROOT / "storage/model_cache",
    )
    res = execute_rag_query(
        question="What benefits unlock when a new hire completes the 90-day probation period?",
        config=RAGConfig().validate(),
        semantic_pipeline=sem,
        provider=OllamaProvider(),
        registry=ActiveGenerationRegistry(1),
        sqlite_store=store,
        tokenizer_cache_dir=PROJECT_ROOT / "storage/tokenizer_cache",
    )
    print("Status          :", res.status.value, "| Verified:", res.verified)
    print("Citations       :", [(c.evidence_id, c.policy_id, c.source_page_numbers) for c in res.citations])
    print("Context Budget  :", res.context_budget.to_dict())
    print("Latencies (ms)  :", {k: round(v, 2) for k, v in res.latency_breakdown_ms.items()})
    print("Answer          :", res.answer)
    assert res.status.value == "answered" and len(res.citations) >= 1


if __name__ == "__main__":
    main()

