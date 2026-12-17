"""Experiment 18: Conversational RAG Follow-Up Query Reformulation."""

from _shared import PROJECT_ROOT, print_concept_guide
from ai.llm.generation import ActiveGenerationRegistry
from ai.llm.ollama_provider import OllamaProvider
from ai.rag.config import RAGConfig
from ai.rag.pipeline import execute_rag_query
from ai.rag.retriever import build_rag_retrieval_dependencies


def main() -> None:
    print_concept_guide(
        "18",
        "Conversational Follow-Up RAG",
        meaning="Expanding context-dependent follow-up questions using prior user topics without treating assistant text as truth.",
        why_needed="'How many days can I carry forward?' fails vector search in isolation without knowing the prior turn was PTO.",
        how_it_works="conversation_context appends prior user topic keywords & Policy IDs only when follow-up pronouns appear.",
        manual_impl="process_conversational_query(q, history) -> retrieve(retrieval_query) -> answer using fresh SQLite chunks.",
        common_mistakes="Answering Turn 2 from Turn 1's assistant summary instead of retrieving fresh authoritative chunks.",
        limitations="Complex multi-topic switches may need explicit clarification rather than keyword appending.",
        execution_mode="REAL_MODEL_EXECUTION (Multi-Turn Conversational RAG)",
    )
    history = [
        {"role": "user", "content": "What is Nexora's Paid Time Off (PTO) leave policy in POL-HR-001?"},
        {"role": "assistant", "content": "Full-time employees receive 20 business days of PTO [E1]."},
    ]
    sem, store = build_rag_retrieval_dependencies(
        PROJECT_ROOT / "storage/database/enterprise_ai.db",
        PROJECT_ROOT / "storage/vector_db/chroma",
        PROJECT_ROOT / "storage/model_cache",
    )
    res = execute_rag_query(
        question="How many unused days can I carry forward to next year?",
        history_messages=history,
        config=RAGConfig().validate(),
        semantic_pipeline=sem,
        provider=OllamaProvider(),
        registry=ActiveGenerationRegistry(1),
        sqlite_store=store,
        tokenizer_cache_dir=PROJECT_ROOT / "storage/tokenizer_cache",
    )
    print("Was Rewritten   :", res.query_analysis.was_rewritten)
    print("Retrieval Query :", res.query_analysis.retrieval_query)
    print("Observed Output :", res.answer)
    assert res.query_analysis.was_rewritten and ("5" in res.answer or "March 31" in res.answer)


if __name__ == "__main__":
    main()

