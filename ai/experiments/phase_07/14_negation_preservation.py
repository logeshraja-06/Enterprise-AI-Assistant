"""Experiment 14: Negation Preservation — Protecting 'prohibited', 'not', and 'never' end-to-end."""

from _shared import PROJECT_ROOT, print_concept_guide
from ai.llm.generation import ActiveGenerationRegistry
from ai.llm.ollama_provider import OllamaProvider
from ai.rag.config import RAGConfig
from ai.rag.pipeline import execute_rag_query
from ai.rag.retriever import build_rag_retrieval_dependencies


def main() -> None:
    print_concept_guide(
        "14",
        "Negation Preservation (End-to-End)",
        meaning="Ensuring negations ('not', 'never', 'prohibited') survive query cleanup, retrieval, and generation.",
        why_needed="Dropping one negation word flips a forbidden vendor gift card or forced password rotation rule to its opposite.",
        how_it_works="Conservative NFC normalization preserves all negations; grounded prompt instructs literal exception adherence.",
        manual_impl="Verify both POL-SEC-001 (no 90-day rotation) and POL-GOV-001 (gift cards prohibited).",
        common_mistakes="Standard stopword lists often include 'not' and 'no' and strip them blindly.",
        limitations="3B models can paraphrase 'prohibited' as 'not allowed', which requires flexible negation checks.",
        execution_mode="REAL_MODEL_EXECUTION (Full Phase 7 RAG)",
    )
    sem, store = build_rag_retrieval_dependencies(
        PROJECT_ROOT / "storage/database/enterprise_ai.db",
        PROJECT_ROOT / "storage/vector_db/chroma",
        PROJECT_ROOT / "storage/model_cache",
    )
    res = execute_rag_query(
        question="Does Nexora enforce mandatory 90-day password rotation?",
        config=RAGConfig().validate(),
        semantic_pipeline=sem,
        provider=OllamaProvider(),
        registry=ActiveGenerationRegistry(1),
        sqlite_store=store,
        tokenizer_cache_dir=PROJECT_ROOT / "storage/tokenizer_cache",
    )
    print("Status:", res.status.value, "| Answer:", res.answer)
    assert "not" in res.answer.lower() or "does not" in res.answer.lower() or "no" in res.answer.lower()


if __name__ == "__main__":
    main()

