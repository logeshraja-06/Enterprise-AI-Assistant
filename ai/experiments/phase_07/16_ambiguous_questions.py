"""Experiment 16: Ambiguous & Underspecified Questions Requiring Clarification."""

from _shared import PROJECT_ROOT, print_concept_guide
from ai.llm.generation import ActiveGenerationRegistry
from ai.llm.ollama_provider import OllamaProvider
from ai.rag.config import RAGConfig
from ai.rag.pipeline import execute_rag_query
from ai.rag.retriever import build_rag_retrieval_dependencies


def main() -> None:
    print_concept_guide(
        "16",
        "Ambiguous Questions & Clarification Handling",
        meaning="Recognizing when a user question omits key conditions (e.g., domestic vs international travel).",
        why_needed="Picking only one branch ($50 or $75) misleads the employee depending on their trip.",
        how_it_works="Conditional cues trigger clarification_required status + concise summary of options + follow-up question.",
        manual_impl="Detect underspecified conditional patterns -> return branches grounded in [E1] + clarifying question.",
        common_mistakes="Answering arbitrarily with only the first bullet point found in the PDF.",
        limitations="Pattern-based branch detection complements but does not replace true semantic pragmatics.",
        execution_mode="REAL_MODEL_EXECUTION (Full Phase 7 RAG)",
    )
    sem, store = build_rag_retrieval_dependencies(
        PROJECT_ROOT / "storage/database/enterprise_ai.db",
        PROJECT_ROOT / "storage/vector_db/chroma",
        PROJECT_ROOT / "storage/model_cache",
    )
    res = execute_rag_query(
        question="What is the daily meal allowance when traveling for Nexora?",
        config=RAGConfig().validate(),
        semantic_pipeline=sem,
        provider=OllamaProvider(),
        registry=ActiveGenerationRegistry(1),
        sqlite_store=store,
        tokenizer_cache_dir=PROJECT_ROOT / "storage/tokenizer_cache",
    )
    print("Status:", res.status.value, "| Answer:", res.answer)
    assert res.status.value == "clarification_required"


if __name__ == "__main__":
    main()

