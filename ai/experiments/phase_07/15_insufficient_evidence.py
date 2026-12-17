"""Experiment 15: Insufficient Evidence & Safe Abstention on Unsupported Topics."""

from _shared import PROJECT_ROOT, print_concept_guide
from ai.llm.generation import ActiveGenerationRegistry
from ai.llm.ollama_provider import OllamaProvider
from ai.rag.config import RAGConfig
from ai.rag.pipeline import execute_rag_query
from ai.rag.retriever import build_rag_retrieval_dependencies


def main() -> None:
    print_concept_guide(
        "15",
        "Insufficient Evidence & Safe Abstention",
        meaning="Explicitly declining to fabricate policy claims when Nexora documents lack requested topics.",
        why_needed="Out-of-scope queries (pet bereavement, ESOP equity, gym reimbursement) still match related chunks by cosine similarity.",
        how_it_works="System prompt + evidence selector + post-generation validation route abstentions cleanly to insufficient_evidence.",
        manual_impl="If topic is unmentioned in supplied [E#], emit STANDARD_INSUFFICIENT_MESSAGE cleanly.",
        common_mistakes="Treating top-1 cosine hit > 0.50 as automatic permission to fabricate or guess.",
        limitations="False-premise questions contradicted by existing rules (e.g. BYOD stipend vs IT laptop rule) lie on a fine boundary.",
        execution_mode="REAL_MODEL_EXECUTION (Full Phase 7 RAG)",
    )
    sem, store = build_rag_retrieval_dependencies(
        PROJECT_ROOT / "storage/database/enterprise_ai.db",
        PROJECT_ROOT / "storage/vector_db/chroma",
        PROJECT_ROOT / "storage/model_cache",
    )
    res = execute_rag_query(
        question="Does Nexora provide an annual $1,000 employee stock option (ESOP) cliff grant?",
        config=RAGConfig().validate(),
        semantic_pipeline=sem,
        provider=OllamaProvider(),
        registry=ActiveGenerationRegistry(1),
        sqlite_store=store,
        tokenizer_cache_dir=PROJECT_ROOT / "storage/tokenizer_cache",
    )
    print("Status:", res.status.value, "| Answer:", res.answer)
    assert res.status.value == "insufficient_evidence"


if __name__ == "__main__":
    main()

