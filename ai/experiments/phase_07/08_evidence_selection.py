"""Experiment 08: Multi-Signal Evidence Selection vs Fixed Cosine Thresholds."""

from _shared import PROJECT_ROOT, print_concept_guide
from ai.rag.evidence_selector import select_and_assess_evidence
from ai.rag.query_processor import analyze_standalone_query
from ai.rag.retriever import build_rag_retrieval_dependencies, retrieve_policy_evidence


def main() -> None:
    print_concept_guide(
        "08",
        "Evidence Selection & Answerability Heuristics",
        meaning="Combining semantic similarity, SQLite verification, lexical focus coverage & conditional ambiguity checks.",
        why_needed="Phase 5 showed unanswerable 'pet bereavement' gets ~0.58 cosine similarity, beating some real queries.",
        how_it_works="Computes keyword/stem overlap and flags when core query nouns (pet/dog) are absent across all evidence.",
        manual_impl="Combine cosine >= floor AND lexical overlap / domain-noun presence rather than single cutoff.",
        common_mistakes="Using cosine >= 0.50 as a naive 'guaranteed answerable' gate.",
        limitations="Lexical heuristics alone can miss valid paraphrases if vocabulary diverges.",
        execution_mode="REAL_MODEL_EXECUTION (ChromaDB + SQLite retrieval)",
    )
    sem, _ = build_rag_retrieval_dependencies(
        PROJECT_ROOT / "storage/database/enterprise_ai.db",
        PROJECT_ROOT / "storage/vector_db/chroma",
        PROJECT_ROOT / "storage/model_cache",
    )
    for q in (
        "How many PTO days do full-time Nexora employees receive?",
        "Does Nexora offer paid pet bereavement leave if a dog passes away?",
    ):
        qa = analyze_standalone_query(q)
        raw = retrieve_policy_evidence(q, sem, top_k=5)
        rep = select_and_assess_evidence(qa, raw["evidence_items"])
        print(f"Query: {q}\n  max_sim={rep.max_similarity:.3f} | assessment={rep.answerability_assessment} | missing={rep.missing_focus_terms}")


if __name__ == "__main__":
    main()

