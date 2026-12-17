"""Experiment 06: Top-K Comparison — Context completeness vs noise/latency tradeoffs."""

from _shared import PROJECT_ROOT, print_concept_guide
from ai.rag.retriever import build_rag_retrieval_dependencies, retrieve_policy_evidence


def main() -> None:
    print_concept_guide(
        "06",
        "Top-K Comparison (K=1 vs K=3 vs K=5)",
        meaning="Measuring how increasing Top-K alters evidence coverage and noisy distractor count.",
        why_needed="Multi-policy questions (e.g. probation + WFH + PTO) fail at K=1 while huge K wastes 4096-token budget.",
        how_it_works="Runs identical queries with top_k=1, 3, and 5 and compares unique policies & rank similarity tail.",
        manual_impl="Compare policy sets retrieved across K in [1, 3, 5].",
        common_mistakes="Assuming Top-K=1 is sufficient for synthesis questions or setting K=20 unconditionally.",
        limitations="For our 54-chunk corpus, K=5 achieves 100% Recall@5 while leaving comfortable prompt headroom.",
        execution_mode="REAL_MODEL_EXECUTION (ChromaDB + SQLite)",
    )
    sem, _ = build_rag_retrieval_dependencies(
        PROJECT_ROOT / "storage/database/enterprise_ai.db",
        PROJECT_ROOT / "storage/vector_db/chroma",
        PROJECT_ROOT / "storage/model_cache",
    )
    q = "What benefits unlock when a new hire completes the 90-day probation period?"
    for k in (1, 3, 5):
        out = retrieve_policy_evidence(q, sem, top_k=k)
        pols = [f"{e.policy_id}:{e.cosine_similarity:.3f}" for e in out["evidence_items"]]
        print(f"K={k} ->", pols)


if __name__ == "__main__":
    main()

