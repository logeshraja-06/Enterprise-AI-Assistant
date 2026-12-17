"""Experiment 05: Retrieving Authoritative Policy Chunks from ChromaDB + SQLite."""

from _shared import PROJECT_ROOT, print_concept_guide
from ai.rag.retriever import build_rag_retrieval_dependencies, retrieve_policy_evidence


def main() -> None:
    print_concept_guide(
        "05",
        "Retrieve Policy Chunks & Authoritative SQLite Verification",
        meaning="Fetching top-k cosine neighbors from ChromaDB and resolving canonical text/pages from SQLite.",
        why_needed="ChromaDB is a derived index; SQLite guarantees deleted or stale document chunks are never cited.",
        how_it_works="Query ChromaDB -> extract candidate embedding IDs -> verify active/non-stale status in SQLite.",
        manual_impl="hits = collection.query(query_embeddings=[vec], n_results=5) -> lookup SQLite rows.",
        common_mistakes="Serving text cached only inside Chroma metadata after a document was deleted or reprocessed.",
        limitations="Vector retrieval relies on dense semantic similarity and can miss exact rare acronyms without Phase 8 hybrid search.",
        execution_mode="REAL_MODEL_EXECUTION (ChromaDB + SQLite)",
    )
    sem, _ = build_rag_retrieval_dependencies(
        PROJECT_ROOT / "storage/database/enterprise_ai.db",
        PROJECT_ROOT / "storage/vector_db/chroma",
        PROJECT_ROOT / "storage/model_cache",
    )
    res = retrieve_policy_evidence("Within how many hours must a lost laptop be reported?", sem, top_k=3)
    for item in res["evidence_items"]:
        print(f"[{item.evidence_id}] {item.policy_id} p.{item.source_page_numbers} sim={item.cosine_similarity:.4f} sqlite_ok={item.validated_against_sqlite}")
    assert len(res["evidence_items"]) == 3 and all(e.validated_against_sqlite for e in res["evidence_items"])


if __name__ == "__main__":
    main()

