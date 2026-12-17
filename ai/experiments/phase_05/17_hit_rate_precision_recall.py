"""
Experiment 17: Manual Hit Rate@K, Precision@K, and Recall@K Calculation

Concept:
- Hit Rate@K: 1 if at least one relevant chunk appears in top-K, else 0.
- Precision@K: (# relevant in top-K) / K.
- Recall@K: (# relevant in top-K) / total relevant chunks for the query.
"""


def metrics_for_query(retrieved: list[str], relevant: set[str], k: int) -> dict[str, float]:
    top_k = retrieved[:k]
    hits = sum(1 for cid in top_k if cid in relevant)
    return {
        "hit_rate": 1.0 if hits > 0 else 0.0,
        "precision": round(hits / k, 4),
        "recall": round(hits / len(relevant), 4) if relevant else 0.0,
    }


def main() -> None:
    print("=== Experiment 17: Hit Rate@K, Precision@K, Recall@K ===")
    relevant = {"chunk_A", "chunk_B"}
    retrieved = ["chunk_X", "chunk_A", "chunk_Y", "chunk_B", "chunk_Z"]
    for k in (1, 3, 5):
        print(f"K={k}:", metrics_for_query(retrieved, relevant, k))


if __name__ == "__main__":
    main()

