from _shared import build_live_advanced_pipeline, print_concept_guide

print_concept_guide(
    "01",
    "Sparse BM25 vs. Dense Semantic Retrieval",
    "Sparse retrieval matches exact lexical terms; dense vectors capture semantic paraphrases.",
    "Neither single paradigm dominates every enterprise query.",
    "Run the same exact-code query and paraphrased query through sparse_only and dense_only.",
)
pipe = build_live_advanced_pipeline()
for q in ("POL-SEC-001 password length", "How can an employee stay active at the airport on work trips?"):
    sp = pipe.search(q, mode="sparse_only", top_k=3, use_cache=False)["results"]
    dn = pipe.search(q, mode="dense_only", top_k=3, use_cache=False)["results"]
    print(f"\nQuery: {q}")
    print("  Sparse Top-1:", sp[0]["policy_id"], sp[0]["section_heading"], f"bm25={sp[0]['bm25_score']:.3f}")
    print("  Dense  Top-1:", dn[0]["policy_id"], dn[0]["section_heading"], f"cos={dn[0]['cosine_similarity']:.3f}")

