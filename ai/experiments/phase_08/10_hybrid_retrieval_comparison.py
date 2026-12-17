from _shared import build_live_advanced_pipeline, print_concept_guide

print_concept_guide(
    "10",
    "Dense vs. Sparse vs. Hybrid RRF vs. Hybrid+Rerank Comparison",
    "Executes all 4 active retrieval strategies on the live Nexora corpus.",
    "Visualizes rank shifts and latency overhead between retrievers.",
    "Run pipeline.search across 4 modes on gift card under $75 policy question.",
)
pipe = build_live_advanced_pipeline()
q = "Are employees allowed to accept gift cards from a vendor if under $75?"
for m in ("dense_only", "sparse_only", "hybrid_rrf", "hybrid_reranked"):
    out = pipe.search(q, mode=m, top_k=3, use_cache=False)
    tops = [(r["policy_id"], r["section_heading"][:28]) for r in out["results"]]
    print(f"  {m:16s} ({out['latency_breakdown_ms']['end_to_end_ms']:6.2f} ms): {tops}")

