from _shared import build_live_advanced_pipeline, print_concept_guide

print_concept_guide(
    "12",
    "Live Cross-Encoder Pairwise Reranking",
    "Loads pinned cross-encoder/ms-marco-MiniLM-L6-v2 (rev 233902d2) and scores Stage-1 hybrid candidates.",
    "Inspects actual rank shifts (`pre_rerank_rank` vs `reranker_rank`) on Nexora chunks.",
    "Run stage-1 hybrid_rrf (K=10) then rerank to Top-5 cleanly.",
)
pipe = build_live_advanced_pipeline()
q = "What is the minimum password length and rotation rule?"
h1 = pipe.search(q, mode="hybrid_rrf", top_k=10, use_cache=False)["results"]
ranked, diag = pipe.reranker.rerank(q, h1, top_k=5)
print("Reranker diag:", {k: diag[k] for k in ("device", "latency_ms", "candidates_scored", "truncated_inputs_count")})
for idx, r in enumerate(ranked, 1):
    print(f"  #{idx}: was RRF #{r.get('pre_rerank_rank')} | {r['policy_id']} {r['section_heading']} | logit={r['reranker_score']:.4f}")
