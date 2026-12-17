from _shared import build_live_advanced_pipeline, print_concept_guide
from ai.retrieval.optimization.diversity import select_with_mmr

print_concept_guide(
    "16",
    "Evidence Redundancy & Maximal Marginal Relevance (MMR)",
    "MMR penalizes candidates lexically/semantically similar to already-selected chunks.",
    "Helpful against duplicate boilerplate, yet risky if two chunks from the same policy hold distinct exceptions (why MMR stays optional in Nexora!).",
    "Compare lambda=1.0 (pure relevance) vs lambda=0.5 (strong diversity) on EVAL-024 candidates.",
)
pipe = build_live_advanced_pipeline()
cands = pipe.search("new hire PTO and WFH probation eligibility", mode="hybrid_rrf", top_k=10, use_cache=False)["results"]
pure_rel, _ = select_with_mmr(cands, top_k=4, lambda_mult=1.0)
diverse, diag = select_with_mmr(cands, top_k=4, lambda_mult=0.5)
print("Pure Relevance policies:", [r["policy_id"] for r in pure_rel])
print("MMR lam=0.5   policies:", [r["policy_id"] for r in diverse])
print("MMR unique policies  :", diag.get("unique_policies_covered"), "| rejected:", diag.get("rejected_count"))

