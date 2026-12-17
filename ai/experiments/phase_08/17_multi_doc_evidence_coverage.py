from _shared import build_live_advanced_pipeline, print_concept_guide
from ai.retrieval.optimization.coverage import compute_required_evidence_coverage

print_concept_guide(
    "17",
    "Multi-Document Evidence Coverage Accounting",
    "Top-1 accuracy fails when a question requires clauses from TWO separate policies (POL-HR-001 + POL-HR-003/004).",
    "Explicit coverage metrics measure whether ALL required policies appear inside Top-K.",
    "Inspect multi-policy coverage for EVAL-024 under single-shot dense vs bounded multi-hop.",
)
pipe = build_live_advanced_pipeline()
q = "A new hire starts on March 10 and asks if they can take 4 PTO days and work from home 2 days a week immediately."
res = pipe.search(q, mode="hybrid_reranked", top_k=5, use_cache=False)["results"]
cov = compute_required_evidence_coverage(
    [r["chunk_id"] for r in res], [], [r["policy_id"] for r in res], ["POL-HR-001", "POL-HR-003"]
)
print("Single-query retrieved policies:", [r["policy_id"] for r in res])
print("Coverage:", cov)

