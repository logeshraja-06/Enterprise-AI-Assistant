from _shared import build_live_advanced_pipeline, print_concept_guide
from ai.rag.multi_hop import execute_bounded_multi_hop
from ai.rag.query_decomposition import decompose_query

print_concept_guide(
    "19",
    "Deterministic Bounded Multi-Hop Retrieval (Max 2 Rounds, No Agents)",
    "Executes each subquery deterministically, optionally follows explicit `(see POL-...)` cross-refs in Round 2, and guarantees per-subquery representation.",
    "Solves compound multi-policy questions cleanly with deterministic time/hop caps and zero agent loops.",
    "Run execute_bounded_multi_hop on decomposed EVAL-024 subqueries.",
)
pipe = build_live_advanced_pipeline()
q = "A new hire starts on March 10 and asks if they can take 4 PTO days and work from home 2 days a week immediately. What do Nexora policies say?"
subs = decompose_query(q)["subqueries"]
mh = execute_bounded_multi_hop(subs, pipe, mode="hybrid_reranked", final_top_k=5)
print("Hop rounds:", mh["hop_rounds"])
print("Final policies:", [(c["policy_id"], c["matched_subqueries"]) for c in mh["candidates"]])

