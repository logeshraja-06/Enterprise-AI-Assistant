from _shared import print_concept_guide
from ai.retrieval.hybrid.fusion import reciprocal_rank_fusion

print_concept_guide(
    "09",
    "RRF Constant k Sensitivity (k=10 vs k=30 vs k=60)",
    "Smaller k sharply amplifies #1 hits; larger k smooths differences between rank #1 and rank #3.",
    "Shows how tuning k changes sensitivity to top-rank consensus vs tail diversity.",
    "Measure #1 vs #3 gap across k=10, 30, 60, 120.",
)
l1 = [{"chunk_id": "A"}, {"chunk_id": "B"}, {"chunk_id": "C"}]
l2 = [{"chunk_id": "B"}, {"chunk_id": "C"}, {"chunk_id": "A"}]
for k in (10, 30, 60, 120):
    fused, _ = reciprocal_rank_fusion(l1, l2, k=k, fused_limit=3)
    gap = fused[0]["rrf_score"] - fused[-1]["rrf_score"]
    print(f"k={k:3d}: top={fused[0]['chunk_id']} ({fused[0]['rrf_score']:.5f}) | spread={gap:.5f}")
