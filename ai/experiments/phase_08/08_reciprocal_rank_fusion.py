from _shared import print_concept_guide
from ai.retrieval.hybrid.fusion import reciprocal_rank_fusion

print_concept_guide(
    "08",
    "Reciprocal Rank Fusion (RRF) Mechanics",
    "RRF combines heterogeneous lists purely from 1-based ordinal rank: sum(w / (k + rank)).",
    "Scale-invariant fusion boosts candidates endorsed by BOTH dense semantics and BM25 lexical search.",
    "Verify RRF output mathematically against manual 1/(60+rank) values.",
)
dense = [{"chunk_id": "C1", "rank": 1}, {"chunk_id": "C2", "rank": 2}, {"chunk_id": "C3", "rank": 3}]
sparse = [{"chunk_id": "C2", "rank": 1}, {"chunk_id": "C4", "rank": 2}, {"chunk_id": "C1", "rank": 5}]
fused, diag = reciprocal_rank_fusion(dense, sparse, k=60, fused_limit=4)
for item in fused:
    print(f"  {item['chunk_id']}: rrf_score={item['rrf_score']:.6f} | dense_r={item.get('dense_rank')} sparse_r={item.get('sparse_rank')}")
assert fused[0]["chunk_id"] in ("C1", "C2")
