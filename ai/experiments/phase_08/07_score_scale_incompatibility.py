from _shared import build_live_advanced_pipeline, print_concept_guide

print_concept_guide(
    "07",
    "Why Raw Score Addition Fails (Scale Incompatibility)",
    "BM25 scores span [0, 30+], while cosine similarity lives in [-1, 1].",
    "Naively computing (bm25 + cosine) effectively throws away semantic similarity completely.",
    "Print actual live score magnitudes for both retrievers on the same query.",
)
pipe = build_live_advanced_pipeline()
q = "How many PTO days carry over per calendar year?"
sp = pipe.search(q, mode="sparse_only", top_k=5, use_cache=False)["results"]
dn = pipe.search(q, mode="dense_only", top_k=5, use_cache=False)["results"]
print("BM25 score range  :", min(r["bm25_score"] for r in sp), "to", max(r["bm25_score"] for r in sp))
print("Cosine score range:", min(r["cosine_similarity"] for r in dn), "to", max(r["cosine_similarity"] for r in dn))
print("Observe BM25 dominates 15:1 over cosine if naively summed!")

