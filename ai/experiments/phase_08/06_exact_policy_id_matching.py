from _shared import build_live_advanced_pipeline, print_concept_guide

print_concept_guide(
    "06",
    "Exact Policy Identifier & Code Matching",
    "Sparse BM25 gives huge IDF weight to exact identifiers like POL-SEC-001 or SpendFlow.",
    "Dense semantic vectors often smooth alphanumeric codes, whereas BM25 isolates them cleanly.",
    "Query POL-FIN-001 SpendFlow and compare sparse vs dense hits.",
)
pipe = build_live_advanced_pipeline()
for q in ("POL-FIN-001 SpendFlow", "POL-HR-003 90-day probation"):
    sp = pipe.search(q, mode="sparse_only", top_k=2, use_cache=False)["results"]
    dn = pipe.search(q, mode="dense_only", top_k=2, use_cache=False)["results"]
    print(f"Query: {q}")
    print("  BM25 :", [(r["policy_id"], round(r["bm25_score"], 2)) for r in sp])
    print("  Dense:", [(r["policy_id"], round(r["cosine_similarity"], 3)) for r in dn])

