from _shared import print_concept_guide
from ai.retrieval.sparse.bm25 import BM25Config, BM25Scorer

print_concept_guide(
    "05",
    "BM25 k1 & b Parameter Sensitivity",
    "k1 controls TF saturation speed; b controls document length penalization.",
    "Understanding sensitivity helps explain why short concise clauses vs multi-bullet sections swap ranks.",
    "Compare b=0.0 (no length norm) vs b=0.75 vs b=1.0 on synthetic policy texts.",
)
records = [
    {"chunk_id": "short_exact", "chunk_text": "Gift cards are strictly prohibited under Nexora policy."},
    {"chunk_id": "long_padded", "chunk_text": " ".join(["general expense guidance travel reimbursement"] * 12) + " gift cards are strictly prohibited."},
]
for b_val in (0.0, 0.75, 1.0):
    sc = BM25Scorer(BM25Config(k1=1.5, b=b_val)).fit(records)
    res = sc.search("gift cards prohibited", top_k=2)
    print(f"b={b_val}: " + ", ".join(f"{r['record']['chunk_id']}={r['bm25_score']:.3f}" for r in res))
