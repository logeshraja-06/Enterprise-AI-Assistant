import math
from _shared import print_concept_guide
from ai.retrieval.sparse.bm25 import BM25Config, BM25Scorer
from ai.retrieval.sparse.tokenizer import tokenize_lexical

print_concept_guide(
    "04",
    "Manual BM25 vs. Production BM25Scorer Parity",
    "Verifies our BM25Scorer matches textbook Lucene Okapi BM25 to floating-point precision.",
    "Ensures zero hidden heuristics or scaling drift inside ai.retrieval.sparse.bm25.",
    "Compare manual formula output against BM25Scorer.fit() / search() base_bm25_score.",
)
records = [
    {"chunk_id": "c1", "chunk_text": "pto days annual allowance 20"},
    {"chunk_id": "c2", "chunk_text": "pto carryover limit 5 days"},
]
scorer = BM25Scorer(BM25Config(k1=1.5, b=0.75, exact_phrase_boost=0.0, policy_id_boost=0.0)).fit(records)
hits = scorer.search("pto carryover", top_k=2)

t1, t2 = tokenize_lexical(records[0]["chunk_text"]), tokenize_lexical(records[1]["chunk_text"])
N, avgdl, k1, b = 2, (len(t1) + len(t2)) / 2.0, 1.5, 0.75
manual = 0.0
for qt, df in [("pto", 2), ("carryover", 1)]:
    idf = math.log(1.0 + (N - df + 0.5) / (df + 0.5))
    tf = t2.count(qt)
    manual += idf * ((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (len(t2) / avgdl))))
prod_c2 = next(h["bm25_score"] for h in hits if h["record"]["chunk_id"] == "c2")
diff = abs(manual - prod_c2)
print(f"Manual={manual:.6f}, Production={prod_c2:.6f}, Diff={diff:.2e}")
assert diff < 1e-5
