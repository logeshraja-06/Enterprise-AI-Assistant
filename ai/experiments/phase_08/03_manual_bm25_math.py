import math
from _shared import print_concept_guide

print_concept_guide(
    "03",
    "Manual Okapi BM25 Formula Walkthrough",
    "BM25 scores term rarity (IDF) times bounded term saturation normalized by document length.",
    "Prevents repeated words or long verbose policies from unfairly crowding out concise clauses.",
    "Compute IDF and per-term BM25 score by hand on a 3-document toy policy corpus.",
)
docs = [
    ["pto", "20", "days", "year"],
    ["pto", "carryover", "5", "days", "march", "31", "unused", "forfeited"],
    ["sick", "leave", "10", "days", "not", "carry", "over"],
]
N = len(docs)
avgdl = sum(len(d) for d in docs) / N
k1, b = 1.5, 0.75
query = ["pto", "carryover"]
for idx, d in enumerate(docs):
    score = 0.0
    dl = len(d)
    for qt in query:
        df = sum(1 for doc in docs if qt in doc)
        idf = math.log((N - df + 0.5) / (df + 0.5) + 1.0)
        tf = d.count(qt)
        if tf > 0:
            score += idf * ((tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / avgdl)))
    print(f"Doc {idx} ({d[:3]}... dl={dl}): BM25={score:.6f}")

