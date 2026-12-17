from _shared import print_concept_guide
from ai.rag.query_decomposition import decompose_query

print_concept_guide(
    "18",
    "Conservative Entity-Preserving Query Decomposition",
    "Splits only genuine compound/multi-policy questions into <=3 clauses while preserving dates, numbers & negation.",
    "Prevents simple single-hop questions from suffering multi-hop latency or dilution.",
    "Test both simple and compound queries through decompose_query.",
)
for q in (
    "What is the minimum password length?",
    "A new hire starts on March 10 and asks if they can take 4 PTO days and work from home 2 days a week immediately. What do Nexora policies say?",
):
    d = decompose_query(q, max_subqueries=3)
    print(f"\nOrig: {q}\n  Decomposed={d['was_decomposed']} | Subs={d['subqueries']}")

