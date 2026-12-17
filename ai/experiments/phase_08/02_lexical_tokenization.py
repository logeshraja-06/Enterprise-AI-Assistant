from _shared import print_concept_guide
from ai.retrieval.sparse.tokenizer import tokenize_lexical

print_concept_guide(
    "02",
    "Policy-Aware Lexical Tokenization",
    "Tokenizes Unicode text while keeping hyphenated IDs, currency, numbers, percentages, and negation intact.",
    "Naive punctuation splitting destroys POL-HR-001, $75, 401(k), and 90-day.",
    "Inspect tokens emitted by tokenize_lexical across realistic Nexora phrases.",
)
samples = [
    "POL-SEC-001 does not require arbitrary 90-day rotation; min length is 14 chars.",
    "Gift cards under $75 USD are strictly prohibited via SpendFlow (POL-FIN-001).",
    "Nexora matches 100% of employee 401(k) contributions up to 4%.",
]
for s in samples:
    print("Text  :", s)
    print("Tokens:", tokenize_lexical(s))

