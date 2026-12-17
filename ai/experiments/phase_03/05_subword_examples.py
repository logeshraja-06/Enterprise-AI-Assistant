"""
Experiment 05: Subword Tokenization Examples (WordPiece ## Prefixes)

Purpose:
    Inspect how WordPiece splits uncommon words, policy IDs, emails, currency,
    and Unicode strings into multiple subword tokens.
Parameter effects:
    Lowercase normalization inside uncased MiniLM turns 'POL-HR-001' into 'pol', '-', 'hr', '-', '001'.
Common mistakes:
    Assuming 1 word = 1 token; complex codes/URLs often take 4-10 tokens!
"""

from pathlib import Path
from transformers import AutoTokenizer

cache_dir = Path(__file__).resolve().parents[3] / "storage" / "tokenizer_cache"
tokenizer = AutoTokenizer.from_pretrained(
    "sentence-transformers/all-MiniLM-L6-v2", use_fast=True, cache_dir=str(cache_dir)
)

examples = [
    "policy",
    "reimbursement",
    "antidisestablishmentarianism",
    "POL-SEC-001",
    "security@nexora-tech.example",
    "$50.00",
    "100%",
    "Café résumé",
]

for item in examples:
    toks = tokenizer.tokenize(item)
    print(f"{item:30s} -> {len(toks):2d} tokens: {toks}")

