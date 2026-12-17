# Sparse Lexical Retrieval & Okapi BM25 Guide

## Why Sparse Search Matters Alongside Embeddings

Dense embeddings compress a paragraph into a single 384-dimensional vector. While excellent for paraphrases ("work from home" <-> "telecommute"), bi-encoders frequently dilute rare exact policy codes (`POL-SEC-001`), system names (`SpendFlow`, `TimePortal`), or exact day/dollar counts (`14 characters`, `$75`, `90-day`). Okapi BM25 excels at exact lexical term rarity.

## Implementation (`ai/retrieval/sparse/`)

1. **Policy-Aware Lexical Tokenizer (`tokenizer.py`)**:
   - Normalizes Unicode via `NFKC` and lowercases safely while keeping negation words (`not`, `never`, `cannot`).
   - Preserves hyphenated policy identifiers (`pol-sec-001`), sub-tokens (`pol`, `sec`, `001`), numbers (`14`, `90`), currency (`$75`), percentages (`4%`, `100%`), and hyphenated windows (`90-day`).
2. **Manual Okapi BM25 Scorer (`bm25.py`)**:
   - Smoothed Robertson IDF: $\text{IDF}(t) = \ln\left(1 + \frac{N - \text{df}(t) + 0.5}{\text{df}(t) + 0.5}\right)$
   - Term saturation & document length normalization (`k1 = 1.5`, `b = 0.75`):
     $$\text{BM25}(D, Q) = \sum_{t \in Q} \text{IDF}(t) \cdot \frac{\text{tf}(t, D) \cdot (k_1 + 1)}{\text{tf}(t, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$
   - Plus transparent exact Policy ID (`+1.5`) and 3-word phrase (`+0.35`) bonuses.
   - Verified parity against manual math in `04_bm25_vs_production_parity.py` (`Diff = 2.63e-07` vs unboosted manual formula).
3. **Persistent Lifecycle Index (`storage.py`, `index.py`)**:
   - Built solely from active, non-stale SQLite `document_chunks` joined with `documents` (`54` chunks on Nexora corpus).
   - Persists atomically to `storage/vector_db/sparse/bm25_index.json` alongside SHA-256 `corpus_fingerprint`.

## Measured Performance on Nexora Corpus

- **Primary Retrieval (24 Answerable)**: `Hit@1 = 23/24 (95.83%)`, `Hit@5 = 23/24 (95.83%)`, `MRR = 0.9583`, `nDCG@5 = 0.9583`, `Multi-Doc = 1/1`, median latency **`5.92 ms`**!
- **Primary End-to-End (36 Questions)**: **`23/24` mandatory answerable (`95.8%`)**, `19/24` legacy verbatim, `6/6` abstention, `6/6` clarification, `41/41` valid citations, `36/36` numeric, `4/4` negation, median `1067.26 ms`.

