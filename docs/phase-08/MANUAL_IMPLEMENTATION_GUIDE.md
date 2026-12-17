# Manual Implementation Guide — Rebuilding Phase 8 Step by Step

1. **Build Lexical Tokenizer & Manual BM25**:
   - Tokenize with `NFKC`, preserve `POL-[A-Z]+-\d+`, `$75`, `90-day`, and negations.
   - Index only active non-stale SQLite chunks (`WHERE is_active = 1 AND is_stale = 0`) and hash the sorted `(chunk_id, chunk_content_hash)` pairs into `corpus_fingerprint`.
2. **Implement Scale-Invariant RRF**:
   - Fetch Dense Top-10 and Sparse Top-10 independently, assign `1`-based ordinal ranks, and compute `1/(60+d_rank) + 1/(60+s_rank)` keyed strictly by `chunk_id`.
3. **Integrate Pinned Cross-Encoder Reranker**:
   - Cache `cross-encoder/ms-marco-MiniLM-L6-v2` at pinned SHA `233902d25c440f23af6f7d6e94d2946bac0bee0a` with `trust_remote_code=False`, wrap inference under `torch.inference_mode()` + bounded semaphore, log any `> 512` token truncations, and benchmark CPU vs CUDA (`12.3x` faster on CUDA).
4. **Add Conservative Decomposition, Multi-Hop & Extractive Compression**:
   - Only split queries matching genuine multi-clause cues (`max_subqueries=3`), execute subqueries sequentially (avoiding Rust fast-tokenizer `Already borrowed` thread errors), run at most 1 cross-reference follow-up hop (`max_rounds=2`), and prune only generic boilerplate via `compress_evidence_extractive`.
5. **Freeze on Development Before Holdout**:
   - Run A–G on the `10`-item development split first (`G_full_advanced_multihop`: `10/10`), freeze config, then run the unseen `12`-item holdout (`9/9` answerables vs `8/9` baseline) once cleanly.

