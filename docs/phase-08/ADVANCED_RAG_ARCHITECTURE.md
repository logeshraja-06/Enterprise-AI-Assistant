# Phase 8 Advanced RAG Architecture

## End-to-End Flow

```text
Employee Question
  -> Query Validation & Conversational Processing (`ai/rag/conversation_context.py`)
  -> Conservative Query Decomposition (`ai/rag/query_decomposition.py`, <= 3 subqueries)
  -> Bounded Multi-Hop Orchestration (`ai/rag/multi_hop.py`, <= 2 sequential rounds when decomposed)
     -> Dense Vector Search (ChromaDB cosine, all-MiniLM-L6-v2, Top-10)
     -> Sparse Lexical Search (Okapi BM25 k1=1.5/b=0.75, Top-10)
     -> Reciprocal Rank Fusion (k=60 -> Top-15 fused candidates)
     -> Cross-Encoder Reranking (`cross-encoder/ms-marco-MiniLM-L6-v2` CUDA, rev 233902d2)
     -> Optional MMR Diversity (off by default after dev evaluation)
  -> Authoritative SQLite Evidence Verification & Selection (`ai/rag/evidence_selector.py`)
  -> Extractive Context Compression (`ai/rag/context_compression.py`)
  -> Bounded Prompt Context Packing (4096-token Ollama budget)
  -> Local Generation (`qwen2.5:3b` Q4_K_M @ `127.0.0.1:11434`)
  -> Deterministic Citation, Numeric, Policy ID & Polarity Validation (`ai/rag/answer_validator.py`)
  -> Persisted Conversation + Trace (`storage/database/enterprise_ai.db`)
```

## Key Design Principles

1. **Additive Modularity**: Phase 5 (`SemanticSearchPipeline`), Phase 6 (`OllamaProvider`), and Phase 7 (`execute_rag_query`) remain intact and independently selectable.
2. **Corpus Authority**: SQLite remains the sole source of truth for active documents and chunk hashes; ChromaDB vectors and the disk-cached BM25 index (`storage/vector_db/sparse/bm25_index.json`) are derived rebuildable indices keyed by `corpus_fingerprint`.
3. **Zero Agents / Zero Paid APIs**: Multi-hop retrieval uses deterministic 2-round cross-reference bounds rather than unconstrained LangGraph/ReAct loops.
4. **Empirically Frozen Defaults**: `hybrid_reranked` + CUDA reranking + selective decomposition/multi-hop + extractive compression (`enable_mmr=False`) was frozen on the `10`-question development split before inspecting unseen holdout performance.

## Code Locations

- `ai/retrieval/sparse/` (`tokenizer.py`, `bm25.py`, `storage.py`, `index.py`)
- `ai/retrieval/hybrid/` (`fusion.py`, `pipeline.py`)
- `ai/retrieval/reranking/` (`config.py`, `model_registry.py`, `cross_encoder.py`)
- `ai/retrieval/optimization/` (`cache.py`, `diversity.py`, `coverage.py`, `hnsw_tuning.py`, `diagnostics.py`)
- `ai/rag/` (`query_decomposition.py`, `multi_hop.py`, `context_compression.py`, `advanced_pipeline.py`, `advanced_streaming.py`, `ablation.py`)

