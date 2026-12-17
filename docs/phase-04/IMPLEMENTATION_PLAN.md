# Phase 4 Implementation Plan — Embeddings, Transformers & Neural Network Inference

## 1. Objective & Scope
Phase 4 adds real PyTorch neural network inference and dense vector embeddings using `sentence-transformers/all-MiniLM-L6-v2` to the Nexora Technologies Enterprise AI Policy Assistant.

### Strictly Included in Phase 4
- Compatible PyTorch CUDA 12.6 + Sentence Transformers installation inside `backend/.venv`.
- Singleton model lifecycle manager with thread-safe lazy loading, `model.eval()`, `torch.inference_mode()`, offline cache-first resolution, `trust_remote_code=False`, and `safetensors` weights.
- Reproducible embedding input construction (`heading_plus_text` default and `text_only` experimental ablation) enforcing the effective **256-token** limit without silent truncation.
- Embedding generation for all **54** active Phase 3 structure-aware chunks (`(54, 384)` float32, L2-normalized).
- SQLite metadata/BLOB registry (`embedding_models`, `embedding_runs`, `chunk_embeddings`) paired with atomic NumPy `.npy` matrices and JSON manifests.
- Full lifecycle integration: stale invalidation on document reprocessing or chunk regeneration, idempotent reuse on unchanged content, and cascade cleanup on document deletion.
- Educational Transformer forward-pass inspector, pairwise vector similarity math playground, 2D PCA corpus projection, CPU vs. RTX 4050 CUDA benchmark suite, 20 standalone learning scripts, and comprehensive automated tests.

### Strictly Excluded (Deferred to Phases 5+)
- ChromaDB, FAISS, or any persistent ANN vector index (`storage/vector_db/` remains unpopulated).
- Corpus-wide top-k semantic search, hybrid BM25 search, or cross-encoder reranking.
- LLM integration, RAG answer generation, model training, fine-tuning, LoRA, AI agents, or OCR.

## 2. Package Architecture Added
```text
ai/embeddings/
├── __init__.py
├── config.py        # EmbeddingConfig, pinned revision, input format & limits
├── models.py        # EmbeddingQualityReport, ChunkEmbeddingRecord, PairwiseSimilarityResult
├── model_loader.py  # MiniLMEmbeddingModelManager, resolve_device (auto/cpu/cuda)
├── pooling.py       # Attention-mask-aware mean_pool_pytorch & mean_pool_numpy
├── normalization.py # L2 normalization & norm helpers
├── similarity.py    # Cosine similarity, dot product, L2 distance, pairwise breakdown
├── quality.py       # Matrix & vector numerical validation
├── encoder.py       # Inference encoder, Transformer inspector, AutoModel comparison
├── storage.py       # SQLite schema migration + atomic .npy & manifest writer
├── pipeline.py      # Corpus idempotent embedding pipeline & NumPy SVD 2D PCA
└── diagnostics.py   # CPU vs. CUDA benchmarking & memory profiling
```

## 3. Verification Milestones
1. Verify PyTorch CUDA execution on NVIDIA GeForce RTX 4050 Laptop GPU (`6140 MiB` VRAM).
2. Download pinned `all-MiniLM-L6-v2` revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` into `storage/model_cache/`.
3. Verify manual `AutoModel` + mask-aware mean pooling + L2 normalization matches `SentenceTransformer.encode()`.
4. Generate and persist embeddings for all 54 active Nexora policy chunks (`82,944` raw bytes).
5. Run 5-repetition CPU vs. CUDA FP32 (+ experimental CUDA FP16) benchmark.
6. Execute all 20 standalone Phase 4 experiments, full backend pytest suite, frontend Vite build, and live UI/API checks.

