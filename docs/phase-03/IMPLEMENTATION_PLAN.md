# Phase 3 Implementation Plan — Text Chunking & Tokenization

## 1. Objective
Implement real model-aligned tokenization (`sentence-transformers/all-MiniLM-L6-v2` WordPiece `AutoTokenizer` without PyTorch or model weights), three deterministic chunking strategies (**Fixed-size**, **Recursive**, **Structure-aware**), chunk quality & source-coverage validation, SQLite chunk lifecycle storage, educational playgrounds, 12 standalone learning experiments, and full automated testing—while strictly deferring embeddings, vector databases, semantic retrieval, and LLMs to Phases 4+.

## 2. Core Components
1. **Tokenizer Manager (`ai/chunking/tokenizer.py`):** Offline-capable singleton wrapper around `BertTokenizerFast` (`vocab_size=30,522`, effective embedding `max_seq_length=256`, advertised BERT limit `512`), offset mapping, token counting, decoding, and educational padding/truncation demos.
2. **Three Chunking Strategies (`ai/chunking/strategies/`):**
   - `fixed_size.py`: Token-window slicing with word-boundary snapping and overlap.
   - `recursive.py`: Hierarchical splitting (`\n\n` -> `\n` -> sentences -> words -> token slices) with greedy span packing and overlap.
   - `structure_aware.py` *(Default)*: Preserves policy title, numbered/Markdown headings, bullet conditions, and tables together while keeping contextual headings separate from `chunk_text` and falling back recursively if a section exceeds budget.
3. **Quality Validation & SQLite Lifecycle (`ai/chunking/quality.py`, `storage.py`, `pipeline.py`):**
   - Checks token limits (`<= 256`), source-span coverage, duplicate chunks, and preservation of policy IDs, numbers, currency, dates, percentages, and negations.
   - Safe migration adding `chunk_runs` & `document_chunks`, foreign-key cascade deletion, and automatic stale invalidation on Phase 2 document reprocessing.
4. **APIs, UI & Experiments:** FastAPI `/api/nlp/tokenize`, `/api/nlp/tokenizer/info`, `/api/chunks/*`, `/api/documents/{id}/chunks*`; Document Inspector Chunks tab, Tokenization & Chunking Playgrounds, Strategy Comparison view; 12 standalone Python experiments in `ai/experiments/phase_03/`.

