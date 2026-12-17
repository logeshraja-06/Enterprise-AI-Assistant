# Pretrained Embedding Model Configuration Report (`all-MiniLM-L6-v2`)

All values below were measured directly from the downloaded and instantiated model inside `backend/.venv` using [`ai/embeddings/model_loader.py`](file:///e:/Enterprise%20Ai%20Project/enterprise-ai-assistant/ai/embeddings/model_loader.py).

## 1. Model Identity & Provenance
| Property | Verified Value |
| :--- | :--- |
| Model Identifier | `sentence-transformers/all-MiniLM-L6-v2` |
| Pinned & Resolved Revision | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| Tokenizer Revision Match | Exact match (`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, WordPiece Fast, vocab `30,522`) |
| Weights Format | `model.safetensors` (`use_safetensors=True`, `trust_remote_code=False`) |
| Weights Size on Disk | `90,868,376` bytes (`~86.66 MiB` / `90.87 MB`) |
| Clean Model Cache Size | `91,632,065` bytes (`~87.39 MiB` — filtered to exclude ONNX/OpenVINO/TF/bin bloat) |
| Offline Reload Verified | Yes (`local_files_only=True` succeeded after initial snapshot cache) |
| License (from model card) | `apache-2.0` |

## 2. Verified Architecture & Parameter Breakdown
| Architectural Component | Inspected Value |
| :--- | :--- |
| Model Type / Class | `bert` (`BertModel`) distilled into 6-layer MiniLM encoder |
| Module Pipeline | `0: Transformer`, `1: Pooling`, `2: Normalize` |
| Transformer Encoder Layers (`num_hidden_layers`) | `6` |
| Attention Heads per Layer (`num_attention_heads`) | `12` |
| Hidden Size (`hidden_size`) | `384` (so each head dimension `d_k = 384 / 12 = 32`) |
| Feed-Forward Intermediate Size (`intermediate_size`) | `1536` (`4x` hidden size, GELU activation) |
| Vocabulary Size (`vocab_size`) | `30,522` WordPiece tokens |
| Tokenizer Positional Capacity (`max_position_embeddings`) | `512` |
| **Effective SentenceTransformer Limit (`max_seq_length`)** | **`256` tokens** |
| Output Sentence Embedding Dimension | **`384`** (`float32`) |
| Pooling Mode | Attention-mask-aware `mean` pooling (`word_embedding_dimension: 384`) |
| L2 Normalization Layer | Enabled (`has_l2_normalize_module: true`) |
| Total Parameters | **`22,713,216`** (`~22.71M`) |
| Trainable Parameters During Inference | **`0`** (`model.eval()`, `requires_grad_(False)`) |

### Important Distinction: `512` vs `256` Max Sequence Length
The underlying BERT backbone allocates positional embeddings for up to **512** tokens, **however** `all-MiniLM-L6-v2` was trained and configured (`sentence_bert_config.json`) for an effective maximum sequence length of **`256`** WordPiece tokens. All Phase 3 chunks + contextual headings are validated against `<= 256` encoded tokens (corpus observed range: `50` to `214`, mean `101.65`) with **no silent truncation**.

## 3. Documented Model Limitations
1. **English-Centric Corpus**: Trained primarily on English sentence pairs (~1B pairs); non-English policy text degrades semantic quality.
2. **Short Context Cap (`256` tokens)**: Multi-paragraph clauses must remain chunked cleanly before embedding.
3. **Similarity != Factual Truth**: Captures topical neighborhood rather than logical negation polarity or numerical precision (`"10 days"` vs. `"20 days"` scored cosine `0.885174`).

