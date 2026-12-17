# Embedding Quality & Corpus Generation Report (Phase 4)

All metrics below come from the real corpus generation run (`erun_d40a37a7fc40c2e2`) on the 8 Nexora Technologies policy PDFs in `storage/database/enterprise_ai.db`.

## 1. Corpus Verification & Run Summary
| Metric | Measured Result |
| :--- | :--- |
| Source Policies | `8` (`POL-HR-001`..`005`, `POL-SEC-001`, `POL-FIN-001`, `POL-GOV-001`) |
| Eligible Active Chunks (`structure_aware`) | **`54`** (`0` stale skipped) |
| Newly Embedded Chunks (Initial Run) | **`54`** |
| Reused Chunks (Repeat Run / Idempotency) | **`54`** (`skipped_idempotent: true`, `0.0 ms` inference) |
| Embedding Matrix Shape & Dtype | `(54, 384)`, little-endian `float32` |
| Input Construction Mode | `heading_plus_text` (`v1.0.0`) |
| Encoded Token Count (`[CLS]` + heading + text + `[SEP]`) | Min `50`, Max `214`, Total `5,489`, Mean `101.65` (all `<= 256`) |
| Generation / Storage Latency (`cuda`, `bs=16`) | `730.957 ms` generation / `25.934 ms` SQLite + atomic `.npy` save |

## 2. Numerical Validation Checks (`validate_embedding_matrix`)
- **Vector Count**: `54 / 54` passed.
- **Dimension**: `384 / 384` passed.
- **Dtype**: `float32` passed.
- **NaN / Inf Count**: `0` NaN, `0` Inf passed.
- **Zero-Vector Count**: `0` passed.
- **L2 Norm Range**: Min `0.99999994`, Max `1.0000001`, violations (`|norm - 1.0| > 1e-3`) = `0`.
- **Oversized Sequence Inputs (`> 256` tokens)**: `0` (no silent truncation).
- **SQLite vs. `.npy` Reload Parity (`allow_pickle=False`)**: Max abs diff `0.0`.

> [!NOTE]
> Numerical validation confirms clean, uncorrupted, unit-norm float32 vectors and exact traceability to source chunks. It does **not** constitute retrieval accuracy evaluation, which awaits Phase 5/6 RAG benchmarking against the 36 evaluation questions.

## 3. Per-Document Breakdown
| Policy ID | Document ID | Policy Title | Chunks Embedded | Encoded Tokens (Min–Max) |
| :--- | :--- | :--- | :---: | :---: |
| `POL-FIN-001` | `doc_c6bbe40af7e1` | Expense Reimbursement Policy | 7 | 65–146 |
| `POL-GOV-001` | `doc_446a2d313427` | Code of Conduct | 7 | 57–109 |
| `POL-HR-001` | `doc_d78fb6585db2` | Employee Leave Policy | 7 | 70–214 |
| `POL-HR-002` | `doc_5a13fa752d49` | HR and Attendance Policy | 7 | 59–160 |
| `POL-HR-003` | `doc_cd3f8b535de7` | Work From Home Policy | 6 | 77–135 |
| `POL-HR-004` | `doc_8dcbbee021c9` | Employee Onboarding Policy | 6 | 57–179 |
| `POL-HR-005` | `doc_0e08b483aca3` | Salary and Benefits Policy | 7 | 50–169 |
| `POL-SEC-001` | `doc_d27861916bb8` | IT and Information Security Policy | 7 | 67–168 |
| **Total** | **8 Documents** | | **54** | **50–214** |

## 4. Storage Size Comparison (Theoretical vs. Measured)
- **Theoretical raw FP32 vector payload**: $54 \times 384 \times 4\text{ bytes} = \mathbf{82,944\text{ bytes}}$.
- **Measured atomic `.npy` file (`erun_d40a37a7fc40c2e2.npy`)**: **`83,072` bytes** (`82,944` raw bytes + `128`-byte NumPy v1.0 `.npy` header).
- **Measured total SQLite DB (`enterprise_ai.db`)**: **`425,984` bytes** (stores Phase 2 documents/units + Phase 3 chunks/runs + Phase 4 `embedding_models`/`embedding_runs`/`chunk_embeddings` metadata & BLOBs).

## 5. Manual AutoModel vs. SentenceTransformer Verification
Running our manual PyTorch implementation (`AutoTokenizer` + `AutoModel` + `mean_pool_pytorch` + `l2_normalize_pytorch`) on CUDA yielded:
- **Max Absolute Coordinate Difference**: `0.0` (Experiment 14: `1.49e-08`)
- **Cosine Agreement**: `1.0` (`within_tolerance_1e5: true`)

## 6. Observed Limitations on Pairwise Similarity & 2D PCA
- **Similarity vs. Factual Equivalence**:
  - Paraphrase (`leave` vs. `vacation`): cosine `0.761225`
  - Unrelated (`security` vs. `salary`): cosine `0.000799` (L2 distance `1.413648` $\approx \sqrt{2}$)
  - **Negation polarity** (`allowed` vs. `NOT allowed`): cosine **`0.820871`**
  - **Conflicting numbers** (`10 leave days` vs. `20 leave days`): cosine **`0.885174`**
- **2D PCA Projection (`54` corpus vectors)**:
  - PC1 explained variance ratio: **`15.00%`** (`0.150035`)
  - PC2 explained variance ratio: **`10.36%`** (`0.103611`)
  - Cumulative variance retained in 2D: **`25.36%`** (`74.64%` variance compressed away across the remaining 382 dimensions).

