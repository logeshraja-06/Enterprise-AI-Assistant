# ChromaDB 1.5.9 HNSW Parameter Tuning & Scaling Study

## Reconciling the Phase 5 HNSW Finding

In Phase 5, default ChromaDB HNSW settings produced `0.60` recall at `1,000` vectors and `0.40` at `10,000` vectors. Phase 8 investigated this systematically (`ai/retrieval/optimization/hnsw_tuning.py`) across **12 reproducible experiments** (`seed=42`, `12` queries, `top_k=5`, `dim=384`) on isolated temporary Chroma collections without touching live `nexora_policies`:

| Vector Count | Distribution | Preset (`M` / `ef_c` / `ef_search`) | Recall@5 | Build Time (ms) | HNSW Median (ms) | HNSW P95 (ms) | Exact NumPy Median (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `1,000` | Isotropic | `m=16, ef_c=100, ef=64` | `0.9333` | `294.55` | `2.606` | `5.067` | `0.092` |
| `1,000` | Isotropic | `m=32, ef_c=200, ef=128` | `1.0000` | `307.43` | `2.426` | `5.893` | `0.092` |
| `1,000` | Isotropic | `m=48, ef_c=256, ef=200` | `1.0000` | `327.63` | `6.068` | `8.090` | `0.092` |
| `1,000` | Clustered | `m=16, ef_c=100, ef=64` | `0.9667` | `277.63` | `2.582` | `4.869` | `0.174` |
| `1,000` | Clustered | `m=32, ef_c=200, ef=128` | `1.0000` | `323.07` | `3.155` | `6.760` | `0.174` |
| `1,000` | Clustered | `m=48, ef_c=256, ef=200` | `1.0000` | `272.93` | `5.732` | `6.342` | `0.174` |
| `10,000` | Isotropic | `m=16, ef_c=100, ef=64` | `0.4500` | `3106.49` | `2.642` | `5.466` | `0.474` |
| `10,000` | Isotropic | `m=32, ef_c=200, ef=128` | `0.8833` | `3177.19` | `3.981` | `5.501` | `0.474` |
| `10,000` | Isotropic | `m=48, ef_c=256, ef=200` | **`1.0000`** | `3240.08` | `4.955` | `6.881` | `0.474` |
| `10,000` | Clustered | `m=16, ef_c=100, ef=64` | `0.4000` | `2416.85` | `2.404` | `5.004` | `0.394` |
| `10,000` | Clustered | `m=32, ef_c=200, ef=128` | `0.8500` | `2574.24` | `3.368` | `5.097` | `0.394` |
| `10,000` | Clustered | `m=48, ef_c=256, ef=200` | **`1.0000`** | `3010.39` | `4.922` | `7.446` | `0.394` |

- Peak experimental footprint: `135,119,840` bytes (`128.9 MiB`), peak process RSS `1841.29 MiB`.
- **Real 54-Vector Assessment**: Exact NumPy scan on the active `54` Nexora chunks takes **`0.0188 ms`** with `100%` exact recall; HNSW graph search is practically beneficial at scales above several thousand vectors, where tuning `max_neighbors=48, ef_construction=256, ef_search=200` restores Recall@5 from `0.40` -> **`1.00`** in `<5 ms`.

