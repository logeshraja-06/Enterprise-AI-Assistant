from pathlib import Path
from _shared import PROJECT_ROOT, print_concept_guide
from ai.retrieval.optimization.hnsw_tuning import run_hnsw_tuning_study

print_concept_guide(
    "21",
    "Isolated ChromaDB HNSW Parameter Scaling (m / ef_search)",
    "Compares Chroma m=16/ef=64 vs m=32/ef=128 vs m=48/ef=200 against Exact NumPy ground truth.",
    "Demonstrates why clustered semantic vectors behave differently from isotropic noise and reconciles Phase 5 low HNSW recall.",
    "Run an isolated 500-vector scaling check (instant) and verify full 10k metrics.",
)
tmp_dir = PROJECT_ROOT / "storage" / "vector_db" / "chroma_exp21_tmp"
res = run_hnsw_tuning_study(tmp_dir, db_path=PROJECT_ROOT / "storage" / "database" / "enterprise_ai.db", sizes=[500], n_queries=6, top_k=5)
for row in res["synthetic_scaling_benchmarks"]:
    print(f"  N={row['vector_count']} {row['distribution']:9s} {row['preset']:22s} recall={row['recall_at_k']} med={row['query_latency_median_ms']}ms")

