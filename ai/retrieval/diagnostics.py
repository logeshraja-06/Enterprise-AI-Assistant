"""Retrieval benchmarking, HNSW diagnostics, exact vs. approximate comparison, and isolated scaling checks."""

import statistics
import tempfile
import time
from typing import Any, Dict, List, Optional
import numpy as np

from ai.embeddings.model_loader import MiniLMEmbeddingModelManager, resolve_device
from ai.retrieval.chroma_client import ChromaClientManager
from ai.retrieval.collection_manager import ChromaCollectionManager
from ai.retrieval.config import RetrievalConfig
from ai.retrieval.exact_search import ExactNumpySearcher
from ai.retrieval.query_encoder import encode_search_query
from ai.retrieval.semantic_search import SemanticSearchPipeline

try:
    import psutil
except ImportError:
    psutil = None


def _p95(vals: List[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, int(round(0.95 * (len(s) - 1))))
    return round(float(s[idx]), 3)


def compare_chroma_vs_exact(
    query: str,
    semantic_pipeline: SemanticSearchPipeline,
    exact_searcher: ExactNumpySearcher,
    top_k: int = 5,
    filters: Optional[Dict[str, Any]] = None,
    similarity_threshold: Optional[float] = None,
    config: Optional[RetrievalConfig] = None,
) -> Dict[str, Any]:
    """Run identical query vector through both ChromaDB HNSW and brute-force NumPy exact search."""
    cfg = config or semantic_pipeline.config
    q_vec, q_meta = encode_search_query(query, semantic_pipeline.model_manager, cfg)

    chroma_res = semantic_pipeline.search_with_query_vector(
        query_vec=q_vec,
        query_meta=q_meta,
        top_k=top_k,
        filters=filters,
        similarity_threshold=similarity_threshold,
        config=cfg,
    )
    exact_res = exact_searcher.search_with_query_vector(
        query_vec=q_vec,
        query_meta=q_meta,
        top_k=top_k,
        filters=filters,
        similarity_threshold=similarity_threshold,
        config=cfg,
    )

    c_ids = [r.chunk_id for r in chroma_res["results"]]
    e_ids = [r.chunk_id for r in exact_res["results"]]
    overlap_count = len(set(c_ids) & set(e_ids))
    union_denom = max(len(e_ids), 1)
    recall_agreement = round(overlap_count / union_denom, 4) if e_ids else (1.0 if not c_ids else 0.0)
    exact_order_match = c_ids == e_ids

    c_scores = {r.chunk_id: r.cosine_similarity for r in chroma_res["results"]}
    e_scores = {r.chunk_id: r.cosine_similarity for r in exact_res["results"]}
    common = set(c_scores.keys()) & set(e_scores.keys())
    max_score_diff = max([abs(c_scores[cid] - e_scores[cid]) for cid in common], default=0.0)

    return {
        "query": q_meta["normalized_query_text"],
        "query_embedding_latency_ms": q_meta["query_embedding_latency_ms"],
        "device_used": q_meta["device_used"],
        "top_k": top_k,
        "filters_applied": chroma_res["filters_applied"],
        "chroma": chroma_res,
        "exact_numpy": exact_res,
        "agreement": {
            "topk_recall_agreement": recall_agreement,
            "exact_rank_order_match": exact_order_match,
            "overlap_count": overlap_count,
            "max_similarity_diff": round(float(max_score_diff), 7),
        },
    }


def run_retrieval_benchmarks(
    semantic_pipeline: SemanticSearchPipeline,
    exact_searcher: ExactNumpySearcher,
    model_manager: MiniLMEmbeddingModelManager,
    repetitions: int = 5,
    include_synthetic_scaling: bool = True,
    synthetic_sizes: List[int] = (1000, 10000),
) -> Dict[str, Any]:
    """
    Measure cold Chroma init, warm access, query embedding (CPU vs CUDA), ChromaDB search,
    exact NumPy search, metadata-filtered search, RAM/VRAM usage, storage footprint, and
    optional isolated synthetic HNSW vs brute-force scaling.
    """
    import os
    import torch

    cfg = semantic_pipeline.config
    sample_query = "How many Paid Time Off days do full-time Nexora employees receive per calendar year?"

    # 1. Cold vs warm ChromaDB collection access
    t0 = time.perf_counter()
    fresh_client = ChromaClientManager(semantic_pipeline.index_manager.chroma_dir)
    fresh_col_mgr = ChromaCollectionManager(fresh_client, cfg)
    cold_col = fresh_col_mgr.get_or_create_collection()
    _ = cold_col.count()
    cold_chroma_ms = round((time.perf_counter() - t0) * 1000, 3)

    t1 = time.perf_counter()
    _ = fresh_col_mgr.get_existing_collection().count()
    warm_chroma_ms = round((time.perf_counter() - t1) * 1000, 3)
    fresh_client.reset_client()

    # Re-open primary client cleanly
    col = semantic_pipeline.index_manager.collection_manager.get_or_create_collection()

    # 2. Query embedding CPU vs CUDA
    dev_status = resolve_device("auto")
    devices_tested = ["cpu", "cuda"] if dev_status["cuda_available"] else ["cpu"]
    query_embed_metrics: Dict[str, Any] = {}
    q_vec_baseline: Optional[np.ndarray] = None
    q_meta_baseline: Optional[Dict[str, Any]] = None

    for dev in devices_tested:
        dev_cfg = RetrievalConfig(device_preference=dev)
        # warmup
        q_vec, q_meta = encode_search_query(sample_query, model_manager, dev_cfg)
        if q_vec_baseline is None or dev == "cuda":
            q_vec_baseline, q_meta_baseline = q_vec, q_meta

        lats = []
        for _ in range(repetitions):
            _, m = encode_search_query(sample_query, model_manager, dev_cfg)
            lats.append(m["query_embedding_latency_ms"])
        query_embed_metrics[dev] = {
            "median_ms": round(float(statistics.median(lats)), 3),
            "p95_ms": _p95(lats),
        }

    # 3. Search timing: ChromaDB vs Exact NumPy vs Filtered ChromaDB
    chroma_lats, exact_lats, filtered_lats = [], [], []
    # warmup
    semantic_pipeline.search_with_query_vector(q_vec_baseline, q_meta_baseline, top_k=5)
    exact_searcher.search_with_query_vector(q_vec_baseline, q_meta_baseline, top_k=5)

    for _ in range(repetitions):
        r_c = semantic_pipeline.search_with_query_vector(q_vec_baseline, q_meta_baseline, top_k=5)
        chroma_lats.append(r_c["vector_search_latency_ms"])
        r_e = exact_searcher.search_with_query_vector(q_vec_baseline, q_meta_baseline, top_k=5)
        exact_lats.append(r_e["vector_search_latency_ms"])
        r_f = semantic_pipeline.search_with_query_vector(
            q_vec_baseline, q_meta_baseline, top_k=5, filters={"policy_id": "POL-HR-001"}
        )
        filtered_lats.append(r_f["vector_search_latency_ms"])

    rss_mib = (
        round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)
        if psutil is not None
        else None
    )
    gpu_mem = None
    if torch.cuda.is_available():
        gpu_mem = {
            "allocated_mib": round(torch.cuda.memory_allocated(0) / (1024 * 1024), 2),
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 2),
        }

    # 4. Optional isolated synthetic scaling benchmark (1k, 10k)
    scaling_results: List[Dict[str, Any]] = []
    if include_synthetic_scaling:
        rng = np.random.default_rng(123)
        q_rand = rng.normal(size=(384,)).astype(np.float32)
        q_rand /= max(float(np.linalg.norm(q_rand)), 1e-12)

        for n_vecs in synthetic_sizes:
            mat = rng.normal(size=(n_vecs, 384)).astype(np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            mat = mat / np.maximum(norms, 1e-12)

            with tempfile.TemporaryDirectory() as td:
                tmp_client = ChromaClientManager(td)
                c = tmp_client.get_client().get_or_create_collection(
                    name=f"synth_{n_vecs}",
                    embedding_function=None,
                    configuration={"hnsw": {"space": "cosine", "ef_construction": 100, "ef_search": 64, "max_neighbors": 16}},
                )
                ids = [f"s_{i}" for i in range(n_vecs)]
                t_idx0 = time.perf_counter()
                bs = 500
                for start in range(0, n_vecs, bs):
                    end = min(n_vecs, start + bs)
                    c.upsert(ids=ids[start:end], embeddings=mat[start:end].tolist())
                idx_ms = round((time.perf_counter() - t_idx0) * 1000, 3)

                # Chroma warm query
                c.query(query_embeddings=[q_rand.tolist()], n_results=5)
                c_runs = []
                for _ in range(3):
                    ts = time.perf_counter()
                    cr = c.query(query_embeddings=[q_rand.tolist()], n_results=5)
                    c_runs.append((time.perf_counter() - ts) * 1000)

                # Exact NumPy linear scan
                e_runs = []
                ex_top5 = []
                for _ in range(3):
                    ts = time.perf_counter()
                    sims = mat @ q_rand
                    top_idx = np.argpartition(-sims, 5)[:5]
                    top_sorted = top_idx[np.argsort(-sims[top_idx])]
                    ex_top5 = [f"s_{int(i)}" for i in top_sorted]
                    e_runs.append((time.perf_counter() - ts) * 1000)

                ch_top5 = list((cr.get("ids") or [[]])[0])
                recall5 = len(set(ch_top5) & set(ex_top5)) / 5.0
                scaling_results.append(
                    {
                        "synthetic_vector_count": n_vecs,
                        "isolated_index_build_ms": idx_ms,
                        "chroma_hnsw_median_ms": round(float(statistics.median(c_runs)), 3),
                        "exact_numpy_median_ms": round(float(statistics.median(e_runs)), 3),
                        "hnsw_recall_at_5_vs_exact": round(recall5, 2),
                        "note": "Synthetic random unit vectors in isolated temp collection; measures index scaling only, not policy quality.",
                    }
                )
                tmp_client.reset_client()

    chroma_med = round(float(statistics.median(chroma_lats)), 3)
    exact_med = round(float(statistics.median(exact_lats)), 3)
    filt_med = round(float(statistics.median(filtered_lats)), 3)

    return {
        "methodology": {
            "repetitions": repetitions,
            "corpus_vectors": int(col.count()),
            "precision_baseline": "float32",
            "note": "ChromaDB HNSW runs purely on CPU RAM/disk; PyTorch CUDA accelerates neural query embedding only.",
        },
        "chroma_initialization": {
            "cold_client_access_ms": cold_chroma_ms,
            "warm_collection_access_ms": warm_chroma_ms,
            "index_storage_bytes": semantic_pipeline.index_manager.client_manager.get_storage_size_bytes(),
        },
        "query_embedding_latency": query_embed_metrics,
        "vector_search_latency": {
            "chroma_hnsw_median_ms": chroma_med,
            "chroma_hnsw_p95_ms": _p95(chroma_lats),
            "exact_numpy_median_ms": exact_med,
            "exact_numpy_p95_ms": _p95(exact_lats),
            "filtered_chroma_median_ms": filt_med,
            "filtered_chroma_p95_ms": _p95(filtered_lats),
        },
        "memory": {
            "host_process_rss_mib": rss_mib,
            "gpu_memory": gpu_mem,
        },
        "synthetic_scaling": scaling_results,
    }

