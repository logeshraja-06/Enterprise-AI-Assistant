"""Shared helpers for Phase 8 Advanced RAG educational experiments."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[3]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def print_concept_guide(
    exp_num: str,
    title: str,
    meaning: str,
    why_needed: str,
    how_it_works: str,
    execution_mode: str = "REAL_EXECUTION",
) -> None:
    print("=" * 72)
    print(f"PHASE 8 EXPERIMENT {exp_num}: {title}")
    print(f"Execution Mode : {execution_mode}")
    print("-" * 72)
    print(f"What It Means  : {meaning}")
    print(f"Why Needed     : {why_needed}")
    print(f"How It Works   : {how_it_works}")
    print("-" * 72)


def build_live_advanced_pipeline(rerank_device: str = "auto"):
    from ai.embeddings.model_loader import get_embedding_model_manager
    from ai.retrieval.config import RetrievalConfig
    from ai.retrieval.hybrid.pipeline import AdvancedRetrievalPipeline
    from ai.retrieval.index_manager import VectorIndexManager
    from ai.retrieval.optimization.cache import RetrievalCacheManager
    from ai.retrieval.reranking.config import RerankerConfig
    from ai.retrieval.reranking.cross_encoder import CrossEncoderReranker
    from ai.retrieval.reranking.model_registry import get_reranker_model_manager
    from ai.retrieval.semantic_search import SemanticSearchPipeline
    from ai.retrieval.sparse.index import SparseIndexManager

    db_path = PROJECT_ROOT / "storage" / "database" / "enterprise_ai.db"
    chroma_dir = PROJECT_ROOT / "storage" / "vector_db" / "chroma"
    sparse_dir = PROJECT_ROOT / "storage" / "vector_db" / "sparse"
    model_cache = PROJECT_ROOT / "storage" / "model_cache"

    ret_cfg = RetrievalConfig(device_preference="auto")
    idx_mgr = VectorIndexManager(db_path=db_path, chroma_dir=chroma_dir, config=ret_cfg)
    emb_mgr = get_embedding_model_manager(cache_dir=model_cache, device_preference="auto")
    dense_pipe = SemanticSearchPipeline(idx_mgr, emb_mgr, ret_cfg)
    sparse_mgr = SparseIndexManager(db_path=db_path, sparse_dir=sparse_dir)
    ce_mgr = get_reranker_model_manager(cache_dir=model_cache, device_preference=rerank_device)
    reranker = CrossEncoderReranker(model_manager=ce_mgr, config=RerankerConfig(device_preference=rerank_device))
    return AdvancedRetrievalPipeline(dense_pipe, sparse_mgr, reranker, RetrievalCacheManager())

