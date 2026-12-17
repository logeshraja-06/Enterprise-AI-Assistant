"""Adapter integrating Phase 5 SemanticSearchPipeline and authoritative SQLite verification."""

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ai.embeddings.model_loader import MiniLMEmbeddingModelManager, get_embedding_model_manager
from ai.rag.models import EvidenceItem
from ai.retrieval.config import RetrievalConfig
from ai.retrieval.exact_search import AuthoritativeSQLiteStore
from ai.retrieval.index_manager import VectorIndexManager
from ai.retrieval.semantic_search import IndexNotReadyError, SemanticSearchPipeline


def build_rag_retrieval_dependencies(
    db_path: Path,
    chroma_dir: Path,
    model_cache_dir: Path,
    device_preference: str = "auto",
    embedding_model_id: str = "sentence-transformers/all-MiniLM-L6-v2",
    input_mode: str = "heading_plus_text",
    chunking_strategy: str = "structure_aware",
) -> Tuple[SemanticSearchPipeline, AuthoritativeSQLiteStore]:
    """Instantiate Phase 5 retrieval pipeline sharing the cached process MiniLM manager."""
    cfg = RetrievalConfig(
        model_identifier=embedding_model_id,
        device_preference=device_preference,
        input_mode=input_mode,
        chunking_strategy=chunking_strategy,
    )
    index_manager = VectorIndexManager(db_path=db_path, chroma_dir=chroma_dir, config=cfg)
    model_manager: MiniLMEmbeddingModelManager = get_embedding_model_manager(
        cache_dir=model_cache_dir,
        device_preference=device_preference,
    )
    pipeline = SemanticSearchPipeline(
        index_manager=index_manager,
        model_manager=model_manager,
        config=cfg,
    )
    sqlite_store = AuthoritativeSQLiteStore(db_path=db_path)
    return pipeline, sqlite_store


def retrieve_policy_evidence(
    retrieval_query: str,
    semantic_pipeline: SemanticSearchPipeline,
    top_k: int = 5,
    filters: Optional[Dict[str, Any]] = None,
    similarity_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Execute MiniLM encoding + ChromaDB semantic search + authoritative SQLite check.
    Returns normalized EvidenceItem list plus Phase 5 latency & diagnostics metadata.
    """
    t0 = time.perf_counter()
    raw = semantic_pipeline.search(
        query=retrieval_query,
        top_k=top_k,
        filters=filters,
        similarity_threshold=similarity_threshold,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    def _field(obj: Any, name: str, default: Any = None) -> Any:
        if isinstance(obj, dict):
            return obj.get(name, default)
        return getattr(obj, name, default)

    items: List[EvidenceItem] = []
    for cand in raw.get("results", []):
        items.append(
            EvidenceItem(
                evidence_id=f"E{len(items) + 1}",
                chunk_id=_field(cand, "chunk_id"),
                document_id=_field(cand, "document_id"),
                policy_id=_field(cand, "policy_id"),
                policy_title=_field(cand, "policy_title"),
                policy_version=_field(cand, "policy_version"),
                category=_field(cand, "category"),
                section_heading=_field(cand, "section_heading"),
                source_page_numbers=list(_field(cand, "source_page_numbers") or []),
                chunk_index=int(_field(cand, "chunk_index", 0)),
                chunk_text=_field(cand, "chunk_text", ""),
                cosine_similarity=float(_field(cand, "cosine_similarity", 0.0)),
                retrieval_rank=int(_field(cand, "rank", len(items) + 1)),
                chunk_content_hash=_field(cand, "chunk_content_hash", ""),
                embedding_input_hash=_field(cand, "embedding_input_hash"),
                model_revision=_field(cand, "model_revision", ""),
                input_format_version=_field(cand, "input_format_version", ""),
                validated_against_sqlite=bool(_field(cand, "validated_against_sqlite", True)),
            )
        )

    return {
        "evidence_items": items,
        "query_meta": raw.get("query_meta", {}),
        "diagnostics": raw.get("diagnostics", {}),
        "latency_ms": raw.get("latency_ms", {"end_to_end_ms": round(elapsed_ms, 2)}),
        "retrieval_config": raw.get("retrieval_config", {}),
    }


__all__ = [
    "IndexNotReadyError",
    "build_rag_retrieval_dependencies",
    "retrieve_policy_evidence",
]
