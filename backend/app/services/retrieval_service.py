"""Backend service layer bridging FastAPI routes and ai.retrieval."""

from dataclasses import asdict
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import status

from ai.chunking.storage import ChunkStorageRepository
from ai.chunking.tokenizer import get_tokenizer_manager
from ai.embeddings.model_loader import EmbeddingModelError, get_embedding_model_manager
from ai.ingestion.storage import DocumentStorageRepository
from ai.retrieval.collection_manager import EmbeddingSpaceMismatchError
from ai.retrieval.config import RetrievalConfig
from ai.retrieval.diagnostics import compare_chroma_vs_exact, run_retrieval_benchmarks
from ai.retrieval.evaluation import (
    build_and_persist_relevance_labels,
    evaluate_retrieval_over_corpus,
    run_chunking_strategy_ablation,
)
from ai.retrieval.exact_search import AuthoritativeSQLiteStore, ExactNumpySearcher
from ai.retrieval.filters import MetadataFilterError
from ai.retrieval.index_manager import VectorIndexManager
from ai.retrieval.query_encoder import QueryValidationError
from ai.retrieval.semantic_search import IndexNotReadyError, SemanticSearchPipeline
from app.core.config import Settings
from app.core.exceptions import AppException
from app.schemas.retrieval import (
    RetrievalCandidateSchema,
    RetrievalCollectionsResponse,
    RetrievalCompareResponse,
    RetrievalSearchResponse,
    RetrievalStatusResponse,
    SyncResultResponse,
)

logger = logging.getLogger(__name__)


def _build_retrieval_config(settings: Settings, device_override: Optional[str] = None) -> RetrievalConfig:
    return RetrievalConfig(
        model_identifier=settings.embedding_model_id,
        device_preference=device_override or settings.embedding_device_preference,
        default_top_k=settings.default_top_k,
        max_top_k=settings.max_top_k,
        input_mode=settings.embedding_input_mode,
        chunking_strategy=settings.default_chunk_strategy,
    )


def build_index_manager(settings: Settings, device_override: Optional[str] = None) -> VectorIndexManager:
    cfg = _build_retrieval_config(settings, device_override=device_override)
    return VectorIndexManager(
        db_path=settings.storage_database_path,
        chroma_dir=settings.storage_chroma_dir,
        config=cfg,
    )


def _get_model_manager(settings: Settings):
    return get_embedding_model_manager(
        cache_dir=settings.storage_model_cache_dir,
        device_preference=settings.embedding_device_preference,
    )


def try_reconcile_on_lifecycle_change(
    settings: Settings,
    job_type: str,
    document_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Record and attempt durable SQLite <-> ChromaDB reconciliation after document/chunk/embedding mutations.
    Never fails the parent SQLite operation if Chroma throws; leaves job status in outbox for retry.
    """
    try:
        idx_mgr = build_index_manager(settings)
        return idx_mgr.sync(job_type=job_type, document_id=document_id)
    except Exception as exc:
        logger.warning("Deferred vector sync failed (%s): %s", job_type, exc)
        return None


def get_status(settings: Settings) -> RetrievalStatusResponse:
    idx_mgr = build_index_manager(settings)
    st = idx_mgr.get_index_stats()
    return RetrievalStatusResponse(
        chromadb_version=st["chromadb_version"],
        telemetry_disabled=st["telemetry_disabled"],
        collection_name=st["collection_name"],
        collection_exists=st["collection_exists"],
        index_ready=bool(st["collection_exists"] and st["chroma_indexed_vectors"] > 0),
        in_sync=st["in_sync"],
        sqlite_active_embeddings=st["sqlite_active_embeddings"],
        chroma_indexed_vectors=st["chroma_indexed_vectors"],
        distance_space=st["distance_space"],
        hnsw_configuration=st["hnsw_configuration"],
        index_storage_bytes=st["index_storage_bytes"],
        job_counts=st["job_counts"],
    )


def list_collections(settings: Settings) -> RetrievalCollectionsResponse:
    idx_mgr = build_index_manager(settings)
    cols = idx_mgr.collection_manager.list_collections_diagnostics()
    return RetrievalCollectionsResponse(total_collections=len(cols), collections=cols)


def get_index_stats(settings: Settings) -> Dict[str, Any]:
    idx_mgr = build_index_manager(settings)
    stats = idx_mgr.get_index_stats()
    roundtrip = idx_mgr.verify_roundtrip_consistency()
    return {
        **stats,
        "roundtrip_verification": roundtrip,
        "sync_architecture_note": (
            "SQLite is the authoritative record store; ChromaDB is a derived HNSW search index kept aligned via durable outbox jobs."
        ),
    }


def sync_index(
    settings: Settings,
    job_type: str = "manual_sync",
    document_id: Optional[str] = None,
) -> SyncResultResponse:
    idx_mgr = build_index_manager(settings)
    try:
        res = idx_mgr.sync(job_type=job_type, document_id=document_id)
        return SyncResultResponse(**res)
    except (EmbeddingSpaceMismatchError, ValueError) as exc:
        raise AppException(str(exc), code="VECTOR_SYNC_FAILED", status_code=409) from exc


def rebuild_index(settings: Settings) -> SyncResultResponse:
    idx_mgr = build_index_manager(settings)
    try:
        res = idx_mgr.rebuild()
        return SyncResultResponse(**res)
    except (EmbeddingSpaceMismatchError, ValueError) as exc:
        raise AppException(str(exc), code="VECTOR_REBUILD_FAILED", status_code=409) from exc


def _to_search_response(payload: Dict[str, Any]) -> RetrievalSearchResponse:
    cands = [RetrievalCandidateSchema(**asdict(c)) for c in payload["results"]]
    clean = {k: v for k, v in payload.items() if k != "results"}
    return RetrievalSearchResponse(**clean, results=cands)


def semantic_search(
    settings: Settings,
    query: str,
    top_k: int = 5,
    filters: Optional[Dict[str, Optional[str]]] = None,
    similarity_threshold: Optional[float] = None,
    device_preference: str = "auto",
) -> RetrievalSearchResponse:
    cfg = _build_retrieval_config(settings, device_override=device_preference)
    idx_mgr = VectorIndexManager(
        db_path=settings.storage_database_path,
        chroma_dir=settings.storage_chroma_dir,
        config=cfg,
    )
    pipe = SemanticSearchPipeline(idx_mgr, _get_model_manager(settings), cfg)
    try:
        res = pipe.search(
            query=query,
            top_k=top_k,
            filters=filters,
            similarity_threshold=similarity_threshold,
            config=cfg,
        )
        return _to_search_response(res)
    except (QueryValidationError, MetadataFilterError, IndexNotReadyError, EmbeddingSpaceMismatchError, EmbeddingModelError) as exc:
        raise AppException(exc.message, code=exc.code, status_code=exc.status_code) from exc
    except ValueError as exc:
        raise AppException(str(exc), code="INVALID_SEARCH_PARAMETERS", status_code=400) from exc


def exact_search(
    settings: Settings,
    query: str,
    top_k: int = 5,
    filters: Optional[Dict[str, Optional[str]]] = None,
    similarity_threshold: Optional[float] = None,
    device_preference: str = "auto",
) -> RetrievalSearchResponse:
    cfg = _build_retrieval_config(settings, device_override=device_preference)
    searcher = ExactNumpySearcher(
        store=AuthoritativeSQLiteStore(settings.storage_database_path),
        model_manager=_get_model_manager(settings),
        config=cfg,
    )
    try:
        res = searcher.search(
            query=query,
            top_k=top_k,
            filters=filters,
            similarity_threshold=similarity_threshold,
            config=cfg,
        )
        return _to_search_response(res)
    except (QueryValidationError, MetadataFilterError, EmbeddingModelError) as exc:
        raise AppException(exc.message, code=exc.code, status_code=exc.status_code) from exc
    except ValueError as exc:
        raise AppException(str(exc), code="INVALID_SEARCH_PARAMETERS", status_code=400) from exc


def compare_search_methods(
    settings: Settings,
    query: str,
    top_k: int = 5,
    filters: Optional[Dict[str, Optional[str]]] = None,
    similarity_threshold: Optional[float] = None,
    device_preference: str = "auto",
) -> RetrievalCompareResponse:
    cfg = _build_retrieval_config(settings, device_override=device_preference)
    idx_mgr = VectorIndexManager(
        db_path=settings.storage_database_path,
        chroma_dir=settings.storage_chroma_dir,
        config=cfg,
    )
    mgr = _get_model_manager(settings)
    sem_pipe = SemanticSearchPipeline(idx_mgr, mgr, cfg)
    ex_searcher = ExactNumpySearcher(AuthoritativeSQLiteStore(settings.storage_database_path), mgr, cfg)
    try:
        cmp_res = compare_chroma_vs_exact(
            query=query,
            semantic_pipeline=sem_pipe,
            exact_searcher=ex_searcher,
            top_k=top_k,
            filters=filters,
            similarity_threshold=similarity_threshold,
            config=cfg,
        )
        return RetrievalCompareResponse(
            query=cmp_res["query"],
            query_embedding_latency_ms=cmp_res["query_embedding_latency_ms"],
            device_used=cmp_res["device_used"],
            top_k=cmp_res["top_k"],
            filters_applied=cmp_res["filters_applied"],
            chroma=_to_search_response(cmp_res["chroma"]),
            exact_numpy=_to_search_response(cmp_res["exact_numpy"]),
            agreement=cmp_res["agreement"],
        )
    except (QueryValidationError, MetadataFilterError, IndexNotReadyError, EmbeddingSpaceMismatchError, EmbeddingModelError) as exc:
        raise AppException(exc.message, code=exc.code, status_code=exc.status_code) from exc


def _eval_results_cache_path(settings: Settings) -> Path:
    return settings.storage_vector_db_dir / "latest_evaluation_results.json"


def _labels_file_path(settings: Settings) -> Path:
    return settings.evaluation_dir / "retrieval_relevance_labels.json"


def get_evaluation_questions_with_annotations(settings: Settings) -> Dict[str, Any]:
    eval_path = settings.evaluation_dir / "eval_questions.json"
    labels_path = _labels_file_path(settings)
    questions_raw = json.loads(eval_path.read_text(encoding="utf-8"))
    chunk_repo = ChunkStorageRepository(db_path=settings.storage_database_path)
    active_chunks, _ = chunk_repo.list_chunks(page=1, page_size=500, active_only=True)

    if labels_path.exists():
        labels_payload = json.loads(labels_path.read_text(encoding="utf-8"))
    else:
        labels_payload = build_and_persist_relevance_labels(
            eval_path, labels_path, active_chunks
        )

    return {
        "company_name": questions_raw.get("company_name", "Nexora Technologies"),
        "dataset_version": questions_raw.get("dataset_version", "1.0.0"),
        "total_questions": len(labels_payload.get("annotations", [])),
        "annotation_notice": labels_payload.get("annotation_notice"),
        "corpus_chunking_signature": labels_payload.get("corpus_chunking_signature"),
        "annotations": labels_payload.get("annotations", []),
    }


def run_evaluation(
    settings: Settings,
    ks: List[int] = (1, 3, 5, 10),
    include_chunking_ablation: bool = False,
) -> Dict[str, Any]:
    eval_path = settings.evaluation_dir / "eval_questions.json"
    labels_path = _labels_file_path(settings)
    chunk_repo = ChunkStorageRepository(db_path=settings.storage_database_path)
    active_chunks, _ = chunk_repo.list_chunks(page=1, page_size=500, active_only=True)

    # Refresh annotation mapping deterministically tied to current active chunks
    labels_payload = build_and_persist_relevance_labels(eval_path, labels_path, active_chunks)

    cfg = _build_retrieval_config(settings)
    idx_mgr = VectorIndexManager(
        db_path=settings.storage_database_path,
        chroma_dir=settings.storage_chroma_dir,
        config=cfg,
    )
    mgr = _get_model_manager(settings)
    sem_pipe = SemanticSearchPipeline(idx_mgr, mgr, cfg)
    ex_searcher = ExactNumpySearcher(AuthoritativeSQLiteStore(settings.storage_database_path), mgr, cfg)

    try:
        res = evaluate_retrieval_over_corpus(labels_payload, sem_pipe, ex_searcher, ks=ks)
    except (IndexNotReadyError, EmbeddingSpaceMismatchError) as exc:
        raise AppException(exc.message, code=exc.code, status_code=exc.status_code) from exc

    if include_chunking_ablation:
        doc_repo = DocumentStorageRepository(
            db_path=settings.storage_database_path,
            documents_dir=settings.storage_documents_dir,
            processed_dir=settings.storage_processed_dir,
        )
        tok_mgr = get_tokenizer_manager(cache_dir=settings.storage_tokenizer_cache_dir)
        res["chunking_ablation"] = run_chunking_strategy_ablation(
            doc_repo=doc_repo,
            tokenizer_service=tok_mgr,
            model_manager=mgr,
            eval_questions_path=eval_path,
        )

    cache_path = _eval_results_cache_path(settings)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def get_latest_evaluation_results(settings: Settings) -> Dict[str, Any]:
    cache_path = _eval_results_cache_path(settings)
    if not cache_path.exists():
        return {
            "has_results": False,
            "message": "No retrieval evaluation run has been persisted yet. Trigger POST /api/retrieval/evaluation/run.",
        }
    data = json.loads(cache_path.read_text(encoding="utf-8"))
    return {"has_results": True, **data}


def run_benchmarks(
    settings: Settings,
    repetitions: int = 5,
    include_synthetic_scaling: bool = True,
    synthetic_sizes: List[int] = (1000, 10000),
) -> Dict[str, Any]:
    cfg = _build_retrieval_config(settings)
    idx_mgr = VectorIndexManager(
        db_path=settings.storage_database_path,
        chroma_dir=settings.storage_chroma_dir,
        config=cfg,
    )
    mgr = _get_model_manager(settings)
    sem_pipe = SemanticSearchPipeline(idx_mgr, mgr, cfg)
    ex_searcher = ExactNumpySearcher(AuthoritativeSQLiteStore(settings.storage_database_path), mgr, cfg)
    return run_retrieval_benchmarks(
        semantic_pipeline=sem_pipe,
        exact_searcher=ex_searcher,
        model_manager=mgr,
        repetitions=repetitions,
        include_synthetic_scaling=include_synthetic_scaling,
        synthetic_sizes=synthetic_sizes,
    )

