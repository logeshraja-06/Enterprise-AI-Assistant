"""Backend service bridging FastAPI routes and ai.embeddings."""

import math
import time
from typing import Any, Dict, List, Optional

from fastapi import status
import numpy as np

from ai.chunking.storage import ChunkStorageRepository
from ai.embeddings.config import EmbeddingConfig
from ai.embeddings.diagnostics import run_cpu_vs_gpu_benchmark
from ai.embeddings.encoder import (
    build_embedding_input,
    encode_texts,
    inspect_transformer_forward,
)
from ai.embeddings.model_loader import (
    EmbeddingModelError,
    MiniLMEmbeddingModelManager,
    get_embedding_model_manager,
)
from ai.embeddings.pipeline import EmbeddingPipeline, EmbeddingPipelineError
from ai.embeddings.similarity import compute_pairwise_metrics
from ai.embeddings.storage import EmbeddingStorageRepository
from ai.ingestion.storage import DocumentStorageRepository
from app.core.config import Settings
from app.core.exceptions import AppException, ResourceNotFoundError
from app.schemas.embeddings import (
    ChunkEmbeddingSchema,
    EmbeddingListResponse,
    EmbeddingModelInfoResponse,
    EmbeddingModelStatusResponse,
    EmbeddingStatsResponse,
    EncodedVectorItem,
    EncodeTextResponse,
    GenerateEmbeddingsResponse,
    PCAVisualizationResponse,
    PairwiseCompareResponse,
    TransformerInspectResponse,
)


def _get_manager(settings: Settings) -> MiniLMEmbeddingModelManager:
    return get_embedding_model_manager(
        cache_dir=settings.storage_model_cache_dir,
        device_preference=settings.embedding_device_preference,
    )


def build_embedding_pipeline(settings: Settings) -> EmbeddingPipeline:
    doc_repo = DocumentStorageRepository(
        db_path=settings.storage_database_path,
        documents_dir=settings.storage_documents_dir,
        processed_dir=settings.storage_processed_dir,
    )
    chunk_repo = ChunkStorageRepository(db_path=settings.storage_database_path)
    emb_repo = EmbeddingStorageRepository(
        db_path=settings.storage_database_path,
        embeddings_dir=settings.storage_embeddings_dir,
    )
    return EmbeddingPipeline(
        doc_repo=doc_repo,
        chunk_repo=chunk_repo,
        emb_repo=emb_repo,
        model_manager=_get_manager(settings),
    )


def get_model_status(settings: Settings) -> EmbeddingModelStatusResponse:
    try:
        mgr = _get_manager(settings)
        return EmbeddingModelStatusResponse(**mgr.get_status())
    except EmbeddingModelError as exc:
        raise AppException(exc.message, code=exc.code, status_code=exc.status_code) from exc


def get_model_info(
    settings: Settings, load_if_needed: bool = False
) -> EmbeddingModelInfoResponse:
    try:
        mgr = _get_manager(settings)
        return EmbeddingModelInfoResponse(**mgr.get_model_info(load_if_needed=load_if_needed))
    except EmbeddingModelError as exc:
        raise AppException(exc.message, code=exc.code, status_code=exc.status_code) from exc


def load_model(
    settings: Settings, device_preference: str = "auto"
) -> EmbeddingModelInfoResponse:
    try:
        mgr = _get_manager(settings)
        mgr.get_model(requested_device=device_preference)
        return EmbeddingModelInfoResponse(**mgr.get_model_info(load_if_needed=False))
    except EmbeddingModelError as exc:
        raise AppException(exc.message, code=exc.code, status_code=exc.status_code) from exc


def encode_user_texts(
    settings: Settings,
    texts: List[str],
    device_preference: str = "auto",
    batch_size: int = 16,
    normalize_embeddings: bool = True,
    include_full_vectors: bool = True,
) -> EncodeTextResponse:
    if len(texts) > settings.max_encode_batch_size:
        raise AppException(
            message=f"Batch size {len(texts)} exceeds max_encode_batch_size={settings.max_encode_batch_size}.",
            code="BATCH_SIZE_EXCEEDED",
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    for idx, t in enumerate(texts):
        if len(t) > settings.max_encode_input_chars:
            raise AppException(
                message=f"Text at index {idx} exceeds {settings.max_encode_input_chars} characters.",
                code="INPUT_TOO_LARGE",
                status_code=status.HTTP_400_BAD_REQUEST,
            )

    try:
        mgr = _get_manager(settings)
        model = mgr.get_model(requested_device=device_preference)
        vecs, meta = encode_texts(
            manager=mgr,
            texts=texts,
            batch_size=batch_size,
            normalize_embeddings=normalize_embeddings,
            device_preference=device_preference,
            max_seq_length=model.max_seq_length,
        )
        tok = model.tokenizer
        items: List[EncodedVectorItem] = []
        for idx, (txt, vec) in enumerate(zip(texts, vecs)):
            enc = tok(txt, add_special_tokens=True, truncation=False)
            ids = [int(i) for i in enc["input_ids"]]
            toks = tok.convert_ids_to_tokens(ids)
            items.append(
                EncodedVectorItem(
                    index=idx,
                    text_preview=txt[:160],
                    tokens=toks,
                    token_ids=ids,
                    token_count=len(ids),
                    dimension=int(vec.shape[0]),
                    vector_norm=round(float(np.linalg.norm(vec)), 6),
                    vector_preview=[round(float(x), 6) for x in vec[:16]],
                    vector_values=(
                        [round(float(x), 6) for x in vec.tolist()]
                        if include_full_vectors
                        else None
                    ),
                )
            )
        return EncodeTextResponse(
            model_identifier=mgr.model_id,
            model_revision=mgr._resolved_revision or mgr.pinned_revision,
            device_used=meta["device_used"],
            dtype=meta["dtype"],
            normalized=normalize_embeddings,
            latency_ms=meta["latency_ms"],
            embeddings_per_second=meta["embeddings_per_second"],
            items=items,
        )
    except EmbeddingModelError as exc:
        raise AppException(exc.message, code=exc.code, status_code=exc.status_code) from exc


def inspect_transformer(
    settings: Settings, text: str, device_preference: str = "auto"
) -> TransformerInspectResponse:
    try:
        mgr = _get_manager(settings)
        res = inspect_transformer_forward(
            manager=mgr, text=text, device_preference=device_preference
        )
        return TransformerInspectResponse(**res)
    except EmbeddingModelError as exc:
        raise AppException(exc.message, code=exc.code, status_code=exc.status_code) from exc


def compare_pairwise_texts(
    settings: Settings,
    text_a: str,
    text_b: str,
    device_preference: str = "auto",
) -> PairwiseCompareResponse:
    try:
        mgr = _get_manager(settings)
        started = time.perf_counter()
        norm_vecs, meta = encode_texts(
            manager=mgr,
            texts=[text_a, text_b],
            batch_size=2,
            normalize_embeddings=True,
            device_preference=device_preference,
        )
        raw_vecs, _ = encode_texts(
            manager=mgr,
            texts=[text_a, text_b],
            batch_size=2,
            normalize_embeddings=False,
            device_preference=device_preference,
        )
        metrics = compute_pairwise_metrics(
            norm_vecs[0], norm_vecs[1], raw_vecs[0], raw_vecs[1]
        )
        total_ms = round((time.perf_counter() - started) * 1000, 3)
        return PairwiseCompareResponse(
            text_a=text_a,
            text_b=text_b,
            dimension=int(norm_vecs.shape[1]),
            device_used=meta["device_used"],
            **metrics,
            preview_a=[round(float(x), 6) for x in norm_vecs[0][:12]],
            preview_b=[round(float(x), 6) for x in norm_vecs[1][:12]],
            latency_ms=total_ms,
            safety_note=(
                "High cosine similarity reflects topical/contextual overlap, NOT factual agreement. "
                "Conflicting rules (e.g., '10 days' vs '20 days' or 'allowed' vs 'NOT allowed') can still score high similarity."
            ),
        )
    except EmbeddingModelError as exc:
        raise AppException(exc.message, code=exc.code, status_code=exc.status_code) from exc


def generate_embeddings(
    settings: Settings,
    device_preference: str = "auto",
    batch_size: int = 16,
    input_mode: str = "heading_plus_text",
    normalize_embeddings: bool = True,
    force_regenerate: bool = False,
    document_id: Optional[str] = None,
) -> GenerateEmbeddingsResponse:
    pipeline = build_embedding_pipeline(settings)
    cfg = EmbeddingConfig(
        device_preference=device_preference,
        batch_size=batch_size,
        input_mode=input_mode,
        normalize_embeddings=normalize_embeddings,
    )
    try:
        res = pipeline.generate_embeddings(
            config=cfg, document_id=document_id, force_regenerate=force_regenerate
        )
        if not res.get("skipped_idempotent"):
            from app.services import retrieval_service

            retrieval_service.try_reconcile_on_lifecycle_change(
                settings, job_type="embedding_generation", document_id=document_id
            )
        return GenerateEmbeddingsResponse(**res)
    except EmbeddingPipelineError as exc:
        raise AppException(exc.message, code=exc.code, status_code=exc.status_code) from exc


def list_embeddings(
    settings: Settings,
    page: int = 1,
    page_size: int = 20,
    document_id: Optional[str] = None,
    policy_id: Optional[str] = None,
    active_only: bool = True,
) -> EmbeddingListResponse:
    pipeline = build_embedding_pipeline(settings)
    rows, total = pipeline.emb_repo.list_embeddings(
        page=page,
        page_size=page_size,
        document_id=document_id,
        policy_id=policy_id,
        active_only=active_only,
    )
    total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 1
    return EmbeddingListResponse(
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
        items=[ChunkEmbeddingSchema(**r) for r in rows],
    )


def get_embedding_detail(
    settings: Settings, embedding_id: str, include_full_vector: bool = True
) -> ChunkEmbeddingSchema:
    pipeline = build_embedding_pipeline(settings)
    item = pipeline.emb_repo.get_embedding_by_id(
        embedding_id, include_full_vector=include_full_vector
    )
    if not item:
        raise ResourceNotFoundError(
            message=f"Embedding '{embedding_id}' was not found.",
            details={"embedding_id": embedding_id},
        )
    return ChunkEmbeddingSchema(**item)


def get_chunk_embedding(
    settings: Settings, chunk_id: str, include_full_vector: bool = False
) -> ChunkEmbeddingSchema:
    pipeline = build_embedding_pipeline(settings)
    chunk = pipeline.chunk_repo.get_chunk_by_id(chunk_id)
    if not chunk:
        raise ResourceNotFoundError(
            message=f"Chunk '{chunk_id}' was not found.",
            details={"chunk_id": chunk_id},
        )
    item = pipeline.emb_repo.get_embedding_by_chunk_id(
        chunk_id, include_full_vector=include_full_vector
    )
    if not item:
        raise ResourceNotFoundError(
            message=f"No active embedding exists for chunk '{chunk_id}'.",
            details={"chunk_id": chunk_id},
        )
    return ChunkEmbeddingSchema(**item)


def get_document_embeddings(
    settings: Settings, document_id: str
) -> EmbeddingListResponse:
    pipeline = build_embedding_pipeline(settings)
    doc = pipeline.doc_repo.get_by_id(document_id)
    if not doc:
        raise ResourceNotFoundError(
            message=f"Document '{document_id}' was not found.",
            details={"document_id": document_id},
        )
    return list_embeddings(
        settings=settings, page=1, page_size=500, document_id=document_id, active_only=True
    )


def get_embedding_stats(settings: Settings) -> EmbeddingStatsResponse:
    pipeline = build_embedding_pipeline(settings)
    return EmbeddingStatsResponse(**pipeline.emb_repo.get_stats())


def get_pca_visualization(settings: Settings) -> PCAVisualizationResponse:
    pipeline = build_embedding_pipeline(settings)
    return PCAVisualizationResponse(**pipeline.compute_pca_2d_projection())


def run_benchmark(
    settings: Settings, repetitions: int = 5, include_fp16_cuda: bool = True
) -> Dict[str, Any]:
    pipeline = build_embedding_pipeline(settings)
    chunks, _ = pipeline.chunk_repo.list_chunks(page=1, page_size=500, active_only=True)
    if not chunks:
        raise AppException(
            message="No active chunks available to benchmark.",
            code="NO_ACTIVE_CHUNKS",
            status_code=status.HTTP_404_NOT_FOUND,
        )
    texts = [
        build_embedding_input(c["chunk_text"], c.get("contextual_heading"), "heading_plus_text")
        for c in chunks
    ]
    try:
        return run_cpu_vs_gpu_benchmark(
            manager=pipeline.model_manager,
            corpus_texts=texts,
            batch_sizes=[1, 8, 16, 32],
            repetitions=repetitions,
            include_fp16_cuda=include_fp16_cuda,
        )
    except EmbeddingModelError as exc:
        raise AppException(exc.message, code=exc.code, status_code=exc.status_code) from exc

