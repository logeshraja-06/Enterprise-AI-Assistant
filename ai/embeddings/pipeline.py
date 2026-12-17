"""
End-to-end Phase 4 Embedding Generation Pipeline & PCA Visualization.

Orchestrates:
Active Chunks -> Input Construction -> Token Limit Validation ->
Idempotent Reuse Check -> Model Inference -> Quality Validation ->
Atomic SQLite & Float32 Binary Storage.
"""

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import time
from typing import Any, Dict, List, Optional

import numpy as np

from ai.chunking.storage import ChunkStorageRepository
from ai.embeddings.config import (
    EMBEDDING_VERSION,
    INPUT_FORMAT_VERSION,
    EmbeddingConfig,
)
from ai.embeddings.encoder import (
    build_embedding_input,
    count_encoded_tokens,
    encode_texts,
)
from ai.embeddings.model_loader import (
    EmbeddingModelError,
    MiniLMEmbeddingModelManager,
)
from ai.embeddings.models import ChunkEmbeddingRecord
from ai.embeddings.quality import validate_embedding_matrix
from ai.embeddings.storage import (
    EmbeddingStorageRepository,
    encode_vector_le_f32,
)
from ai.ingestion.storage import DocumentStorageRepository


class EmbeddingPipelineError(Exception):
    """Structured error raised during corpus embedding generation."""

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def _hash_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _deterministic_embedding_id(
    chunk_id: str,
    model_revision: str,
    input_hash: str,
    input_mode: str,
) -> str:
    sig = f"{chunk_id}|{model_revision}|{input_hash[:16]}|{input_mode}"
    return f"emb_{hashlib.sha256(sig.encode('utf-8')).hexdigest()[:16]}"


class EmbeddingPipeline:
    """Coordinates active chunk embedding generation, reuse, and PCA projection."""

    def __init__(
        self,
        doc_repo: DocumentStorageRepository,
        chunk_repo: ChunkStorageRepository,
        emb_repo: EmbeddingStorageRepository,
        model_manager: MiniLMEmbeddingModelManager,
    ) -> None:
        self.doc_repo = doc_repo
        self.chunk_repo = chunk_repo
        self.emb_repo = emb_repo
        self.model_manager = model_manager

    def generate_embeddings(
        self,
        config: EmbeddingConfig,
        document_id: Optional[str] = None,
        force_regenerate: bool = False,
    ) -> Dict[str, Any]:
        """
        Generate (or idempotently reuse) embeddings for all active, non-stale chunks
        (or for a specific document's active chunks).
        """
        try:
            config.validate()
        except ValueError as exc:
            raise EmbeddingPipelineError("INVALID_EMBEDDING_CONFIG", str(exc), 400) from exc

        chunks, _ = self.chunk_repo.list_chunks(
            page=1,
            page_size=2000,
            document_id=document_id,
            active_only=True,
        )
        if not chunks:
            raise EmbeddingPipelineError(
                "NO_ACTIVE_CHUNKS",
                "No active, non-stale chunks available for embedding generation.",
                404,
            )

        # Verify source documents are PROCESSED (never encode failed/OCR_REQUIRED docs)
        eligible_chunks: List[Dict[str, Any]] = []
        skipped_ineligible = 0
        for ch in chunks:
            doc = self.doc_repo.get_by_id(ch["document_id"])
            if not doc or doc["processing_status"] != "PROCESSED":
                skipped_ineligible += 1
                continue
            if not (ch.get("chunk_text") or "").strip():
                skipped_ineligible += 1
                continue
            eligible_chunks.append(ch)

        if not eligible_chunks:
            raise EmbeddingPipelineError(
                "NO_ELIGIBLE_CHUNKS",
                "No eligible chunks from PROCESSED documents found.",
                422,
            )

        try:
            model = self.model_manager.get_model(
                requested_device=config.device_preference
            )
            model_info = self.model_manager.get_model_info(load_if_needed=False)
        except EmbeddingModelError as exc:
            raise EmbeddingPipelineError(exc.code, exc.message, exc.status_code) from exc

        resolved_rev = model_info.get("resolved_revision") or config.model_revision
        effective_max_len = int(model_info.get("effective_max_seq_length", 256))
        norm_method = "l2" if config.normalize_embeddings else "none"
        now_iso = datetime.now(timezone.utc).isoformat()
        self.emb_repo.upsert_model_record(model_info, timestamp=now_iso)

        # Build exact embedding inputs & check token lengths before inference
        prepared: List[Dict[str, Any]] = []
        oversized_count = 0
        for ch in eligible_chunks:
            emb_input = build_embedding_input(
                chunk_text=ch["chunk_text"],
                contextual_heading=ch.get("contextual_heading"),
                input_mode=config.input_mode,
            )
            tok_count = count_encoded_tokens(model, emb_input)
            if tok_count > effective_max_len:
                oversized_count += 1
                raise EmbeddingPipelineError(
                    "CHUNK_EXCEEDS_MODEL_MAX_SEQ_LENGTH",
                    f"Chunk '{ch['chunk_id']}' requires {tok_count} tokens in '{config.input_mode}' mode, "
                    f"exceeding effective limit {effective_max_len}.",
                    422,
                )
            prepared.append(
                {
                    "chunk": ch,
                    "input_text": emb_input,
                    "input_hash": _hash_text(emb_input),
                    "encoded_token_count": tok_count,
                }
            )

        # Idempotency check against existing active embeddings
        existing_map = (
            {}
            if force_regenerate
            else self.emb_repo.get_active_embeddings_by_chunk(
                model_identifier=model_info["model_identifier"],
                model_revision=resolved_rev,
                input_mode=config.input_mode,
                input_format_version=INPUT_FORMAT_VERSION,
                normalization_method=norm_method,
            )
        )

        to_encode = []
        reused_items = []
        for item in prepared:
            ch = item["chunk"]
            prev = existing_map.get(ch["chunk_id"])
            if (
                prev is not None
                and prev["embedding_input_hash"] == item["input_hash"]
                and prev["chunk_content_hash"] == ch["chunk_content_hash"]
            ):
                reused_items.append((item, prev))
            else:
                to_encode.append(item)

        if not to_encode and not force_regenerate:
            return {
                "skipped_idempotent": True,
                "document_id": document_id,
                "model_identifier": model_info["model_identifier"],
                "model_revision": resolved_rev,
                "input_mode": config.input_mode,
                "total_eligible_chunks": len(prepared),
                "newly_encoded_chunks": 0,
                "reused_chunks": len(reused_items),
                "skipped_ineligible_chunks": skipped_ineligible,
                "embedding_dimension": int(model_info.get("embedding_dimension", 384)),
                "matrix_shape": [len(prepared), int(model_info.get("embedding_dimension", 384))],
                "inference_device": model_info["active_device"],
                "generation_latency_ms": 0.0,
                "storage_latency_ms": 0.0,
            }

        gen_start = time.perf_counter()
        encoded_vecs_by_chunk: Dict[str, np.ndarray] = {}
        encode_meta: Dict[str, Any] = {
            "device_used": model_info["active_device"],
            "latency_ms": 0.0,
        }
        if to_encode:
            vecs, encode_meta = encode_texts(
                manager=self.model_manager,
                texts=[x["input_text"] for x in to_encode],
                batch_size=config.batch_size,
                normalize_embeddings=config.normalize_embeddings,
                device_preference=config.device_preference,
                precision=config.precision,
                max_seq_length=effective_max_len,
            )
            for item, vec in zip(to_encode, vecs):
                encoded_vecs_by_chunk[item["chunk"]["chunk_id"]] = vec

        # Assemble final ordered matrix matching eligible chunk order
        ordered_vectors: List[np.ndarray] = []
        for item in prepared:
            cid = item["chunk"]["chunk_id"]
            if cid in encoded_vecs_by_chunk:
                ordered_vectors.append(encoded_vecs_by_chunk[cid])
            else:
                ordered_vectors.append(existing_map[cid]["_vector"])

        full_matrix = np.vstack(ordered_vectors).astype(np.float32)
        quality = validate_embedding_matrix(
            vectors=full_matrix,
            expected_count=len(prepared),
            expected_dim=int(model_info.get("embedding_dimension", 384)),
            normalized=config.normalize_embeddings,
            oversized_input_count=oversized_count,
        )
        if not quality.passed:
            raise EmbeddingPipelineError(
                "EMBEDDING_QUALITY_FAILED",
                f"Embedding validation failed: {'; '.join(quality.warnings)}",
                500,
            )

        gen_ms = round((time.perf_counter() - gen_start) * 1000, 3)

        run_sig = (
            f"{model_info['model_identifier']}|{resolved_rev}|{config.input_mode}|"
            f"{INPUT_FORMAT_VERSION}|{norm_method}|{document_id or 'corpus'}|"
            f"{','.join(p['input_hash'][:8] for p in prepared)}"
        )
        run_id = f"erun_{hashlib.sha256(run_sig.encode('utf-8')).hexdigest()[:16]}"
        npy_rel = f"runs/{run_id}.npy"
        per_chunk_ms = round(
            encode_meta["latency_ms"] / max(len(to_encode), 1), 4
        )

        records: List[ChunkEmbeddingRecord] = []
        for row_idx, item in enumerate(prepared):
            ch = item["chunk"]
            vec = full_matrix[row_idx]
            norm_val = float(np.linalg.norm(vec))
            emb_id = _deterministic_embedding_id(
                chunk_id=ch["chunk_id"],
                model_revision=resolved_rev,
                input_hash=item["input_hash"],
                input_mode=config.input_mode,
            )
            is_reused = ch["chunk_id"] not in encoded_vecs_by_chunk
            records.append(
                ChunkEmbeddingRecord(
                    embedding_id=emb_id,
                    run_id=run_id,
                    chunk_id=ch["chunk_id"],
                    document_id=ch["document_id"],
                    policy_id=ch.get("policy_id"),
                    model_identifier=model_info["model_identifier"],
                    model_revision=resolved_rev,
                    tokenizer_revision=ch["tokenizer_revision"],
                    embedding_dimension=int(full_matrix.shape[1]),
                    embedding_dtype="float32",
                    embedding_vector_bytes=encode_vector_le_f32(vec),
                    embedding_input_hash=item["input_hash"],
                    chunk_content_hash=ch["chunk_content_hash"],
                    input_format_version=INPUT_FORMAT_VERSION,
                    input_mode=config.input_mode,
                    normalization_method=norm_method,
                    vector_norm=round(norm_val, 6),
                    encoded_token_count=item["encoded_token_count"],
                    inference_device=encode_meta["device_used"],
                    inference_latency=0.0 if is_reused else per_chunk_ms,
                    embedding_version=EMBEDDING_VERSION,
                    artifact_rel_path=npy_rel,
                    row_index=row_idx,
                    is_active=True,
                    is_stale=False,
                    created_at=now_iso,
                )
            )

        store_start = time.perf_counter()
        run_record = {
            "run_id": run_id,
            "model_identifier": model_info["model_identifier"],
            "model_revision": resolved_rev,
            "tokenizer_revision": prepared[0]["chunk"]["tokenizer_revision"],
            "input_mode": config.input_mode,
            "input_format_version": INPUT_FORMAT_VERSION,
            "normalization_method": norm_method,
            "embedding_dtype": "float32",
            "embedding_dimension": int(full_matrix.shape[1]),
            "batch_size": config.batch_size,
            "inference_device": encode_meta["device_used"],
            "total_chunks": len(prepared),
            "newly_encoded_chunks": len(to_encode),
            "reused_chunks": len(reused_items),
            "quality_passed": quality.passed,
            "quality_report": asdict(quality),
            "generation_latency_ms": gen_ms,
            "storage_latency_ms": 0.0,
            "created_at": now_iso,
        }
        self.emb_repo.save_embedding_run(
            run_record=run_record,
            records=records,
            matrix=full_matrix,
            target_chunk_ids=[p["chunk"]["chunk_id"] for p in prepared],
            deactivate_all_other_spaces=(document_id is None),
        )
        store_ms = round((time.perf_counter() - store_start) * 1000, 3)
        with self.emb_repo._connect() as conn:
            conn.execute(
                "UPDATE embedding_runs SET storage_latency_ms = ? WHERE run_id = ?",
                (store_ms, run_id),
            )
        self.emb_repo.cleanup_orphaned_artifacts()

        return {
            "skipped_idempotent": False,
            "run_id": run_id,
            "document_id": document_id,
            "model_identifier": model_info["model_identifier"],
            "model_revision": resolved_rev,
            "input_mode": config.input_mode,
            "total_eligible_chunks": len(prepared),
            "newly_encoded_chunks": len(to_encode),
            "reused_chunks": len(reused_items),
            "skipped_ineligible_chunks": skipped_ineligible,
            "embedding_dimension": int(full_matrix.shape[1]),
            "matrix_shape": [int(full_matrix.shape[0]), int(full_matrix.shape[1])],
            "inference_device": encode_meta["device_used"],
            "quality_report": asdict(quality),
            "generation_latency_ms": gen_ms,
            "storage_latency_ms": store_ms,
        }

    def compute_pca_2d_projection(self) -> Dict[str, Any]:
        """
        Compute exact 2D PCA projection on active corpus vectors using NumPy SVD.
        Handles insufficient datasets (< 3 vectors) safely without fabricating points.
        """
        meta, matrix = self.emb_repo.get_active_corpus_vectors()
        n = len(meta)
        if n < 3:
            return {
                "available": False,
                "reason": (
                    f"At least 3 active embeddings are required for meaningful 2D PCA projection (found {n})."
                ),
                "total_points": n,
                "explained_variance_ratio": [],
                "cumulative_explained_variance": 0.0,
                "points": [],
            }

        centered = matrix.astype(np.float64) - np.mean(matrix.astype(np.float64), axis=0, keepdims=True)
        _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
        coords_2d = centered @ vt[:2].T

        explained_var = (singular_values ** 2) / max(n - 1, 1)
        total_var = float(np.sum(explained_var))
        ratios = (
            [round(float(explained_var[0] / total_var), 6), round(float(explained_var[1] / total_var), 6)]
            if total_var > 0
            else [0.0, 0.0]
        )

        points: List[Dict[str, Any]] = []
        for idx, m in enumerate(meta):
            points.append(
                {
                    **m,
                    "x": round(float(coords_2d[idx, 0]), 6),
                    "y": round(float(coords_2d[idx, 1]), 6),
                }
            )

        return {
            "available": True,
            "reason": None,
            "total_points": n,
            "explained_variance_ratio": ratios,
            "cumulative_explained_variance": round(sum(ratios), 6),
            "note": (
                "2D PCA projection compresses 384 dimensions down to 2 axes, losing substantial "
                "information. Visible proximity does not prove retrieval accuracy."
            ),
            "points": points,
        }

