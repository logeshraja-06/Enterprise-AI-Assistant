"""End-to-end Phase 3 Chunking Pipeline, Preview, and Strategy Comparison."""

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import statistics
import time
from typing import Any, Dict, List, Optional

from ai.chunking.models import (
    CHUNKING_VERSION,
    ChunkConfig,
    ChunkQualityReport,
    ChunkRecord,
    DraftChunk,
)
from ai.chunking.quality import validate_chunk_set
from ai.chunking.storage import ChunkStorageRepository
from ai.chunking.strategies.base import UnitSpan, build_canonical_unit_spans
from ai.chunking.strategies.fixed_size import chunk_fixed_size
from ai.chunking.strategies.recursive import chunk_recursive
from ai.chunking.strategies.structure_aware import chunk_structure_aware
from ai.chunking.tokenizer import MiniLMTokenizerManager
from ai.ingestion.storage import DocumentStorageRepository


class ChunkingPipelineError(Exception):
    """Structured error raised during Phase 3 chunk generation."""

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def _config_hash(config: ChunkConfig) -> str:
    raw = (
        f"{config.strategy}|{config.chunk_size_tokens}|{config.chunk_overlap_tokens}|"
        f"{config.min_chunk_tokens}|{config.max_encoded_sequence_length}|{CHUNKING_VERSION}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _deterministic_chunk_id(
    document_id: str,
    document_content_hash: str,
    config_hash: str,
    chunk_index: int,
    char_offsets: List[Dict[str, Any]],
) -> str:
    span_sig = (
        f"{char_offsets[0]['global_char_start']}:{char_offsets[-1]['global_char_end']}"
        if char_offsets
        else "empty"
    )
    raw = f"{document_id}|{document_content_hash[:16]}|{config_hash}|{chunk_index}|{span_sig}"
    return f"chk_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]}"


def _dispatch_strategy(
    full_text: str,
    unit_spans: List[UnitSpan],
    config: ChunkConfig,
    tokenizer: MiniLMTokenizerManager,
    policy_id: Optional[str],
    policy_title: Optional[str],
) -> List[DraftChunk]:
    if config.strategy == "fixed_size":
        return chunk_fixed_size(
            full_text, unit_spans, config, tokenizer, policy_id, policy_title
        )
    if config.strategy == "recursive":
        return chunk_recursive(
            full_text, unit_spans, config, tokenizer, policy_id, policy_title
        )
    if config.strategy == "structure_aware":
        return chunk_structure_aware(
            full_text, unit_spans, config, tokenizer, policy_id, policy_title
        )
    raise ChunkingPipelineError(
        "INVALID_STRATEGY",
        f"Unsupported chunking strategy '{config.strategy}'.",
        status_code=400,
    )


class DocumentChunkingPipeline:
    """Coordinates tokenization, chunking strategies, quality validation, and SQLite storage."""

    def __init__(
        self,
        doc_repo: DocumentStorageRepository,
        chunk_repo: ChunkStorageRepository,
        tokenizer_manager: MiniLMTokenizerManager,
    ) -> None:
        self.doc_repo = doc_repo
        self.chunk_repo = chunk_repo
        self.tokenizer = tokenizer_manager

    def _build_chunk_records(
        self,
        document_id: str,
        policy_id: Optional[str],
        policy_title: Optional[str],
        policy_version: Optional[str],
        preprocessing_version: str,
        document_content_hash: str,
        config: ChunkConfig,
        drafts: List[DraftChunk],
    ) -> List[ChunkRecord]:
        tok_info = self.tokenizer.get_info()
        cfg_h = _config_hash(config)
        now_iso = datetime.now(timezone.utc).isoformat()

        chunk_ids = [
            _deterministic_chunk_id(
                document_id=document_id,
                document_content_hash=document_content_hash,
                config_hash=cfg_h,
                chunk_index=d.chunk_index,
                char_offsets=d.source_character_offsets,
            )
            for d in drafts
        ]

        records: List[ChunkRecord] = []
        for idx, d in enumerate(drafts):
            token_count = self.tokenizer.count_tokens(
                d.chunk_text, add_special_tokens=False
            )
            # Compute encoded length with contextual heading + [CLS]/[SEP]
            encoded_input = (
                f"{d.contextual_heading}\n{d.chunk_text}"
                if d.contextual_heading
                else d.chunk_text
            )
            encoded_count = self.tokenizer.count_tokens(
                encoded_input, add_special_tokens=True
            )
            chunk_hash = hashlib.sha256(d.chunk_text.encode("utf-8")).hexdigest()

            records.append(
                ChunkRecord(
                    chunk_id=chunk_ids[idx],
                    document_id=document_id,
                    policy_id=policy_id,
                    policy_title=policy_title,
                    policy_version=policy_version,
                    chunk_index=d.chunk_index,
                    chunking_strategy=config.strategy,
                    chunking_version=CHUNKING_VERSION,
                    tokenizer_identifier=tok_info["model_identifier"],
                    tokenizer_revision=tok_info["tokenizer_revision"],
                    preprocessing_version=preprocessing_version,
                    document_content_hash=document_content_hash,
                    chunk_content_hash=chunk_hash,
                    chunk_text=d.chunk_text,
                    contextual_heading=d.contextual_heading,
                    section_heading=d.section_heading,
                    source_unit_ids=d.source_unit_ids,
                    source_page_numbers=d.source_page_numbers,
                    source_character_offsets=d.source_character_offsets,
                    character_count=len(d.chunk_text),
                    word_count=len(d.chunk_text.split()),
                    token_count=token_count,
                    encoded_token_count=encoded_count,
                    overlap_token_count=d.overlap_token_count,
                    previous_chunk_id=chunk_ids[idx - 1] if idx > 0 else None,
                    next_chunk_id=chunk_ids[idx + 1] if idx + 1 < len(chunk_ids) else None,
                    quality_warnings=list(d.strategy_notes),
                    is_active=True,
                    created_at=now_iso,
                )
            )
        return records

    def chunk_document(
        self,
        document_id: str,
        config: ChunkConfig,
        force_regenerate: bool = False,
    ) -> Dict[str, Any]:
        """Generate and persist chunks for a single PROCESSED document."""
        try:
            config.validate()
        except ValueError as exc:
            raise ChunkingPipelineError("INVALID_CHUNK_CONFIG", str(exc), 400) from exc

        doc = self.doc_repo.get_by_id(document_id)
        if not doc:
            raise ChunkingPipelineError(
                "RESOURCE_NOT_FOUND", f"Document '{document_id}' was not found.", 404
            )
        if doc["processing_status"] != "PROCESSED":
            raise ChunkingPipelineError(
                "DOCUMENT_NOT_PROCESSED",
                f"Document '{document_id}' has status '{doc['processing_status']}' and cannot be chunked.",
                422,
            )

        units = self.doc_repo.get_document_units(document_id)
        full_text, unit_spans = build_canonical_unit_spans(units)
        if not full_text.strip():
            raise ChunkingPipelineError(
                "EMPTY_DOCUMENT_TEXT",
                f"Document '{document_id}' has no cleaned text to chunk.",
                422,
            )

        tok_info = self.tokenizer.get_info()
        cfg_h = _config_hash(config)

        if not force_regenerate:
            existing_run = self.chunk_repo.get_matching_active_run(
                document_id=document_id,
                document_content_hash=doc["sha256"],
                config_hash=cfg_h,
                tokenizer_revision=tok_info["tokenizer_revision"],
            )
            if existing_run:
                return {
                    "document_id": document_id,
                    "policy_id": doc["policy_id"],
                    "skipped_idempotent": True,
                    "run_id": existing_run["run_id"],
                    "strategy": existing_run["strategy"],
                    "total_chunks": existing_run["total_chunks"],
                    "source_coverage_ratio": existing_run["source_coverage_ratio"],
                    "quality_passed": bool(existing_run["quality_passed"]),
                    "generation_time_ms": 0.0,
                    "storage_time_ms": 0.0,
                }

        gen_start = time.perf_counter()
        drafts = _dispatch_strategy(
            full_text=full_text,
            unit_spans=unit_spans,
            config=config,
            tokenizer=self.tokenizer,
            policy_id=doc["policy_id"],
            policy_title=doc["policy_title"],
        )
        records = self._build_chunk_records(
            document_id=document_id,
            policy_id=doc["policy_id"],
            policy_title=doc["policy_title"],
            policy_version=doc["policy_version"],
            preprocessing_version=doc["preprocessing_version"],
            document_content_hash=doc["sha256"],
            config=config,
            drafts=drafts,
        )
        quality: ChunkQualityReport = validate_chunk_set(
            document_id=document_id,
            source_full_text=full_text,
            unit_spans=unit_spans,
            chunks=records,
            config=config,
        )
        gen_ms = round((time.perf_counter() - gen_start) * 1000, 3)

        doc_hash = doc["sha256"]
        tok_rev = tok_info["tokenizer_revision"]
        run_sig = f"{document_id}|{doc_hash}|{cfg_h}|{tok_rev}".encode("utf-8")
        run_id = f"run_{hashlib.sha256(run_sig).hexdigest()[:16]}"
        store_start = time.perf_counter()
        now_iso = datetime.now(timezone.utc).isoformat()
        run_record = {
            "run_id": run_id,
            "document_id": document_id,
            "strategy": config.strategy,
            "chunk_size_tokens": config.chunk_size_tokens,
            "chunk_overlap_tokens": config.chunk_overlap_tokens,
            "min_chunk_tokens": config.min_chunk_tokens,
            "max_encoded_sequence_length": config.max_encoded_sequence_length,
            "chunking_version": CHUNKING_VERSION,
            "tokenizer_identifier": tok_info["model_identifier"],
            "tokenizer_revision": tok_info["tokenizer_revision"],
            "preprocessing_version": doc["preprocessing_version"],
            "document_content_hash": doc["sha256"],
            "config_hash": cfg_h,
            "total_chunks": len(records),
            "source_coverage_ratio": quality.source_coverage_ratio,
            "quality_passed": quality.passed,
            "quality_report": asdict(quality),
            "generation_time_ms": gen_ms,
            "storage_time_ms": 0.0,
            "created_at": now_iso,
        }
        # Measure storage latency cleanly
        self.chunk_repo.save_chunk_run(run_record, records)
        store_ms = round((time.perf_counter() - store_start) * 1000, 3)
        # Update stored storage_time_ms for accurate reporting
        with self.chunk_repo._connect() as conn:
            conn.execute(
                "UPDATE chunk_runs SET storage_time_ms = ? WHERE run_id = ?",
                (store_ms, run_id),
            )

        return {
            "document_id": document_id,
            "policy_id": doc["policy_id"],
            "skipped_idempotent": False,
            "run_id": run_id,
            "strategy": config.strategy,
            "total_chunks": len(records),
            "source_coverage_ratio": quality.source_coverage_ratio,
            "quality_passed": quality.passed,
            "quality_report": asdict(quality),
            "generation_time_ms": gen_ms,
            "storage_time_ms": store_ms,
        }

    def generate_for_corpus(
        self,
        config: ChunkConfig,
        document_ids: Optional[List[str]] = None,
        force_regenerate: bool = False,
    ) -> Dict[str, Any]:
        """Generate chunks across specified documents or all PROCESSED documents."""
        try:
            config.validate()
        except ValueError as exc:
            raise ChunkingPipelineError("INVALID_CHUNK_CONFIG", str(exc), 400) from exc

        if document_ids:
            target_ids = document_ids
        else:
            docs, _ = self.doc_repo.list_documents(
                page=1, page_size=500, status="PROCESSED"
            )
            target_ids = [d["document_id"] for d in docs]

        total_start = time.perf_counter()
        results: List[Dict[str, Any]] = []
        newly_chunked = 0
        skipped_idempotent = 0
        total_chunks_active = 0

        for doc_id in target_ids:
            outcome = self.chunk_document(
                document_id=doc_id,
                config=config,
                force_regenerate=force_regenerate,
            )
            if outcome["skipped_idempotent"]:
                skipped_idempotent += 1
            else:
                newly_chunked += 1
            total_chunks_active += outcome["total_chunks"]
            results.append(outcome)

        total_ms = round((time.perf_counter() - total_start) * 1000, 3)
        return {
            "strategy": config.strategy,
            "config": config.to_dict(),
            "processed_documents": len(target_ids),
            "newly_chunked_documents": newly_chunked,
            "skipped_idempotent_documents": skipped_idempotent,
            "total_chunks": total_chunks_active,
            "total_time_ms": total_ms,
            "documents": results,
        }

    def preview_text(
        self,
        text: str,
        config: ChunkConfig,
        title: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Stateless Chunking Playground preview. Never modifies SQLite or persisted chunks.
        """
        try:
            config.validate()
        except ValueError as exc:
            raise ChunkingPipelineError("INVALID_CHUNK_CONFIG", str(exc), 400) from exc

        normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
        if not normalized:
            raise ChunkingPipelineError(
                "EMPTY_PREVIEW_TEXT", "Preview input text cannot be empty.", 400
            )

        started = time.perf_counter()
        fake_units = [
            {
                "unit_index": 0,
                "unit_type": "paragraph",
                "page_number": None,
                "section_title": title or "Playground Input",
                "line_start": 1,
                "line_end": len(normalized.splitlines()),
                "cleaned_text": normalized,
            }
        ]
        full_text, unit_spans = build_canonical_unit_spans(fake_units)
        drafts = _dispatch_strategy(
            full_text=full_text,
            unit_spans=unit_spans,
            config=config,
            tokenizer=self.tokenizer,
            policy_id=None,
            policy_title=title,
        )
        records = self._build_chunk_records(
            document_id="preview_only",
            policy_id=None,
            policy_title=title,
            policy_version=None,
            preprocessing_version="playground",
            document_content_hash=hashlib.sha256(full_text.encode("utf-8")).hexdigest(),
            config=config,
            drafts=drafts,
        )
        quality = validate_chunk_set(
            document_id="preview_only",
            source_full_text=full_text,
            unit_spans=unit_spans,
            chunks=records,
            config=config,
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)

        return {
            "preview_only": True,
            "persisted": False,
            "strategy": config.strategy,
            "config": config.to_dict(),
            "source_text": full_text,
            "source_char_count": len(full_text),
            "source_word_count": len(full_text.split()),
            "source_token_count": self.tokenizer.count_tokens(
                full_text, add_special_tokens=False
            ),
            "latency_ms": elapsed_ms,
            "quality": asdict(quality),
            "chunks": [asdict(c) for c in records],
        }

    def compare_strategies(
        self,
        chunk_size_tokens: int = 200,
        chunk_overlap_tokens: int = 30,
        min_chunk_tokens: int = 40,
        document_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Compare fixed_size, recursive, and structure_aware across one document
        or the entire PROCESSED corpus without overwriting active SQLite chunks.
        """
        if document_id:
            doc = self.doc_repo.get_by_id(document_id)
            if not doc:
                raise ChunkingPipelineError(
                    "RESOURCE_NOT_FOUND", f"Document '{document_id}' was not found.", 404
                )
            docs = [doc]
        else:
            docs, _ = self.doc_repo.list_documents(
                page=1, page_size=500, status="PROCESSED"
            )

        if not docs:
            raise ChunkingPipelineError(
                "NO_PROCESSED_DOCUMENTS",
                "No PROCESSED documents available to compare.",
                404,
            )

        tok_info = self.tokenizer.get_info()
        effective_max = tok_info["embedding_effective_max_length"]
        total_start = time.perf_counter()
        strategy_summaries: List[Dict[str, Any]] = []

        for strat in ("fixed_size", "recursive", "structure_aware"):
            cfg = ChunkConfig(
                strategy=strat,
                chunk_size_tokens=chunk_size_tokens,
                chunk_overlap_tokens=chunk_overlap_tokens,
                min_chunk_tokens=min_chunk_tokens,
                max_encoded_sequence_length=effective_max,
            )
            try:
                cfg.validate()
            except ValueError as exc:
                raise ChunkingPipelineError("INVALID_CHUNK_CONFIG", str(exc), 400) from exc

            strat_start = time.perf_counter()
            all_token_counts: List[int] = []
            total_overlap_dup = 0
            total_violations = 0
            total_missing_spans = 0
            all_warnings: List[str] = []
            coverages: List[float] = []
            per_doc: List[Dict[str, Any]] = []

            for doc in docs:
                units = self.doc_repo.get_document_units(doc["document_id"])
                full_text, unit_spans = build_canonical_unit_spans(units)
                d_start = time.perf_counter()
                drafts = _dispatch_strategy(
                    full_text=full_text,
                    unit_spans=unit_spans,
                    config=cfg,
                    tokenizer=self.tokenizer,
                    policy_id=doc["policy_id"],
                    policy_title=doc["policy_title"],
                )
                records = self._build_chunk_records(
                    document_id=doc["document_id"],
                    policy_id=doc["policy_id"],
                    policy_title=doc["policy_title"],
                    policy_version=doc["policy_version"],
                    preprocessing_version=doc["preprocessing_version"],
                    document_content_hash=doc["sha256"],
                    config=cfg,
                    drafts=drafts,
                )
                q = validate_chunk_set(
                    document_id=doc["document_id"],
                    source_full_text=full_text,
                    unit_spans=unit_spans,
                    chunks=records,
                    config=cfg,
                )
                d_ms = round((time.perf_counter() - d_start) * 1000, 3)

                all_token_counts.extend(c.token_count for c in records)
                total_overlap_dup += q.overlap_duplicated_tokens
                total_violations += q.token_limit_violations
                total_missing_spans += len(q.missing_source_spans)
                coverages.append(q.source_coverage_ratio)
                all_warnings.extend(q.warnings)
                per_doc.append(
                    {
                        "document_id": doc["document_id"],
                        "policy_id": doc["policy_id"],
                        "filename": doc["original_filename"],
                        "chunk_count": q.total_chunks,
                        "min_tokens": q.min_tokens,
                        "max_tokens": q.max_tokens,
                        "avg_tokens": q.avg_tokens,
                        "median_tokens": q.median_tokens,
                        "overlap_duplicated_tokens": q.overlap_duplicated_tokens,
                        "source_coverage_ratio": q.source_coverage_ratio,
                        "token_limit_violations": q.token_limit_violations,
                        "warning_count": len(q.warnings),
                        "generation_time_ms": d_ms,
                    }
                )

            strat_ms = round((time.perf_counter() - strat_start) * 1000, 3)
            strategy_summaries.append(
                {
                    "strategy": strat,
                    "total_documents": len(docs),
                    "total_chunks": len(all_token_counts),
                    "min_tokens": min(all_token_counts) if all_token_counts else 0,
                    "max_tokens": max(all_token_counts) if all_token_counts else 0,
                    "avg_tokens": round(statistics.mean(all_token_counts), 2)
                    if all_token_counts
                    else 0.0,
                    "median_tokens": round(float(statistics.median(all_token_counts)), 2)
                    if all_token_counts
                    else 0.0,
                    "overlap_duplicated_tokens": total_overlap_dup,
                    "average_source_coverage_ratio": round(statistics.mean(coverages), 4)
                    if coverages
                    else 0.0,
                    "token_limit_violations": total_violations,
                    "missing_source_spans": total_missing_spans,
                    "warning_count": len(all_warnings),
                    "generation_time_ms": strat_ms,
                    "per_document": per_doc,
                }
            )

        return {
            "compared_documents": len(docs),
            "config": {
                "chunk_size_tokens": chunk_size_tokens,
                "chunk_overlap_tokens": chunk_overlap_tokens,
                "min_chunk_tokens": min_chunk_tokens,
                "max_encoded_sequence_length": effective_max,
            },
            "total_comparison_time_ms": round(
                (time.perf_counter() - total_start) * 1000, 3
            ),
            "strategies": strategy_summaries,
        }
