"""Typed data structures for Phase 5 retrieval, synchronization, and evaluation."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class RetrievalCandidate:
    """Single ranked retrieved chunk resolved with authoritative SQLite metadata."""

    rank: int
    embedding_id: str
    chunk_id: str
    document_id: str
    policy_id: Optional[str]
    policy_title: Optional[str]
    policy_version: Optional[str]
    category: Optional[str]
    section_heading: Optional[str]
    source_page_numbers: List[int]
    chunk_index: int
    chunk_text: str
    cosine_similarity: float
    cosine_distance: float
    dot_product: float
    euclidean_distance: float
    chunk_content_hash: str
    embedding_input_hash: str
    model_revision: str
    input_format_version: str
    vector_norm: float
    validated_against_sqlite: bool = True


@dataclass
class SyncJobRecord:
    """Durable synchronization job tracking SQLite <-> ChromaDB reconciliation."""

    job_id: str
    job_type: str
    document_id: Optional[str]
    collection_name: str
    status: str  # pending, running, completed, failed
    attempts: int
    upserted_count: int
    deleted_count: int
    skipped_count: int
    error_message: Optional[str]
    created_at: str
    updated_at: str
    completed_at: Optional[str] = None

