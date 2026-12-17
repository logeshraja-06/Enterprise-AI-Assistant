"""Configuration and embedding-space identity definitions for Phase 5 retrieval."""

from dataclasses import dataclass
import hashlib
from typing import Optional

from ai.embeddings.config import (
    DEFAULT_EMBEDDING_MODEL_ID,
    EXPECTED_EMBEDDING_DIM,
    EXPECTED_MAX_SEQ_LENGTH,
    INPUT_FORMAT_VERSION,
    PINNED_MODEL_REVISION,
)

INDEX_SCHEMA_VERSION = "5.0.0"
DEFAULT_CHROMA_DISTANCE_SPACE = "cosine"
DEFAULT_TOP_K = 5
MIN_TOP_K = 1
MAX_TOP_K = 20
MAX_QUERY_CHARS = 1500
DEFAULT_UPSERT_BATCH_SIZE = 32


@dataclass(frozen=True)
class RetrievalConfig:
    """Configuration for ChromaDB HNSW collection and semantic search."""

    model_identifier: str = DEFAULT_EMBEDDING_MODEL_ID
    model_revision: str = PINNED_MODEL_REVISION
    embedding_dimension: int = EXPECTED_EMBEDDING_DIM
    normalization_method: str = "l2"
    input_format_version: str = INPUT_FORMAT_VERSION
    input_mode: str = "heading_plus_text"
    chunking_strategy: str = "structure_aware"
    index_schema_version: str = INDEX_SCHEMA_VERSION
    distance_space: str = DEFAULT_CHROMA_DISTANCE_SPACE
    hnsw_ef_construction: int = 100
    hnsw_ef_search: int = 64
    hnsw_max_neighbors: int = 16
    upsert_batch_size: int = DEFAULT_UPSERT_BATCH_SIZE
    default_top_k: int = DEFAULT_TOP_K
    max_top_k: int = MAX_TOP_K
    max_seq_length: int = EXPECTED_MAX_SEQ_LENGTH
    device_preference: str = "auto"

    def collection_name(self, prefix: str = "nexora_policies") -> str:
        """
        Build a deterministic, versioned ChromaDB collection name (3..63 chars)
        bound strictly to the compatible embedding space.
        """
        sig = (
            f"{self.model_identifier}|{self.model_revision}|{self.embedding_dimension}|"
            f"{self.normalization_method}|{self.input_format_version}|{self.input_mode}|"
            f"{self.chunking_strategy}|{self.index_schema_version}|{self.distance_space}"
        )
        short_hash = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:12]
        slug = f"{prefix}_{self.chunking_strategy[:10]}_{short_hash}"
        return slug[:63]

    def space_metadata(self) -> dict:
        """ChromaDB-serializable primitive metadata describing the embedding space."""
        return {
            "model_identifier": self.model_identifier,
            "model_revision": self.model_revision,
            "embedding_dimension": int(self.embedding_dimension),
            "normalization_method": self.normalization_method,
            "input_format_version": self.input_format_version,
            "input_mode": self.input_mode,
            "chunking_strategy": self.chunking_strategy,
            "index_schema_version": self.index_schema_version,
            "distance_space": self.distance_space,
        }


def validate_top_k(top_k: int, max_top_k: int = MAX_TOP_K) -> int:
    if not isinstance(top_k, int) or top_k < MIN_TOP_K or top_k > max_top_k:
        raise ValueError(f"top_k must be an integer between {MIN_TOP_K} and {max_top_k}.")
    return top_k


def validate_similarity_threshold(threshold: Optional[float]) -> Optional[float]:
    if threshold is None:
        return None
    val = float(threshold)
    if val < -1.0 or val > 1.0:
        raise ValueError("similarity_threshold must be between -1.0 and 1.0.")
    return val

