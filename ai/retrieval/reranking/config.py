"""Configuration & pinned metadata for the Phase 8 lightweight Cross-Encoder reranker."""

from dataclasses import dataclass

DEFAULT_RERANKER_MODEL_ID = "cross-encoder/ms-marco-MiniLM-L6-v2"
PINNED_RERANKER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
DEFAULT_RERANKER_LICENSE = "apache-2.0"
DEFAULT_RERANKER_MAX_LENGTH = 512
DEFAULT_RERANKER_BATCH_SIZE = 16
DEFAULT_RERANK_CANDIDATE_LIMIT = 15


@dataclass(frozen=True)
class RerankerConfig:
    model_id: str = DEFAULT_RERANKER_MODEL_ID
    revision: str = PINNED_RERANKER_REVISION
    license: str = DEFAULT_RERANKER_LICENSE
    max_length: int = DEFAULT_RERANKER_MAX_LENGTH
    batch_size: int = DEFAULT_RERANKER_BATCH_SIZE
    candidate_limit: int = DEFAULT_RERANK_CANDIDATE_LIMIT
    device_preference: str = "cpu"  # Default evaluated cleanly via CPU vs CUDA benchmark
    trust_remote_code: bool = False

    def validate(self) -> "RerankerConfig":
        if not (64 <= self.max_length <= 512):
            raise ValueError(f"Reranker max_length must be in [64, 512]; got {self.max_length}.")
        if not (1 <= self.batch_size <= 64):
            raise ValueError(f"Reranker batch_size must be in [1, 64]; got {self.batch_size}.")
        if not (1 <= self.candidate_limit <= 30):
            raise ValueError(f"Reranker candidate_limit must be in [1, 30]; got {self.candidate_limit}.")
        if self.device_preference.lower() not in ("auto", "cpu", "cuda"):
            raise ValueError(f"Invalid reranker device_preference: {self.device_preference}")
        return self

