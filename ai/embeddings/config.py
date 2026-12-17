"""Configuration constants and runtime settings for Phase 4 embeddings."""

from dataclasses import dataclass
from typing import Literal

EMBEDDING_VERSION = "4.0.0"
INPUT_FORMAT_VERSION = "1.0.0"
DEFAULT_EMBEDDING_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
# Matches Phase 3 resolved tokenizer revision
PINNED_MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
EXPECTED_EMBEDDING_DIM = 384
EXPECTED_MAX_SEQ_LENGTH = 256
DEFAULT_BATCH_SIZE = 16
VALID_DEVICES = ("auto", "cpu", "cuda")
VALID_INPUT_MODES = ("heading_plus_text", "text_only")
VALID_PRECISIONS = ("float32", "float16")


@dataclass
class EmbeddingConfig:
    """Validated runtime configuration for embedding generation."""

    model_identifier: str = DEFAULT_EMBEDDING_MODEL_ID
    model_revision: str = PINNED_MODEL_REVISION
    device_preference: Literal["auto", "cpu", "cuda"] = "auto"
    batch_size: int = DEFAULT_BATCH_SIZE
    input_mode: Literal["heading_plus_text", "text_only"] = "heading_plus_text"
    normalize_embeddings: bool = True
    precision: Literal["float32", "float16"] = "float32"
    max_seq_length: int = EXPECTED_MAX_SEQ_LENGTH

    def validate(self) -> None:
        if self.device_preference not in VALID_DEVICES:
            raise ValueError(
                f"Invalid device_preference '{self.device_preference}'. "
                f"Choose from: {', '.join(VALID_DEVICES)}."
            )
        if self.input_mode not in VALID_INPUT_MODES:
            raise ValueError(
                f"Invalid input_mode '{self.input_mode}'. "
                f"Choose from: {', '.join(VALID_INPUT_MODES)}."
            )
        if self.precision not in VALID_PRECISIONS:
            raise ValueError(
                f"Invalid precision '{self.precision}'. Choose from: {', '.join(VALID_PRECISIONS)}."
            )
        if self.batch_size < 1 or self.batch_size > 128:
            raise ValueError("batch_size must be between 1 and 128.")
        if self.max_seq_length < 16 or self.max_seq_length > 512:
            raise ValueError("max_seq_length must be between 16 and 512.")

