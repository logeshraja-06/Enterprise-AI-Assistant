"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    """Typed runtime configuration for the Phase 1 FastAPI backend."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = Field(default="Enterprise AI Company Policy Assistant")
    app_version: str = Field(default="0.1.0")
    app_phase: str = Field(default="Phase 1 - Project Foundation")
    environment: str = Field(default="development")
    debug: bool = Field(default=True)
    log_level: str = Field(default="INFO")

    host: str = Field(default="127.0.0.1")
    port: int = Field(default=8000)
    cors_origins_raw: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173",
        alias="CORS_ORIGINS",
    )

    # Phase 2 Document Ingestion Limits & Storage Overrides
    max_upload_file_size_mb: int = Field(default=20, ge=1, le=200)
    max_upload_batch_size: int = Field(default=20, ge=1, le=100)
    storage_dir_override: str = Field(default="", alias="STORAGE_DIR_OVERRIDE")

    # Phase 3 Tokenization & Chunking Defaults
    tokenizer_model_id: str = Field(default="sentence-transformers/all-MiniLM-L6-v2")
    default_chunk_strategy: str = Field(default="structure_aware")
    default_chunk_size_tokens: int = Field(default=200, ge=10, le=254)
    default_chunk_overlap_tokens: int = Field(default=30, ge=0, le=253)
    default_min_chunk_tokens: int = Field(default=40, ge=1, le=254)
    max_tokenize_input_chars: int = Field(default=50000, ge=100, le=200000)
    max_chunk_batch_documents: int = Field(default=50, ge=1, le=500)

    # Phase 4 Pretrained Embedding & PyTorch Inference Settings
    embedding_model_id: str = Field(default="sentence-transformers/all-MiniLM-L6-v2")
    embedding_device_preference: str = Field(default="auto")
    embedding_batch_size: int = Field(default=16, ge=1, le=128)
    embedding_input_mode: str = Field(default="heading_plus_text")
    max_encode_batch_size: int = Field(default=64, ge=1, le=128)
    max_encode_input_chars: int = Field(default=8000, ge=100, le=20000)

    # Phase 5 ChromaDB Vector Database & Retrieval Settings
    default_top_k: int = Field(default=5, ge=1, le=20)
    max_top_k: int = Field(default=20, ge=1, le=50)
    max_query_chars: int = Field(default=1500, ge=50, le=5000)

    # Phase 6 Local LLM Runtime & Streaming Settings (Localhost Ollama only)
    ollama_base_url: str = Field(default="http://127.0.0.1:11434")
    llm_default_model: str = Field(default="qwen2.5:3b")
    llm_request_timeout_seconds: float = Field(default=120.0, ge=10.0, le=600.0)
    llm_default_keep_alive: str = Field(default="5m")
    llm_default_context_length: int = Field(default=4096, ge=512, le=32768)
    llm_default_max_tokens: int = Field(default=512, ge=16, le=4096)
    llm_default_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_max_concurrent: int = Field(default=1, ge=1, le=2)

    @property
    def max_upload_file_size_bytes(self) -> int:
        return self.max_upload_file_size_mb * 1024 * 1024

    @property
    def cors_origins(self) -> List[str]:
        """Parse comma-separated allowed origins without trailing slashes."""
        return [
            origin.strip().rstrip("/")
            for origin in self.cors_origins_raw.split(",")
            if origin.strip()
        ]

    @property
    def datasets_dir(self) -> Path:
        return PROJECT_ROOT / "datasets"

    @property
    def policies_dir(self) -> Path:
        return self.datasets_dir / "company_policies"

    @property
    def evaluation_dir(self) -> Path:
        return self.datasets_dir / "evaluation"

    @property
    def storage_root_dir(self) -> Path:
        if self.storage_dir_override.strip():
            return Path(self.storage_dir_override.strip())
        return PROJECT_ROOT / "storage"

    @property
    def storage_documents_dir(self) -> Path:
        return self.storage_root_dir / "documents"

    @property
    def storage_processed_dir(self) -> Path:
        return self.storage_root_dir / "processed"

    @property
    def storage_database_path(self) -> Path:
        return self.storage_root_dir / "database" / "enterprise_ai.db"

    @property
    def storage_tokenizer_cache_dir(self) -> Path:
        return PROJECT_ROOT / "storage" / "tokenizer_cache"

    @property
    def storage_model_cache_dir(self) -> Path:
        return PROJECT_ROOT / "storage" / "model_cache"

    @property
    def storage_embeddings_dir(self) -> Path:
        return self.storage_root_dir / "embeddings"

    @property
    def storage_vector_db_dir(self) -> Path:
        return self.storage_root_dir / "vector_db"

    @property
    def storage_chroma_dir(self) -> Path:
        return self.storage_vector_db_dir / "chroma"

    @property
    def storage_llm_eval_dir(self) -> Path:
        return self.storage_root_dir / "llm_eval"

    @property
    def storage_ollama_models_dir(self) -> Path:
        return self.storage_root_dir / "ollama_models"


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()

