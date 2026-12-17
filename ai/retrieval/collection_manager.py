"""Versioned ChromaDB collection lifecycle & compatibility validation."""

from typing import Any, Dict, List, Optional

from ai.retrieval.chroma_client import ChromaClientManager
from ai.retrieval.config import RetrievalConfig


class EmbeddingSpaceMismatchError(Exception):
    """Raised when an existing Chroma collection conflicts with active embedding config."""

    def __init__(self, code: str, message: str, status_code: int = 409) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


class ChromaCollectionManager:
    """Manages versioned cosine HNSW collections with strict embedding-space guards."""

    def __init__(
        self,
        client_manager: ChromaClientManager,
        config: Optional[RetrievalConfig] = None,
    ) -> None:
        self.client_manager = client_manager
        self.config = config or RetrievalConfig()

    def get_or_create_collection(
        self,
        collection_name: Optional[str] = None,
        config: Optional[RetrievalConfig] = None,
    ):
        cfg = config or self.config
        name = collection_name or cfg.collection_name()
        client = self.client_manager.get_client()

        col = client.get_or_create_collection(
            name=name,
            embedding_function=None,
            configuration={
                "hnsw": {
                    "space": cfg.distance_space,
                    "ef_construction": int(cfg.hnsw_ef_construction),
                    "ef_search": int(cfg.hnsw_ef_search),
                    "max_neighbors": int(cfg.hnsw_max_neighbors),
                }
            },
            metadata={
                **cfg.space_metadata(),
                "hnsw:space": cfg.distance_space,
                "managed_by": "nexora_enterprise_ai_phase5",
            },
        )
        self.validate_collection_compatibility(col, cfg)
        return col

    def get_existing_collection(self, collection_name: Optional[str] = None):
        cfg = self.config
        name = collection_name or cfg.collection_name()
        client = self.client_manager.get_client()
        existing_names = {
            c.name if hasattr(c, "name") else str(c)
            for c in client.list_collections()
        }
        if name not in existing_names:
            return None
        col = client.get_collection(name=name, embedding_function=None)
        return col

    def validate_collection_compatibility(
        self, collection, config: Optional[RetrievalConfig] = None
    ) -> None:
        cfg = config or self.config
        meta = collection.metadata or {}
        checks = {
            "model_identifier": cfg.model_identifier,
            "model_revision": cfg.model_revision,
            "embedding_dimension": int(cfg.embedding_dimension),
            "normalization_method": cfg.normalization_method,
            "input_format_version": cfg.input_format_version,
            "index_schema_version": cfg.index_schema_version,
        }
        for key, expected in checks.items():
            actual = meta.get(key)
            if actual is not None and actual != expected:
                raise EmbeddingSpaceMismatchError(
                    "EMBEDDING_SPACE_MISMATCH",
                    f"Collection '{collection.name}' has {key}={actual!r}, expected {expected!r}. "
                    "Incompatible embedding spaces cannot be mixed.",
                    status_code=409,
                )

        # Verify distance metric configured is explicitly cosine
        cfg_json = getattr(collection, "configuration_json", None) or {}
        hnsw_cfg = cfg_json.get("hnsw") or {}
        space = hnsw_cfg.get("space") or meta.get("hnsw:space") or meta.get("distance_space")
        if space != cfg.distance_space:
            raise EmbeddingSpaceMismatchError(
                "DISTANCE_METRIC_MISMATCH",
                f"Collection '{collection.name}' uses distance space {space!r}, expected {cfg.distance_space!r}.",
                status_code=409,
            )

    def delete_collection_if_exists(self, collection_name: str) -> bool:
        client = self.client_manager.get_client()
        existing = {
            c.name if hasattr(c, "name") else str(c)
            for c in client.list_collections()
        }
        if collection_name in existing:
            client.delete_collection(name=collection_name)
            return True
        return False

    def list_collections_diagnostics(self) -> List[Dict[str, Any]]:
        client = self.client_manager.get_client()
        cols = []
        for col in client.list_collections():
            cfg_json = getattr(col, "configuration_json", None) or {}
            cols.append(
                {
                    "name": col.name,
                    "vector_count": int(col.count()),
                    "metadata": dict(col.metadata or {}),
                    "hnsw_configuration": dict(cfg_json.get("hnsw") or {}),
                    "is_active_default": col.name == self.config.collection_name(),
                }
            )
        return cols

