"""High-level ChromaDB index lifecycle, roundtrip check, rebuild, and diagnostics."""

from pathlib import Path
import time
from typing import Any, Dict, List, Optional
import numpy as np

from ai.retrieval.chroma_client import ChromaClientManager
from ai.retrieval.collection_manager import ChromaCollectionManager
from ai.retrieval.config import RetrievalConfig
from ai.retrieval.exact_search import AuthoritativeSQLiteStore
from ai.retrieval.synchronization import VectorSynchronizationManager


class VectorIndexManager:
    """Coordinates SQLite authoritative embeddings and ChromaDB derived vector index."""

    def __init__(
        self,
        db_path: Path,
        chroma_dir: Path,
        config: Optional[RetrievalConfig] = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.chroma_dir = Path(chroma_dir)
        self.config = config or RetrievalConfig()
        self.client_manager = ChromaClientManager(self.chroma_dir)
        self.collection_manager = ChromaCollectionManager(
            client_manager=self.client_manager, config=self.config
        )
        self.sync_manager = VectorSynchronizationManager(
            db_path=self.db_path,
            collection_manager=self.collection_manager,
            config=self.config,
        )
        self.sqlite_store = AuthoritativeSQLiteStore(self.db_path)

    def sync(
        self,
        job_type: str = "manual_sync",
        document_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self.sync_manager.reconcile(
            job_type=job_type,
            document_id=document_id,
            config=self.config,
        )

    def rebuild(self) -> Dict[str, Any]:
        """Drop derived ChromaDB collection completely and re-index from SQLite."""
        started = time.perf_counter()
        col_name = self.config.collection_name()
        self.collection_manager.delete_collection_if_exists(col_name)
        res = self.sync_manager.reconcile(
            job_type="full_rebuild",
            document_id=None,
            config=self.config,
            collection_name=col_name,
        )
        res["rebuild_total_latency_ms"] = round((time.perf_counter() - started) * 1000, 3)
        return res

    def verify_roundtrip_consistency(self) -> Dict[str, Any]:
        """Compare stored ChromaDB float vectors directly against authoritative SQLite float32."""
        col = self.collection_manager.get_existing_collection(self.config.collection_name())
        if col is None:
            return {
                "collection_exists": False,
                "checked_vectors": 0,
                "max_abs_difference": None,
                "consistent": False,
            }

        sqlite_records = self.sqlite_store.load_active_compatible_records(self.config)
        sqlite_map = {r["embedding_id"]: r["vector"] for r in sqlite_records}

        fetched = col.get(include=["embeddings"])
        ids = list(fetched.get("ids") or [])
        embs = fetched.get("embeddings")
        if embs is None or len(ids) == 0:
            return {
                "collection_exists": True,
                "checked_vectors": 0,
                "max_abs_difference": None,
                "consistent": len(sqlite_map) == 0,
            }

        max_diff = 0.0
        missing_in_sqlite = 0
        for idx, eid in enumerate(ids):
            if eid not in sqlite_map:
                missing_in_sqlite += 1
                continue
            chroma_vec = np.asarray(embs[idx], dtype=np.float32)
            diff = float(np.max(np.abs(chroma_vec - sqlite_map[eid])))
            if diff > max_diff:
                max_diff = diff

        return {
            "collection_exists": True,
            "checked_vectors": len(ids),
            "sqlite_active_count": len(sqlite_map),
            "missing_in_sqlite": missing_in_sqlite,
            "max_abs_difference": max_diff,
            "consistent": (
                len(ids) == len(sqlite_map)
                and missing_in_sqlite == 0
                and max_diff < 1e-5
            ),
        }

    def get_index_stats(self) -> Dict[str, Any]:
        col_name = self.config.collection_name()
        col = self.collection_manager.get_existing_collection(col_name)
        sqlite_records = self.sqlite_store.load_active_compatible_records(self.config)
        job_counts = self.sync_manager.get_job_counts()
        recent_jobs = self.sync_manager.list_jobs(limit=10)

        chroma_count = int(col.count()) if col is not None else 0
        cfg_json = dict(getattr(col, "configuration_json", None) or {}) if col is not None else {}
        hnsw_cfg = dict(cfg_json.get("hnsw") or {})

        # Real indexed per-document counts derived from active records + registry
        with self.sync_manager._connect() as conn:
            reg_rows = conn.execute(
                """
                SELECT document_id, COUNT(*) AS cnt
                FROM vector_index_registry
                WHERE collection_name = ?
                GROUP BY document_id
                """,
                (col_name,),
            ).fetchall()
        indexed_by_doc = {r["document_id"]: int(r["cnt"]) for r in reg_rows}

        return {
            "chromadb_version": self.client_manager.get_chroma_version(),
            "telemetry_disabled": True,
            "collection_name": col_name,
            "collection_exists": col is not None,
            "distance_space": hnsw_cfg.get("space") or self.config.distance_space,
            "hnsw_configuration": hnsw_cfg,
            "space_metadata": dict(col.metadata or {}) if col is not None else self.config.space_metadata(),
            "sqlite_active_embeddings": len(sqlite_records),
            "chroma_indexed_vectors": chroma_count,
            "in_sync": (col is not None and chroma_count == len(sqlite_records) and job_counts["failed"] == 0),
            "index_storage_bytes": self.client_manager.get_storage_size_bytes(),
            "job_counts": job_counts,
            "recent_sync_jobs": recent_jobs,
            "indexed_by_document": indexed_by_doc,
        }

