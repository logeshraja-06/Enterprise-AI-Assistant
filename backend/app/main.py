"""FastAPI application entry point for Phase 1."""

from contextlib import asynccontextmanager
import logging
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from ai.chunking.storage import ChunkStorageRepository
from ai.embeddings.storage import EmbeddingStorageRepository
from ai.llm.conversation import ConversationRepository
from ai.rag.storage import RAGStorageRepository
from ai.retrieval.chroma_client import ChromaClientManager
from ai.retrieval.collection_manager import ChromaCollectionManager
from ai.retrieval.synchronization import VectorSynchronizationManager
from app.api.router import api_router
from app.core.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging, request_id_ctx
from app.services import document_service

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings: Settings = get_settings()
    logger.info(
        "Starting %s v%s (%s) in %s mode on port %s",
        settings.app_name,
        settings.app_version,
        settings.app_phase,
        settings.environment,
        settings.port,
    )
    manifest_path = settings.policies_dir / "manifest.json"
    if manifest_path.exists():
        try:
            sample_report = await run_in_threadpool(
                document_service.ingest_samples, settings
            )
            logger.info(
                "Sample policy PDF ingestion verified: total=%s, newly_ingested=%s, skipped_duplicates=%s",
                sample_report.total_sample_policies,
                sample_report.newly_ingested,
                sample_report.already_present_skipped,
            )
        except Exception as exc:
            logger.warning("Startup sample policy ingestion skipped: %s", exc)
    # Ensure Phase 3, 4 & 5 SQLite tables are migrated cleanly on startup
    ChunkStorageRepository(db_path=settings.storage_database_path)
    EmbeddingStorageRepository(
        db_path=settings.storage_database_path,
        embeddings_dir=settings.storage_embeddings_dir,
    )
    _chroma_mgr = ChromaClientManager(settings.storage_chroma_dir)
    VectorSynchronizationManager(
        db_path=settings.storage_database_path,
        collection_manager=ChromaCollectionManager(_chroma_mgr),
    )
    ConversationRepository(db_path=settings.storage_database_path)
    RAGStorageRepository(db_path=settings.storage_database_path)
    yield
    _chroma_mgr.reset_client()
    logger.info("Shutting down %s", settings.app_name)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Phase 1 backend foundation for the Enterprise AI Company Policy Assistant "
            "(Nexora Technologies synthetic knowledge base). AI/RAG pipelines are upcoming in Phases 2-6."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    # Restricted development CORS allowing only configured frontend origin(s)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Accept", "X-Request-ID"],
    )

    @app.middleware("http")
    async def request_logging_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:8]
        token = request_id_ctx.set(req_id)
        start = time.perf_counter()
        try:
            response = await call_next(request)
            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
            response.headers["X-Request-ID"] = req_id
            logger.info(
                "%s %s -> %s (%.2f ms)",
                request.method,
                request.url.path,
                response.status_code,
                elapsed_ms,
            )
            return response
        finally:
            request_id_ctx.reset(token)

    register_exception_handlers(app)
    app.include_router(api_router)
    return app


app = create_app()

