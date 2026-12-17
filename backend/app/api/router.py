"""Top-level API router mounted at /api."""

from fastapi import APIRouter

from app.api.routes import (
    chunks,
    conversations,
    documents,
    embeddings,
    health,
    knowledge_base,
    llm,
    nlp,
    rag,
    retrieval,
    retrieval_advanced,
    system,
)

api_router = APIRouter(prefix="/api")
api_router.include_router(health.router)
api_router.include_router(system.router)
api_router.include_router(knowledge_base.router)
api_router.include_router(documents.router)
api_router.include_router(nlp.router)
api_router.include_router(chunks.router)
api_router.include_router(embeddings.router)
api_router.include_router(retrieval_advanced.router)
api_router.include_router(retrieval.router)
api_router.include_router(llm.router)
api_router.include_router(conversations.router)
api_router.include_router(rag.router)

