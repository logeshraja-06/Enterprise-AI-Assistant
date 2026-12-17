"""Phase 7 Retrieval-Augmented Generation (RAG) & Grounded Policy Assistant routes."""

from fastapi import APIRouter, Depends, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from app.core.config import Settings, get_settings
from app.schemas.common import ErrorResponse
from app.schemas.rag import (
    RAGAskRequest,
    RAGBenchmarkRequest,
    RAGEvaluationRunRequest,
    RAGPreviewRequest,
)
from app.schemas.retrieval_advanced import (
    AdvancedRAGPreviewRequest,
    AdvancedRAGEvaluationRunRequest,
    QueryDecomposeRequest,
)
from app.services import rag_service

router = APIRouter(prefix="/rag", tags=["RAG Policy Assistant & Grounding"])


@router.get("/status", summary="Check RAG readiness (MiniLM, ChromaDB index sync, Ollama Qwen2.5 runtime)")
async def rag_status(settings: Settings = Depends(get_settings)):
    return await run_in_threadpool(rag_service.get_rag_status, settings)


@router.get("/config", summary="Get active Phase 7 RAG configuration defaults and bounds")
async def rag_config(settings: Settings = Depends(get_settings)):
    return rag_service.get_rag_config_summary(settings)


@router.post(
    "/preview",
    responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Inspect RAG retrieval, evidence selection, token budget & grounded prompt without generating",
)
async def rag_preview(payload: RAGPreviewRequest, settings: Settings = Depends(get_settings)):
    return await run_in_threadpool(rag_service.preview_rag_pipeline, settings, payload)


@router.post(
    "/ask",
    responses={400: {"model": ErrorResponse}, 429: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Execute synchronous end-to-end grounded Nexora RAG query",
)
async def rag_ask(payload: RAGAskRequest, settings: Settings = Depends(get_settings)):
    return await run_in_threadpool(rag_service.ask_rag, settings, payload)


@router.post(
    "/ask/stream",
    responses={400: {"model": ErrorResponse}, 429: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Stream RAG pipeline stages, provisional deltas & validated cited result via SSE",
)
async def rag_ask_stream(payload: RAGAskRequest, settings: Settings = Depends(get_settings)):
    gen = await run_in_threadpool(rag_service.ask_rag_stream, settings, payload)
    return StreamingResponse(
        gen,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/runs", summary="List persisted RAG execution traces (paginated)")
async def list_rag_runs(
    page: int = Query(default=1, ge=1, le=500),
    page_size: int = Query(default=20, ge=1, le=100),
    settings: Settings = Depends(get_settings),
):
    return await run_in_threadpool(rag_service.list_rag_runs, settings, page, page_size)


@router.get(
    "/runs/{run_id}",
    responses={404: {"model": ErrorResponse}},
    summary="Get full execution trace, evidence selection, citations & live historical source status for one RAG run",
)
async def get_rag_run(run_id: str, settings: Settings = Depends(get_settings)):
    return await run_in_threadpool(rag_service.get_rag_run_detail, settings, run_id)


@router.post("/runs/{run_id}/cancel", summary="Cancel an active streaming or synchronous RAG generation run")
async def cancel_rag_run(run_id: str):
    return rag_service.cancel_rag_run(run_id)


@router.get("/evaluation/questions", summary="List the 36 policy benchmark questions + Phase 7 challenge suite")
async def get_rag_eval_questions(settings: Settings = Depends(get_settings)):
    return rag_service.get_rag_evaluation_questions(settings)


@router.post(
    "/evaluation/run",
    responses={503: {"model": ErrorResponse}},
    summary="Execute Phase 7 RAG evaluation & 3-way groundedness comparison against live local Qwen2.5",
)
async def run_rag_evaluation(payload: RAGEvaluationRunRequest, settings: Settings = Depends(get_settings)):
    return await run_in_threadpool(rag_service.run_rag_evaluation, settings, payload)


@router.get("/evaluation/results", summary="Retrieve latest persisted Phase 7 RAG evaluation metrics")
async def get_rag_eval_results(settings: Settings = Depends(get_settings)):
    return await run_in_threadpool(rag_service.get_latest_rag_evaluation, settings)


@router.post(
    "/benchmark",
    responses={503: {"model": ErrorResponse}},
    summary="Benchmark cold/warm RAG stage latencies, VRAM, RAM & context length impact",
)
async def run_rag_benchmark(payload: RAGBenchmarkRequest, settings: Settings = Depends(get_settings)):
    return await run_in_threadpool(rag_service.run_rag_benchmark, settings, payload)


@router.post("/query/decompose", summary="Conservatively decompose multi-clause policy queries without losing entities")
async def decompose_query_endpoint(payload: QueryDecomposeRequest):
    return await run_in_threadpool(rag_service.decompose_rag_query, payload)


@router.post(
    "/advanced/preview",
    responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Inspect Phase 8 decomposition, hybrid/rerank retrieval, compression & prompt without LLM generation",
)
async def advanced_rag_preview(payload: AdvancedRAGPreviewRequest, settings: Settings = Depends(get_settings)):
    return await run_in_threadpool(rag_service.preview_advanced_rag, settings, payload)


@router.post(
    "/advanced/evaluation/run",
    responses={503: {"model": ErrorResponse}},
    summary="Run Phase 8 ablation & evaluation over dev, primary, or holdout split",
)
async def run_advanced_rag_eval(payload: AdvancedRAGEvaluationRunRequest, settings: Settings = Depends(get_settings)):
    return await run_in_threadpool(rag_service.run_advanced_rag_evaluation, settings, payload)


@router.get(
    "/advanced/evaluation/results",
    summary="Get persisted Phase 8 ablation, unseen holdout, HNSW scaling & Cross-Encoder CPU vs CUDA benchmarks",
)
async def get_advanced_rag_eval_results(settings: Settings = Depends(get_settings)):
    return await run_in_threadpool(rag_service.get_advanced_rag_evaluation_results, settings)

