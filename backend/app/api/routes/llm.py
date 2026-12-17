"""Phase 6 Local LLM Management, Generation, Streaming & Diagnostics routes."""

from fastapi import APIRouter, Depends, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from app.core.config import Settings, get_settings
from app.schemas.common import ErrorResponse
from app.schemas.llm import (
    LLMBenchmarkRequest,
    LLMChatRequest,
    LLMEvaluationRequest,
    LLMGenerateRequest,
    LLMModelActionRequest,
    QuantizationCalculatorRequest,
)
from app.services import llm_service

router = APIRouter(prefix="/llm", tags=["Local LLM & Streaming Inference"])


@router.get("/status", summary="Check local Ollama availability, installed/running models & busy status")
async def llm_status(settings: Settings = Depends(get_settings)):
    return await run_in_threadpool(llm_service.get_llm_status, settings)


@router.get("/models", summary="List installed Ollama models and RTX 4050 candidate catalog")
async def list_llm_models(settings: Settings = Depends(get_settings)):
    return await run_in_threadpool(llm_service.list_models, settings)


@router.post(
    "/models/load",
    responses={404: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Warm/load a local Ollama model into GPU VRAM/RAM cleanly",
)
async def load_llm_model(
    payload: LLMModelActionRequest,
    settings: Settings = Depends(get_settings),
):
    return await run_in_threadpool(llm_service.load_model, settings, payload)


@router.post(
    "/models/unload",
    responses={503: {"model": ErrorResponse}},
    summary="Explicitly unload an Ollama model (keep_alive=0) to release VRAM",
)
async def unload_llm_model(
    payload: LLMModelActionRequest,
    settings: Settings = Depends(get_settings),
):
    return await run_in_threadpool(llm_service.unload_model, settings, payload)


@router.get(
    "/models/{model_id:path}",
    responses={404: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Inspect architecture, quantization, digest, license & residency for one installed model",
)
async def inspect_llm_model(model_id: str, settings: Settings = Depends(get_settings)):
    return await run_in_threadpool(llm_service.get_model_detail, settings, model_id)


@router.get("/templates", summary="List educational prompt templates & conceptual ChatML preview")
async def get_prompt_templates():
    return llm_service.list_templates_and_preview()


@router.post("/quantization/calculate", summary="Theoretical LLM weight & KV-cache memory calculator")
async def calculate_quantization_memory(payload: QuantizationCalculatorRequest):
    return llm_service.calculate_quantization(payload)


@router.post(
    "/generate",
    responses={400: {"model": ErrorResponse}, 429: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Non-streaming single-prompt local LLM generation",
)
async def generate_text(payload: LLMGenerateRequest, settings: Settings = Depends(get_settings)):
    return await run_in_threadpool(llm_service.generate_single, settings, payload)


@router.post(
    "/chat",
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}, 429: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Non-streaming multi-turn local LLM chat completion",
)
async def chat_completion(payload: LLMChatRequest, settings: Settings = Depends(get_settings)):
    return await run_in_threadpool(llm_service.chat_non_streaming, settings, payload)


@router.post(
    "/chat/stream",
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}, 429: {"model": ErrorResponse}},
    summary="Real token-by-token SSE streaming chat completion (supports AbortController cancellation)",
)
async def chat_completion_stream(payload: LLMChatRequest, settings: Settings = Depends(get_settings)):
    gen = await run_in_threadpool(llm_service.chat_streaming_generator, settings, payload)
    return StreamingResponse(
        gen,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/generation/{run_id}/cancel", summary="Signal immediate cancellation for an active LLM generation run")
async def cancel_generation(run_id: str):
    return llm_service.cancel_generation_run(run_id)


@router.get("/diagnostics", summary="Runtime Ollama residency, VRAM/RAM usage & recent run latency metrics")
async def llm_diagnostics(settings: Settings = Depends(get_settings)):
    return await run_in_threadpool(llm_service.get_diagnostics, settings)


@router.post(
    "/benchmark",
    responses={503: {"model": ErrorResponse}},
    summary="Run real cold/warm load, TTFT, tok/s, length scaling & MiniLM coexistence benchmarks",
)
async def run_llm_benchmark(
    payload: LLMBenchmarkRequest = LLMBenchmarkRequest(),
    settings: Settings = Depends(get_settings),
):
    return await run_in_threadpool(llm_service.run_benchmark, settings, payload)


@router.post(
    "/evaluation/run",
    responses={503: {"model": ErrorResponse}},
    summary="Execute Phase 6 prompt engineering comparison, hallucination & format-compliance checks",
)
async def run_llm_evaluation(
    payload: LLMEvaluationRequest = LLMEvaluationRequest(),
    settings: Settings = Depends(get_settings),
):
    return await run_in_threadpool(llm_service.run_evaluation, settings, payload)


@router.get("/evaluation/results", summary="Fetch latest persisted Phase 6 LLM evaluation report")
async def get_llm_evaluation_results(settings: Settings = Depends(get_settings)):
    return await run_in_threadpool(llm_service.get_latest_evaluation_results, settings)

