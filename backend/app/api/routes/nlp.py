"""Educational NLP preprocessing and tokenization playground endpoints."""

from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool

from app.core.config import Settings, get_settings
from app.schemas.chunks import TokenizeRequest, TokenizeResponse, TokenizerInfoResponse
from app.schemas.common import ErrorResponse
from app.schemas.documents import NLPPreprocessRequest, NLPPreprocessResponse
from app.services import chunk_service, document_service

router = APIRouter(prefix="/nlp", tags=["NLP Preprocessing & Tokenization"])


@router.post(
    "/preprocess",
    response_model=NLPPreprocessResponse,
    summary="Run the Phase 2 deterministic NLP preprocessing pipeline on sample text",
    description="Uses the exact backend preprocessing function used during document ingestion.",
)
async def preprocess_sample_text(
    payload: NLPPreprocessRequest,
) -> NLPPreprocessResponse:
    return document_service.run_nlp_playground(
        text=payload.text,
        simulate_pdf_mode=payload.simulate_pdf_mode,
    )


@router.get(
    "/tokenizer/info",
    response_model=TokenizerInfoResponse,
    responses={503: {"model": ErrorResponse}},
    summary="Inspect MiniLM tokenizer configuration, vocabulary size, and sequence limits",
)
async def get_tokenizer_info(
    settings: Settings = Depends(get_settings),
) -> TokenizerInfoResponse:
    return await run_in_threadpool(chunk_service.get_tokenizer_info, settings)


@router.post(
    "/tokenize",
    response_model=TokenizeResponse,
    responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Tokenize text using sentence-transformers/all-MiniLM-L6-v2 WordPiece tokenizer",
)
async def tokenize_text(
    payload: TokenizeRequest,
    settings: Settings = Depends(get_settings),
) -> TokenizeResponse:
    return await run_in_threadpool(
        chunk_service.tokenize_sample_text,
        settings,
        payload.text,
        payload.include_special_tokens,
        payload.include_padding_truncation_demo,
        payload.demo_max_length,
    )

