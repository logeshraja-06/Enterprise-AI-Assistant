"""Read-only knowledge base and evaluation benchmark routes (Phase 1 static dataset inspection)."""

from fastapi import APIRouter, Depends

from app.core.config import Settings, get_settings
from app.schemas.common import ErrorResponse
from app.schemas.knowledge_base import (
    EvaluationDatasetResponse,
    PolicyDocumentDetail,
    PolicyListResponse,
)
from app.services.knowledge_base_service import (
    get_policy_detail,
    list_evaluation_questions,
    list_policies,
)

router = APIRouter(tags=["Knowledge Base"])


@router.get(
    "/policies",
    response_model=PolicyListResponse,
    summary="List synthetic company policy documents",
    description="Returns metadata for the Nexora Technologies synthetic policy dataset.",
)
async def get_policies(settings: Settings = Depends(get_settings)) -> PolicyListResponse:
    return list_policies(settings)


@router.get(
    "/policies/{policy_id}",
    response_model=PolicyDocumentDetail,
    responses={404: {"model": ErrorResponse}},
    summary="Get synthetic policy details",
    description="Returns full Markdown source and file metadata for a single synthetic policy.",
)
async def get_policy_by_id(
    policy_id: str,
    settings: Settings = Depends(get_settings),
) -> PolicyDocumentDetail:
    return get_policy_detail(settings, policy_id)


@router.get(
    "/evaluation/questions",
    response_model=EvaluationDatasetResponse,
    summary="List Phase 1 evaluation benchmark questions",
    description="Returns synthetic evaluation questions (no evaluation run executed in Phase 1).",
)
async def get_evaluation_questions(
    settings: Settings = Depends(get_settings),
) -> EvaluationDatasetResponse:
    return list_evaluation_questions(settings)

