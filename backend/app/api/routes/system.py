"""System diagnostics route."""

from fastapi import APIRouter, Depends

from app.core.config import Settings, get_settings
from app.schemas.system import SystemInfoResponse
from app.services.system_service import build_system_info_response

router = APIRouter(prefix="/system", tags=["System"])


@router.get(
    "/info",
    response_model=SystemInfoResponse,
    summary="Safe development diagnostics",
    description="Exposes safe runtime, hardware, dataset count, and Phase 1 feature flag info.",
)
async def get_system_info(
    settings: Settings = Depends(get_settings),
) -> SystemInfoResponse:
    return build_system_info_response(settings)

