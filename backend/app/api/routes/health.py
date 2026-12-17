"""Health check route."""

from fastapi import APIRouter, Depends

from app.core.config import Settings, get_settings
from app.schemas.health import HealthResponse
from app.services.system_service import build_health_response

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Backend health check",
    description="Returns service liveness, phase metadata, UTC timestamp, and uptime.",
)
async def get_health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    return build_health_response(settings)

