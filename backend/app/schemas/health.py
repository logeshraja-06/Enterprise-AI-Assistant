"""Health check endpoint schema."""

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Response model for GET /api/health."""

    status: str = Field(..., examples=["healthy"])
    service: str = Field(..., examples=["Enterprise AI Company Policy Assistant"])
    version: str = Field(..., examples=["0.1.0"])
    phase: str = Field(..., examples=["Phase 1 - Project Foundation"])
    environment: str = Field(..., examples=["development"])
    timestamp: str
    uptime_seconds: float = Field(..., ge=0.0)

