"""Shared response and error schemas."""

from typing import Any, Optional
from pydantic import BaseModel, Field


class ErrorDetail(BaseModel):
    """Structured error detail payload."""

    code: str = Field(..., examples=["RESOURCE_NOT_FOUND"])
    message: str = Field(..., examples=["Requested policy was not found."])
    details: Optional[Any] = None
    request_id: str = Field(..., examples=["a1b2c3d4"])
    timestamp: str


class ErrorResponse(BaseModel):
    """Standardized API error envelope."""

    status: str = Field(default="error")
    error: ErrorDetail

