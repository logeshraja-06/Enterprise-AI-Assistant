"""System information and safe diagnostics schemas."""

from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class HardwareDiagnostics(BaseModel):
    """Safe hardware metadata for local development awareness."""

    gpu_detected: bool
    gpu_name: Optional[str] = None
    vram_total_mib: Optional[int] = None
    note: str


class DatasetSummary(BaseModel):
    """Counts of real Phase 1 synthetic dataset assets on disk."""

    company_name: str
    synthetic_data_notice: str
    policy_markdown_count: int
    policy_pdf_count: int
    evaluation_question_count: int


class AICapabilityStatus(BaseModel):
    """Explicit Phase 1 status of upcoming AI modules."""

    embeddings: str = Field(default="upcoming_phase_2")
    vector_database: str = Field(default="upcoming_phase_2")
    semantic_retrieval: str = Field(default="upcoming_phase_3")
    llm_integration: str = Field(default="upcoming_phase_4")
    rag_pipeline: str = Field(default="upcoming_phase_4")
    automated_evaluation: str = Field(default="upcoming_phase_5")
    ai_security_guardrails: str = Field(default="upcoming_phase_6")


class SystemInfoResponse(BaseModel):
    """Safe development diagnostics for GET /api/system/info."""

    app_name: str
    version: str
    phase: str
    environment: str
    python_version: str
    fastapi_version: str
    os_name: str
    architecture: str
    uptime_seconds: float
    backend_port: int
    cors_allowed_origins: List[str]
    hardware: HardwareDiagnostics
    datasets: DatasetSummary
    ai_capabilities: AICapabilityStatus
    feature_flags: Dict[str, bool]

