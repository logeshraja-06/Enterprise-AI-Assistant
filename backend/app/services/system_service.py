"""Safe system diagnostics and health metadata service."""

from datetime import datetime, timezone
import json
import logging
import platform
import subprocess
import time

import fastapi

from app.core.config import Settings
from app.schemas.health import HealthResponse
from app.schemas.system import (
    AICapabilityStatus,
    DatasetSummary,
    HardwareDiagnostics,
    SystemInfoResponse,
)

logger = logging.getLogger(__name__)
APP_START_MONOTONIC = time.monotonic()


def get_uptime_seconds() -> float:
    """Return process uptime in seconds."""
    return round(max(0.0, time.monotonic() - APP_START_MONOTONIC), 2)


def _detect_gpu_safely() -> HardwareDiagnostics:
    """Query local NVIDIA GPU name and VRAM via nvidia-smi without failing."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            first_line = result.stdout.strip().splitlines()[0]
            parts = [part.strip() for part in first_line.split(",")]
            gpu_name = parts[0] if parts else None
            vram_mib = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None
            return HardwareDiagnostics(
                gpu_detected=True,
                gpu_name=gpu_name,
                vram_total_mib=vram_mib,
                note="GPU detected for future Phase 2+ local inference. Unused in Phase 1.",
            )
    except (FileNotFoundError, subprocess.SubprocessError, ValueError) as exc:
        logger.debug("nvidia-smi probe skipped or unavailable: %s", exc)

    return HardwareDiagnostics(
        gpu_detected=False,
        gpu_name=None,
        vram_total_mib=None,
        note="No NVIDIA GPU telemetry reported; CPU-only mode.",
    )


def _summarize_datasets(settings: Settings) -> DatasetSummary:
    """Count real sample policy and evaluation files on disk."""
    md_files = (
        list(settings.policies_dir.glob("*.md"))
        if settings.policies_dir.exists()
        else []
    )
    pdf_files = (
        list(settings.storage_documents_dir.glob("*.pdf"))
        if settings.storage_documents_dir.exists()
        else []
    )

    eval_count = 0
    eval_path = settings.evaluation_dir / "eval_questions.json"
    if eval_path.exists():
        try:
            data = json.loads(eval_path.read_text(encoding="utf-8"))
            eval_count = len(data.get("questions", []))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not read evaluation dataset count: %s", exc)

    return DatasetSummary(
        company_name="Nexora Technologies",
        synthetic_data_notice="Synthetic learning data only — not real company policies.",
        policy_markdown_count=len(md_files),
        policy_pdf_count=len(pdf_files),
        evaluation_question_count=eval_count,
    )


def build_health_response(settings: Settings) -> HealthResponse:
    """Build standard health response payload."""
    return HealthResponse(
        status="healthy",
        service=settings.app_name,
        version=settings.app_version,
        phase=settings.app_phase,
        environment=settings.environment,
        timestamp=datetime.now(timezone.utc).isoformat(),
        uptime_seconds=get_uptime_seconds(),
    )


def build_system_info_response(settings: Settings) -> SystemInfoResponse:
    """Build safe development diagnostics payload (never exposes secrets)."""
    return SystemInfoResponse(
        app_name=settings.app_name,
        version=settings.app_version,
        phase=settings.app_phase,
        environment=settings.environment,
        python_version=platform.python_version(),
        fastapi_version=fastapi.__version__,
        os_name=platform.system(),
        architecture=platform.machine(),
        uptime_seconds=get_uptime_seconds(),
        backend_port=settings.port,
        cors_allowed_origins=settings.cors_origins,
        hardware=_detect_gpu_safely(),
        datasets=_summarize_datasets(settings),
        ai_capabilities=AICapabilityStatus(),
        feature_flags={
            "ai_assistant_enabled": False,
            "document_ingestion_enabled": True,
            "nlp_preprocessing_enabled": True,
            "tokenization_enabled": True,
            "chunking_enabled": True,
            "embeddings_enabled": True,
            "vector_search_enabled": True,
            "llm_inference_enabled": True,
            "local_llm_chat_enabled": True,
            "llm_streaming_enabled": True,
            "rag_pipeline_enabled": True,
            "rag_streaming_enabled": True,
            "company_policy_assistant_enabled": True,
            "model_evaluation_enabled": True,
        },
    )

