"""Read-only file inspection service for synthetic policy & evaluation datasets."""

from collections import Counter
import json
import logging
from typing import Dict, List

from app.core.config import Settings
from app.core.exceptions import ResourceNotFoundError
from app.schemas.knowledge_base import (
    EvaluationDatasetResponse,
    EvaluationQuestionItem,
    PolicyDocumentDetail,
    PolicyDocumentSummary,
    PolicyListResponse,
)

logger = logging.getLogger(__name__)


def _load_manifest(settings: Settings) -> dict:
    manifest_path = settings.policies_dir / "manifest.json"
    if not manifest_path.exists():
        logger.warning("Policy manifest not found at %s", manifest_path)
        return {
            "company_name": "Nexora Technologies",
            "synthetic_data_notice": "Synthetic learning data only — not real company policies.",
            "policies": [],
        }
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _build_policy_summary(settings: Settings, entry: dict) -> PolicyDocumentSummary:
    pdf_path = settings.storage_documents_dir / entry["pdf_file"]
    pdf_exists = pdf_path.exists()
    pdf_size = pdf_path.stat().st_size if pdf_exists else None

    return PolicyDocumentSummary(
        policy_id=entry["policy_id"],
        title=entry["title"],
        category=entry["category"],
        version=entry["version"],
        effective_date=entry["effective_date"],
        owner=entry["owner"],
        summary=entry["summary"],
        markdown_file=entry["markdown_file"],
        pdf_file=entry["pdf_file"],
        pdf_exists=pdf_exists,
        pdf_size_bytes=pdf_size,
        page_count=entry.get("page_count"),
        sections=entry.get("sections", []),
        synthetic_data=True,
    )


def list_policies(settings: Settings) -> PolicyListResponse:
    """Return metadata for all synthetic Nexora Technologies policies."""
    manifest = _load_manifest(settings)
    policies: List[PolicyDocumentSummary] = [
        _build_policy_summary(settings, item) for item in manifest.get("policies", [])
    ]
    return PolicyListResponse(
        company_name=manifest.get("company_name", "Nexora Technologies"),
        synthetic_data_notice=manifest.get(
            "synthetic_data_notice",
            "Synthetic learning data only — not real company policies.",
        ),
        total_policies=len(policies),
        policies=policies,
    )


def get_policy_detail(settings: Settings, policy_id: str) -> PolicyDocumentDetail:
    """Return metadata and Markdown content for a specific policy ID."""
    manifest = _load_manifest(settings)
    match = next(
        (
            item
            for item in manifest.get("policies", [])
            if item["policy_id"].upper() == policy_id.upper()
        ),
        None,
    )
    if match is None:
        raise ResourceNotFoundError(
            message=f"Policy '{policy_id}' was not found.",
            details={"policy_id": policy_id},
        )

    md_path = settings.policies_dir / match["markdown_file"]
    if not md_path.exists():
        raise ResourceNotFoundError(
            message=f"Source document for policy '{policy_id}' is missing.",
            details={"policy_id": policy_id},
        )

    summary = _build_policy_summary(settings, match)
    return PolicyDocumentDetail(
        **summary.model_dump(),
        content_markdown=md_path.read_text(encoding="utf-8"),
    )


def list_evaluation_questions(settings: Settings) -> EvaluationDatasetResponse:
    """Return the Phase 1 evaluation benchmark questions without fabricated results."""
    eval_path = settings.evaluation_dir / "eval_questions.json"
    if not eval_path.exists():
        return EvaluationDatasetResponse(
            synthetic_data_notice="Synthetic evaluation benchmark — no model evaluation run in Phase 1.",
            total_questions=0,
            category_counts={},
            evaluation_executed=False,
            evaluation_status="upcoming_phase_5",
            questions=[],
        )

    raw = json.loads(eval_path.read_text(encoding="utf-8"))
    questions = [EvaluationQuestionItem(**item) for item in raw.get("questions", [])]
    counts: Dict[str, int] = dict(Counter(q.category for q in questions))

    return EvaluationDatasetResponse(
        synthetic_data_notice=raw.get(
            "synthetic_data_notice",
            "Synthetic evaluation benchmark — no model evaluation run in Phase 1.",
        ),
        total_questions=len(questions),
        category_counts=counts,
        evaluation_executed=False,
        evaluation_status="upcoming_phase_5",
        questions=questions,
    )

