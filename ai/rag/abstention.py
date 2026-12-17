"""Final response status determination, safe abstention messaging & clarification messages."""

from typing import Tuple

from ai.rag.models import (
    EvidenceSelectionReport,
    RAGResponseStatus,
    ValidationReport,
)

STANDARD_INSUFFICIENT_MESSAGE = (
    "The available Nexora company policies do not provide enough information to answer this question. "
    "Please contact HR for clarification."
)

STANDARD_VALIDATION_FAILED_MESSAGE = (
    "A grounded, fully verified answer could not be validated against the retrieved Nexora policy excerpts. "
    "Please review the cited policy documents directly or contact HR for clarification."
)


def resolve_final_status_and_message(
    raw_answer: str,
    selection_report: EvidenceSelectionReport,
    validation: ValidationReport,
) -> Tuple[RAGResponseStatus, str, bool]:
    """
    Map pre-generation evidence assessment + post-generation validation into the explicit employee-facing
    RAGResponseStatus, safe message, and `verified` flag.
    """
    if not validation.passed:
        return RAGResponseStatus.VALIDATION_FAILED, STANDARD_VALIDATION_FAILED_MESSAGE, False

    if selection_report.conflict_detected:
        return RAGResponseStatus.CONFLICTING_EVIDENCE, raw_answer, True

    # If pre-selection detected conditional policy ambiguity AND answer asks for clarification, prioritize clarification over generic abstention
    if selection_report.answerability_assessment == "ambiguous" and (
        validation.clarification_detected
        or selection_report.conditional_branches_detected
        or "clarify" in (raw_answer or "").lower()
    ):
        return RAGResponseStatus.CLARIFICATION_REQUIRED, raw_answer, True

    # If the model itself explicitly abstained, honor abstention cleanly as insufficient_evidence
    if validation.abstention_detected:
        return RAGResponseStatus.INSUFFICIENT_EVIDENCE, raw_answer, True

    # Fallback clarification check for borderline cases
    if selection_report.answerability_assessment == "ambiguous" or (
        selection_report.clarification_needed and validation.clarification_detected
    ):
        return RAGResponseStatus.CLARIFICATION_REQUIRED, raw_answer, True

    # Only override if zero selected evidence or missing focus AND zero citations supported
    if not selection_report.selected_evidence or (
        selection_report.answerability_assessment == "insufficient" and validation.citations_valid is False
    ):
        return RAGResponseStatus.INSUFFICIENT_EVIDENCE, STANDARD_INSUFFICIENT_MESSAGE, True

    return RAGResponseStatus.ANSWERED, raw_answer, True

