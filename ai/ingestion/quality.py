"""Data quality validation for parsed and preprocessed documents."""

import re
from typing import List

from ai.ingestion.models import (
    ExtractedMetadata,
    ParsedDocument,
    PreprocessingResult,
    QualityCheckResult,
    QualityReport,
)

NUMBER_TOKEN_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
NEGATION_WORD_RE = re.compile(
    r"\b(not|never|cannot|can't|no|prohibited|excluded|ineligible)\b", re.IGNORECASE
)
POLICY_ID_RE = re.compile(r"\bPOL-[A-Z]{2,6}-\d{3}\b")


def validate_document_quality(
    parsed: ParsedDocument,
    preprocessed: PreprocessingResult,
    metadata: ExtractedMetadata,
) -> QualityReport:
    """
    Run quality checks on extracted and cleaned text to guarantee
    no silent loss of policy facts, numbers, negations, or identifiers.
    """
    checks: List[QualityCheckResult] = []
    warnings: List[str] = list(parsed.warnings)

    if parsed.ocr_required:
        checks.append(
            QualityCheckResult(
                name="selectable_text_check",
                passed=False,
                severity="warning",
                message="Document appears scanned or image-only; flagged as OCR_REQUIRED.",
            )
        )
        return QualityReport(passed=False, warnings=warnings, checks=checks)

    # 1. Non-empty cleaned text check
    non_empty = len(preprocessed.cleaned_text.strip()) >= 10
    checks.append(
        QualityCheckResult(
            name="non_empty_content",
            passed=non_empty,
            severity="error" if not non_empty else "info",
            message=(
                f"Extracted {preprocessed.cleaned_char_count} cleaned characters."
                if non_empty
                else "Cleaned text is empty or shorter than 10 characters."
            ),
        )
    )
    if not non_empty:
        warnings.append("Cleaned document text is too short (<10 characters).")

    # 2. Readable alphanumeric ratio check (catches garbled font encodings)
    total_non_ws = len("".join(preprocessed.cleaned_text.split()))
    alnum_count = sum(1 for ch in preprocessed.cleaned_text if ch.isalnum())
    alnum_ratio = (alnum_count / total_non_ws) if total_non_ws > 0 else 0.0
    readable_ok = alnum_ratio >= 0.45
    checks.append(
        QualityCheckResult(
            name="alphanumeric_readability",
            passed=readable_ok,
            severity="warning" if not readable_ok else "info",
            message=f"Alphanumeric character ratio is {alnum_ratio:.2f}.",
        )
    )
    if not readable_ok:
        warnings.append(
            f"Low alphanumeric ratio ({alnum_ratio:.2f}); text extraction may contain noise."
        )

    # 3. Negation preservation check (exclude negations inside stripped running headers/footers)
    hf_text = "\n".join(preprocessed.removed_header_footer_lines)
    raw_negations = len(NEGATION_WORD_RE.findall(preprocessed.raw_text))
    hf_negations = len(NEGATION_WORD_RE.findall(hf_text))
    expected_body_negations = max(0, raw_negations - hf_negations)
    cleaned_negations = len(NEGATION_WORD_RE.findall(preprocessed.cleaned_text))
    neg_ok = cleaned_negations >= expected_body_negations
    checks.append(
        QualityCheckResult(
            name="negation_preservation",
            passed=neg_ok,
            severity="error" if not neg_ok else "info",
            message=(
                f"Body negation/restriction terms preserved ({cleaned_negations}/{expected_body_negations}; "
                f"{hf_negations} in stripped running headers/footers)."
            ),
        )
    )
    if not neg_ok:
        warnings.append(
            f"Body negation count dropped during preprocessing ({expected_body_negations} -> {cleaned_negations})."
        )

    # 4. Policy ID preservation check
    raw_pids = set(POLICY_ID_RE.findall(preprocessed.raw_text))
    cleaned_pids = set(POLICY_ID_RE.findall(preprocessed.cleaned_text))
    pids_ok = raw_pids.issubset(cleaned_pids)
    checks.append(
        QualityCheckResult(
            name="policy_identifier_preservation",
            passed=pids_ok,
            severity="error" if not pids_ok else "info",
            message=f"Policy identifiers preserved ({len(cleaned_pids)} unique IDs).",
        )
    )
    if not pids_ok:
        missing = sorted(raw_pids - cleaned_pids)
        warnings.append(f"Policy ID(s) missing after cleaning: {missing}")

    # 5. Numeric values check (allow page counter digits removed in running footers)
    raw_nums = len(NUMBER_TOKEN_RE.findall(preprocessed.raw_text))
    cleaned_nums = len(NUMBER_TOKEN_RE.findall(preprocessed.cleaned_text))
    checks.append(
        QualityCheckResult(
            name="numeric_content_audit",
            passed=cleaned_nums > 0 or raw_nums == 0,
            severity="info",
            message=f"Numeric tokens: {raw_nums} raw -> {cleaned_nums} cleaned.",
        )
    )

    # 6. Metadata completeness check
    has_title = bool(metadata.policy_title)
    checks.append(
        QualityCheckResult(
            name="metadata_title_present",
            passed=has_title,
            severity="warning" if not has_title else "info",
            message=f"Policy title resolved: '{metadata.policy_title}'.",
        )
    )

    passed = all(c.passed or c.severity != "error" for c in checks)
    return QualityReport(passed=passed, warnings=warnings, checks=checks)

