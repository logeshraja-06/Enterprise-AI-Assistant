"""Metadata filter validation, ChromaDB `where` translation, and NumPy parity matching."""

import json
from typing import Any, Dict, List, Optional

ALLOWED_FILTER_FIELDS = (
    "policy_id",
    "document_id",
    "category",
    "policy_version",
    "section_heading",
)


class MetadataFilterError(Exception):
    """Structured error raised on unsupported or invalid metadata filters."""

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def validate_filters(raw_filters: Optional[Dict[str, Any]]) -> Dict[str, str]:
    """Validate and clean incoming metadata filters (non-authorizational search scoping only)."""
    if not raw_filters:
        return {}
    if not isinstance(raw_filters, dict):
        raise MetadataFilterError(
            "INVALID_FILTER_TYPE", "Metadata filters must be a JSON object.", 400
        )

    cleaned: Dict[str, str] = {}
    for key, val in raw_filters.items():
        if key not in ALLOWED_FILTER_FIELDS:
            raise MetadataFilterError(
                "UNSUPPORTED_FILTER_FIELD",
                f"Filter field '{key}' is unsupported. Allowed fields: {', '.join(ALLOWED_FILTER_FIELDS)}.",
                400,
            )
        if val is None:
            continue
        str_val = str(val).strip()
        if str_val:
            cleaned[key] = str_val
    return cleaned


def build_chroma_where_filter(cleaned_filters: Dict[str, str]) -> Optional[Dict[str, Any]]:
    """Convert validated filters into a ChromaDB `where` expression."""
    if not cleaned_filters:
        return None
    clauses = [{field: {"$eq": value}} for field, value in cleaned_filters.items()]
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def record_matches_filters(record: Dict[str, Any], cleaned_filters: Dict[str, str]) -> bool:
    """Exact parity check matching SQLite/Chroma metadata record against validated filters."""
    for field, target in cleaned_filters.items():
        actual = record.get(field)
        if actual is None or str(actual).strip() != target:
            return False
    return True


def serialize_page_numbers(pages: List[int]) -> str:
    """ChromaDB metadata values only support primitives (str/int/float/bool); store pages safely."""
    return json.dumps([int(p) for p in (pages or [])])

