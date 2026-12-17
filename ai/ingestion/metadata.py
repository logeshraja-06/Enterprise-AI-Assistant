"""Metadata extraction from document text, file headers, and trusted policy manifest."""

import json
from pathlib import Path
import re
from typing import Any, Dict, Optional

from ai.ingestion.models import ExtractedMetadata

POLICY_ID_RE = re.compile(r"\b(POL-[A-Z]{2,6}-\d{3})\b")
POLICY_VERSION_RE = re.compile(r"\b(v\d+\.\d+(?:\.\d+)?)\b", re.IGNORECASE)
EFFECTIVE_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")


def load_policy_manifest_index(manifest_path: Optional[Path]) -> Dict[str, dict]:
    """Load manifest.json indexed by both pdf_file and policy_id."""
    if not manifest_path or not manifest_path.exists():
        return {}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        index: Dict[str, dict] = {}
        for item in data.get("policies", []):
            if item.get("pdf_file"):
                index[item["pdf_file"].lower()] = item
            if item.get("markdown_file"):
                index[item["markdown_file"].lower()] = item
            if item.get("policy_id"):
                index[item["policy_id"].upper()] = item
        return index
    except (OSError, json.JSONDecodeError):
        return {}


def extract_document_metadata(
    filename: str,
    cleaned_text: str,
    source_metadata: Optional[Dict[str, Any]] = None,
    manifest_path: Optional[Path] = None,
    is_sample_policy: bool = False,
) -> ExtractedMetadata:
    """
    Extract structured metadata conservatively without inventing missing values.

    Uses the trusted Phase 1 manifest for canonical synthetic policies when
    matched by sample status/filename, and regex/title heuristics otherwise.
    """
    manifest_index = load_policy_manifest_index(manifest_path)

    # Trusted manifest match for sample policies
    if is_sample_policy and filename.lower() in manifest_index:
        entry = manifest_index[filename.lower()]
        return ExtractedMetadata(
            policy_id=entry.get("policy_id"),
            policy_title=entry.get("title"),
            policy_version=entry.get("version"),
            effective_date=entry.get("effective_date"),
            owner=entry.get("owner"),
            category=entry.get("category"),
            metadata_source="manifest",
        )

    policy_id_match = POLICY_ID_RE.search(cleaned_text) or POLICY_ID_RE.search(filename)
    policy_id = policy_id_match.group(1).upper() if policy_id_match else None

    version_match = POLICY_VERSION_RE.search(cleaned_text[:1500])
    policy_version = version_match.group(1).lower() if version_match else None

    date_match = EFFECTIVE_DATE_RE.search(cleaned_text[:1500])
    effective_date = date_match.group(1) if date_match else None

    # Derive title from source metadata, Markdown H1, or first meaningful short line
    title: Optional[str] = None
    if source_metadata and source_metadata.get("title"):
        title = str(source_metadata["title"]).strip()
    else:
        for line in cleaned_text.splitlines()[:12]:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("# "):
                title = stripped[2:].strip()
                break
            if (
                len(stripped) >= 4
                and len(stripped) <= 120
                and not stripped.upper().startswith("NOTICE:")
                and not stripped.startswith("|")
            ):
                title = stripped
                break

    if not title:
        title = Path(filename).stem.replace("_", " ").strip() or "Untitled Document"

    owner = (
        str(source_metadata["author"]).strip()
        if source_metadata and source_metadata.get("author")
        else None
    )

    return ExtractedMetadata(
        policy_id=policy_id,
        policy_title=title,
        policy_version=policy_version,
        effective_date=effective_date,
        owner=owner,
        category=None,
        metadata_source="extracted",
    )

