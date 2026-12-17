"""Citation marker parsing, validation against evidence snapshot, and SQLite resolution."""

import re
from typing import Dict, List, Optional, Tuple

from ai.rag.models import EvidenceItem, RAGCitation

# Matches [E1], [E1, E2], [E1][E2], or standalone E1 / E2 references
CITATION_GROUP_RE = re.compile(r"\[([^\]]*\bE\d+\b[^\]]*)\]|\b(E\d+)\b")
EVIDENCE_TOKEN_RE = re.compile(r"\b(E\d+)\b")


def extract_cited_evidence_ids(answer_text: str) -> List[str]:
    """Extract ordered unique evidence IDs (e.g. ['E1', 'E2']) referenced in generated text."""
    seen = set()
    ordered: List[str] = []
    for match in CITATION_GROUP_RE.finditer(answer_text or ""):
        chunk = match.group(1) or match.group(2) or ""
        for eid in EVIDENCE_TOKEN_RE.findall(chunk):
            norm = eid.upper()
            if norm not in seen:
                seen.add(norm)
                ordered.append(norm)
    return ordered


def resolve_citations(
    answer_text: str,
    supplied_evidence: List[EvidenceItem],
    active_chunk_hashes: Optional[Dict[str, str]] = None,
) -> Tuple[List[RAGCitation], List[str]]:
    """
    Resolve every model-emitted E# identifier against the supplied retrieval snapshot
    and authoritative SQLite chunk hash map (when available).
    Returns (resolved_valid_citations, invalid_evidence_ids).
    """
    evidence_map = {item.evidence_id.upper(): item for item in supplied_evidence}
    cited_ids = extract_cited_evidence_ids(answer_text)

    resolved: List[RAGCitation] = []
    invalid_ids: List[str] = []

    for eid in cited_ids:
        item = evidence_map.get(eid)
        if item is None:
            invalid_ids.append(eid)
            continue

        source_status = "verified_active"
        if active_chunk_hashes is not None:
            current_hash = active_chunk_hashes.get(item.chunk_id)
            if current_hash is None:
                source_status = "source_deleted"
            elif current_hash != item.chunk_content_hash:
                source_status = "source_modified"

        resolved.append(
            RAGCitation(
                evidence_id=item.evidence_id,
                document_id=item.document_id,
                policy_id=item.policy_id,
                policy_title=item.policy_title,
                policy_version=item.policy_version,
                chunk_id=item.chunk_id,
                source_page_numbers=list(item.source_page_numbers),
                section_heading=item.section_heading,
                excerpt=item.chunk_text,
                cosine_similarity=round(float(item.cosine_similarity), 4),
                chunk_content_hash=item.chunk_content_hash,
                source_status=source_status,
                valid_reference=True,
            )
        )

    return resolved, invalid_ids

