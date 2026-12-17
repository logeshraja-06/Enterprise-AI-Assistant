"""Experiment 11: Citation Mapping — Resolving temporary E1/E2 markers to SQLite documents."""

from _shared import print_concept_guide
from ai.rag.citation_manager import extract_cited_evidence_ids, resolve_citations
from ai.rag.models import EvidenceItem


def main() -> None:
    print_concept_guide(
        "11",
        "Citation Mapping & Source Resolution",
        meaning="Translating short model-emitted markers ([E1]) back into verifiable SQLite documents and page numbers.",
        why_needed="LLMs frequently hallucinate exact UUIDs or page numbers if forced to recall raw chunk_ids verbatim.",
        how_it_works="Regex extracts E# markers from answer text -> looks up supplied snapshot -> checks live chunk hashes.",
        manual_impl="matches = re.findall(r'\\bE\\d+\\b', answer) -> lookup evidence_map[m].",
        common_mistakes="Letting the LLM invent document URLs or page numbers without server-side snapshot mapping.",
        limitations="Valid marker attribution proves the source existed in context, not that every word of prose was entailed.",
        execution_mode="DETERMINISTIC_SNAPSHOT_RESOLUTION",
    )
    e1 = EvidenceItem("E1", "chk_99c", "doc_d78", "POL-HR-001", "Employee Leave Policy", "v2.1", "HR", "2. PTO", [1], 1, "20 business days PTO.", 0.8, 1, "h_active", "eh", "rev", "1.0")
    ans = "Full-time employees receive 20 business days of PTO [E1]."
    ids = extract_cited_evidence_ids(ans)
    cits, bad = resolve_citations(ans, [e1], active_chunk_hashes={"chk_99c": "h_active"})
    print("Extracted IDs:", ids, "| Invalid:", bad)
    print("Resolved Citation:", cits[0].to_dict())
    assert len(cits) == 1 and not bad and cits[0].source_status == "verified_active"


if __name__ == "__main__":
    main()

