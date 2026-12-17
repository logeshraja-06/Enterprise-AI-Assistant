"""Experiment 07: Context Deduplication — Removing identical/near-duplicate chunks cleanly."""

from _shared import print_concept_guide
from ai.rag.evidence_selector import select_and_assess_evidence
from ai.rag.models import EvidenceItem
from ai.rag.query_processor import analyze_standalone_query


def main() -> None:
    print_concept_guide(
        "07",
        "Context Deduplication",
        meaning="Dropping exact hash duplicates and >88% text-overlap chunks before prompt assembly.",
        why_needed="Duplicate chunks consume scarce 4096 tokens and create redundant [E1]/[E2] confusion.",
        how_it_works="Tracks seen chunk_content_hash values plus difflib prefix similarity inside identical document IDs.",
        manual_impl="if chunk.hash in seen_hashes: reject('exact_duplicate_content').",
        common_mistakes="Silently deduplicating across different policies even when two policies discuss separate conditions.",
        limitations="Heuristic character similarity threshold (0.88) assumes near-identical phrasing equals redundancy.",
        execution_mode="DETERMINISTIC_UNIT_SIMULATION (no LLM needed)",
    )
    qa = analyze_standalone_query("How many PTO days do employees get?")
    e1 = EvidenceItem("E1", "c1", "doc1", "POL-HR-001", "Leave", "v2.1", "HR", "2. PTO", [1], 1, "Full-time employees receive 20 business days of PTO per calendar year.", 0.85, 1, "hash_abc", "eh1", "rev1", "1.0")
    e2 = EvidenceItem("E2", "c2", "doc1", "POL-HR-001", "Leave", "v2.1", "HR", "2. PTO dup", [1], 2, "Full-time employees receive 20 business days of PTO per calendar year.", 0.84, 2, "hash_abc", "eh2", "rev1", "1.0")
    rep = select_and_assess_evidence(qa, [e1, e2])
    print("Selected:", [e.chunk_id for e in rep.selected_evidence], "| Rejected:", [(e.chunk_id, e.rejection_reason) for e in rep.rejected_evidence])
    assert len(rep.selected_evidence) == 1 and rep.rejected_evidence[0].rejection_reason == "exact_duplicate_content"


if __name__ == "__main__":
    main()

