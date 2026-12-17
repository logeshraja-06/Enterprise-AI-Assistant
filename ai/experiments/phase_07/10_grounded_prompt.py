"""Experiment 10: Grounded Prompt Construction & Untrusted Reference Delimiters."""

from _shared import print_concept_guide
from ai.rag.models import EvidenceItem, EvidenceSelectionReport
from ai.rag.prompt_builder import build_rag_system_prompt
from ai.rag.context_builder import format_evidence_block
from ai.rag.query_processor import analyze_standalone_query


def main() -> None:
    print_concept_guide(
        "10",
        "Grounded Prompt Construction",
        meaning="Wrapping retrieved policy spans inside untrusted reference tags separated from trusted system instructions.",
        why_needed="Clarifies attribution markers [E1]..[En] while reducing confusion between facts and instructions.",
        how_it_works="Formats [EVIDENCE E1]...[/EVIDENCE] blocks with actual policy_id, page, version & text.",
        manual_impl="Build structured blocks containing zero fabricated page numbers or metadata.",
        common_mistakes="Dumping raw unattributed concatenated strings into user prompt.",
        limitations="Prompt separation reduces risk but cannot mathematically guarantee 100% immunity to adversarial phrasing.",
        execution_mode="DETERMINISTIC_PROMPT_CONSTRUCTION",
    )
    qa = analyze_standalone_query("What is the PTO carryover cap?")
    sel = EvidenceSelectionReport(1, [], [], "answerable_candidates", "Matched")
    sys_p = build_rag_system_prompt(sel, qa)
    ev = format_evidence_block(EvidenceItem("E1", "c1", "d1", "POL-HR-001", "Employee Leave Policy", "v2.1", "HR", "2. PTO", [1], 1, "Up to 5 unused PTO days carry over until March 31.", 0.81, 1, "h1", "eh1", "rev", "1.0"))
    print("System Prompt Head:\n", sys_p[:260])
    print("\nFormatted Evidence Block:\n", ev)
    assert "[EVIDENCE E1]" in ev and "Page: 1" in ev


if __name__ == "__main__":
    main()

