"""Experiment 17: Conflicting Policy Evidence Detection."""

from _shared import print_concept_guide
from ai.rag.evidence_selector import select_and_assess_evidence
from ai.rag.models import EvidenceItem
from ai.rag.query_processor import analyze_standalone_query


def main() -> None:
    print_concept_guide(
        "17",
        "Conflicting Policy Evidence Detection",
        meaning="Identifying incompatible or contradictory directives across separate documents without picking arbitrarily.",
        why_needed="Outdated addenda or overlapping policy drafts can contain contradictory permissions/prohibitions.",
        how_it_works="Compares cross-document selected chunks sharing topic overlap where one states prohibition and the other permission.",
        manual_impl="If cross-doc shared topics >= 5 and opposing allow/prohibit polarity -> surface conflict_detected=True.",
        common_mistakes="Falsely flagging an intra-document exception (e.g. $75 gift limit vs gift card prohibition) as a conflict.",
        limitations="Cross-document numeric conflict checks are heuristic; true semantic contradiction NLI stays human/Phase 8+",
        execution_mode="DETERMINISTIC_CONFLICT_SIMULATION",
    )
    qa = analyze_standalone_query("Can remote contractors expense coworking software under company cards?")
    e1 = EvidenceItem("E1", "c1", "doc_A", "POL-FIN-001", "Finance", "v1.0", "Finance", "Remote Software", [1], 1, "Remote contractors software coworking cards expenses are permitted and reimbursed up to $100.", 0.85, 1, "h1", "eh1", "rev", "1.0")
    e2 = EvidenceItem("E2", "c2", "doc_B", "POL-SEC-002", "Security Draft", "v2.0", "Security", "Remote Software", [1], 1, "Remote contractors software coworking cards expenses are prohibited and never reimbursed.", 0.82, 2, "h2", "eh2", "rev", "1.0")
    rep = select_and_assess_evidence(qa, [e1, e2])
    print("Assessment:", rep.answerability_assessment, "| Conflict:", rep.conflict_detected, "| Details:", rep.conflict_details)
    assert rep.conflict_detected and rep.answerability_assessment == "conflicting"


if __name__ == "__main__":
    main()

