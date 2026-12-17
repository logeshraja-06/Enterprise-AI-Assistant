"""Experiment 12: Invalid & Fabricated Citation Detection."""

from _shared import print_concept_guide
from ai.rag.answer_validator import validate_generated_answer
from ai.rag.models import EvidenceItem


def main() -> None:
    print_concept_guide(
        "12",
        "Invalid & Fabricated Citation Detection",
        meaning="Rejecting model outputs that cite nonexistent evidence markers (e.g. [E9]) or invent unlisted Policy IDs.",
        why_needed="Models sometimes hallucinate a fake reference tag ([E9]) or extrapolate a familiar policy code.",
        how_it_works="answer_validator audits all cited E# markers, policy IDs, and numbers against the supplied snapshot.",
        manual_impl="assert set(cited_ids).issubset(supplied_ids) and no unknown POL-XXX-NNN strings.",
        common_mistakes="Accepting any bracketed '[E9]' string cleanly in UI cards or ignoring uncited answers.",
        limitations="Cannot prove semantic entailment if a model quotes a valid ID next to a paraphrased fallacy.",
        execution_mode="DETERMINISTIC_VALIDATION_TEST",
    )
    e1 = EvidenceItem("E1", "chk_1", "doc_1", "POL-HR-001", "Leave", "v2.1", "HR", "2. PTO", [1], 1, "Employees receive 20 PTO days.", 0.8, 1, "h1", "eh1", "rev", "1.0")
    bad_ans = "Employees receive 25 PTO days according to POL-HR-999 [E9]."
    rep, cits = validate_generated_answer(bad_ans, "How many PTO days?", [e1])
    print("Validation Passed:", rep.passed)
    print("Invalid E# IDs   :", rep.invalid_citation_ids)
    print("Missing Numbers  :", rep.missing_numeric_claims)
    print("Missing PolicyIDs:", rep.missing_policy_ids)
    assert not rep.passed and "E9" in rep.invalid_citation_ids and "25" in rep.missing_numeric_claims and "POL-HR-999" in rep.missing_policy_ids


if __name__ == "__main__":
    main()

