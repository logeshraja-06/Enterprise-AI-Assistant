"""Experiment 13: Numeric Consistency Checking (Dates, Dollars, Percentages, Quotas)."""

from _shared import print_concept_guide
from ai.rag.answer_validator import validate_generated_answer
from ai.rag.models import EvidenceItem


def main() -> None:
    print_concept_guide(
        "13",
        "Numeric Consistency Validation",
        meaning="Verifying that every numeric figure, dollar limit, and percentage in an answer appears in retrieved evidence.",
        why_needed="Small LLMs may subtly alter $50 to $60 or 14 days to 15 days under sampling entropy.",
        how_it_works="Regex extracts numeric tokens from the answer (excluding [E#] and list indices) and checks evidence text.",
        manual_impl="assert answer_numbers.issubset(evidence_numbers | question_numbers).",
        common_mistakes="Failing to handle commas ($1,500) or splitting Policy IDs like POL-HR-001 as numeric claim '001'.",
        limitations="Allows correctly extracted numbers; cannot verify if a model swapped two valid numbers between clauses.",
        execution_mode="DETERMINISTIC_VALIDATION_TEST",
    )
    e1 = EvidenceItem("E1", "c1", "d1", "POL-FIN-001", "Expense", "v1.2", "Finance", "3. Travel", [1], 1, "Domestic travel meals are capped at $50 USD per day; receipts due within 30 calendar days.", 0.82, 1, "h1", "eh1", "rev", "1.0")
    ok_rep, _ = validate_generated_answer("Domestic meals are capped at $50 per day [E1].", "Meal cap?", [e1])
    bad_rep, _ = validate_generated_answer("Domestic meals are capped at $65 per day [E1].", "Meal cap?", [e1])
    print("Grounded $50 passed:", ok_rep.passed, "| Hallucinated $65 passed:", bad_rep.passed, "notes:", bad_rep.missing_numeric_claims)
    assert ok_rep.passed and not bad_rep.passed and "$65" in bad_rep.missing_numeric_claims


if __name__ == "__main__":
    main()

