"""Experiment 22: Automated RAG Evaluation Metrics (Separating Retrieval, Citations & Claims)."""

import json
from _shared import PROJECT_ROOT, print_concept_guide
from ai.rag.evaluation import _check_required_claims, _evaluate_retrieval_hit_mrr


def main() -> None:
    print_concept_guide(
        "22",
        "RAG Evaluation Metrics & Denominator Hygiene",
        meaning="Measuring Hit@K/MRR separately from citation validity, abstention rate, and numeric/claim preservation.",
        why_needed="A single headline 'accuracy %' hides whether failures came from retrieval misses, bad abstention, or formatting.",
        how_it_works="Computes deterministic retrieval hit ratios alongside per-category generation checks with explicit numerators.",
        manual_impl="Report numerator/denominator + scoring method for Hit@1/5, Abstention, Clarification, Citations & Claims.",
        common_mistakes="Treating heuristic substring checks as complete semantic entailment proof.",
        limitations="Paraphrases ('not allowed' vs 'prohibited') require human review or careful negation sets.",
        execution_mode="DETERMINISTIC_METRIC_CALCULATION",
    )
    ret = _evaluate_retrieval_hit_mrr(["chk_b", "chk_a"], ["chk_a"])
    claims = _check_required_claims("Employees get 20 PTO days [E1], carrying up to 5 until March 31.", ["20", "5", "March 31"], [])
    print("Sample Retrieval Metrics (Rank #2):", ret)
    print("Sample Claim Match Report         :", claims)
    eval_file = PROJECT_ROOT / "storage/llm_eval/latest_rag_evaluation.json"
    if eval_file.exists():
        data = json.loads(eval_file.read_text(encoding="utf-8"))
        print("Latest Persisted Summary:", json.dumps(data.get("summary", {}), indent=2)[:500])
    assert ret["mrr"] == 0.5 and claims["all_claims_matched"]


if __name__ == "__main__":
    main()

