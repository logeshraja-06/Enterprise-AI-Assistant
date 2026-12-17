"""
Experiment 16: Retrieval Evaluation Dataset Inspection

Concept:
Evaluation requires non-circular ground-truth labels derived from authoritative policy rules and
factual spans—kept strictly separate for answerable, unanswerable, and ambiguous queries.
"""

import json
import pathlib
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[3]


def main() -> None:
    print("=== Experiment 16: Retrieval Evaluation Dataset ===")
    labels_path = ROOT / "datasets" / "evaluation" / "retrieval_relevance_labels.json"
    data = json.loads(labels_path.read_text(encoding="utf-8"))
    counts = Counter(a["category"] for a in data["annotations"])
    print("Dataset version:", data["dataset_version"], "| Notice:", data["annotation_notice"])
    print("Category breakdown:", dict(counts))
    sample = next(a for a in data["annotations"] if a["category"] == "answerable")
    print("Sample answerable:", sample["question_id"], "| policies:", sample["expected_policy_ids"], "| relevant_chunks:", len(sample["relevant_chunk_ids"]))


if __name__ == "__main__":
    main()

