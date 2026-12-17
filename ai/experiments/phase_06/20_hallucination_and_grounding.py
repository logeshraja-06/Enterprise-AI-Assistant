"""
Experiment 20: Hallucination vs. Manual Grounding Comparison

Concept:
Compares ungrounded company-specific queries against supplying the authoritative policy text
manually, proving why Phase 7 automated ChromaDB RAG injection is mandatory before deployment.
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.llm.evaluation import run_hallucination_experiments
from ai.llm.ollama_provider import OllamaProvider


def main() -> None:
    print("=== Experiment 20: Hallucination & Grounding Limitations ===")
    provider = OllamaProvider()
    res = run_hallucination_experiments(provider, "qwen2.5:3b")
    for c in res["cases"]:
        print(f"\n[{c['case_id']}] {c['title']}")
        print("Output:", c["response"][:240].replace("\n", " "))
        print("Matched expected tokens:", c["expected_tokens_matched"])


if __name__ == "__main__":
    main()

