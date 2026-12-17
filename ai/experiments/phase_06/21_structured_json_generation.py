"""
Experiment 21 (Optional): Structured JSON Schema Generation & Validation

Concept:
Verifies deterministic `json.loads()` parsing over schema-constrained prompts at low temperature.
"""

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.llm.config import GenerationParameters
from ai.llm.ollama_provider import OllamaProvider


def main() -> None:
    print("=== Experiment 21: Structured JSON Generation ===")
    provider = OllamaProvider()
    res = provider.chat(
        "qwen2.5:3b",
        [
            {"role": "system", "content": 'Return ONLY valid JSON with keys "policy_id", "pto_days", "carryover_days". No markdown fences.'},
            {"role": "user", "content": "POL-HR-001 grants 20 annual PTO days and allows 5 days carryover until March 31."},
        ],
        GenerationParameters(temperature=0.0, max_tokens=100).validate(),
    )
    print("Raw output:", res["content"])
    parsed = json.loads(res["content"].strip().strip("`").replace("json\n", "", 1))
    print("Parsed JSON object:", parsed)


if __name__ == "__main__":
    main()

