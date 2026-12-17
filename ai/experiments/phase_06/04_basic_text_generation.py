"""
Experiment 04: Basic Non-Streaming Local LLM Generation & Usage Metrics

Concept:
Sends a single prompt to local Ollama `/api/chat` (`stream=False`) and inspects the generated
text plus runtime token counts (`prompt_eval_count`, `eval_count`) and tok/s speed.
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.llm.config import GenerationParameters
from ai.llm.ollama_provider import OllamaProvider


def main() -> None:
    print("=== Experiment 04: Basic Text Generation ===")
    provider = OllamaProvider()
    params = GenerationParameters(temperature=0.2, max_tokens=100, context_length=4096).validate()
    res = provider.generate(
        model_id="qwen2.5:3b",
        prompt="In two crisp sentences, explain why L2 normalization simplifies cosine similarity to a dot product.",
        system="You are a concise AI engineer.",
        params=params,
    )
    print("Response:\n", res["content"])
    print("Prompt tokens:", res["prompt_eval_count"], "| Gen tokens:", res["eval_count"], "| Speed (tok/s):", res["generation_tokens_per_sec"])


if __name__ == "__main__":
    main()

