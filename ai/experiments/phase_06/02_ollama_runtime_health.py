"""
Experiment 02: Local Ollama Runtime Health Check

Concept:
Before issuing generative LLM prompts, verify local loopback connectivity (`127.0.0.1:11434`),
server version, and installed/running models via httpx without calling external APIs.
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.llm.ollama_provider import OllamaProvider


def main() -> None:
    print("=== Experiment 02: Ollama Runtime Health Check ===")
    provider = OllamaProvider()
    health = provider.health_check()
    print("Health:", health)


if __name__ == "__main__":
    main()

