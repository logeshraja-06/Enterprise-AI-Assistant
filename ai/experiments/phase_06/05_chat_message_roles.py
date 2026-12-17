"""
Experiment 05: Chat Message Roles (`system`, `user`, `assistant`)

Concept:
Structured chat APIs separate behavioral rules (`system`), user requests (`user`), and prior replies
(`assistant`) so the model distinguishes instructions from conversational turns cleanly.
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.llm.config import GenerationParameters
from ai.llm.ollama_provider import OllamaProvider


def main() -> None:
    print("=== Experiment 05: Chat Message Roles ===")
    provider = OllamaProvider()
    messages = [
        {"role": "system", "content": "Always start replies with `[NEXORA-TUTOR]`."},
        {"role": "user", "content": "Remember variable X = 42."},
        {"role": "assistant", "content": "[NEXORA-TUTOR] Noted, X is 42."},
        {"role": "user", "content": "What is X * 2?"},
    ]
    res = provider.chat("qwen2.5:3b", messages, GenerationParameters(temperature=0.0, max_tokens=60).validate())
    print("Multi-role reply:", res["content"])


if __name__ == "__main__":
    main()

