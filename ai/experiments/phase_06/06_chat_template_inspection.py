"""
Experiment 06: ChatML Template Inspection

Concept:
Models expect special role delimiters (`<|im_start|>role ... <|im_end|>` for Qwen2.5 ChatML).
Our backend passes structured role dictionaries to Ollama's template engine rather than manually
concatenating raw control tokens into user strings.
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.llm.chat_templates import render_chatml_preview
from ai.llm.ollama_provider import OllamaProvider


def main() -> None:
    print("=== Experiment 06: Chat Template Inspection ===")
    provider = OllamaProvider()
    meta = provider.show_model("qwen2.5:3b")
    print("Ollama model template snippet:\n", (meta.template_preview or "")[:220])
    sample = render_chatml_preview([
        {"role": "system", "content": "Answer concisely."},
        {"role": "user", "content": "Define GGUF."},
    ])
    print("\nConceptual rendered ChatML prompt:\n", sample)


if __name__ == "__main__":
    main()

