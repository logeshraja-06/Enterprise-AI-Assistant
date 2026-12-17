"""
Experiment 03: Inspecting Verified Model Architecture, Quantization & Digest

Concept:
Queries Ollama `/api/show` and `/api/tags` to reveal exact parameter count, GGUF quantization,
decoder layers, GQA attention heads, license summary, and effective runtime context limits.
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.llm.ollama_provider import OllamaProvider


def main() -> None:
    print("=== Experiment 03: Model Metadata Inspection ===")
    provider = OllamaProvider()
    meta = provider.show_model("qwen2.5:3b")
    print("Model:", meta.model_id, "| Size GB:", meta.size_gb, "| Quant:", meta.quantization_format)
    print("Arch:", meta.architecture, "| Params:", meta.parameter_count, "| Max Ctx:", meta.model_context_length)
    print("Layers / Q Heads / KV Heads:", meta.details.get("block_count"), meta.details.get("attention_head_count"), meta.details.get("attention_head_count_kv"))
    print("License:", meta.license_name)


if __name__ == "__main__":
    main()

