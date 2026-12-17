"""
Experiment 19: Live Cold/Warm Load, TTFT, tok/s & MiniLM Coexistence Benchmark

Concept:
Executes real local Ollama generation measurements on this RTX 4050 laptop and verifies that
Phase 4 MiniLM embeddings and Phase 6 Qwen2.5 coexist safely within 6GB VRAM.
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.llm.diagnostics import run_llm_benchmarks
from ai.llm.ollama_provider import OllamaProvider


def main() -> None:
    print("=== Experiment 19: CPU/GPU & Coexistence Benchmark ===")
    provider = OllamaProvider()
    res = run_llm_benchmarks(
        provider=provider,
        model_id="qwen2.5:3b",
        test_minilm_coexistence=True,
        minilm_cache_dir=ROOT / "storage" / "model_cache",
    )
    print("Cold load (ms):", res["cold_load"]["load_duration_ms"], "| Placement:", res["cold_load"]["placement"])
    print("Warm TTFT median (ms):", res["warm_streaming_summary"]["ttft_median_ms"])
    print("Gen speed median (tok/s):", res["warm_streaming_summary"]["generation_tok_per_sec_median"])
    print("MiniLM Coexistence:", res["minilm_coexistence"])


if __name__ == "__main__":
    main()

