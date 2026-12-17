"""
Experiment 14: Quantization Weight Memory & Block Overhead Calculator

Concept:
Separates model parameter weights across FP32, FP16, INT8/Q8_0, and Q4_K_M/Q4_0 (~0.5625 B/param
accounting for block quantization scales) plus FP16 KV cache memory against the 6GB RTX 4050 GPU.
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.llm.model_registry import compute_theoretical_quantization_memory


def main() -> None:
    print("=== Experiment 14: Quantization Memory Calculation (3.09B @ ctx=4096) ===")
    report = compute_theoretical_quantization_memory(parameters_billions=3.09, context_length=4096)
    for row in report["formats"]:
        print(
            f"{row['format']:28s} | weights={row['weights_gb']:5.2f} GB | "
            f"total_est={row['estimated_total_vram_gb']:5.2f} GB | fits_6gb={row['fits_6gb_rtx4050']}"
        )


if __name__ == "__main__":
    main()

