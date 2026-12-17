"""
Experiment 04: CPU vs. CUDA Tensor Operations

Concept:
CPU memory (system RAM) and GPU memory (VRAM) are separate physical address spaces.
To run PyTorch ops on an NVIDIA GPU, both tensors must be explicitly moved to `cuda`.

Why Needed:
Shows actual device placement, CUDA synchronization before timing GPU work, and graceful CPU fallback.

Common Mistakes:
- Adding a CPU tensor and a CUDA tensor (`RuntimeError: Expected all tensors to be on the same device`).
- Timing GPU code without `torch.cuda.synchronize()` (CUDA kernel launches are asynchronous!).
"""

import time
import torch


def main() -> None:
    print("=== Experiment 04: CPU vs. CUDA Tensor Operations ===")
    print(f"torch.__version__: {torch.__version__}")
    print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")

    size = 1024
    a_cpu = torch.randn((size, size), device="cpu", dtype=torch.float32)
    b_cpu = torch.randn((size, size), device="cpu", dtype=torch.float32)

    t0 = time.perf_counter()
    c_cpu = a_cpu @ b_cpu
    cpu_ms = (time.perf_counter() - t0) * 1000
    print(f"CPU matmul {tuple(c_cpu.shape)} on {c_cpu.device}: {cpu_ms:.3f} ms")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}, CUDA runtime: {torch.version.cuda}")
        a_gpu = a_cpu.to("cuda")
        b_gpu = b_cpu.to("cuda")
        # Warmup
        _ = a_gpu @ b_gpu
        torch.cuda.synchronize()

        t1 = time.perf_counter()
        c_gpu = a_gpu @ b_gpu
        torch.cuda.synchronize()
        gpu_ms = (time.perf_counter() - t1) * 1000
        print(f"CUDA matmul {tuple(c_gpu.shape)} on {c_gpu.device}: {gpu_ms:.3f} ms")

        max_diff = float(torch.max(torch.abs(c_cpu - c_gpu.cpu())).item())
        print(f"Max numerical diff (CPU vs GPU): {max_diff:.2e} (IEEE-754 FMA reduction differences)")
    else:
        print("CUDA unavailable -> using CPU fallback.")


if __name__ == "__main__":
    main()

