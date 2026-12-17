# PyTorch & NVIDIA CUDA Hardware Guide (Phase 4)

## 1. Distinguishing GPU Hardware, Driver, Toolkit, and PyTorch CUDA Runtime
When running deep learning workloads on Windows 11, four distinct layers interact:

1. **Physical GPU & VRAM**: **NVIDIA GeForce RTX 4050 Laptop GPU** with **6,140 MiB** (`6,438,780,928` bytes) dedicated GDDR6 VRAM and Tensor/CUDA cores designed for massively parallel matrix multiplications.
2. **NVIDIA Display Driver (`610.91` / CUDA UMD `13.3`)**: Kernel-mode and user-mode OS driver (`nvidia-smi`) that exposes the GPU hardware to Windows and provides backward-compatible support for CUDA runtimes `<= 13.3`.
3. **System CUDA Toolkit (`nvcc`)**: Optional developer SDK needed only when compiling custom C++/CUDA kernels (`torch.utils.cpp_extension`). Not required for running prebuilt PyTorch wheels.
4. **PyTorch Bundled CUDA Runtime (`torch 2.14.1+cu126`, CUDA `12.6`)**: Precompiled CUDA 12.6 + cuBLAS + cuDNN libraries packaged directly inside `backend/.venv`. PyTorch talks straight to the installed NVIDIA driver without requiring a system-wide CUDA 12.6 Toolkit installation.

## 2. Verified Environment Diagnostics (Measured)
- **Python**: `3.10.11` (`backend/.venv`)
- **PyTorch**: `2.14.1+cu126` (`pip check`: `No broken requirements found.`)
- **`torch.cuda.is_available()`**: `True`
- **`torch.version.cuda`**: `"12.6"`
- **Device 0**: `NVIDIA GeForce RTX 4050 Laptop GPU` (`6140 MiB` VRAM)
- **Live CUDA Tensor Verification**: Matrix multiply `(256, 384) @ (384, 256)` on `cuda:0` succeeded cleanly with `dtype=torch.float32`.

## 3. Device Selection Architecture (`auto` / `cpu` / `cuda`)
Implemented in [`ai/embeddings/model_loader.py`](file:///e:/Enterprise%20Ai%20Project/enterprise-ai-assistant/ai/embeddings/model_loader.py):
- `auto`: Uses `cuda` if `torch.cuda.is_available()` is `True`, otherwise records an explicit fallback reason and runs on `cpu`.
- `cpu`: Forces host CPU inference (useful for baseline parity checks and low-VRAM hosts).
- `cuda`: Explicitly requires CUDA and raises structured `503 CUDA_UNAVAILABLE` if unavailable rather than silently lying about GPU usage.

### Why Single-Process Singleton Ownership Matters on a 6GB Laptop GPU
Loading duplicate copies of neural networks across multiple Uvicorn workers or duplicate `AutoModel` instances wastes VRAM. `MiniLMEmbeddingModelManager` uses a process-wide thread-safe lock (`threading.Lock`) and moves one shared model cleanly between devices when needed (`model.to(target_device)` + `torch.cuda.empty_cache()` when moving off GPU). Note: **never** claim GPU acceleration simply because a GPU exists — every API response reports the actual `device_used` (`"cuda"` or `"cpu"`).

