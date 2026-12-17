"""Recommended local model catalog & theoretical quantization memory calculator."""

from typing import Any, Dict, List

RECOMMENDED_LOCAL_MODELS: List[Dict[str, Any]] = [
    {
        "model_id": "qwen2.5:3b",
        "display_name": "Qwen 2.5 3B Instruct",
        "family": "qwen2",
        "parameters_b": 3.09,
        "recommended_for_rtx4050_6gb": True,
        "estimated_download_gb": 1.9,
        "notes": "Default Phase 6 model: strong instruction adherence, JSON formatting, and fits comfortably in 6GB VRAM alongside MiniLM.",
    },
    {
        "model_id": "qwen2.5:1.5b",
        "display_name": "Qwen 2.5 1.5B Instruct",
        "family": "qwen2",
        "parameters_b": 1.54,
        "recommended_for_rtx4050_6gb": True,
        "estimated_download_gb": 1.0,
        "notes": "Ultra-fast lightweight option (~1 GB) leaving generous VRAM headroom.",
    },
    {
        "model_id": "llama3.2:3b",
        "display_name": "Llama 3.2 3B Instruct",
        "family": "llama",
        "parameters_b": 3.21,
        "recommended_for_rtx4050_6gb": True,
        "estimated_download_gb": 2.0,
        "notes": "Optional alternative 3B instruction model for comparison.",
    },
    {
        "model_id": "gemma3:4b",
        "display_name": "Gemma 3 4B Instruct",
        "family": "gemma3",
        "parameters_b": 4.3,
        "recommended_for_rtx4050_6gb": True,
        "estimated_download_gb": 3.3,
        "notes": "Heavier 4B option (~3.3 GB); fits in 6GB VRAM at smaller context sizes.",
    },
]

QUANTIZATION_BIT_WIDTHS: Dict[str, float] = {
    "FP32 (32-bit float)": 4.0,
    "FP16 / BF16 (16-bit float)": 2.0,
    "INT8 / Q8_0 (8-bit quantized)": 1.0625,  # 32-weight block + fp16 scale overhead
    "Q4_K_M (4-bit k-quant mixed)": 0.5625,  # ~4.5 bits/weight avg incl. super-block scales
    "Q4_0 (4-bit legacy block)": 0.5625,      # 16 bytes weights + 2 bytes fp16 scale per 32 weights
}


def compute_theoretical_quantization_memory(
    parameters_billions: float,
    context_length: int = 4096,
    num_layers: int = 36,
    num_kv_heads: int = 2,
    head_dim: int = 128,
) -> Dict[str, Any]:
    """
    Theoretical memory calculator separating weight storage, block-scale overhead,
    and FP16 KV-cache activation buffers (distinct from Ollama runtime allocations).
    """
    params = max(0.1, float(parameters_billions)) * 1e9
    kv_cache_mb = round((2 * num_layers * num_kv_heads * head_dim * context_length * 2) / (1024**2), 2)
    compute_scratch_mb = 320.0  # Typical CUDA cuBLAS/ggml activation buffer estimate

    rows = []
    for label, bytes_per_param in QUANTIZATION_BIT_WIDTHS.items():
        weights_gb = (params * bytes_per_param) / (1024**3)
        total_est_gb = weights_gb + ((kv_cache_mb + compute_scratch_mb) / 1024.0)
        rows.append(
            {
                "format": label,
                "effective_bytes_per_param": bytes_per_param,
                "weights_gb": round(weights_gb, 2),
                "kv_cache_mb": kv_cache_mb,
                "activation_scratch_mb": compute_scratch_mb,
                "estimated_total_vram_gb": round(total_est_gb, 2),
                "fits_6gb_rtx4050": total_est_gb <= 5.5,
            }
        )
    return {
        "parameters_billions": parameters_billions,
        "context_length": context_length,
        "kv_cache_fp16_mb": kv_cache_mb,
        "disclaimer": "Theoretical calculation only. Actual Ollama runtime memory varies with ggml buffer alignment, CUDA context (~300 MB), and OS driver overhead.",
        "formats": rows,
    }

