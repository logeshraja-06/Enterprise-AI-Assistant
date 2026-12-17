"""
Production inference encoder, educational transformer inspector, and
manual AutoModel vs. official SentenceTransformer comparison utilities.
"""

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ai.embeddings.config import EXPECTED_MAX_SEQ_LENGTH
from ai.embeddings.model_loader import EmbeddingModelError, MiniLMEmbeddingModelManager
from ai.embeddings.normalization import l2_normalize_pytorch
from ai.embeddings.pooling import mean_pool_pytorch
from ai.embeddings.similarity import cosine_similarity


def build_embedding_input(
    chunk_text: str,
    contextual_heading: Optional[str] = None,
    input_mode: str = "heading_plus_text",
) -> str:
    """
    Construct the exact input string fed to BOTH token-limit validation
    and neural network encoding. Preserves original chunk_text untouched.
    """
    clean_chunk = (chunk_text or "").strip()
    if input_mode == "heading_plus_text" and contextual_heading and contextual_heading.strip():
        return f"{contextual_heading.strip()}\n\n{clean_chunk}"
    return clean_chunk


def count_encoded_tokens(model, text: str) -> int:
    """Count exact encoded tokens including [CLS] and [SEP] using the model's tokenizer."""
    tok = model.tokenizer
    encoded = tok(text, add_special_tokens=True, truncation=False)
    return len(encoded["input_ids"])


def validate_texts_for_encoding(
    model,
    texts: List[str],
    max_seq_length: int = EXPECTED_MAX_SEQ_LENGTH,
) -> List[int]:
    """
    Validate all inputs are non-empty and within the effective 256-token limit.
    Never silently truncates policy content.
    """
    if not texts:
        raise EmbeddingModelError(
            "EMPTY_TEXT_LIST", "At least one text input is required for encoding.", 400
        )

    token_counts: List[int] = []
    for idx, text in enumerate(texts):
        if not isinstance(text, str) or not text.strip():
            raise EmbeddingModelError(
                "EMPTY_INPUT_TEXT",
                f"Input text at index {idx} is empty or whitespace.",
                400,
            )
        t_count = count_encoded_tokens(model, text)
        if t_count > max_seq_length:
            raise EmbeddingModelError(
                "INPUT_EXCEEDS_MAX_SEQ_LENGTH",
                f"Input at index {idx} requires {t_count} encoded tokens, exceeding model limit {max_seq_length}. "
                "Silent truncation is disabled.",
                400,
            )
        token_counts.append(t_count)
    return token_counts


def encode_texts(
    manager: MiniLMEmbeddingModelManager,
    texts: List[str],
    batch_size: int = 16,
    normalize_embeddings: bool = True,
    device_preference: Optional[str] = None,
    precision: str = "float32",
    max_seq_length: int = EXPECTED_MAX_SEQ_LENGTH,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Encode one or more validated texts into FP32 embeddings using SentenceTransformer.
    Uses model.eval() + torch.inference_mode() and bounded concurrency.
    """
    import torch

    model = manager.get_model(requested_device=device_preference)
    token_counts = validate_texts_for_encoding(
        model, texts, max_seq_length=max_seq_length
    )
    active_device = manager._active_device or "cpu"

    if precision == "float16" and active_device != "cuda":
        raise EmbeddingModelError(
            "FP16_REQUIRES_CUDA",
            "FP16 inference benchmarking requires an active CUDA device.",
            400,
        )

    started = time.perf_counter()
    with manager.inference_guard():
        with torch.inference_mode():
            if active_device == "cuda":
                torch.cuda.synchronize()
            if precision == "float16" and active_device == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    vecs = model.encode(
                        texts,
                        batch_size=batch_size,
                        normalize_embeddings=normalize_embeddings,
                        convert_to_numpy=True,
                        show_progress_bar=False,
                    )
            else:
                vecs = model.encode(
                    texts,
                    batch_size=batch_size,
                    normalize_embeddings=normalize_embeddings,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
            if active_device == "cuda":
                torch.cuda.synchronize()

    latency_ms = round((time.perf_counter() - started) * 1000, 3)
    arr = np.asarray(vecs, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)

    return arr, {
        "device_used": active_device,
        "precision": precision,
        "dtype": str(arr.dtype),
        "batch_size": batch_size,
        "normalized": normalize_embeddings,
        "token_counts": token_counts,
        "latency_ms": latency_ms,
        "embeddings_per_second": round(len(texts) / max(latency_ms / 1000.0, 1e-6), 2),
    }


def inspect_transformer_forward(
    manager: MiniLMEmbeddingModelManager,
    text: str,
    device_preference: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Educational Transformer inspection mode for a bounded sample text (<= 256 tokens).
    Captures intermediate tensor shapes, layer count, hidden states, pooling, and
    bounded attention preview without altering normal production inference.
    """
    import torch

    if not text or not text.strip():
        raise EmbeddingModelError("EMPTY_INPUT_TEXT", "Sample text cannot be empty.", 400)
    if len(text) > 2000:
        raise EmbeddingModelError(
            "INSPECTION_TEXT_TOO_LONG",
            "Educational inspection input is bounded to 2,000 characters.",
            400,
        )

    model = manager.get_model(requested_device=device_preference)
    validate_texts_for_encoding(model, [text], max_seq_length=model.max_seq_length)
    active_device = manager._active_device or "cpu"
    tok = model.tokenizer
    auto_model = model[0].auto_model
    cfg = auto_model.config

    started = time.perf_counter()
    with manager.inference_guard():
        with torch.inference_mode():
            encoded = tok(
                text,
                return_tensors="pt",
                padding=False,
                truncation=False,
                add_special_tokens=True,
            )
            input_ids = encoded["input_ids"].to(active_device)
            attention_mask = encoded["attention_mask"].to(active_device)

            # Initial token + positional + token_type embedding layer
            initial_emb = auto_model.embeddings(input_ids=input_ids)

            if active_device == "cuda":
                torch.cuda.synchronize()
            outputs = auto_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                output_attentions=True,
            )
            if active_device == "cuda":
                torch.cuda.synchronize()

            last_hidden = outputs.last_hidden_state
            pooled = mean_pool_pytorch(last_hidden, attention_mask)
            normalized = l2_normalize_pytorch(pooled)

            # Bounded attention check (head 0 of final layer, first <= 16 tokens)
            attention_info: Dict[str, Any]
            if outputs.attentions is not None and len(outputs.attentions) > 0:
                last_attn = outputs.attentions[-1][0]  # (num_heads, seq, seq)
                cap = min(12, last_attn.shape[1])
                head0_slice = last_attn[0, :cap, :cap].detach().cpu().numpy()
                attention_info = {
                    "supported": True,
                    "attention_tensor_shape": list(outputs.attentions[-1].shape),
                    "preview_layer": len(outputs.attentions),
                    "preview_head": 0,
                    "preview_token_cap": cap,
                    "matrix_preview": [
                        [round(float(v), 4) for v in row] for row in head0_slice
                    ],
                    "note": "Attention weights illustrate token-to-token weighting on layer 6 head 0, not a complete explanation of reasoning.",
                }
            else:
                attention_info = {
                    "supported": False,
                    "attention_tensor_shape": None,
                    "matrix_preview": None,
                    "note": (
                        "Active PyTorch attention backend (SDPA) did not return raw attention matrices; "
                        "values are not fabricated."
                    ),
                }

    latency_ms = round((time.perf_counter() - started) * 1000, 3)
    ids_list = [int(i) for i in input_ids[0].detach().cpu().tolist()]
    mask_list = [int(m) for m in attention_mask[0].detach().cpu().tolist()]
    tokens_list = tok.convert_ids_to_tokens(ids_list)
    norm_vec = normalized[0].detach().cpu().numpy().astype(np.float32)

    hidden_shapes = (
        [list(h.shape) for h in outputs.hidden_states]
        if outputs.hidden_states is not None
        else [list(last_hidden.shape)]
    )

    return {
        "input_text": text,
        "tokens": tokens_list,
        "token_count": len(tokens_list),
        "token_ids": ids_list,
        "attention_mask": mask_list,
        "input_tensor_shape": list(input_ids.shape),
        "initial_token_embedding_shape": list(initial_emb.shape),
        "transformer_layer_count": int(cfg.num_hidden_layers),
        "attention_head_count": int(cfg.num_attention_heads),
        "hidden_size": int(cfg.hidden_size),
        "intermediate_size": int(cfg.intermediate_size),
        "vocab_size": int(cfg.vocab_size),
        "max_position_embeddings": int(cfg.max_position_embeddings),
        "total_parameters": int(sum(p.numel() for p in auto_model.parameters())),
        "hidden_state_shapes": hidden_shapes,
        "last_hidden_state_shape": list(last_hidden.shape),
        "pooled_embedding_shape": list(pooled.shape),
        "final_embedding_dimension": int(norm_vec.shape[0]),
        "vector_norm": round(float(np.linalg.norm(norm_vec)), 6),
        "final_embedding_preview": [round(float(x), 6) for x in norm_vec[:16]],
        "attention_inspection": attention_info,
        "device_used": active_device,
        "dtype": str(norm_vec.dtype),
        "latency_ms": latency_ms,
    }


def compare_manual_automodel_vs_sentence_transformer(
    manager: MiniLMEmbeddingModelManager,
    text: str,
    device_preference: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Execute manual AutoModel + AutoTokenizer + mean_pool_pytorch + l2_normalize_pytorch
    using the exact same loaded backbone weights (avoiding duplicate GPU model memory)
    and compare numerically against SentenceTransformer.encode().
    """
    import torch

    model = manager.get_model(requested_device=device_preference)
    active_device = manager._active_device or "cpu"
    validate_texts_for_encoding(model, [text], max_seq_length=model.max_seq_length)

    # 1. Official SentenceTransformer output
    official_arr, meta = encode_texts(
        manager,
        [text],
        batch_size=1,
        normalize_embeddings=True,
        device_preference=active_device,
    )
    official_vec = official_arr[0]

    # 2. Manual forward pass via AutoTokenizer + AutoModel + explicit mean pooling + L2 norm
    tok = model.tokenizer
    auto_model = model[0].auto_model
    with manager.inference_guard():
        with torch.inference_mode():
            encoded = tok(
                [text],
                padding=True,
                truncation=False,
                return_tensors="pt",
            ).to(active_device)
            outputs = auto_model(**encoded)
            pooled = mean_pool_pytorch(
                outputs.last_hidden_state, encoded["attention_mask"]
            )
            normalized = l2_normalize_pytorch(pooled)
            manual_vec = normalized[0].detach().cpu().numpy().astype(np.float32)

    abs_diff = np.abs(official_vec - manual_vec)
    return {
        "text": text,
        "device_used": active_device,
        "model_revision": manager._resolved_revision or manager.pinned_revision,
        "dimension": int(official_vec.shape[0]),
        "max_abs_difference": float(np.max(abs_diff)),
        "mean_abs_difference": float(np.mean(abs_diff)),
        "l2_difference": float(np.linalg.norm(official_vec - manual_vec)),
        "cosine_agreement": round(cosine_similarity(official_vec, manual_vec), 8),
        "official_norm": round(float(np.linalg.norm(official_vec)), 6),
        "manual_norm": round(float(np.linalg.norm(manual_vec)), 6),
        "within_tolerance_1e5": bool(np.max(abs_diff) < 1e-5),
        "official_latency_ms": meta["latency_ms"],
    }

