"""Real pretrained MiniLM model, PyTorch CPU/CUDA, and manual-pooling integration tests."""

import numpy as np
import pytest
import torch

from ai.embeddings.config import EXPECTED_EMBEDDING_DIM, EXPECTED_MAX_SEQ_LENGTH, PINNED_MODEL_REVISION
from ai.embeddings.encoder import (
    compare_manual_automodel_vs_sentence_transformer,
    encode_texts,
    inspect_transformer_forward,
)
from ai.embeddings.model_loader import EmbeddingModelError, MiniLMEmbeddingModelManager


@pytest.fixture(scope="module")
def shared_model_manager():
    mgr = MiniLMEmbeddingModelManager(device_preference="auto")
    mgr.get_model()
    return mgr


def test_offline_model_loading_architecture_and_revision(shared_model_manager):
    info = shared_model_manager.get_model_info(load_if_needed=False)
    assert info["loaded"] is True
    assert info["resolved_revision"] == PINNED_MODEL_REVISION
    assert info["embedding_dimension"] == EXPECTED_EMBEDDING_DIM
    assert info["effective_max_seq_length"] == EXPECTED_MAX_SEQ_LENGTH
    assert info["total_parameters"] == 22713216
    assert info["trainable_parameters"] == 0
    assert info["offline_ready"] is True

    arch = info["architecture_details"]
    assert arch["num_hidden_layers"] == 6
    assert arch["num_attention_heads"] == 12
    assert arch["hidden_size"] == 384
    assert arch["vocab_size"] == 30522
    assert arch["pooling"]["pooling_mode"] == "mean"
    assert arch["has_l2_normalize_module"] is True


def test_single_batch_encoding_validation_and_limits(shared_model_manager):
    texts = [
        "Full-time employees accrue 20 business days of annual Paid Time Off.",
        "Multi-factor authentication is mandatory on all corporate systems.",
    ]
    vecs, meta = encode_texts(shared_model_manager, texts, batch_size=2)
    assert vecs.shape == (2, EXPECTED_EMBEDDING_DIM)
    assert vecs.dtype == np.float32
    assert np.all(np.isfinite(vecs))
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)
    assert meta["normalized"] is True

    # Empty input must fail cleanly
    with pytest.raises(EmbeddingModelError) as empty_exc:
        encode_texts(shared_model_manager, [""])
    assert empty_exc.value.code == "EMPTY_INPUT_TEXT"

    # Oversized input (> 256 encoded tokens) must fail without silent truncation
    oversized = "policy compliance leave reimbursement rule " * 80
    with pytest.raises(EmbeddingModelError) as over_exc:
        encode_texts(shared_model_manager, [oversized])
    assert over_exc.value.code == "INPUT_EXCEEDS_MAX_SEQ_LENGTH"


def test_manual_automodel_pooling_matches_sentence_transformer(shared_model_manager):
    cmp_res = compare_manual_automodel_vs_sentence_transformer(
        shared_model_manager,
        "Employees must NOT accept gifts or gift cards exceeding $75 USD.",
    )
    assert cmp_res["dimension"] == EXPECTED_EMBEDDING_DIM
    assert cmp_res["within_tolerance_1e5"] is True
    assert cmp_res["cosine_agreement"] >= 0.999999


def test_cpu_and_real_cuda_inference_agreement(shared_model_manager):
    sample = [
        "Report security incidents within 1 hour to security@nexora-tech.example.",
        "Sick leave allowance is 10 business days per calendar year from Day 1.",
    ]
    cpu_vecs, cpu_meta = encode_texts(
        shared_model_manager, sample, batch_size=2, device_preference="cpu"
    )
    assert cpu_meta["device_used"] == "cpu"
    assert cpu_vecs.shape == (2, EXPECTED_EMBEDDING_DIM)

    if torch.cuda.is_available():
        gpu_vecs, gpu_meta = encode_texts(
            shared_model_manager, sample, batch_size=2, device_preference="cuda"
        )
        assert gpu_meta["device_used"] == "cuda"
        assert gpu_vecs.shape == (2, EXPECTED_EMBEDDING_DIM)
        cosines = [float(np.dot(cpu_vecs[i], gpu_vecs[i])) for i in range(2)]
        assert all(c > 0.99999 for c in cosines)
        assert float(np.max(np.abs(cpu_vecs - gpu_vecs))) < 1e-4


def test_transformer_forward_inspector(shared_model_manager):
    insp = inspect_transformer_forward(
        shared_model_manager,
        "POL-HR-001: Employees receive 20 annual PTO days.",
    )
    assert insp["transformer_layer_count"] == 6
    assert insp["attention_head_count"] == 12
    assert insp["hidden_size"] == 384
    assert insp["final_embedding_dimension"] == 384
    assert insp["last_hidden_state_shape"][2] == 384
    assert insp["pooled_embedding_shape"] == [1, 384]
    assert insp["vector_norm"] == pytest.approx(1.0, abs=1e-4)
    assert len(insp["tokens"]) == insp["token_count"]
    assert len(insp["attention_mask"]) == insp["token_count"]

