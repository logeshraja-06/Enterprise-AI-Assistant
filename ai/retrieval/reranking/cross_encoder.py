"""Batched pairwise Cross-Encoder reranking with truncation audit & graceful fallback."""

import time
from typing import Any, Dict, List, Optional, Tuple

import torch

from ai.retrieval.reranking.config import RerankerConfig
from ai.retrieval.reranking.model_registry import CrossEncoderModelManager, RerankerModelError


def prepare_reranker_passage_text(candidate: Dict[str, Any]) -> str:
    """Include condition-preserving policy metadata + chunk text cleanly without inventing text."""
    header_parts = [
        part for part in (candidate.get("policy_id"), candidate.get("policy_title"), candidate.get("section_heading")) if part
    ]
    prefix = " | ".join(header_parts)
    body = candidate.get("chunk_text") or ""
    return f"{prefix}\n{body}" if prefix else body


class CrossEncoderReranker:
    """Scores `(query, passage)` pairs via CrossEncoder while auditing truncation & runtime fallback."""

    def __init__(
        self,
        model_manager: Optional[CrossEncoderModelManager] = None,
        config: Optional[RerankerConfig] = None,
    ) -> None:
        self.model_manager = model_manager
        self.config = (config or RerankerConfig()).validate()

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = 5,
        candidate_limit: Optional[int] = None,
        device_override: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        if not candidates:
            return [], {"rerank_applied": False, "fallback_used": False, "reason": "no_candidates", "latency_ms": 0.0}

        limit = min(len(candidates), candidate_limit or self.config.candidate_limit)
        working = [{**c} for c in candidates[:limit]]
        remainder = [{**c} for c in candidates[limit:]]

        if self.model_manager is None:
            return self._fallback(working + remainder, top_k, "reranker_manager_not_configured")

        t0 = time.perf_counter()
        try:
            model = self.model_manager.ensure_loaded(device_override=device_override)
        except RerankerModelError as exc:
            return self._fallback(working + remainder, top_k, exc.message)

        pairs = [(query, prepare_reranker_passage_text(c)) for c in working]

        # Inspect true pair token counts vs max_length cleanly so truncation is never silent
        truncated_count = 0
        pair_token_lengths: List[int] = []
        tok = getattr(model, "tokenizer", None)
        if tok is not None:
            for q_txt, p_txt in pairs:
                try:
                    encoded = tok(q_txt, p_txt, truncation=False, add_special_tokens=True)
                    tok_len = len(encoded["input_ids"])
                except Exception:
                    tok_len = 0
                pair_token_lengths.append(tok_len)
                if tok_len > self.config.max_length:
                    truncated_count += 1
        else:
            pair_token_lengths = [0] * len(pairs)

        try:
            with self.model_manager._inference_sem:
                with torch.inference_mode():
                    raw_scores = model.predict(
                        pairs,
                        batch_size=self.config.batch_size,
                        show_progress_bar=False,
                    )
        except Exception as exc:
            return self._fallback(working + remainder, top_k, f"reranker_inference_error: {exc}")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        for idx, (cand, score_val, plen) in enumerate(zip(working, raw_scores, pair_token_lengths)):
            cand["pre_rerank_rank"] = int(cand.get("rank") or (idx + 1))
            cand["reranker_score"] = round(float(score_val), 6)
            cand["reranker_pair_tokens"] = int(plen)
            cand["reranker_truncated"] = bool(plen > self.config.max_length)

        # Deterministic sort descending by Cross-Encoder logit, tie-breaking on pre-rerank rank then chunk_id
        working.sort(
            key=lambda x: (
                -float(x["reranker_score"]),
                int(x.get("pre_rerank_rank", 9999)),
                x["chunk_id"],
            )
        )
        for new_rank, cand in enumerate(working, start=1):
            cand["reranker_rank"] = new_rank
            cand["rank"] = new_rank

        final_items = working[:top_k] if top_k else working
        diag = {
            "rerank_applied": True,
            "fallback_used": False,
            "model_id": self.model_manager.model_id,
            "revision": self.model_manager.revision,
            "device": self.model_manager._active_device,
            "candidates_scored": len(working),
            "truncated_inputs_count": truncated_count,
            "max_length": self.config.max_length,
            "latency_ms": round(elapsed_ms, 2),
            "score_semantics_note": "Cross-Encoder logit ranks query-passage relevance; it does not prove factual entailment.",
        }
        return final_items, diag

    @staticmethod
    def _fallback(candidates: List[Dict[str, Any]], top_k: int, reason: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        out = [{**c} for c in candidates[:top_k]]
        for idx, c in enumerate(out, start=1):
            c["rank"] = idx
            c["reranker_score"] = None
            c["reranker_rank"] = None
            c["reranker_truncated"] = False
        return out, {
            "rerank_applied": False,
            "fallback_used": True,
            "fallback_reason": reason,
            "latency_ms": 0.0,
        }

