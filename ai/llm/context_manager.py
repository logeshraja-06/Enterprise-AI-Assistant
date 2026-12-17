"""Bounded context window budget & complete-turn truncation logic.

Preserves system instructions and the latest user prompt unconditionally; removes
oldest historical conversation turns cleanly when approaching `context_length`.
"""

from typing import Dict, List, Optional, Tuple

from ai.llm.config import LLMValidationError
from ai.llm.models import ContextBudgetReport
from ai.llm.token_accounting import (
    CHAT_MESSAGE_FRAMING_TOKENS,
    ESTIMATOR_LABEL,
    estimate_messages_tokens,
    estimate_text_tokens,
)

SAFETY_TOKEN_MARGIN = 64


def fit_messages_to_context_budget(
    system_prompt: Optional[str],
    history_messages: List[Dict[str, str]],
    latest_user_message: str,
    context_length: int,
    max_output_tokens: int,
) -> Tuple[List[Dict[str, str]], ContextBudgetReport]:
    """
    Construct bounded structured messages `[system?, ...kept_history, latest_user]`.
    Never truncates the system prompt or latest user message silently; rejects cleanly
    if the mandatory prompt plus reserved output budget cannot fit inside `context_length`.
    """
    if not isinstance(latest_user_message, str) or not latest_user_message.strip():
        raise LLMValidationError("EMPTY_USER_MESSAGE", "User prompt cannot be empty.", 400)

    clean_user = latest_user_message.strip()
    clean_sys = (system_prompt or "").strip()

    available_prompt_budget = context_length - max_output_tokens - SAFETY_TOKEN_MARGIN
    if available_prompt_budget <= 32:
        raise LLMValidationError(
            "CONTEXT_BUDGET_TOO_SMALL",
            f"context_length ({context_length}) minus max_tokens ({max_output_tokens}) leaves insufficient prompt budget.",
            400,
        )

    sys_msg = [{"role": "system", "content": clean_sys}] if clean_sys else []
    user_msg = [{"role": "user", "content": clean_user}]

    sys_tokens = estimate_messages_tokens(sys_msg) if sys_msg else 0
    user_tokens = CHAT_MESSAGE_FRAMING_TOKENS + estimate_text_tokens(clean_user) + 3
    mandatory_tokens = sys_tokens + user_tokens

    if mandatory_tokens > available_prompt_budget:
        raise LLMValidationError(
            "CONTEXT_BUDGET_EXCEEDED",
            (
                f"Mandatory system + user prompt (~{mandatory_tokens} est. tokens) plus "
                f"{max_output_tokens} reserved output tokens exceeds context_length ({context_length}). "
                "Shorten your prompt or increase context_length."
            ),
            400,
        )

    # Keep complete turns from newest to oldest inside remaining budget
    normalized_hist = [
        {"role": m["role"], "content": m["content"]}
        for m in (history_messages or [])
        if m.get("role") in {"user", "assistant"} and isinstance(m.get("content"), str) and m["content"].strip()
    ]

    remaining_budget = available_prompt_budget - mandatory_tokens
    kept_reversed: List[Dict[str, str]] = []
    dropped_count = 0
    dropped_tokens = 0
    kept_hist_tokens = 0

    # Group history from oldest -> newest as turns or individual msgs, evaluate newest-first
    idx = len(normalized_hist) - 1
    while idx >= 0:
        # Pair assistant with preceding user turn when present so half-turns aren't orphaned
        if (
            idx >= 1
            and normalized_hist[idx]["role"] == "assistant"
            and normalized_hist[idx - 1]["role"] == "user"
        ):
            turn = [normalized_hist[idx - 1], normalized_hist[idx]]
            step = 2
        else:
            turn = [normalized_hist[idx]]
            step = 1

        turn_tokens = sum(CHAT_MESSAGE_FRAMING_TOKENS + estimate_text_tokens(m["content"]) for m in turn)
        if kept_hist_tokens + turn_tokens <= remaining_budget and dropped_count == 0:
            kept_reversed.extend(reversed(turn))
            kept_hist_tokens += turn_tokens
        else:
            dropped_count += len(turn)
            dropped_tokens += turn_tokens
        idx -= step

    kept_history = list(reversed(kept_reversed))
    final_messages = sys_msg + kept_history + user_msg
    total_prompt_est = estimate_messages_tokens(final_messages)

    report = ContextBudgetReport(
        context_limit_tokens=context_length,
        reserved_output_tokens=max_output_tokens,
        available_prompt_budget_tokens=available_prompt_budget,
        estimated_prompt_tokens=total_prompt_est,
        system_prompt_tokens=sys_tokens,
        latest_user_tokens=user_tokens,
        kept_message_count=len(final_messages),
        dropped_message_count=dropped_count,
        dropped_estimated_tokens=dropped_tokens,
        truncated=dropped_count > 0,
        utilization_ratio=round(min(1.0, (total_prompt_est + max_output_tokens) / context_length), 4),
        accounting_method=ESTIMATOR_LABEL,
    )
    return final_messages, report

