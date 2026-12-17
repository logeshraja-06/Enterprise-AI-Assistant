"""Prompt assembly bridging templates, manual context, and bounded conversation context."""

from typing import Dict, List, Optional, Tuple

from ai.llm.chat_templates import PROMPT_TEMPLATES
from ai.llm.config import (
    MAX_SYSTEM_PROMPT_CHARS,
    MAX_USER_MESSAGE_CHARS,
    GenerationParameters,
    LLMValidationError,
)
from ai.llm.context_manager import fit_messages_to_context_budget
from ai.llm.models import ContextBudgetReport


def resolve_system_prompt(
    template_id: Optional[str] = None,
    custom_system_prompt: Optional[str] = None,
) -> str:
    if custom_system_prompt is not None and custom_system_prompt.strip():
        sys_text = custom_system_prompt.strip()
    elif template_id and template_id in PROMPT_TEMPLATES:
        sys_text = PROMPT_TEMPLATES[template_id]["system_prompt"]
    else:
        sys_text = PROMPT_TEMPLATES["general_assistant"]["system_prompt"]

    if len(sys_text) > MAX_SYSTEM_PROMPT_CHARS:
        raise LLMValidationError(
            "SYSTEM_PROMPT_TOO_LONG",
            f"System prompt exceeds {MAX_SYSTEM_PROMPT_CHARS} character limit.",
            400,
        )
    return sys_text


def build_chat_prompt_payload(
    user_message: str,
    history_messages: Optional[List[Dict[str, str]]] = None,
    template_id: Optional[str] = None,
    system_prompt: Optional[str] = None,
    manual_context: Optional[str] = None,
    params: Optional[GenerationParameters] = None,
) -> Tuple[List[Dict[str, str]], ContextBudgetReport]:
    """Assemble validated structured messages for Ollama /api/chat without ChromaDB injection."""
    if not isinstance(user_message, str) or not user_message.strip():
        raise LLMValidationError("EMPTY_USER_MESSAGE", "Prompt cannot be empty.", 400)
    if len(user_message) > MAX_USER_MESSAGE_CHARS:
        raise LLMValidationError(
            "USER_MESSAGE_TOO_LONG",
            f"Prompt ({len(user_message)} chars) exceeds limit of {MAX_USER_MESSAGE_CHARS} characters.",
            400,
        )

    cfg_params = (params or GenerationParameters()).validate()
    resolved_sys = resolve_system_prompt(template_id=template_id, custom_system_prompt=system_prompt)

    effective_user = user_message.strip()
    if manual_context and manual_context.strip():
        ctx_clean = manual_context.strip()
        if len(ctx_clean) > MAX_USER_MESSAGE_CHARS:
            raise LLMValidationError(
                "MANUAL_CONTEXT_TOO_LONG",
                f"Manual context exceeds {MAX_USER_MESSAGE_CHARS} character limit.",
                400,
            )
        effective_user = (
            f"MANUALLY SUPPLIED REFERENCE CONTEXT (Phase 6 Experiment — Not Automated RAG):\n"
            f"\"\"\"\n{ctx_clean}\n\"\"\"\n\nUSER QUESTION:\n{effective_user}"
        )

    return fit_messages_to_context_budget(
        system_prompt=resolved_sys,
        history_messages=history_messages or [],
        latest_user_message=effective_user,
        context_length=cfg_params.context_length,
        max_output_tokens=cfg_params.max_tokens,
    )

