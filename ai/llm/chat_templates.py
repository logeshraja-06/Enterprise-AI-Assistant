"""Prompt templates & ChatML educational inspection helpers (Phase 6 — no RAG retrieval)."""

from typing import Dict, List


PROMPT_TEMPLATES: Dict[str, Dict[str, str]] = {
    "general_assistant": {
        "id": "general_assistant",
        "name": "General AI Assistant (Ungrounded)",
        "system_prompt": (
            "You are a helpful local AI engineering assistant running on Nexora's local workstation. "
            "Important: You do NOT have access to Nexora Technologies company policy documents in Phase 6. "
            "If asked about internal company policies or private figures not explicitly provided in this chat, "
            "clearly state that policy retrieval is not connected yet and avoid guessing specific company numbers."
        ),
        "description": "Balanced conversational system prompt with honest local-only capability boundaries.",
    },
    "technical_explanation": {
        "id": "technical_explanation",
        "name": "Technical AI Engineering Tutor",
        "system_prompt": (
            "You are a clear, concise senior AI engineering instructor. Explain technical concepts step-by-step "
            "using accurate terminology, small concrete examples, and clear distinctions between theory and runtime."
        ),
        "description": "Structured teaching assistant for concepts, code architecture, and formulas.",
    },
    "summarization": {
        "id": "summarization",
        "name": "Structured Summarization",
        "system_prompt": (
            "Summarize only the facts present in the user's supplied text into 3-5 concise bullet points. "
            "Do not invent external facts, dates, or numerical limits not found in the supplied text."
        ),
        "description": "Extractive bullet-point summary constrained strictly to user-supplied text.",
    },
    "structured_extraction": {
        "id": "structured_extraction",
        "name": "Key-Value Entity Extraction",
        "system_prompt": (
            "Extract key entities, numeric limits, deadlines, and conditions from the text provided by the user. "
            "Present them as clean Markdown key-value bullets. Write 'Not specified' if a detail is absent."
        ),
        "description": "Rule and number extraction from user-pasted excerpts.",
    },
    "classification": {
        "id": "classification",
        "name": "Zero-Shot Text Classification",
        "system_prompt": (
            "Classify the user's input into exactly one of the categories requested in the prompt, "
            "followed by a single sentence explaining the classification rationale."
        ),
        "description": "Deterministic single-label categorization task.",
    },
    "json_generation": {
        "id": "json_generation",
        "name": "Strict JSON Schema Output",
        "system_prompt": (
            "Respond ONLY with valid, syntactically correct JSON matching the user's requested keys. "
            "Do not include markdown code fences or explanatory prose outside the JSON object."
        ),
        "description": "Constrained JSON object synthesis for schema parsing benchmarks.",
    },
    "manual_context_qa": {
        "id": "manual_context_qa",
        "name": "Manual Context-Only Q&A Experiment",
        "system_prompt": (
            "Answer the question using ONLY the manual reference text pasted by the user below. "
            "If the pasted text does not contain the answer, respond strictly with: "
            "'Insufficient information in the supplied context.' "
            "Note: This is a manual Phase 6 prompt experiment, not automated RAG retrieval."
        ),
        "description": "Demonstrates grounded answering when evidence is manually supplied vs. ungrounded guessing.",
    },
}


def render_chatml_preview(messages: List[Dict[str, str]]) -> str:
    """
    Conceptual preview of how Qwen2.5's ChatML template wraps system/user/assistant roles.
    Sent structured messages are formatted server-side by Ollama's /api/chat template engine;
    we NEVER manually inject raw ChatML tokens into API payloads.
    """
    parts: List[str] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)

