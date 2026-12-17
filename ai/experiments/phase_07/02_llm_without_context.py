"""Experiment 02: LLM Without Context — Why ungrounded LLMs guess private policy numbers."""

from _shared import print_concept_guide
from ai.llm.config import GenerationParameters
from ai.llm.ollama_provider import OllamaProvider


def main() -> None:
    print_concept_guide(
        "02",
        "LLM Without Context (Baseline Failure)",
        meaning="Querying the decoder LLM directly using only pre-trained parametric memory.",
        why_needed="Proves visually why Phase 6 standalone chat cannot act as an authoritative Nexora policy assistant.",
        how_it_works="Sends the user prompt to Ollama /api/chat with zero retrieved ChromaDB chunks.",
        manual_impl="provider.chat(model='qwen2.5:3b', messages=[{'role': 'user', 'content': q}]).",
        common_mistakes="Mistaking fluent corporate phrasing from an ungrounded model for real policy compliance.",
        limitations="Without retrieval, the model either guesses plausible numbers (e.g. 12-15 PTO days) or admits ignorance.",
        execution_mode="REAL_MODEL_EXECUTION (Ollama qwen2.5:3b without context)",
    )
    q = "What is Nexora Technologies' exact daily domestic vs international travel meal per diem limit in POL-FIN-001?"
    resp = OllamaProvider().chat(
        model_id="qwen2.5:3b",
        messages=[
            {"role": "system", "content": "You are a helpful AI assistant."},
            {"role": "user", "content": q},
        ],
        params=GenerationParameters(temperature=0.1, max_tokens=160).validate(),
    )
    print("Input Question :", q)
    print("Observed Output:", resp["content"])
    assert len(resp["content"].strip()) > 0


if __name__ == "__main__":
    main()

