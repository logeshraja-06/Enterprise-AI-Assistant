"""Experiment 03: Manual Context Generation — Grounding via hand-pasted evidence vs retrieval."""

from _shared import print_concept_guide
from ai.llm.config import GenerationParameters
from ai.llm.ollama_provider import OllamaProvider


def main() -> None:
    print_concept_guide(
        "03",
        "Manual Context Generation",
        meaning="Supplying an exact policy paragraph manually before automating ChromaDB lookup.",
        why_needed="Isolates LLM reading-comprehension quality from retrieval ranking quality.",
        how_it_works="Embeds a known POL-FIN-001 snippet directly in the user prompt and enforces strict grounding.",
        manual_impl="messages=[system('Only use supplied context'), user(snippet + question)].",
        common_mistakes="Does not scale because employees cannot know which PDF page to copy-paste beforehand.",
        limitations="Manual pasting fails when answers span multiple policies or when documents are updated.",
        execution_mode="REAL_MODEL_EXECUTION (Ollama qwen2.5:3b + supplied snippet)",
    )
    snippet = "Nexora SpendFlow domestic meal per diem is capped at $50 USD per day and international travel meals at $75 USD per day."
    q = "Compare domestic and international meal caps."
    resp = OllamaProvider().chat(
        model_id="qwen2.5:3b",
        messages=[
            {"role": "system", "content": "Answer using ONLY the supplied excerpt."},
            {"role": "user", "content": f"Excerpt: {snippet}\n\nQuestion: {q}"},
        ],
        params=GenerationParameters(temperature=0.1, max_tokens=120).validate(),
    )
    print("Supplied Excerpt:", snippet)
    print("Observed Output :", resp["content"])
    assert "50" in resp["content"] and "75" in resp["content"]


if __name__ == "__main__":
    main()

