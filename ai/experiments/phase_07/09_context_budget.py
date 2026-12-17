"""Experiment 09: Context Window Budgeting — Packing evidence within 4096 Qwen BPE tokens."""

from _shared import PROJECT_ROOT, print_concept_guide
from ai.rag.context_builder import assemble_evidence_context
from ai.rag.models import EvidenceItem


def main() -> None:
    print_concept_guide(
        "09",
        "Context Budget Management",
        meaning="Allocating Qwen 4096-token budget across system instructions, history, evidence, and output reservation.",
        why_needed="Prevents silent prompt truncation on local 6GB VRAM runtimes.",
        how_it_works="Counts exact Qwen2.5 BPE tokens (fallback labeled estimate), caps history at 25%, packs top evidence greedily.",
        manual_impl="remaining = ctx - sys - q - out_reserve - safety; add evidence while remaining >= block_tok.",
        common_mistakes="Reusing MiniLM 30k WordPiece token counts as Qwen 151k BPE counts.",
        limitations="Oversized chunks exceeding remaining budget are explicitly dropped and logged in dropped_reasons.",
        execution_mode="REAL_TOKENIZER_EXECUTION (Qwen2.5-3B-Instruct BPE tokenizer)",
    )
    items = [
        EvidenceItem(f"E{i}", f"chk_{i}", "doc1", "POL-HR-001", "Leave", "v2.1", "HR", f"Sec {i}", [1], i, "Nexora policy paragraph text repeated to illustrate packing budget behavior. " * 25, 0.8 - i * 0.05, i, f"h{i}", f"eh{i}", "rev", "1.0")
        for i in range(1, 6)
    ]
    packed, msgs, _, rep = assemble_evidence_context(
        system_prompt="You are Nexora assistant.",
        user_question="How many PTO days?",
        selected_evidence=items,
        context_length=1024,
        reserved_output_tokens=256,
        safety_margin_tokens=96,
        tokenizer_cache_dir=PROJECT_ROOT / "storage/tokenizer_cache",
    )
    print("Budget Report:", rep.to_dict())
    print("Packed:", len(packed), "| Dropped:", rep.dropped_evidence_count, "| Mode:", rep.token_count_mode)
    assert rep.selected_evidence_count >= 1 and rep.dropped_evidence_count >= 1


if __name__ == "__main__":
    main()

