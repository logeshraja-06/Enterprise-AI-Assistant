"""
Experiment 15: Bounded Context Window & Turn Eviction

Concept:
Preserves system prompt and latest user message unconditionally while evicting oldest complete
conversation turns cleanly when approaching `context_length - max_tokens`.
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.llm.context_manager import fit_messages_to_context_budget


def main() -> None:
    print("=== Experiment 15: Context Window Management ===")
    history = [
        {"role": "user", "content": "Old question 1 " + ("padding " * 40)},
        {"role": "assistant", "content": "Old answer 1 " + ("padding " * 40)},
        {"role": "user", "content": "Recent question 2 about tokenization."},
        {"role": "assistant", "content": "Recent answer 2 explaining BPE tokens."},
    ]
    msgs, report = fit_messages_to_context_budget(
        system_prompt="You are concise.",
        history_messages=history,
        latest_user_message="Follow-up: How big is Q4_K_M?",
        context_length=512,
        max_output_tokens=128,
    )
    print("Kept messages:", len(msgs), "| Dropped:", report.dropped_message_count, "| Truncated:", report.truncated)
    print("Utilization:", report.utilization_ratio, "| Method:", report.accounting_method)


if __name__ == "__main__":
    main()

