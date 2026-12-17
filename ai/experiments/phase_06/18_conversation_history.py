"""
Experiment 18: SQLite Conversation Persistence & Regeneration Lineage

Concept:
Demonstrates storing conversations, messages, and superseding an assistant response upon
regeneration inside an isolated temporary SQLite database.
"""

import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.llm.conversation import ConversationRepository


def main() -> None:
    print("=== Experiment 18: SQLite Conversation Persistence ===")
    with tempfile.TemporaryDirectory() as tmp:
        repo = ConversationRepository(pathlib.Path(tmp) / "conv_demo.db")
        conv = repo.create_conversation(model_id="qwen2.5:3b")
        u_msg = repo.append_message(conv["conversation_id"], "user", "What is RoPE positional encoding?")
        a1 = repo.append_message(conv["conversation_id"], "assistant", "Draft 1 response.", parent_message_id=u_msg["message_id"])
        a2 = repo.append_message(
            conv["conversation_id"],
            "assistant",
            "Regenerated clearer explanation.",
            parent_message_id=u_msg["message_id"],
            regenerated_from_message_id=a1["message_id"],
        )
        loaded = repo.get_conversation_with_messages(conv["conversation_id"])
        print("Active message count:", len(loaded["messages"]), "| Active reply:", loaded["messages"][-1]["content"])
        print("Regenerated from:", a2["regenerated_from_message_id"])


if __name__ == "__main__":
    main()

