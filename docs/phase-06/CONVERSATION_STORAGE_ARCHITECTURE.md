# SQLite Conversation Storage Architecture

Implemented in [conversation.py](file:///e:/Enterprise%20Ai%20Project/enterprise-ai-assistant/ai/llm/conversation.py) inside `storage/database/enterprise_ai.db` alongside Phases 1–5 tables (`documents`, `document_chunks`, `chunk_embeddings`, `vector_*`).

## 1. Tables & Schema Design

- **`conversations`:** `conversation_id` (`conv_<hex12>`), `title`, `model_id`, `system_prompt`, `template_id`, `settings_json` (config snapshot), `message_count`, `created_at`, `updated_at`.
- **`conversation_messages`:** `message_id` (`msg_<hex12>`), `conversation_id` (foreign key `ON DELETE CASCADE`), `role` (`user` | `assistant`), `content`, `model_id`, `parent_message_id`, `regenerated_from_message_id`, `run_id`, `completion_status` (`completed` | `cancelled` | `error`), `error_message`, `is_active` (`1` | `0`), `created_at`.
- **`generation_runs`:** `run_id` (`run_<hex12>`), `conversation_id` (`ON DELETE SET NULL`), `message_id`, `model_id`, `provider`, `stream_mode`, `settings_snapshot_json`, `context_report_json`, `prompt_eval_count`, `eval_count`, `estimated_prompt_tokens`, `time_to_first_token_ms`, `total_duration_ms`, `load_duration_ms`, `prompt_eval_duration_ms`, `eval_duration_ms`, `prompt_tokens_per_sec`, `generation_tokens_per_sec`, `finish_status`, `error_message`, `created_at`, `completed_at`.

## 2. Regeneration & Local Security Boundaries
- **Regeneration Lineage:** Regenerating an assistant reply sets `is_active = 0` on the superseded message, preserves `regenerated_from_message_id`, and avoids duplicating the parent user prompt.
- **No Hidden Chain-of-Thought:** Only explicit generated assistant text and objective runtime usage numbers are persisted.
- **Local Privacy:** Local `conversation_id` strings are UI workspace handles, NOT authentication tokens or multi-tenant authorization boundaries.

