# Abstention & Answerability Guide (`ai/rag/abstention.py`)

## 1. Explicit Response Status Lifecycle

Every RAG response maps deterministically to one of seven explicit statuses:

| Status | Meaning | `verified` Flag |
| :--- | :--- | :---: |
| `answered` | Evidence grounded, citations & numeric claims validated | `True` |
| `insufficient_evidence` | Topic absent from corpus or model properly abstained | `True` |
| `clarification_required` | Underspecified query mapped to conditional policy options | `True` |
| `conflicting_evidence` | Cross-document contradictory directives surfaced | `True` |
| `validation_failed` | Post-generation citation/numeric audit failed | `False` |
| `runtime_unavailable` | Ollama offline, model missing, or Chroma index not ready | `False` |
| `cancelled` | User aborted stream/run cleanly via `AbortController` | `False` |

---

## 2. Clarification vs. Abstention Priority Fix

During live testing (`EVAL-032`, `16_ambiguous_questions.py`), `qwen2.5:3b` sometimes prefaced a clarification response with `"The available company policies do not provide enough information to specify whether..."` before asking `"Please clarify if you are traveling domestically or internationally"`. Checking pre-selection `ambiguous` status + clarifying indicators (`clarification_detected`, `conditional_branches_detected`, `"clarify"`) *before* `abstention_detected` raised ambiguous clarification accuracy from `3/6` (`50%`) to `6/6` (`100%`) without harming unanswerable abstention (`6/6`).

