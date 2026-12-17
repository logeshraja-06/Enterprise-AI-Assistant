# Grounded Prompt Engineering (`ai/rag/prompt_builder.py`)

## 1. Versioned System Instructions (`nexora-rag-v1.0.0`)

Our grounded system prompt separates **trusted instructions** from **untrusted reference data**:

- Explicitly instructs `qwen2.5:3b` to answer using *only* supplied company policy evidence and never extrapolate unmentioned benefits.
- Instructs the model to preserve conditions, exceptions, monetary values, deadlines, and negation words.
- Enforces bracketed inline markers (`[E1]`, `[E2]`) so claims resolve cleanly back to exact SQLite chunks.
- Adds conditional `CLARIFICATION DIRECTIVE`, `CONFLICT DIRECTIVE`, or `SECURITY NOTICE` modules dynamically based on pre-generation inspection.
- Sets low-entropy decoding defaults (`temperature = 0.1`, `top_p = 0.9`, `top_k = 20`, `repeat_penalty = 1.1`, `max_output_tokens = 512`, `context_length = 4096`).

---

## 2. Untrusted Reference Delimiters

Retrieved snippets are wrapped as structured reference blocks inside the user turn:

```text
[EVIDENCE E1]
Policy ID: POL-HR-001
Document title: Employee Leave Policy
Section: 2. Paid Time Off (Annual Earned Leave)
Page: 1
Version: v2.1
Content: <verified SQLite chunk text>
[/EVIDENCE]
```

## 3. Iteration Insight From Live Evaluation

During Phase 7 debugging, injecting a pre-flight `"MISSING CONCEPT CHECK"` warning listing paraphrase mismatches (e.g., `"tools"` vs `"encryption"`, `"tiers"` vs `"classification"`) frightened the 3B model into falsely abstaining on `6` answerable questions (`EVAL-009`, `010`, `011`, `015`, `017`, `022`). Removing that aggressive prompt injection and refining broad interrogative stopwords raised answerable coverage from `9/24` to `16/24` while preserving `6/6 (100%)` unanswerable abstention.

