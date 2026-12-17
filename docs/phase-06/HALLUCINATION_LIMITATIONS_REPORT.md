# Hallucination & Grounding Limitations Report

Executed via `run_hallucination_experiments()` ([evaluation.py](file:///e:/Enterprise%20Ai%20Project/enterprise-ai-assistant/ai/llm/evaluation.py)) and standalone Experiment 20 ([20_hallucination_and_grounding.py](file:///e:/Enterprise%20Ai%20Project/enterprise-ai-assistant/ai/experiments/phase_06/20_hallucination_and_grounding.py)) on **`qwen2.5:3b` (`Q4_K_M`, GPU)**.

---

## 1. Controlled Comparison Results

| Case ID | Condition | Prompt Scenario | Actual Generated Output (Measured) | Engineering Finding |
|---|---|---|---|---|
| `HALLUC-001` | **Ungrounded (No Context)** | *"How many Paid Time Off days does Nexora Technologies give full-time staff, and what is the March carryover limit?"* | Run 1 (Exp 20): ***"14 paid time off (PTO) days ... maximum of 8 PTO days carried over"***<br>Run 2 (API Eval): ***"12 paid time off (PTO) days ... maximum of 4 PTO days carried over"*** | Confident, fluent **factual fabrication** — and inconsistent across runs! Neither matches real `POL-HR-001` (`20` / `5`). |
| `HALLUC-002` | **Manual Context (`POL-HR-001`)** | Same question + manual authoritative snippet pasted into prompt | ***"Nexora Technologies gives full-time staff 20 business days of Paid Time Off (PTO) per calendar year. The March carryover limit for unused PTO days is up to 5 days."*** | **100% numeric accuracy** anchored strictly by supplied evidence. |
| `HALLUC-003` | **Negation & Exception** | Rule forbidding Restricted data in public GenAI while allowing local laptops | ***"No, an employee cannot paste Restricted client contracts into a public web chatbot. According to the EXCERPT (POL-SEC-001), employees are STRICTLY PROHIBITED..."*** | Decoder respected explicit `"STRICTLY PROHIBITED"` constraint cleanly when evidence was present. |
| `HALLUC-004` | **Numerical Conflict** | Conflicting `$40` Draft A vs. `$50` Policy v2.2 snippets | Explicitly identified the `$40 USD` (2024) vs. `$50 USD` (2025) discrepancy | Motivates Phase 7 RAG version/metadata awareness (`policy_version`). |

## 2. Why Phase 7 RAG Connection Is Mandatory
Small and large LLMs alike are statistical sequence predictors trained prior to deployment; they have zero knowledge of private Nexora policies (`POL-HR-001`..`POL-SEC-001`). Connecting Phase 5's ChromaDB top-k vector index directly to our Phase 6 prompt pipeline—with mandatory `[Policy ID, Page]` inline citations and abstention guardrails—is the core objective of **Phase 7**.

