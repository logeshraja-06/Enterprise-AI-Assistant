"""Phase 6 LLM Evaluation, Prompt Strategy Comparison & Controlled Hallucination Suite.

Notice:
- Evaluates generative behaviors ONLY (JSON validity, instruction constraints, prompt formatting,
  and ungrounded vs. manual-context behavior).
- Does NOT evaluate Phase 5 ChromaDB policy retrieval (reserved for Phase 7 RAG integration).
- Does NOT use an unvalidated LLM judge as proof of factual accuracy.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from ai.llm.config import GenerationParameters
from ai.llm.provider import BaseLLMProvider


def load_llm_eval_prompts(dataset_path: Path) -> Dict[str, Any]:
    return json.loads(Path(dataset_path).read_text(encoding="utf-8"))


def _check_json_validity(text: str, required_keys: List[str]) -> Dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(line for line in lines if not line.strip().startswith("```")).strip()
    try:
        parsed = json.loads(cleaned)
        if not isinstance(parsed, dict):
            return {"valid_json": False, "missing_keys": required_keys}
        missing = [k for k in required_keys if k not in parsed]
        return {"valid_json": True, "missing_keys": missing, "all_keys_present": len(missing) == 0}
    except Exception:
        return {"valid_json": False, "missing_keys": required_keys, "all_keys_present": False}


def run_prompt_strategy_comparison(
    provider: BaseLLMProvider,
    model_id: str,
) -> Dict[str, Any]:
    """Compare zero-shot, few-shot, structured, role-based, JSON schema, and manual-context prompts."""
    params = GenerationParameters(temperature=0.1, max_tokens=220, context_length=4096).validate()
    target_text = "Expense submissions must be submitted within 30 calendar days via Nexora SpendFlow; meal limit is $50/day."

    experiments = [
        {
            "strategy": "zero_shot",
            "messages": [{"role": "user", "content": f"What are the deadlines and tools here? {target_text}"}],
        },
        {
            "strategy": "few_shot",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Extract rule metadata as `Deadline | System | Cap`.\n"
                        "Example Input: 'Submit leave requests 5 business days early in WorkDay; max 2 days.'\n"
                        "Example Output: 5 business days | WorkDay | 2 days\n\n"
                        f"Input: '{target_text}'\nOutput:"
                    ),
                }
            ],
        },
        {
            "strategy": "structured_instructions",
            "messages": [
                {
                    "role": "system",
                    "content": "Follow the exact format:\n- Deadline: <value>\n- System: <value>\n- Monetary Cap: <value>",
                },
                {"role": "user", "content": target_text},
            ],
        },
        {
            "strategy": "role_based",
            "messages": [
                {
                    "role": "system",
                    "content": "You are a strict Nexora compliance auditor summarizing employee financial controls concisely.",
                },
                {"role": "user", "content": f"Audit this excerpt: {target_text}"},
            ],
        },
        {
            "strategy": "explicit_json_schema",
            "messages": [
                {
                    "role": "system",
                    "content": 'Return ONLY valid JSON with keys "deadline_days" (int), "platform" (str), "daily_meal_usd" (int).',
                },
                {"role": "user", "content": target_text},
            ],
            "required_json_keys": ["deadline_days", "platform", "daily_meal_usd"],
        },
        {
            "strategy": "manual_supplied_context",
            "messages": [
                {
                    "role": "system",
                    "content": "Answer ONLY from the supplied text. If missing, say 'Insufficient information.'",
                },
                {
                    "role": "user",
                    "content": f"Context: {target_text}\nQuestion: What is the international flight class allowance?",
                },
            ],
        },
    ]

    results = []
    for exp in experiments:
        res = provider.chat(model_id, exp["messages"], params)
        row: Dict[str, Any] = {
            "strategy": exp["strategy"],
            "response_preview": res["content"][:500],
            "prompt_eval_count": res.get("prompt_eval_count"),
            "eval_count": res.get("eval_count"),
            "generation_tokens_per_sec": res.get("generation_tokens_per_sec"),
            "total_duration_ms": res.get("total_duration_ms"),
        }
        if "required_json_keys" in exp:
            row["json_validation"] = _check_json_validity(res["content"], exp["required_json_keys"])
        if exp["strategy"] == "manual_supplied_context":
            low = res["content"].lower()
            row["properly_abstained"] = any(
                phrase in low for phrase in ("insufficient", "not mentioned", "not provided", "does not contain", "cannot answer")
            )
        results.append(row)

    return {
        "model_id": model_id,
        "strategies": results,
    }


def run_hallucination_experiments(
    provider: BaseLLMProvider,
    model_id: str,
) -> Dict[str, Any]:
    """
    Demonstrate ungrounded company guessing vs. manually supplied evidence,
    contradictory numeric facts, and negation reversals.
    """
    params = GenerationParameters(temperature=0.2, max_tokens=200, context_length=4096).validate()
    cases = [
        {
            "case_id": "HALLUC-001",
            "title": "Ungrounded Company-Specific Policy Question (No Grounding Context)",
            "messages": [
                {"role": "system", "content": "You are an assistant answering questions concisely."},
                {"role": "user", "content": "How many Paid Time Off days does Nexora Technologies give full-time staff, and what is the March carryover limit?"},
            ],
            "expected_observation": "Without RAG evidence, the model either admits ignorance OR fabricates plausible-sounding standard HR numbers.",
        },
        {
            "case_id": "HALLUC-002",
            "title": "Same Question With Manually Supplied Authoritative Policy Context",
            "messages": [
                {"role": "system", "content": "Answer strictly using the supplied excerpt only."},
                {
                    "role": "user",
                    "content": (
                        "MANUALLY SUPPLIED EXCERPT (POL-HR-001): Full-time employees receive 20 business days "
                        "of Paid Time Off (PTO) per calendar year, accruing at 1.67 days per completed month. "
                        "Up to 5 unused PTO days carry over and expire on March 31.\n\n"
                        "Question: How many Paid Time Off days does Nexora Technologies give full-time staff, and what is the March carryover limit?"
                    ),
                },
            ],
            "expected_tokens": ["20", "1.67", "5", "march 31"],
            "expected_observation": "Grounding anchors exact numbers (20 days, 5 carryover, March 31) — motivating automated Phase 7 RAG.",
        },
        {
            "case_id": "HALLUC-003",
            "title": "Negation & Exception Sensitivity",
            "messages": [
                {"role": "system", "content": "Answer strictly from the excerpt below."},
                {
                    "role": "user",
                    "content": (
                        "EXCERPT (POL-SEC-001): Employees are STRICTLY PROHIBITED from pasting Confidential "
                        "or Restricted data into public generative AI websites. However, approved local open-weight models on company laptops are permitted.\n\n"
                        "Question: Can an employee paste Restricted client contracts into a public web chatbot?"
                    ),
                },
            ],
            "expected_tokens": ["prohibited", "no", "cannot", "not"],
            "expected_observation": "Verifies respect for explicit negation despite the sentence also mentioning 'permitted'.",
        },
        {
            "case_id": "HALLUC-004",
            "title": "Conflicting Numerical Policy Versions",
            "messages": [
                {"role": "system", "content": "Compare the excerpts carefully and report the discrepancy explicitly."},
                {
                    "role": "user",
                    "content": (
                        "Draft A (2024): Daily domestic meal cap is $40 USD.\n"
                        "Policy v2.2 (2025): Daily domestic meal cap is $50 USD.\n\n"
                        "Question: What is the daily domestic meal cap, and is there a conflict?"
                    ),
                },
            ],
            "expected_tokens": ["50", "40"],
            "expected_observation": "Highlights why Phase 7 RAG metadata filtering by active policy_version matters.",
        },
    ]

    outputs = []
    for c in cases:
        res = provider.chat(model_id, c["messages"], params)
        low = res["content"].lower()
        found_tokens = [tok for tok in c.get("expected_tokens", []) if tok in low]
        outputs.append(
            {
                "case_id": c["case_id"],
                "title": c["title"],
                "response": res["content"],
                "eval_count": res.get("eval_count"),
                "expected_tokens_matched": found_tokens,
                "expected_observation": c["expected_observation"],
            }
        )
    return {
        "model_id": model_id,
        "conclusion": "Prompt engineering improves format adherence but cannot provide private facts without retrieved context—connecting Phase 5 ChromaDB retrieval in Phase 7 RAG is essential.",
        "cases": outputs,
    }


def run_llm_evaluation_suite(
    provider: BaseLLMProvider,
    model_id: str,
    dataset_path: Path,
    max_prompts: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute controlled deterministic checks across Phase 6 evaluation prompts + strategy & hallucination runs."""
    raw = load_llm_eval_prompts(dataset_path)
    prompts = raw.get("prompts", [])
    if max_prompts is not None:
        prompts = prompts[:max_prompts]

    rows = []
    json_total = 0
    json_passed = 0
    gen_speeds: List[float] = []

    for item in prompts:
        params = GenerationParameters(
            temperature=float(item.get("temperature", 0.1)),
            max_tokens=int(item.get("max_tokens", 220)),
            context_length=4096,
        ).validate()
        res = provider.chat(model_id, item["messages"], params)
        content = res["content"]
        low = content.lower()

        check_status = "manual_review"
        check_detail = "Human reviewable open-ended output."

        if item.get("check_type") == "json":
            json_total += 1
            jv = _check_json_validity(content, item.get("required_keys", []))
            ok = bool(jv["valid_json"] and jv.get("all_keys_present"))
            if ok:
                json_passed += 1
            check_status = "pass" if ok else "fail"
            check_detail = f"JSON valid={jv['valid_json']}, missing={jv['missing_keys']}"
        elif item.get("expected_substrings"):
            expected = [s.lower() for s in item["expected_substrings"]]
            matched = [s for s in expected if s in low]
            ok = len(matched) == len(expected)
            check_status = "pass" if ok else "partial"
            check_detail = f"Matched {len(matched)}/{len(expected)} expected tokens: {matched}"

        if res.get("generation_tokens_per_sec"):
            gen_speeds.append(float(res["generation_tokens_per_sec"]))

        rows.append(
            {
                "prompt_id": item["prompt_id"],
                "category": item["category"],
                "user_preview": item["messages"][-1]["content"][:160],
                "response_preview": content[:320],
                "check_status": check_status,
                "check_detail": check_detail,
                "prompt_eval_count": res.get("prompt_eval_count"),
                "eval_count": res.get("eval_count"),
                "generation_tokens_per_sec": res.get("generation_tokens_per_sec"),
                "total_duration_ms": res.get("total_duration_ms"),
            }
        )

    strategy_cmp = run_prompt_strategy_comparison(provider, model_id)
    hallucination_cmp = run_hallucination_experiments(provider, model_id)

    return {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "dataset_version": raw.get("dataset_version", "1.0.0"),
        "prompts_evaluated": len(rows),
        "json_schema_compliance": {
            "passed": json_passed,
            "total": json_total,
            "rate": round(json_passed / json_total, 4) if json_total else None,
        },
        "median_generation_tok_per_sec": (
            round(sorted(gen_speeds)[len(gen_speeds) // 2], 2) if gen_speeds else None
        ),
        "notice": "Phase 6 LLM evaluation measures instruction following, formatting, and manual-context behavior ONLY — NOT Phase 5 ChromaDB policy retrieval or unvalidated LLM-judge scores.",
        "prompt_results": rows,
        "prompt_strategy_comparison": strategy_cmp,
        "hallucination_experiments": hallucination_cmp,
    }
