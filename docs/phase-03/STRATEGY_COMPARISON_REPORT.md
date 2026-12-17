# Strategy Comparison Report — Eight Nexora Technologies Policies (Phase 3)

All three chunking strategies were benchmarked against the identical 8-document (`16`-page, `20,686`-cleaned-character) corpus using the `sentence-transformers/all-MiniLM-L6-v2` WordPiece tokenizer (`chunk_size_tokens=200`, `chunk_overlap_tokens=30`, `min_chunk_tokens=40`, `max_encoded_sequence_length=256`).

> **Important Epistemic Note:** No retrieval or LLM evaluation has been run yet (deferred to Phases 4–5). We do **not** assume or claim any strategy achieves higher retrieval accuracy before quantitative RAG evaluation runs.

---

## 1. Corpus-Wide Strategy Comparison

| Strategy | Total Docs | Total Chunks | Min Tokens | Avg Tokens | Median Tokens | Max Tokens | Overlap Dup Tokens | Avg Coverage | Limit Violations | Missing Spans | Warnings | Gen Time (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fixed_size` | 8 | 27 | 52 | 183.30 | 198.0 | 200 | 570 | 100.00% | 0 | 0 | 0 | 609.124 |
| `recursive` | 8 | 27 | 46 | 176.26 | 188.0 | 199 | 382 | 99.99% | 0 | 0 | 0 | 1,304.772 |
| `structure_aware` *(Active)* | 8 | 54 | 30 | 81.06 | 75.0 | 192 | 0 | 99.81% | 0 | 0 | 0 | 427.192 |

Total 3-strategy comparison execution time: **`2,341.531 ms`** (`~2.34 s`).

---

## 2. Per-Document Breakdown (`structure_aware` Default Strategy)

| Policy ID | Document | Chunks | Min Tokens | Avg Tokens | Median Tokens | Max Tokens | Overlap Dup | Coverage | Gen Time (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `POL-FIN-001` | `POL-FIN-001_expense_reimbursement_policy.pdf` | 7 | 45 | 79.86 | 62.0 | 121 | 0 | 99.81% | 55.832 |
| `POL-GOV-001` | `POL-GOV-001_code_of_conduct.pdf` | 7 | 39 | 67.29 | 69.0 | 89 | 0 | 99.79% | 47.458 |
| `POL-HR-001` | `POL-HR-001_employee_leave_policy.pdf` | 7 | 54 | 92.14 | 74.0 | 192 | 0 | 99.83% | 52.139 |
| `POL-HR-002` | `POL-HR-002_hr_and_attendance_policy.pdf` | 7 | 40 | 76.14 | 76.0 | 138 | 0 | 99.80% | 49.451 |
| `POL-HR-003` | `POL-HR-003_work_from_home_policy.pdf` | 6 | 59 | 86.50 | 87.0 | 113 | 0 | 99.84% | 50.112 |
| `POL-HR-004` | `POL-HR-004_employee_onboarding_policy.pdf` | 6 | 38 | 83.33 | 67.5 | 154 | 0 | 99.81% | 58.438 |
| `POL-HR-005` | `POL-HR-005_salary_and_benefits_policy.pdf` | 7 | 30 | 73.00 | 58.0 | 146 | 0 | 99.78% | 47.192 |
| `POL-SEC-001` | `POL-SEC-001_it_and_information_security_policy.pdf` | 7 | 48 | 91.29 | 79.0 | 144 | 0 | 99.84% | 53.097 |

*(Per-document counts for `fixed_size` and `recursive`: `POL-FIN-001`: 4, `POL-GOV-001`: 3, `POL-HR-001`: 4, `POL-HR-002`: 3, `POL-HR-003`: 3, `POL-HR-004`: 3, `POL-HR-005`: 3, `POL-SEC-001`: 4.)*

---

## 3. Selection Decision for Initial Active Strategy

We selected **`structure_aware`** as the initial active default strategy for Phase 3 based strictly on engineering criteria:
1. **Meaningful Policy Boundaries:** Produces one focused chunk per policy section (6–7 chunks per 2-page policy) instead of mixing unrelated sections (e.g. Sick Leave + Parental Leave) into 200-token fixed windows.
2. **Zero Cross-Section Overlap Duplication:** Because every individual Nexora policy section fits under the `200`-token content budget (`max = 192`), `overlap_duplicated_tokens = 0` without losing context.
3. **Token-Limit Safety & Source Preservation:** `0` token-limit violations (even after adding `contextual_heading` + `[CLS]`/`[SEP]` inside `256` tokens), `0` missing non-whitespace spans, and clean section headings + PDF page numbers on every chunk.
4. **Fastest Execution:** `427.192 ms` across all 8 policies.

All three strategies remain selectable for Phase 4–5 retrieval benchmarking.

