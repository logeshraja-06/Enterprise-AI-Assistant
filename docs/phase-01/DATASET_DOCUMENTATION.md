# Dataset Documentation — Nexora Technologies (Synthetic Learning Data)

> **Important Notice:** All policy documents and evaluation questions in this repository are **100% synthetic learning data** created for the fictional company **Nexora Technologies**. They do not represent any real company, legal advice, or employment contract.

---

## 1. Policy Corpus Inventory (`datasets/company_policies/` & `storage/documents/`)

Each policy exists in two synchronized formats:
- **Readable Markdown source:** `datasets/company_policies/<POLICY_ID>_<slug>.md`
- **Compiled Multi-Page PDF:** `storage/documents/<POLICY_ID>_<slug>.pdf` (2 pages each, generated deterministically via `datasets/generate_pdfs.py`)
- **Metadata Index:** `datasets/company_policies/manifest.json`

| Policy ID | Title | Version | Owner | Key Topics & Canonical Facts | Pages |
| :--- | :--- | :--- | :--- | :--- | :---: |
| `POL-HR-001` | Employee Leave Policy | `v2.1` | Human Resources Department | 20 PTO days/yr (1.67/mo), 5-day carryover until Mar 31, 10 sick days (note >3 days), 16/6 wk parental leave, 5 bereavement days, 11 holidays | 2 |
| `POL-HR-002` | HR and Attendance Policy | `v1.4` | Human Resources Operations | 40-hr week, 9 AM–6 PM office hours, 10 AM–4 PM core hours, 15-min grace period, absence notice by 9:30 AM (max 11 AM), Friday 5 PM TimePortal | 2 |
| `POL-SEC-001` | IT and Information Security Policy | `v3.0` | InfoSec & IT Infrastructure | Mandatory MFA, 14+ char passwords in Nexora Vault, BitLocker/FileVault encryption, 5-min screen lock, VPN, 4 data tiers, AI upload ban, 1-hr incident SLA | 2 |
| `POL-FIN-001` | Expense Reimbursement Policy | `v1.3` | Finance & Accounting | 30-day SpendFlow deadline (60-day max), \$50 domestic / \$75 int'l meal per diem, \$220/\$280 hotel cap, Manager (<=\$500) / VP / CFO tiers | 2 |
| `POL-HR-003` | Work From Home Policy | `v2.0` | HR & Workplace Experience | Hybrid up to 2 WFH days/wk, Tue/Wed anchor days, post-90-day probation, \$750 home office stipend (> \$300 retained 12 mo), 15-day Work From Anywhere | 2 |
| `POL-HR-004` | Employee Onboarding Policy | `v1.2` | People Operations | Pre-boarding T-5 days, Day 1 orientation, 7-day Code of Conduct, 14-day InfoSec training, 90-day probation (30/60/90 check-ins) | 2 |
| `POL-HR-005` | Salary and Benefits Policy | `v2.2` | Total Rewards & Payroll | Bi-weekly Friday pay, Feb–Mar reviews (Apr 1 merit), 90%/75% health premiums, 4% immediate-vest 401k match, \$1,500 L&D, \$2,500 referral split | 2 |
| `POL-GOV-001` | Code of Conduct | `v1.5` | Legal, Governance & People Ops | Anti-harassment, >5% equity conflict disclosure within 14 days, \$75/yr vendor gift cap (no cash/gift cards), IP ownership, non-retaliation hotline | 2 |

### Cross-Policy Consistency Matrix

All 8 documents share and cross-reference identical enterprise constants:
- **Probation Period:** `90 calendar days` (`POL-HR-001`, `POL-HR-003`, `POL-HR-004`, `POL-HR-005`)
- **Core Collaboration Hours:** `10:00 AM to 4:00 PM` (`POL-HR-002`, `POL-HR-003`)
- **Home Office Stipend:** `\$750 USD` post-probation (`POL-FIN-001`, `POL-HR-003`, `POL-HR-004`)
- **Annual L&D Budget:** `\$1,500 USD` post-probation (`POL-FIN-001`, `POL-HR-004`, `POL-HR-005`)
- **Onboarding Compliance Deadlines:** `7 calendar days` for Code of Conduct (`POL-HR-004`, `POL-GOV-001`) and `14 calendar days` for InfoSec Training (`POL-HR-004`, `POL-SEC-001`)

---

## 2. Evaluation Benchmark Dataset (`datasets/evaluation/eval_questions.json`)

- **Total Questions:** `36` (exceeding the minimum 30 requirement)
- **Category Breakdown:**
  - `answerable`: **24 questions** (easy, medium, and hard multi-document lookups with exact `source_policy_id`, `source_document`, `source_section`, and `source_page`)
  - `unanswerable`: **6 questions** (topics absent from or contradicted by Nexora policies, such as pet bereavement leave, ESOP vesting, gym reimbursement, crypto salary, 5-year sabbatical, and BYOD laptop stipend)
  - `ambiguous`: **6 questions** (underspecified queries requiring clarification or conditional branching, such as leave notice, meal per diem, approval thresholds, WFH eligibility, insurance start date, and flight class)

> **Phase 1 Status:** `evaluation_executed: false`. No model evaluation metrics are generated or fabricated in Phase 1.

---

## 3. How to Regenerate & Validate the Dataset

1. Regenerate all 8 PDFs and `manifest.json`:
   ```powershell
   cd "e:\Enterprise Ai Project\enterprise-ai-assistant"
   .\backend\.venv\Scripts\python.exe .\datasets\generate_pdfs.py
   ```
2. Run automated consistency & citation verification:
   ```powershell
   cd backend
   .\.venv\Scripts\python.exe -m pytest tests/test_dataset_consistency.py -v
   ```

