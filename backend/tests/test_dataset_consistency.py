"""Automated consistency and integrity tests for the synthetic Nexora dataset."""

import json
from pathlib import Path
from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
POLICIES_DIR = PROJECT_ROOT / "datasets" / "company_policies"
STORAGE_DOCS_DIR = PROJECT_ROOT / "storage" / "documents"
EVAL_PATH = PROJECT_ROOT / "datasets" / "evaluation" / "eval_questions.json"


def test_all_eight_policies_exist_with_pdfs_and_synthetic_notice():
    manifest = json.loads((POLICIES_DIR / "manifest.json").read_text(encoding="utf-8"))
    policies = manifest["policies"]
    assert len(policies) == 8

    for entry in policies:
        md_path = POLICIES_DIR / entry["markdown_file"]
        pdf_path = STORAGE_DOCS_DIR / entry["pdf_file"]
        assert md_path.exists(), f"Missing markdown: {md_path}"
        assert pdf_path.exists(), f"Missing PDF: {pdf_path}"

        md_text = md_path.read_text(encoding="utf-8")
        assert "SYNTHETIC LEARNING DATA" in md_text
        assert entry["policy_id"] in md_text
        assert entry["version"] in md_text

        reader = PdfReader(str(pdf_path))
        assert len(reader.pages) == entry["page_count"]
        assert len(reader.pages) >= 2
        for idx, page in enumerate(reader.pages, start=1):
            text = page.extract_text()
            assert "SYNTHETIC LEARNING DATA" in text
            assert entry["policy_id"] in text
            assert f"Page {idx} of {len(reader.pages)}" in text


def test_cross_policy_factual_consistency():
    def read_policy(filename: str) -> str:
        return (POLICIES_DIR / filename).read_text(encoding="utf-8")

    leave = read_policy("POL-HR-001_employee_leave_policy.md")
    attendance = read_policy("POL-HR-002_hr_and_attendance_policy.md")
    security = read_policy("POL-SEC-001_it_and_information_security_policy.md")
    expense = read_policy("POL-FIN-001_expense_reimbursement_policy.md")
    wfh = read_policy("POL-HR-003_work_from_home_policy.md")
    onboarding = read_policy("POL-HR-004_employee_onboarding_policy.md")
    benefits = read_policy("POL-HR-005_salary_and_benefits_policy.md")
    conduct = read_policy("POL-GOV-001_code_of_conduct.md")

    # Consistent 90-day probation across leave, WFH, onboarding, and benefits
    assert "90-calendar-day probation" in leave
    assert "90-calendar-day probation" in wfh
    assert "90-calendar-day probation" in onboarding
    assert "90-day probation" in benefits

    # Consistent $750 home office stipend across expense, WFH, and onboarding
    assert "$750 USD" in expense
    assert "$750 USD" in wfh
    assert "$750 USD" in onboarding

    # Consistent $1,500 L&D budget across expense, onboarding, and benefits
    assert "$1,500 USD" in expense
    assert "$1,500 USD" in onboarding
    assert "$1,500 USD" in benefits

    # Consistent 10:00 AM to 4:00 PM core hours across attendance and WFH
    assert "10:00 AM to 4:00 PM" in attendance
    assert "10:00 AM to 4:00 PM" in wfh

    # Consistent 7-day Code of Conduct and 14-day InfoSec training deadlines
    assert "7 calendar days" in onboarding.lower()
    assert "7 calendar days" in conduct.lower()
    assert "14 calendar days" in onboarding.lower()
    assert "14 calendar days" in security.lower()


def test_evaluation_dataset_structure_and_references():
    data = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    manifest = json.loads((POLICIES_DIR / "manifest.json").read_text(encoding="utf-8"))
    policy_map = {p["policy_id"]: p for p in manifest["policies"]}

    questions = data["questions"]
    assert len(questions) >= 30

    categories = {q["category"] for q in questions}
    assert {"answerable", "unanswerable", "ambiguous"} <= categories

    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids)), "Duplicate evaluation question IDs found"

    for q in questions:
        if q["category"] == "answerable":
            pid = q["source_policy_id"]
            assert pid in policy_map, f"Unknown policy_id {pid} in {q['id']}"
            policy = policy_map[pid]
            assert q["source_document"] == policy["pdf_file"]
            assert q["source_section"] in policy["sections"], (
                f"Section '{q['source_section']}' missing in {pid}"
            )
            assert 1 <= q["source_page"] <= policy["page_count"]
        elif q["category"] == "unanswerable":
            assert q["source_policy_id"] is None
