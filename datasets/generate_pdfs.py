"""
Generate clean, multi-page PDF versions of the Nexora Technologies
synthetic policy documents and build datasets/company_policies/manifest.json.

All generated documents carry explicit SYNTHETIC LEARNING DATA notices,
policy IDs, version numbers, section headings, and Page X of Y footers.
"""

from pathlib import Path
import json
import re
from typing import Dict, List

from fpdf import FPDF
from fpdf.enums import XPos, YPos

ROOT_DIR = Path(__file__).resolve().parent.parent
POLICIES_DIR = ROOT_DIR / "datasets" / "company_policies"
STORAGE_DOCS_DIR = ROOT_DIR / "storage" / "documents"

POLICY_METADATA: List[Dict[str, str]] = [
    {
        "policy_id": "POL-HR-001",
        "title": "Employee Leave Policy",
        "category": "Human Resources",
        "version": "v2.1",
        "effective_date": "2026-01-01",
        "owner": "Human Resources Department",
        "summary": "Covers annual PTO (20 days), sick leave (10 days), parental leave (16/6 weeks), bereavement, public holidays, carryover, and notice rules.",
        "markdown_file": "POL-HR-001_employee_leave_policy.md",
        "pdf_file": "POL-HR-001_employee_leave_policy.pdf",
    },
    {
        "policy_id": "POL-HR-002",
        "title": "HR and Attendance Policy",
        "category": "Human Resources",
        "version": "v1.4",
        "effective_date": "2026-01-01",
        "owner": "Human Resources Operations",
        "summary": "Defines 40-hour workweek, 9 AM-6 PM office hours, 10 AM-4 PM core hours, 15-minute grace period, absence reporting, and TimePortal tracking.",
        "markdown_file": "POL-HR-002_hr_and_attendance_policy.md",
        "pdf_file": "POL-HR-002_hr_and_attendance_policy.pdf",
    },
    {
        "policy_id": "POL-SEC-001",
        "title": "IT and Information Security Policy",
        "category": "Information Security",
        "version": "v3.0",
        "effective_date": "2026-01-15",
        "owner": "Information Security & IT Infrastructure",
        "summary": "Mandates MFA, 14+ char passwords, BitLocker/FileVault encryption, 5-minute screen lock, VPN usage, 4 data tiers, AI upload restrictions, and 1-hour incident reporting.",
        "markdown_file": "POL-SEC-001_it_and_information_security_policy.md",
        "pdf_file": "POL-SEC-001_it_and_information_security_policy.pdf",
    },
    {
        "policy_id": "POL-FIN-001",
        "title": "Expense Reimbursement Policy",
        "category": "Finance & Accounting",
        "version": "v1.3",
        "effective_date": "2026-01-01",
        "owner": "Finance & Accounting Department",
        "summary": "Establishes 30-day SpendFlow receipt submission, domestic/international meal per diems ($50/$75), hotel caps, airfare rules, and manager/VP/CFO approval tiers.",
        "markdown_file": "POL-FIN-001_expense_reimbursement_policy.md",
        "pdf_file": "POL-FIN-001_expense_reimbursement_policy.pdf",
    },
    {
        "policy_id": "POL-HR-003",
        "title": "Work From Home Policy",
        "category": "Workplace & Remote",
        "version": "v2.0",
        "effective_date": "2026-01-01",
        "owner": "Human Resources & Workplace Experience",
        "summary": "Details hybrid model (up to 2 WFH days/week, Tue/Wed anchor days), 90-day probation eligibility, $750 home office stipend, VPN use, and 15-day Work From Anywhere allowance.",
        "markdown_file": "POL-HR-003_work_from_home_policy.md",
        "pdf_file": "POL-HR-003_work_from_home_policy.pdf",
    },
    {
        "policy_id": "POL-HR-004",
        "title": "Employee Onboarding Policy",
        "category": "People Operations",
        "version": "v1.2",
        "effective_date": "2026-01-01",
        "owner": "People Operations & Talent Enablement",
        "summary": "Outlines pre-boarding, Day 1 orientation, 7-day Code of Conduct & 14-day security training deadlines, 90-day probation check-ins (30/60/90), and unlocked benefits.",
        "markdown_file": "POL-HR-004_employee_onboarding_policy.md",
        "pdf_file": "POL-HR-004_employee_onboarding_policy.pdf",
    },
    {
        "policy_id": "POL-HR-005",
        "title": "Salary and Benefits Policy",
        "category": "Total Rewards",
        "version": "v2.2",
        "effective_date": "2026-01-01",
        "owner": "Total Rewards & Payroll",
        "summary": "Describes bi-weekly payroll, annual Feb-Mar reviews (effective Apr 1), 90%/75% health premium coverage, 4% immediate-vesting retirement match, $1,500 L&D budget, and $2,500 referral bonus.",
        "markdown_file": "POL-HR-005_salary_and_benefits_policy.md",
        "pdf_file": "POL-HR-005_salary_and_benefits_policy.pdf",
    },
    {
        "policy_id": "POL-GOV-001",
        "title": "Code of Conduct",
        "category": "Governance & Ethics",
        "version": "v1.5",
        "effective_date": "2026-01-01",
        "owner": "Legal, Governance & People Operations",
        "summary": "Covers anti-harassment standards, 5% conflict-of-interest disclosure within 14 days, $75 annual vendor gift cap (no cash/gift cards), IP protection, and non-retaliation hotline.",
        "markdown_file": "POL-GOV-001_code_of_conduct.md",
        "pdf_file": "POL-GOV-001_code_of_conduct.pdf",
    },
]


class PolicyPDF(FPDF):
    """Custom PDF layout with consistent enterprise header and Page X of Y footer."""

    def __init__(self, meta: Dict[str, str]) -> None:
        super().__init__(orientation="P", unit="mm", format="A4")
        self.meta = meta
        self.alias_nb_pages()
        self.set_auto_page_break(auto=True, margin=22)

    def header(self) -> None:
        self.set_fill_color(241, 245, 249)  # slate-100
        self.set_draw_color(203, 213, 225)  # slate-300
        self.rect(10, 8, 190, 12, style="DF")

        self.set_xy(13, 10.5)
        self.set_font("Helvetica", "B", 8.5)
        self.set_text_color(30, 41, 59)  # slate-800
        self.cell(
            115,
            7,
            f"NEXORA TECHNOLOGIES  |  {self.meta['policy_id']} ({self.meta['version']})",
            new_x=XPos.RIGHT,
            new_y=YPos.TOP,
        )
        self.set_font("Helvetica", "B", 8)
        self.set_text_color(79, 70, 229)  # indigo-600
        self.cell(
            69,
            7,
            "SYNTHETIC LEARNING DATA",
            align="R",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        self.ln(5)

    def footer(self) -> None:
        self.set_y(-16)
        self.set_draw_color(226, 232, 240)
        self.line(10, self.get_y(), 200, self.get_y())
        self.set_y(-13)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 116, 139)  # slate-500
        self.cell(
            135,
            6,
            "SYNTHETIC LEARNING DATA - NOT REAL COMPANY POLICIES | Nexora Technologies",
            new_x=XPos.RIGHT,
            new_y=YPos.TOP,
        )
        self.set_font("Helvetica", "B", 8)
        self.set_text_color(51, 65, 85)
        self.cell(
            55,
            6,
            f"Page {self.page_no()} of {{nb}}",
            align="R",
            new_x=XPos.RIGHT,
            new_y=YPos.TOP,
        )


def _clean_text(text: str) -> str:
    """Strip markdown bold/code markers and normalize characters for core Helvetica font."""
    cleaned = text.replace("**", "").replace("`", "")
    cleaned = (
        cleaned.replace("\u2014", "-")
        .replace("\u2013", "-")
        .replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )
    return cleaned.encode("latin-1", "replace").decode("latin-1")


def _extract_sections(md_text: str) -> List[str]:
    return [
        line.replace("## ", "").strip()
        for line in md_text.splitlines()
        if line.startswith("## ")
    ]


def render_policy_pdf(meta: Dict[str, str], md_text: str, out_path: Path) -> int:
    pdf = PolicyPDF(meta)
    pdf.add_page()

    # Document Title
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_text_color(15, 23, 42)  # slate-900
    pdf.multi_cell(0, 9, _clean_text(meta["title"]))
    pdf.ln(2)

    # Synthetic Learning Data Callout Box
    pdf.set_fill_color(238, 242, 255)  # indigo-50
    pdf.set_draw_color(99, 102, 241)  # indigo-500
    box_y = pdf.get_y()
    pdf.rect(10, box_y, 190, 14, style="DF")
    pdf.set_xy(14, box_y + 2.5)
    pdf.set_font("Helvetica", "B", 8.5)
    pdf.set_text_color(67, 56, 202)  # indigo-700
    pdf.cell(
        0,
        4.5,
        "NOTICE: SYNTHETIC LEARNING DATA - NOT REAL COMPANY POLICIES",
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.set_x(14)
    pdf.set_font("Helvetica", "", 8)
    pdf.set_text_color(51, 65, 85)
    pdf.cell(
        0,
        4.5,
        "Fictional policy created exclusively for educational AI engineering and RAG pipeline exercises.",
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.ln(5)

    # Metadata Summary Box
    meta_rows = [
        ("Policy ID", meta["policy_id"]),
        ("Version", meta["version"]),
        ("Effective Date", meta["effective_date"]),
        ("Category", meta["category"]),
        ("Policy Owner", meta["owner"]),
    ]
    for label, val in meta_rows:
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.set_text_color(51, 65, 85)
        pdf.set_fill_color(248, 250, 252)
        pdf.set_draw_color(226, 232, 240)
        pdf.cell(45, 7, f" {label}", border=1, fill=True)
        pdf.set_font("Helvetica", "", 9.5)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(
            145,
            7,
            f" {_clean_text(val)}",
            border=1,
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
    pdf.ln(4)

    # Render Markdown body sections cleanly
    lines = md_text.splitlines()
    skip_header_block = True
    section_count = 0
    for raw_line in lines:
        line = raw_line.strip()
        if skip_header_block:
            if line == "---":
                skip_header_block = False
            continue

        if not line:
            pdf.ln(2)
            continue

        if line.startswith("## "):
            section_count += 1
            # Force a clean page break after section 3 so every policy spans at least 2 pages
            # and demonstrates consistent multi-page headers/footers.
            if section_count == 4 and pdf.page_no() == 1:
                pdf.add_page()
            pdf.ln(2)
            pdf.set_font("Helvetica", "B", 12.5)
            pdf.set_text_color(30, 41, 59)
            pdf.multi_cell(0, 7, _clean_text(line[3:]))
            pdf.set_draw_color(226, 232, 240)
            pdf.line(10, pdf.get_y(), 200, pdf.get_y())
            pdf.ln(2.5)
        elif line.startswith("- ") or re.match(r"^\d+\.\s+", line):
            bullet_text = line[2:] if line.startswith("- ") else line
            prefix = "-" if line.startswith("- ") else ""
            pdf.set_font("Helvetica", "", 10)
            pdf.set_text_color(30, 41, 59)
            if prefix:
                pdf.set_x(14)
                pdf.multi_cell(184, 5.8, f"-  {_clean_text(bullet_text)}")
            else:
                pdf.set_x(18)
                pdf.multi_cell(180, 5.8, _clean_text(bullet_text))
        else:
            pdf.set_font("Helvetica", "", 10)
            pdf.set_text_color(30, 41, 59)
            pdf.multi_cell(0, 5.8, _clean_text(line))

    STORAGE_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    pdf.output(str(out_path))
    return pdf.page_no()


def main() -> None:
    manifest_entries = []
    for meta in POLICY_METADATA:
        md_path = POLICIES_DIR / meta["markdown_file"]
        pdf_path = STORAGE_DOCS_DIR / meta["pdf_file"]
        md_text = md_path.read_text(encoding="utf-8")
        page_count = render_policy_pdf(meta, md_text, pdf_path)
        sections = _extract_sections(md_text)

        manifest_entries.append(
            {
                **meta,
                "page_count": page_count,
                "sections": sections,
            }
        )
        print(f"Generated {pdf_path.name} ({page_count} pages)")

    manifest = {
        "company_name": "Nexora Technologies",
        "synthetic_data_notice": "SYNTHETIC LEARNING DATA — NOT REAL COMPANY POLICIES.",
        "policies": manifest_entries,
    }
    manifest_path = POLICIES_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()

