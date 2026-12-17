"""Tests for deterministic Phase 2 NLP text preprocessing and playground endpoint."""

from fastapi.testclient import TestClient

from ai.ingestion.preprocessing import PREPROCESSING_VERSION, preprocess_text
from app.main import app

client = TestClient(app)


def test_unicode_nfc_and_whitespace_normalization():
    # Decomposed 'e' + combining acute accent ('Cafe\u0301') -> NFC 'Café'
    raw = "Cafe\u0301   policy\t\tguide  \r\n\r\n\r\n\r\nSection   1:   Rules\u200b."
    res = preprocess_text(raw)

    assert res.preprocessing_version == PREPROCESSING_VERSION
    assert "Caf\u00e9" in res.cleaned_text
    assert "\u0301" not in res.cleaned_text
    assert "\r" not in res.cleaned_text
    assert "\u200b" not in res.cleaned_text
    assert "\n\n\n" not in res.cleaned_text
    assert "Caf\u00e9 policy guide\n\nSection 1: Rules." == res.cleaned_text


def test_preserves_numbers_dates_currency_percentages_ids_emails_and_negations():
    raw = (
        "POL-FIN-001 (v1.3) effective 2026-01-01: Employees must NOT submit claims "
        "older than 60 days. Never exceed $50.00 domestic or $75.00 international (100% cap). "
        "Alcohol cannot be reimbursed. Report issues to security@nexora-tech.example."
    )
    res = preprocess_text(raw)
    cleaned = res.cleaned_text

    for token in (
        "POL-FIN-001",
        "v1.3",
        "2026-01-01",
        "NOT",
        "60",
        "Never",
        "$50.00",
        "$75.00",
        "100%",
        "cannot",
        "security@nexora-tech.example",
    ):
        assert token in cleaned


def test_pdf_hyphen_repair_and_conservative_header_footer_removal():
    p1 = (
        "NEXORA TECHNOLOGIES | POL-HR-001 (v2.1)\n"
        "Employees receive reim-\nbursement within 10 days.\n"
        "SYNTHETIC LEARNING DATA | Page 1 of 2"
    )
    p2 = (
        "NEXORA TECHNOLOGIES | POL-HR-001 (v2.1)\n"
        "POL-HR-001 must not be violated.\n"
        "SYNTHETIC LEARNING DATA | Page 2 of 2"
    )
    res = preprocess_text(f"{p1}\n\n{p2}", unit_texts=[p1, p2], file_type="pdf")

    assert "reimbursement" in res.cleaned_text
    assert "POL-HR-001 must not be violated." in res.cleaned_text
    assert "Page 1 of 2" not in res.cleaned_text
    assert "Page 2 of 2" not in res.cleaned_text
    assert len(res.removed_header_footer_lines) == 4


def test_nlp_playground_endpoint_uses_backend_pipeline():
    resp = client.post(
        "/api/nlp/preprocess",
        json={
            "text": "Cafe\u0301   policy:   Employees  must NOT share  reim-\nbursement secrets ($50).",
            "simulate_pdf_mode": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "Caf\u00e9 policy: Employees must NOT share reimbursement secrets ($50)." == data["cleaned_text"]
    assert data["raw_char_count"] > data["cleaned_char_count"]
    assert len(data["operations"]) >= 5

