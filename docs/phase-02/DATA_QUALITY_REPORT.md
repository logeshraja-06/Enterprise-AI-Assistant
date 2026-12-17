# Data Quality Report — Nexora Technologies Sample Corpus (Phase 2)

## 1. Ingestion Quality Summary
All **8 canonical Nexora Technologies policy PDFs** in `storage/documents/` were ingested through the Phase 2 pipeline (`ai/ingestion/pipeline.py`).

- **Processed Successfully (`PROCESSED`):** `8 / 8`
- **Scanned / Image-Only (`OCR_REQUIRED`):** `0`
- **Failed Quality Checks (`FAILED`):** `0`
- **Total PDF Pages Accounted For:** `16` (2 pages per policy)
- **Extraction Warnings:** `0` across all 8 sample PDFs
- **Idempotency Verified:** Second run reported `newly_ingested: 0`, `already_present_skipped: 8`, `failed: 0`.

## 2. PDF Extraction vs. Markdown Reference Comparison

Each cleaned PDF extraction was audited against its corresponding Markdown source in `datasets/company_policies/` (`_compare_pdf_vs_markdown` in `ai/ingestion/pipeline.py`):

| Policy ID | Markdown Chars | PDF Raw Chars | PDF Cleaned Chars | Policy ID Preserved | Version Preserved | Missing Numeric / Currency Tokens | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `POL-FIN-001` | 2,943 | 2,920 | 2,591 | Yes | Yes (`v1.3`) | `[]` (None) | `consistent` |
| `POL-GOV-001` | 2,713 | 2,736 | 2,409 | Yes | Yes (`v1.5`) | `[]` (None) | `consistent` |
| `POL-HR-001` | 3,416 | 3,354 | 3,021 | Yes | Yes (`v2.1`) | `[]` (None) | `consistent` |
| `POL-HR-002` | 2,818 | 2,819 | 2,493 | Yes | Yes (`v1.4`) | `[]` (None) | `consistent` |
| `POL-HR-003` | 2,877 | 2,863 | 2,537 | Yes | Yes (`v2.0`) | `[]` (None) | `consistent` |
| `POL-HR-004` | 2,460 | 2,468 | 2,139 | Yes | Yes (`v1.2`) | `[]` (None) | `consistent` |
| `POL-HR-005` | 2,687 | 2,646 | 2,321 | Yes | Yes (`v2.2`) | `[]` (None) | `consistent` |
| `POL-SEC-001` | 3,569 | 3,507 | 3,175 | Yes | Yes (`v3.0`) | `[]` (None) | `consistent` |

### Discrepancy Explanation
Character counts differ slightly between Markdown source files (`2,460`–`3,569` chars) and cleaned PDF extractions (`2,139`–`3,175` chars) because Markdown syntax (`**`, `#`, table pipes `|`, `---`) is stripped during PDF rendering, while PDF metadata table formatting adds subtle spacing. All policy IDs, versions, leave counts, monetary limits (`$50`, `$75`, `$220`, `$280`, `$300`, `$500`, `$750`, `$1,500`, `$2,500`), dates, and body negations were verified preserved without silent loss.

## 3. Real Raw vs. Cleaned Example (`POL-HR-001`, `doc_d78fb6585db2`)

**Page 1 Tail (Raw vs. Cleaned):**
- **Raw:** `...hours of their scheduled shift start (per\nPOL-HR-002).\nSYNTHETIC LEARNING DATA - NOT REAL COMPANY POLICIES | Nexora Technologies Page 1 of 2`
- **Cleaned:** `...hours of their scheduled shift start (per\nPOL-HR-002).` *(running footer stripped cleanly without touching policy body)*

**Page 2 Head (Raw vs. Cleaned):**
- **Raw:** `NEXORA TECHNOLOGIES  |  POL-HR-001 (v2.1) SYNTHETIC LEARNING DATA\n4. Parental and Family Leave\n-  Primary Caregiver Leave: 16 weeks of 100% ...`
- **Cleaned:** `4. Parental and Family Leave\n- Primary Caregiver Leave: 16 weeks of 100% paid leave following birth, adoption, or foster placement.` *(running header stripped; double space after `-` collapsed)*

