# Manual Implementation & Verification Guide (Phase 2)

This guide explains how you can manually build, run, and test each Phase 2 component step by step.

## 1. Install Phase 2 Dependencies
```powershell
cd "e:\Enterprise Ai Project\enterprise-ai-assistant\backend"
.\.venv\Scripts\Activate.ps1
pip install python-multipart python-docx
```

## 2. Build & Test Ingestion Modules Manually in Python
From `backend/` (with `.venv` activated):
```python
from pathlib import Path
import sys
sys.path.insert(0, str(Path("..").resolve()))

from ai.ingestion.validators import validate_document_bytes
from ai.ingestion.parsers.pdf_parser import parse_pdf_bytes
from ai.ingestion.preprocessing import preprocess_text

pdf_bytes = Path("../storage/documents/POL-HR-001_employee_leave_policy.pdf").read_bytes()
val = validate_document_bytes("POL-HR-001_employee_leave_policy.pdf", pdf_bytes)
print("Valid:", val.is_valid, "SHA-256:", val.sha256[:16])

parsed = parse_pdf_bytes(pdf_bytes, val.sanitized_filename)
print("Pages:", parsed.page_count, "Extract ms:", parsed.extraction_time_ms)

cleaned = preprocess_text(
    parsed.raw_text,
    unit_texts=[u.raw_text for u in parsed.units],
    file_type="pdf",
)
print("Raw chars:", cleaned.raw_char_count, "Cleaned chars:", cleaned.cleaned_char_count)
```

## 3. Start Backend & Frontend Manually
- **Backend:**
  ```powershell
  cd "e:\Enterprise Ai Project\enterprise-ai-assistant\backend"
  .\.venv\Scripts\uvicorn.exe app.main:app --reload --host 127.0.0.1 --port 8000
  ```
- **Frontend:**
  ```powershell
  cd "e:\Enterprise Ai Project\enterprise-ai-assistant\frontend"
  npm run dev
  ```

## 4. Manual Browser Verification Checklist
Since automated Chrome DevTools debugging was not enabled on the host, open `http://localhost:5173` in your browser and verify:
1. **Overview:** Top header shows green `API Connected`, metric tile shows `8 / 8` ingested documents (`16 pages`).
2. **Document Management:**
   - All 8 Nexora sample PDFs appear with `PROCESSED` badges and `Protected` lock indicator.
   - Click **Inspect** on `POL-HR-001` and test `Cleaned Text`, `Raw Extracted Text`, `Raw vs Cleaned`, `Page-by-Page`, and `Metadata & Quality` tabs.
   - Drag and drop a `.txt`, `.md`, or `.docx` file to see the live upload progress bar, then upload the exact same file again to verify duplicate detection.
   - Click **Delete** on your uploaded test document and confirm removal.
3. **Knowledge Base:** Verify `Processed Policies 8 / 8`, `Extracted Pages 16`, and open **Extracted PDF** vs **Markdown Source**.
4. **AI Pipeline:** Verify all 8 active Phase 2 stages show real metrics, Phases 3–6 remain upcoming, and test all 3 presets in the **Educational NLP Preprocessing Playground**.

