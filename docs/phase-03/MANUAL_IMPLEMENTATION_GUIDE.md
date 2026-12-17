# Manual Implementation & Verification Guide (Phase 3)

## 1. Install Phase 3 CPU Dependencies
```powershell
cd "e:\Enterprise Ai Project\enterprise-ai-assistant\backend"
.\.venv\Scripts\Activate.ps1
uv pip install --python .\.venv\Scripts\python.exe "transformers>=4.45.0,<5.0.0" "psutil>=6.0.0"
```

## 2. Run the 12 Educational Experiments
From `e:\Enterprise Ai Project\enterprise-ai-assistant`:
```powershell
.\backend\.venv\Scripts\python.exe .\ai\experiments\phase_03\02_minilm_tokenizer_usage.py
.\backend\.venv\Scripts\python.exe .\ai\experiments\phase_03\05_subword_examples.py
.\backend\.venv\Scripts\python.exe .\ai\experiments\phase_03\12_chunk_size_comparison.py
```

## 3. Run Automated Tests & Frontend Build
```powershell
cd "e:\Enterprise Ai Project\enterprise-ai-assistant\backend"
.\.venv\Scripts\python.exe -m pytest -v

cd "e:\Enterprise Ai Project\enterprise-ai-assistant\frontend"
npm run build
```

## 4. Manual Browser Verification Checklist
Start backend (`uvicorn app.main:app --port 8000`) and frontend (`npm run dev`), then open `http://localhost:5173`:
1. **Overview:** Confirm `API Connected`, `8 / 8` ingested docs, and `54` active chunks.
2. **Document Management:** Click **Inspect** on `POL-HR-001`, open the **Chunks (7)** tab, step through chunks with **Previous / Next**, and test **Regenerate Chunks** with `recursive` then back to `structure_aware`.
3. **AI Pipeline:**
   - **Pipeline & Strategy Comparison:** Click **Run Live Strategy Comparison** to see real measured stats for `fixed_size`, `recursive`, and `structure_aware`.
   - **Tokenization Playground:** Try all 6 preset chips, toggle `[CLS]`/`[SEP]` and padding/truncation demo, hover colored token pills to see IDs and offsets.
   - **Chunking Playground:** Switch strategies, modify `chunk_size` / `chunk_overlap`, verify overlap highlighting and confirm `GET /api/chunks/stats` remains unchanged (preview isolation).

