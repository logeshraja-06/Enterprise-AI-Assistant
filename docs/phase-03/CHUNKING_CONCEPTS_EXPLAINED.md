# Chunking Concepts Explained (Phase 3 Guide)

Every concept below covers: **(1) What it means**, **(2) Why it is needed**, **(3) How it works internally**, **(4) Real-world example**, **(5) Where implemented**, **(6) Manual Python implementation**, **(7) Independent test**, and **(8) Common mistakes**.

---

## 1. Chunking
1. **What it means:** Dividing long cleaned documents into smaller, self-contained, source-traceable passages ready for future embedding and retrieval.
2. **Why it is needed:** Embedding models have strict token limits (256 tokens in MiniLM), and retrieving a focused 80-token section yields cleaner context for an LLM than dumping an entire 10-page manual.
3. **How it works internally:** Maps cleaned document units into bounded spans while preserving exact character offsets, page numbers, and section headings.
4. **Real-world example:** Splitting `POL-HR-001` (2 pages, ~650 tokens) into 7 focused policy-section chunks (`Purpose`, `PTO`, `Sick Leave`, `Parental Leave`, etc.).
5. **Where implemented:** `ai/chunking/pipeline.py`, `ai/chunking/strategies/`.
6. **Manual Python:** Slice text at paragraph/heading boundaries while checking `count_tokens(chunk) <= budget`.
7. **How to test independently:** Run `POST /api/chunks/preview` in the Chunking Playground.
8. **Common mistakes:** Implementing chunking before cleaning raw text, or discarding page/section references.

---

## 2. Chunk Size
1. **What it means:** The maximum token budget allowed per chunk's text content (default `200` tokens in Phase 3, leaving room for contextual headings and `[CLS]`/`[SEP]` within `256`).
2. **Why it is needed:** Controls granularity: too small loses context; too large mixes unrelated policies or overflows the embedding window.
3. **How it works internally:** Strategies count actual WordPiece tokens and cap each chunk at `effective_budget <= 254 - heading_tokens`.
4. **Real-world example:** Experiment 12 shows `POL-HR-001` yields `12` chunks at `chunk_size=80` vs. `5` chunks at `chunk_size=200`.
5. **Where implemented:** `ai/chunking/models.py` (`ChunkConfig.chunk_size_tokens`).
6. **Manual Python:** Run `12_chunk_size_comparison.py`.
7. **How to test independently:** Adjust `Chunk Size` in the Chunking Playground (`10`–`254`).
8. **Common mistakes:** Setting chunk size in *characters* (`1000` chars) and hoping it fits `256` tokens (numeric/code-heavy text can exceed 256 tokens in under 700 chars!).

---

## 3. Chunk Overlap
1. **What it means:** Repeating a controlled number of trailing tokens (`30` default) from the end of chunk $N$ at the start of chunk $N+1$ when a section/document is split mid-stream.
2. **Why it is needed:** Prevents important conditions or qualifiers straddling a split boundary from being orphaned from their subject.
3. **How it works internally:** Sliding window advances by `step = chunk_size - overlap` (or carries trailing atomic spans up to `overlap_tokens`).
4. **Real-world example:** A 300-token travel section split into two chunks repeats the final sentence of chunk 0 at the top of chunk 1.
5. **Where implemented:** `fixed_size.py`, `recursive.py`, and recursive fallback inside `structure_aware.py`.
6. **Manual Python:** Run `09_chunk_overlap.py`.
7. **How to test independently:** Test both `overlap=0` and `overlap=5` in `test_chunking_unit.py`.
8. **Common mistakes:** Setting `overlap >= chunk_size` (infinite loop!) or forgetting to account for overlap when measuring source coverage.

---

## 4. Fixed-Size Chunking
1. **What it means:** Partitioning text purely by a fixed token window (`200` tokens) with fixed overlap (`30`), regardless of headings or paragraphs.
2. **Why it is needed:** Provides a simple, fast, predictable baseline for strategy comparison.
3. **How it works internally:** Tokenizes the whole text with offset mapping, slices windows `[start:end]`, and snaps `end` backward to whitespace when possible.
4. **Real-world example:** Produces `27` uniform chunks across Nexora's 8 policies (`avg 183.3` tokens), occasionally straddling two unrelated sections.
5. **Where implemented:** `ai/chunking/strategies/fixed_size.py`.
6. **Manual Python:** Run `08_manual_fixed_size_chunking.py`.
7. **How to test independently:** Select `fixed_size` in the Chunking Playground.
8. **Common mistakes:** Decoding tokens back to text (which lowercases everything in uncased MiniLM) instead of slicing `full_text[char_start:char_end]`.

---

## 5. Recursive Chunking
1. **What it means:** Splitting text hierarchically from coarsest natural boundaries to finest (`\n\n` paragraphs -> `\n` lines -> sentences -> words -> tokens) until every piece fits `max_tokens`.
2. **Why it is needed:** Keeps paragraphs and sentences intact far better than fixed token windows.
3. **How it works internally:** Recursively subdivides oversized spans down levels 0–4, then greedily packs atomic pieces with overlap.
4. **Real-world example:** Keeps an entire bullet point together on one chunk instead of cutting a sentence in half.
5. **Where implemented:** `ai/chunking/strategies/recursive.py`.
6. **Manual Python:** Run `10_recursive_chunking.py`.
7. **How to test independently:** Select `recursive` in the Chunking Playground.
8. **Common mistakes:** Letting the recursion bottom out without a level-4 token fallback, causing infinite recursion on an unbroken 300-token string.

---

## 6. Structure-Aware Chunking
1. **What it means:** Chunking along explicit document structure—title/metadata headers, numbered headings (`1. Purpose`), Markdown headings, bullet lists, and tables—falling back to recursive splitting only if a single section exceeds budget.
2. **Why it is needed:** In enterprise policy handbooks, rules and exceptions live under numbered sections; keeping a section whole preserves policy intent without cross-section pollution. *(Note: This is rule/structure-based, NOT embedding-based semantic chunking.)*
3. **How it works internally:** Detects heading boundaries, keeps standalone sections intact even if `< 40` tokens when merging would mix distinct rules, and pairs each chunk with a separate `contextual_heading`.
4. **Real-world example:** `POL-HR-001` becomes 7 clean chunks—one per policy section (`1. Purpose`, `2. Paid Time Off`, `3. Sick Leave`, etc.) with `0` overlap duplication!
5. **Where implemented:** `ai/chunking/strategies/structure_aware.py` (default strategy).
6. **Manual Python:** Run `11_structure_aware_chunking.py`.
7. **How to test independently:** Inspect `POL-HR-001` chunks inside the Document Inspector's `Chunks` tab.
8. **Common mistakes:** Concatenating contextual headings directly into `chunk_text` without storing `chunk_text` cleanly, or claiming structure-aware chunking uses embeddings.

---

## 7. Source Metadata
1. **What it means:** Structured provenance attached to every chunk (`chunk_id`, `document_id`, `policy_id`, `version`, `section_heading`, `source_unit_ids`, `source_page_numbers`, `source_character_offsets`).
2. **Why it is needed:** Enables accurate citations (`POL-HR-001, Page 1`) and metadata-filtered retrieval in Phases 4–5.
3. **How it works internally:** `resolve_source_references()` intersects each chunk's `[char_start, char_end)` range against `UnitSpan` intervals from `document_units`.
4. **Real-world example:** A chunk crossing Page 1 and Page 2 records `source_page_numbers: [1, 2]`, while a DOCX chunk records `source_page_numbers: []` and its exact `section_heading`.
5. **Where implemented:** `ai/chunking/strategies/base.py`, `ai/chunking/storage.py`.
6. **Manual Python:** Check interval overlap `u.char_start < chunk_end and u.char_end > chunk_start`.
7. **How to test independently:** Inspect `source_page_numbers` and `source_character_offsets` via `GET /api/chunks/{chunk_id}`.
8. **Common mistakes:** Fabricating page numbers for DOCX/TXT/Markdown files.

---

## 8. Source Coverage
1. **What it means:** The fraction of non-whitespace source document characters actually represented across the generated chunks (merged after removing overlap duplication).
2. **Why it is needed:** Guarantees no policy paragraph or footnote was silently dropped during chunking.
3. **How it works internally:** Merges all `[global_char_start, global_char_end)` intervals with `_merge_intervals()` and divides by total unit character length.
4. **Real-world example:** Merging overlapping chunks `[0, 500)` and `[420, 900)` counts `[0, 900)` once rather than falsely reporting `108%` coverage!
5. **Where implemented:** `ai/chunking/quality.py` (`validate_chunk_set`).
6. **Manual Python:** Sort `(start, end)` intervals, merge overlapping intervals, sum lengths.
7. **How to test independently:** `test_quality_validation_detects_missing_spans_and_checks_entities`.
8. **Common mistakes:** Summing `len(c.chunk_text)` without merging overlapping spans!

---

## 9. Chunk Duplication
1. **What it means:** Both unintended identical chunks (`chunk_content_hash` duplicates) and intentional token duplication introduced by overlap (`overlap_duplicated_tokens`).
2. **Why it is needed:** Distinguishes healthy overlap (keeps boundary context) from broken duplicate chunk records (wastes index space and skews top-k search).
3. **How it works internally:** `quality.py` flags duplicate `chunk_content_hash` values as errors while reporting `overlap_token_count` separately.
4. **Real-world example:** Fixed-size chunking duplicated `570` overlap tokens across 8 PDFs, whereas structure-aware chunking had `0` overlap duplication because sections fit cleanly.
5. **Where implemented:** `ai/chunking/quality.py`, `ai/chunking/storage.py` (`UNIQUE` constraints).
6. **Manual Python:** Track `seen_hashes = set()` across generated chunk texts.
7. **How to test independently:** Run `POST /api/chunks/compare-strategies`.
8. **Common mistakes:** Creating duplicate DB rows on repeated `/chunks/generate` calls (prevented by idempotent `chunk_runs` checks).

---

## 10. Chunk Quality
1. **What it means:** Automated validation verifying non-empty content, token budget compliance (`<= 256`), source traceability, coverage, zero duplicates, and preservation of numbers, dates, currency, percentages, policy IDs, and negations.
2. **Why it is needed:** Catches silent truncation or lost restrictions before vectors are ever built.
3. **How it works internally:** `validate_chunk_set()` runs structural and regex entity checks and records warnings if a fixed-size boundary cuts near `"unless"` / `"except"`.
4. **Real-world example:** All 54 structure-aware chunks across Nexora's 8 policies passed with `0` token-limit violations and `0` missing spans.
5. **Where implemented:** `ai/chunking/quality.py`.
6. **Manual Python:** Compare regex sets from `source_full_text` against `"\n".join(chunks)`.
7. **How to test independently:** `backend/tests/test_chunking_unit.py`.
8. **Common mistakes:** Assuming numeric/negation preservation proves semantic coherence (it checks data integrity, not retrieval accuracy).

---

## 11. Why Chunking Affects Future RAG Performance
1. **What it means:** Retrieval quality in Phase 4–5 depends directly on what each chunk contains when embedded.
2. **Why it is needed:** If a chunk splits a rule (`"Employees may claim $750..."`) from its condition (`"...only after completing the 90-day probation"`), semantic search may retrieve only half the rule and mislead the LLM.
3. **How it works internally:** Each chunk gets a single vector embedding; clean, self-contained sections yield sharper embeddings than noisy multi-topic blobs.
4. **Real-world example:** Asking *"Can a new hire on Day 10 get the $750 stipend?"* benefits from keeping Section 4 (`90-Day Probation Period`) intact with its bullet list.
5. **Where implemented:** Default `structure_aware` strategy (`ai/chunking/strategies/structure_aware.py`).
6. **Manual Python:** Inspect chunk boundaries side-by-side in the Chunking Playground.
7. **How to test independently:** Will be quantitatively benchmarked against the 36 evaluation questions once Retrieval & RAG are built in Phases 4–5!
8. **Common mistakes:** Choosing a chunking strategy purely on intuition or claiming retrieval superiority before running retrieval evaluation.

