# Citation Architecture & Snapshot Traceability

## 1. Why Short Markers (`[E1]..[En]`) Instead of Raw UUIDs?

Small local models (`3B` parameters) frequently corrupt 16-character chunk IDs (`chk_99c77c851d6a47a5`) or hallucinate page numbers. Assigning compact sequential markers `[E1]`, `[E2]` inside each prompt snapshot allows reliable citation emission while letting the Python backend resolve authoritative document metadata deterministically.

---

## 2. Snapshot Resolution & Historical Source Status (`ai/rag/citation_manager.py` & `storage.py`)

1. `extract_cited_evidence_ids` parses `[E1]`, `[E1, E2]`, `[E1][E2]`, and `E1` references.
2. `resolve_citations` maps each identifier strictly against the supplied evidence snapshot — unknown tags such as `[E9]` fail validation immediately (`invalid_citation_ids`).
3. Every persisted citation stores `chunk_id`, `document_id`, `policy_id`, `policy_title`, `policy_version`, `source_page_numbers`, `section_heading`, `chunk_content_hash`, and `excerpt`.
4. When reloading historical runs or conversations (`GET /api/rag/runs/{run_id}` or `GET /api/conversations/{id}`), SQLite compares each citation's recorded `chunk_content_hash` against live active `document_chunks`, labeling changed or deleted sources explicitly as `source_modified` or `source_deleted` rather than misrepresenting historical text as current policy.
5. In the UI, valid citations render expandable source cards with an **"Open Policy"** button deep-linking straight to `KnowledgeBasePage` (`initialDocumentId`).

