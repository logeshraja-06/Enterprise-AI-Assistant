# Chunk Quality Report (Phase 3)

## 1. Active Corpus Quality Metrics (`structure_aware`, 8 Policies)

- **Active Chunks Generated:** `54` across `8/8` processed Nexora PDFs
- **Stale Chunks:** `0`
- **Minimum / Average / Maximum Content Tokens:** `30` / `81.06` / `192` tokens
- **Total Content Tokens:** `4,377` (`20,632` characters across active chunks)
- **Overlap Duplicated Tokens:** `0`
- **Encoded Sequence Limit (`<= 256` w/ contextual heading + `[CLS]`/`[SEP]`):** **0 violations (`54/54` compliant)**
- **Missing Non-Whitespace Source Spans:** `0`
- **Average Source-Span Coverage:** `99.81%` *(the remaining `0.19%` consists exclusively of `1`-char `\n` newline separators between consecutive structural sections; `missing_source_spans` is `0`)*
- **Duplicate Chunks (`chunk_content_hash`):** `0`
- **Preservation Checks:**
  - Policy IDs (`POL-HR-001` .. `POL-GOV-001`): **100% preserved**
  - Currency values (`$50`, `$75`, `$220`, `$280`, `$300`, `$500`, `$750`, `$1,500`, `$2,500`): **100% preserved**
  - Dates (`2026-01-01`, `2026-01-15`), percentages (`100%`, `90%`, `75%`, `4%`, `5%`), and negation terms (`not`, `never`, `cannot`, `no`, `prohibited`, `excluded`, `ineligible`): **100% preserved**

> **Limitation:** Passing numeric, identifier, and negation preservation checks verifies *data integrity* (no silent truncation or dropped rules); it does **not** prove semantic retrieval accuracy, which can only be evaluated after Phase 4–5 retrieval is implemented.

