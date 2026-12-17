# Phase 3 Manual Learning Experiments (`ai/experiments/phase_03/`)

Twelve standalone beginner-friendly Python scripts demonstrating tokenization and chunking concepts with real measured outputs from `sentence-transformers/all-MiniLM-L6-v2` (cached locally in `storage/tokenizer_cache/`, CPU-only).

| # | Script | Concept | Key Observed Output |
| :--- | :--- | :--- | :--- |
| 01 | `01_whitespace_tokenization.py` | Naive whitespace splitting | `56` chars -> `7` whitespace tokens (`['POL-HR-001', '(v2.1):', ..., '$50.00/day.']`) |
| 02 | `02_minilm_tokenizer_usage.py` | Hugging Face `AutoTokenizer` | `BertTokenizerFast`, `19` tokens for `"POL-HR-001 (v2.1): Employees receive 20 PTO days."` |
| 03 | `03_token_to_id.py` | Token-to-ID conversion | Without special: `7` IDs; With `[CLS]`/`[SEP]`: `[101, ..., 102]` (`9` IDs) |
| 04 | `04_id_to_token_decoding.py` | ID-to-token & text decoding | `['[CLS]', 'rei', '##mb', '##urse', '##ment', ...]` -> `"reimbursement cannot exceed $ 75."` |
| 05 | `05_subword_examples.py` | WordPiece `##` subword splits | `reimbursement` -> `4` tokens; `antidisestablishmentarianism` -> `8` tokens; `POL-SEC-001` -> `5` tokens; `security@nexora-tech.example` -> `9` tokens |
| 06 | `06_special_tokens_and_limits.py` | Vocabulary & limits | `vocab_size=30522`, advertised `512`, special IDs `{'[UNK]': 100, '[SEP]': 102, '[PAD]': 0, '[CLS]': 101, '[MASK]': 103}` |
| 07 | `07_padding_and_truncation.py` | Padding & truncation demo | Short input padded with `[PAD]` (`mask=0`); long sentence truncated at `max_length=10` dropping meal rules |
| 08 | `08_manual_fixed_size_chunking.py` | Offset-based fixed chunking | `3` chunks (`15, 15, 14` tokens) preserving exact casing via `text[c_start:c_end]` |
| 09 | `09_chunk_overlap.py` | Sliding-window overlap | `step = 16 - 5 = 11`: Chunk 0 `[0:16]`, Chunk 1 `[11:27]`, Chunk 2 `[22:33]` |
| 10 | `10_recursive_chunking.py` | Hierarchical recursive split | `3` chunks preserving exact `1. Standard Hours`, `2. Core Collaboration Hours`, `3. Unplanned Absence` boundaries |
| 11 | `11_structure_aware_chunking.py` | Policy structure + heading | `2` chunks with `Heading`, `Pages=[1]`, and separate `contextual_heading` |
| 12 | `12_chunk_size_comparison.py` | Chunk size parameter sweep | On `POL-HR-001`: `80` -> `10` chunks (`avg 71.6`); `150` -> `5` chunks (`avg 134.4`); `200` -> `4` chunks (`avg 166.5`) |

