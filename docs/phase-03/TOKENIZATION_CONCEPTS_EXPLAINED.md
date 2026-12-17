# Tokenization Concepts Explained (Phase 3 Guide)

Every concept below covers: **(1) What it means**, **(2) Why it is needed**, **(3) How it works internally**, **(4) Real-world example**, **(5) Where implemented**, **(6) Manual Python implementation**, **(7) Independent test**, and **(8) Common mistakes**.

---

## 1. Tokens
1. **What it means:** The smallest discrete text units (words, subword fragments, numbers, or punctuation marks) that a language or embedding model actually reads.
2. **Why it is needed:** Neural networks do not read raw Unicode strings directly; they look up embeddings from a fixed table of known tokens.
3. **How it works internally:** A tokenizer breaks an input string into pieces drawn from its vocabulary table—for example, `"$50.00"` becomes `['$', '50', '.', '00']`.
4. **Real-world example:** `"POL-HR-001"` splits into `['pol', '-', 'hr', '-', '001']` (5 tokens, not 1 word!).
5. **Where implemented:** `ai/chunking/tokenizer.py` (`MiniLMTokenizerManager.inspect_text`).
6. **Manual Python:**
   ```python
   from transformers import AutoTokenizer
   tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
   print(tok.tokenize("POL-HR-001: $50.00"))
   ```
7. **How to test independently:** Run `ai/experiments/phase_03/02_minilm_tokenizer_usage.py`.
8. **Common mistakes:** Assuming 1 English word = 1 token (`reimbursement` is 4 tokens in MiniLM!).

---

## 2. Tokenization
1. **What it means:** The deterministic algorithm that converts raw text strings into a sequence of tokens and integer IDs.
2. **Why it is needed:** Ensures Phase 3 chunk sizes match the exact token budget of the Phase 4 embedding model (`all-MiniLM-L6-v2`).
3. **How it works internally:** Normalization (Unicode/lowercasing in uncased BERT) -> pre-tokenization (whitespace/punctuation splitting) -> subword segmentation (`WordPiece`) -> vocabulary ID lookup.
4. **Real-world example:** Measuring whether a policy section fits inside 200 MiniLM tokens before embedding.
5. **Where implemented:** `ai/chunking/tokenizer.py`, `POST /api/nlp/tokenize`.
6. **Manual Python:**
   ```python
   enc = tok("20 PTO days", add_special_tokens=False, return_offsets_mapping=True)
   print(enc["input_ids"], enc["offset_mapping"])
   ```
7. **How to test independently:** Run `backend/tests/test_tokenizer_integration.py`.
8. **Common mistakes:** Using `len(text.split())` as a shortcut—whitespace counting underestimates codes, dates, and long words.

---

## 3. Vocabulary
1. **What it means:** The fixed lookup dictionary mapping every known token string to a unique integer ID (`30,522` entries in `all-MiniLM-L6-v2`).
2. **Why it is needed:** A model's embedding matrix has exactly `vocab_size` rows; every input token must map to one of those rows.
3. **How it works internally:** Built once when training/creating the tokenizer (`vocab.txt` / `tokenizer.json`) and never modified during inference.
4. **Real-world example:** `"policy"` is in the vocabulary as a single token, while `"unreimbursable"` is built from smaller vocabulary pieces.
5. **Where implemented:** `storage/tokenizer_cache/.../vocab.txt`, `GET /api/nlp/tokenizer/info`.
6. **Manual Python:** `print("Vocab size:", tok.vocab_size)`
7. **How to test independently:** Assert `tok.vocab_size == 30522` in `06_special_tokens_and_limits.py`.
8. **Common mistakes:** Assuming a single English-heavy 30k vocabulary is equally compact for non-English languages or proprietary serial codes.

---

## 4. Token IDs
1. **What it means:** The integer indices corresponding to each token in the model's vocabulary.
2. **Why it is needed:** Matrix operations inside transformers require integers, not strings.
3. **How it works internally:** `tok.convert_tokens_to_ids` maps `'mandatory'` -> `10915`.
4. **Real-world example:** `"[CLS] mandatory [SEP]"` -> `[101, 10915, 102]`.
5. **Where implemented:** `ai/chunking/tokenizer.py` (`encode_with_offsets`).
6. **Manual Python:** `ids = tok.encode("Mandatory MFA", add_special_tokens=False)`
7. **How to test independently:** Run `03_token_to_id.py` and `04_id_to_token_decoding.py`.
8. **Common mistakes:** Comparing token IDs across *different* models (ID `10915` in MiniLM does not mean the same word in Llama or GPT!).

---

## 5. Subword Tokenization
1. **What it means:** Splitting rare or compound words into smaller meaningful pieces while keeping common whole words intact.
2. **Why it is needed:** Solves the "Out-Of-Vocabulary" (`[UNK]`) problem without needing a multi-million-word dictionary.
3. **How it works internally:** Unknown words are broken into known prefixes and suffixes (`reimbursement` -> `rei`, `##mb`, `##urse`, `##ment`).
4. **Real-world example:** Even if a new policy coins `"teleworking"`, WordPiece splits it into `['tele', '##working']` instead of losing the word as `[UNK]`.
5. **Where implemented:** `BertTokenizerFast` inside `ai/chunking/tokenizer.py`.
6. **Manual Python:** `print(tok.tokenize("antidisestablishmentarianism"))`
7. **How to test independently:** Run `05_subword_examples.py`.
8. **Common mistakes:** Slicing a string mid-subword token when building fixed-size chunks without snapping to word boundaries.

---

## 6. WordPiece
1. **What it means:** The greedy longest-match subword tokenization algorithm used by BERT and `all-MiniLM-L6-v2`.
2. **Why it is needed:** Balances compact vocabulary (`30,522`) with strong English morphological coverage.
3. **How it works internally:** During training, merges token pairs that maximize training-data likelihood; during inference, matches the longest prefix in `vocab.txt` and marks continuation pieces with `##`.
4. **Real-world example:** `"nexora"` -> `['ne', '##x', '##ora']`.
5. **Where implemented:** `sentence-transformers/all-MiniLM-L6-v2` (`BertTokenizerFast`).
6. **Manual Python:** `tok.tokenize("nexora")`
7. **How to test independently:** Inspect `##` continuation prefixes in the Tokenization Playground.
8. **Common mistakes:** Calling MiniLM's tokenizer "BPE" when it is actually WordPiece.

---

## 7. BPE (Byte-Pair Encoding)
1. **What it means:** An alternative subword algorithm (used by GPT, RoBERTa, Llama) that iteratively merges the most frequent adjacent character or byte pairs.
2. **Why it is needed:** Useful to understand when switching between embedding models (WordPiece) and generative LLMs (BPE) in Phase 4+.
3. **How it works internally:** Starts with individual bytes/characters and merges the single highest-frequency pair repeatedly until reaching target vocab size (no `##` prefix; GPT BPE uses `Ġ` for leading spaces).
4. **Real-world example:** GPT models tokenize `" reimbursement"` with a leading space marker (`Ġreimbursement`).
5. **Where implemented:** Documented for comparison in `AIPipelinePage.jsx` and this guide (our current tokenizer uses WordPiece).
6. **Manual Python:** Conceptual pair-merge loop: find most common adjacent pair in corpus, merge into new symbol.
7. **How to test independently:** Compare tokenizers in future Phase 4 LLM integration.
8. **Common mistakes:** Using a GPT BPE token counter (`tiktoken`) to budget chunks for a BERT/MiniLM embedding model.

---

## 8. Special Tokens
1. **What it means:** Reserved control tokens injected by the tokenizer (`[CLS]`, `[SEP]`, `[PAD]`, `[UNK]`, `[MASK]`).
2. **Why it is needed:** Tell the transformer where sequences start (`[CLS]`, ID `101`), end (`[SEP]`, ID `102`), pad (`[PAD]`, ID `0`), or represent unknown chars (`[UNK]`, ID `100`).
3. **How it works internally:** `add_special_tokens=True` automatically wraps `[101, ...content..., 102]`, consuming 2 tokens of the model's 256-token budget!
4. **Real-world example:** A 255-token chunk becomes 257 tokens with `[CLS]` and `[SEP]` and overflows a 256-token model!
5. **Where implemented:** `ai/chunking/models.py` (`max_content_budget = max_encoded_sequence_length - 2`) and `tokenizer.py`.
6. **Manual Python:** `tok.encode("Hello", add_special_tokens=True)`
7. **How to test independently:** Run `03_token_to_id.py` and `06_special_tokens_and_limits.py`.
8. **Common mistakes:** Counting content tokens with `add_special_tokens=False` and forgetting the +2 `[CLS]`/`[SEP]` overhead.

---

## 9. Context Windows
1. **What it means:** The maximum number of tokens a neural model can attend to in a single forward pass.
2. **Why it is needed:** Self-attention memory scales quadratically with token length, so every embedding and LLM model enforces a fixed context ceiling.
3. **How it works internally:** Positional embeddings exist only up to `max_position_embeddings` (512 in BERT), and SentenceTransformers further constrains `max_seq_length` (256 in MiniLM).
4. **Real-world example:** A 600-token policy PDF exceeds MiniLM's 256-token context window and MUST be chunked.
5. **Where implemented:** `ai/chunking/pipeline.py` (`encoded_token_count <= 256`).
6. **Manual Python:** Verify `encoded_token_count <= 256` for every chunk.
7. **How to test independently:** Test long 550+ token input in `test_tokenizer_integration.py`.
8. **Common mistakes:** Confusing an LLM's large context window (8k–128k) with an embedding model's small window (256–512).

---

## 10. Maximum Sequence Length
1. **What it means:** The effective cap (`256` tokens) configured by the `sentence-transformers/all-MiniLM-L6-v2` pipeline (`sentence_bert_config.json`), distinct from the tokenizer's advertised `512`.
2. **Why it is needed:** Anything beyond token 256 is silently dropped by `SentenceTransformer` during Phase 4 embedding!
3. **How it works internally:** `MiniLMTokenizerManager._inspect_config_files()` downloads `sentence_bert_config.json` and enforces `256` as `embedding_effective_max_length`.
4. **Real-world example:** A chunk of 300 tokens appears valid to a 512-token tokenizer, yet loses its final 46 tokens during embedding.
5. **Where implemented:** `ai/chunking/tokenizer.py` (`_inspect_config_files`).
6. **Manual Python:** Inspect `sentence_bert_config.json` -> `{"max_seq_length": 256}`.
7. **How to test independently:** Call `GET /api/nlp/tokenizer/info` and inspect both `512` and `256`.
8. **Common mistakes:** Blindly trusting `tokenizer.model_max_length` (`512`).

---

## 11. Padding
1. **What it means:** Appending `[PAD]` (`0`) tokens and `attention_mask=0` entries so multiple inputs in a batch share identical tensor length.
2. **Why it is needed:** GPUs/CPUs multiply rectangular matrices in batches.
3. **How it works internally:** `padding="max_length"` fills remaining positions up to `max_length` with ID `0` while `attention_mask` marks real tokens as `1` and pad tokens as `0`.
4. **Real-world example:** `"Short rule."` (5 real tokens) padded to `max_length=10` gets five `[PAD]` tokens.
5. **Where implemented:** Educational demo ONLY in `tokenizer.py` (`demonstrate_padding_and_truncation`).
6. **Manual Python:** `tok(["Hi"], padding="max_length", max_length=8)`
7. **How to test independently:** Run `07_padding_and_truncation.py`.
8. **Common mistakes:** Storing padded `[PAD]` tokens inside persisted text chunks.

---

## 12. Truncation
1. **What it means:** Cutting off tokens beyond `max_length` so an oversized sequence fits a model's input limit.
2. **Why it is needed:** Prevents runtime index crashes during batch inference—**but must NEVER be used to hide oversized policy documents**; proper chunking solves length limits without losing facts.
3. **How it works internally:** `truncation=True` drops tokens after `max_length - 1` and places `[SEP]` at the final slot.
4. **Real-world example:** Truncating `"Employees must NOT exceed $50.00 domestic meal allowance..."` at 10 tokens drops `"domestic meal allowance..."` completely!
5. **Where implemented:** Educational demo ONLY (`demonstrate_padding_and_truncation`); primary chunking uses `truncation=False` and enforces chunk budgets.
6. **Manual Python:** `tok(long_text, truncation=True, max_length=10)`
7. **How to test independently:** Run `07_padding_and_truncation.py`.
8. **Common mistakes:** Setting `truncation=True` on whole documents instead of chunking them, silently losing Page 2 rules!

