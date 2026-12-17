# AI Engineering Concepts Explained (Phase 1 Guide)

This document explains the core AI engineering concepts behind the **Enterprise AI Company Policy Assistant** in plain language—and clarifies why Phase 1 focuses on software foundations and data quality before introducing models.

---

## 1. Five Core Concepts: Training vs. Pretrained Models vs. Inference vs. LLMs vs. RAG

Beginners often conflate these five terms. Understanding how they differ saves weeks of confusion when designing enterprise AI systems.

| Concept | Plain-English Definition | Analogy | When Used in This Project |
| :--- | :--- | :--- | :--- |
| **Model Training** | Teaching a neural network from scratch (or continuing training on massive datasets) by updating millions/billions of internal weights via gradient descent. Requires huge GPU clusters and lots of data. | Writing and studying a textbook from blank pages over years of school. | **Not used here.** Too expensive and unnecessary for reading company policies. |
| **Pretrained Model** | A model that someone else (e.g., Meta, Mistral, Qwen, BAAI) already trained on vast public text so it understands language, grammar, and reasoning out of the box. | Hiring a graduate who already knows how to read and write fluently. | **Phases 2 & 4.** We will download open-source pretrained embedding and chat models. |
| **Inference** | Running a trained/pretrained model forward on a new input to get an output (an embedding vector or generated text) **without** changing the model's weights. | Asking the graduate to read a memo and answer a question. | **Phases 2–4.** Fits comfortably on an RTX 4050 (6GB VRAM) using quantized models. |
| **LLM (Large Language Model)** | A type of pretrained model (like Llama, Mistral, or Qwen) specialized in understanding instructions and generating human-like text. On its own, an LLM only knows what was in its training data—it knows **nothing** about Nexora Technologies' private policies! | A smart generalist consultant who has never seen your company's internal handbook. | **Phase 4.** Generates clear answers, but only from policy excerpts we supply. |
| **RAG (Retrieval-Augmented Generation)** | An architecture that **retrieves** relevant snippets from your private documents first, then feeds those snippets to an LLM so it **generates** a grounded, cited answer. | Handing the consultant the exact 2 pages of the HR handbook before asking them to answer an employee's question. | **Phases 2–5.** The core AI architecture of this assistant. |

### Why RAG Instead of Fine-Tuning for Company Policies?

- **Freshness:** If Nexora updates its PTO policy from 20 days to 22 days, RAG only needs the updated PDF re-indexed (seconds). Fine-tuning requires retraining weights and risks stale memorized answers.
- **Citations & Auditability:** Enterprise employees need to know *which* policy (`POL-HR-001`, Section 2, Page 1) supports an answer. RAG naturally returns source chunks.
- **Abstention (Less Hallucination):** Because the LLM is instructed to answer *only* from retrieved context, it can reliably say *"The policies do not mention pet bereavement leave"* when nothing relevant is retrieved.

---

## 2. Concepts Preparing Us for Phases 2–6

### 2.1 Synthetic Knowledge Base & Canonical Consistency
Real enterprise AI projects fail most often because of **messy data**, not weak models. In Phase 1 we built 8 internally consistent documents for **Nexora Technologies** (so `POL-HR-004` Onboarding, `POL-HR-003` WFH, and `POL-FIN-001` Expenses all agree on the 90-day probation period and \$750 home office stipend). Consistent documents allow us to verify retrieval accuracy cleanly later.

### 2.2 Evaluation Benchmarks (Answerable, Unanswerable, Ambiguous)
Before writing a single line of RAG code, good AI engineers define **how they will measure success**:
- **Answerable (24 questions):** Tests whether retrieval finds the right section/page and whether the LLM extracts accurate numbers and conditions.
- **Unanswerable (6 questions):** Tests **hallucination resistance**—e.g., asking about pet bereavement or crypto salaries, which do not exist in Nexora's policies.
- **Ambiguous (6 questions):** Tests **nuance and clarification**—e.g., *"What is the daily meal allowance?"* depends on domestic (\$50) vs. international (\$75) travel.

### 2.3 Hardware Awareness (RTX 4050 6GB VRAM)
Our Phase 1 `/api/system/info` endpoint safely probes GPU VRAM (`6141 MiB`). Knowing you have ~6 GB of VRAM shapes Phase 2 and Phase 4 architecture decisions:
- Embedding models (like `BAAI/bge-small-en-v1.5` or `all-MiniLM-L6-v2`) need < 0.5 GB VRAM.
- Quantized 3B–7B LLMs (e.g., 4-bit GGUF models around 2.5–4.5 GB) fit cleanly inside 6 GB VRAM alongside the embedding model or via CPU+GPU offloading.

### 2.4 Why Phase 1 Implements Zero AI
Building the FastAPI service, CORS rules, error envelopes, React dashboard, PDF corpus, and evaluation tests **first** ensures that when AI components are added in Phases 2–6, every failure can be isolated clearly (network bug vs. parsing bug vs. retrieval miss vs. LLM prompt issue).

