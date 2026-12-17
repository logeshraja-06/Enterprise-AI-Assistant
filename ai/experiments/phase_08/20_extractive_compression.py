from _shared import print_concept_guide
from ai.rag.context_compression import compress_evidence_extractive
from ai.rag.models import EvidenceItem

print_concept_guide(
    "20",
    "Query-Focused Extractive Context Compression",
    "Filters noisy sentences inside retrieved chunks while hard-preserving sentences containing numbers, negation, dates & policy IDs.",
    "Shrinks prompt size and boosts Qwen2.5 reasoning focus without inventing tokens via generative rewriting.",
    "Compress a multi-sentence chunk and print character & token savings.",
)
ev = EvidenceItem(
    evidence_id="E1", chunk_id="chk_demo", document_id="doc_demo",
    policy_id="POL-GOV-001", policy_title="Code of Conduct", policy_version="v1.0",
    category="Governance", section_heading="4. Gifts, Hospitality, and Anti-Bribery",
    source_page_numbers=[2], chunk_index=4,
    chunk_text=(
        "Purpose and Scope\n"
        "Nexora Technologies strives to maintain ethical vendor relationships across all global offices.\n"
        "Employees may accept or offer nominal business gifts or meals valued at no more than $75 USD per vendor per calendar year.\n"
        "Cash, gift cards, or cash equivalents of any amount are strictly prohibited.\n"
        "Annual compliance workshops take place every autumn in every regional headquarters building."
    ),
    cosine_similarity=0.67, retrieval_rank=1, chunk_content_hash="h", embedding_input_hash="eh",
    model_revision="r", input_format_version="1.0",
)
comp, diag = compress_evidence_extractive([ev], "Can employees accept gift cards under $75?", target_max_tokens_per_chunk=35)
print("Compression diag:", diag)
print("Compressed text :", comp[0].chunk_text)

