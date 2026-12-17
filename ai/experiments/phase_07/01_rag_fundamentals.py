"""Experiment 01: RAG Fundamentals — Connecting retrieval, grounding & generation."""

from _shared import PROJECT_ROOT, print_concept_guide
from ai.rag.pipeline import execute_rag_query
from ai.rag.config import RAGConfig
from ai.rag.retriever import build_rag_retrieval_dependencies
from ai.llm.generation import ActiveGenerationRegistry
from ai.llm.ollama_provider import OllamaProvider


def main() -> None:
    print_concept_guide(
        "01",
        "RAG Fundamentals",
        meaning="Retrieval-Augmented Generation combines non-parametric vector search with parametric LLM text generation.",
        why_needed="Frozen LLM weights do not memorize private or updated Nexora company policies accurately.",
        how_it_works="Embeds the question (MiniLM), fetches top-k policy chunks (ChromaDB + SQLite), injects them into system/user context, and instructs Qwen2.5 to cite [E#].",
        manual_impl="search(query) -> format '[E1] ' + chunk_text -> chat(system='Use only [E#]', user=prompt).",
        common_mistakes="Treating cosine similarity as factual confidence or feeding raw unverified PDFs without chunk boundaries.",
        limitations="3B models can still miss multi-hop constraints or paraphrase exact terms even when evidence is supplied.",
        execution_mode="REAL_MODEL_EXECUTION (MiniLM + ChromaDB + SQLite + Ollama qwen2.5:3b)",
    )
    q = "How many Paid Time Off (PTO) days do full-time Nexora employees receive per year?"
    sem, store = build_rag_retrieval_dependencies(
        PROJECT_ROOT / "storage/database/enterprise_ai.db",
        PROJECT_ROOT / "storage/vector_db/chroma",
        PROJECT_ROOT / "storage/model_cache",
    )
    res = execute_rag_query(
        question=q,
        config=RAGConfig().validate(),
        semantic_pipeline=sem,
        provider=OllamaProvider(),
        registry=ActiveGenerationRegistry(1),
        sqlite_store=store,
        tokenizer_cache_dir=PROJECT_ROOT / "storage/tokenizer_cache",
    )
    print("Input Question :", q)
    print("RAG Status     :", res.status.value, "| Verified:", res.verified)
    print("Citations      :", [(c.evidence_id, c.policy_id, c.source_page_numbers) for c in res.citations])
    print("Observed Output:", res.answer)
    assert res.status.value == "answered" and res.verified and len(res.citations) >= 1


if __name__ == "__main__":
    main()

