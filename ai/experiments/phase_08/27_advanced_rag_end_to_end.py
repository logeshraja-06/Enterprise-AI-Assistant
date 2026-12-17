from _shared import PROJECT_ROOT, build_live_advanced_pipeline, print_concept_guide
from ai.llm.generation import ActiveGenerationRegistry
from ai.llm.ollama_provider import OllamaProvider
from ai.rag.advanced_pipeline import execute_advanced_rag_query
from ai.rag.config import RAGConfig
from ai.retrieval.exact_search import AuthoritativeSQLiteStore

print_concept_guide(
    "27",
    "Full Phase 8 Advanced RAG End-to-End Execution",
    "Runs Query Decomposition -> Hybrid+Rerank -> Bounded Multi-Hop -> Extractive Compression -> Qwen2.5:3b -> Citation/Polarity Validation.",
    "Verifies the complete Phase 8 stack live end-to-end.",
    "Execute EVAL-024 live through execute_advanced_rag_query.",
)
pipe = build_live_advanced_pipeline()
cfg = RAGConfig()
provider = OllamaProvider(base_url=cfg.ollama_base_url)
reg = ActiveGenerationRegistry()
store = AuthoritativeSQLiteStore(PROJECT_ROOT / "storage" / "database" / "enterprise_ai.db")
q = "A new hire starts on March 10 and asks if they can take 4 PTO days and work from home 2 days a week immediately. What do Nexora policies say?"
res = execute_advanced_rag_query(
    question=q, config=cfg, advanced_retrieval=pipe, provider=provider, registry=reg,
    sqlite_store=store, retrieval_mode="hybrid_reranked", enable_mmr=False,
    enable_decomposition=True, enable_multi_hop=True, enable_compression=True,
    tokenizer_cache_dir=PROJECT_ROOT / "storage" / "tokenizer_cache",
)
print("Status   :", res["status"], "| Verified:", res["verified"])
print("Policies :", [c["policy_id"] for c in res["citations"]])
print("Latencies:", res["latency_breakdown_ms"])
print("Answer   :", res["answer"][:260], "...")
assert res["verified"] is True

