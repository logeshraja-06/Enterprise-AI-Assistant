from _shared import build_live_advanced_pipeline, print_concept_guide
from ai.retrieval.optimization.diagnostics import benchmark_reranker_cpu_vs_cuda

print_concept_guide(
    "14",
    "Cross-Encoder CPU vs. RTX 4050 CUDA Benchmark",
    "Measures cold and warm inference latency and VRAM delta between CPU and CUDA.",
    "Guides empirical device placement rather than assuming GPU is always faster or always fits.",
    "Run benchmark_reranker_cpu_vs_cuda on 10 real Nexora candidates.",
)
pipe = build_live_advanced_pipeline("cpu")
cands = pipe.search("home office stipend clawback", mode="hybrid_rrf", top_k=10, use_cache=False)["results"]
bench = benchmark_reranker_cpu_vs_cuda(pipe.reranker.model_manager, "home office stipend clawback", cands, repetitions=2)
print("CPU :", bench["cpu"])
print("CUDA:", bench["cuda"])

