from _shared import print_concept_guide

print_concept_guide(
    "11",
    "Bi-Encoder (Stage 1) vs. Cross-Encoder (Stage 2) Architecture",
    "Bi-Encoders embed query & document independently (O(1) ANN lookup); Cross-Encoders compute joint attention across every query-document token pair (O(K) passes).",
    "Explains why Cross-Encoders cannot pre-index corpora cleanly, so Stage 2 reranks only Top-K candidates (e.g. K=15).",
    "Compare architectural complexity and token interaction properties.",
)
print("Stage 1 (all-MiniLM-L6-v2 Bi-Encoder): E(q) dot E(d) -> 384-d precomputed vectors indexed in ChromaDB.")
print("Stage 2 (ms-marco-MiniLM-L6-v2 Cross-Encoder): [CLS] query [SEP] passage [SEP] -> 1 logit score per pair.")
print("On 15 candidates: 15 forward passes vs scanning 10,000 chunks directly -> funnel keeps latency ~36ms on CUDA!")

