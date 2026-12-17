from _shared import build_live_advanced_pipeline, print_concept_guide

print_concept_guide(
    "13",
    "Cross-Encoder 512-Token Sequence Truncation Audit",
    "Cross-Encoders enforce max_length=512 combined tokens (query + separator + passage).",
    "Policy exceptions at the end of overly long passages would silently vanish if truncated without logging.",
    "Pass an artificially long passage vs normal policy chunk and verify truncated_inputs_count telemetry.",
)
pipe = build_live_advanced_pipeline()
long_cand = {"chunk_id": "synthetic_long", "policy_id": "POL-TEST", "chunk_text": "compliance clause " * 400}
short_cand = {"chunk_id": "synthetic_short", "policy_id": "POL-TEST", "chunk_text": "Gift cards are prohibited."}
_, diag = pipe.reranker.rerank("Are gift cards prohibited?", [long_cand, short_cand], top_k=2)
print("Truncation audit result:", {"truncated_inputs_count": diag["truncated_inputs_count"], "max_length": diag["max_length"]})
assert diag["truncated_inputs_count"] >= 1
