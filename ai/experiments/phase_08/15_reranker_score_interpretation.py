from _shared import build_live_advanced_pipeline, print_concept_guide

print_concept_guide(
    "15",
    "Reranker Logits != Entailment or Truth Probability",
    "Cross-Encoder outputs unbounded MS MARCO ranking logits (positive OR negative), NOT factual verification.",
    "Two passages with opposite numbers ('14 chars' vs '99 chars') can both earn positive logits!",
    "Score contradictory numeric statements against a query to show logit behavior.",
)
pipe = build_live_advanced_pipeline()
cands = [
    {"chunk_id": "true_rule", "policy_id": "POL-SEC-001", "chunk_text": "Nexora passwords must be at least 14 characters long."},
    {"chunk_id": "fake_rule", "policy_id": "POL-SEC-999", "chunk_text": "Nexora passwords must be at least 99 characters long."},
]
ranked, _ = pipe.reranker.rerank("What is Nexora minimum password length?", cands, top_k=2)
for r in ranked:
    print(f"  {r['chunk_id']}: reranker_score={r['reranker_score']:.4f} (still high even for '99 characters'!)")

