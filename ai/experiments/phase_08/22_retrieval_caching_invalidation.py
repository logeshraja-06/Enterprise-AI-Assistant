from _shared import build_live_advanced_pipeline, print_concept_guide

print_concept_guide(
    "22",
    "Corpus-Fingerprint Auto-Invalidated Retrieval Cache",
    "Caches intermediate retrieval results keyed by query, filters, params & authoritative corpus fingerprint.",
    "Cuts repeat retrieval latency to <3ms while immediately invalidating when documents change (zero stale policy risk!).",
    "Measure Cache Miss -> Cache Hit -> Fingerprint Change Invalidation.",
)
pipe = build_live_advanced_pipeline()
q = "What is the 401k match?"
r1 = pipe.search(q, mode="hybrid_rrf", top_k=5, use_cache=True)
r2 = pipe.search(q, mode="hybrid_rrf", top_k=5, use_cache=True)
print(f"Miss: hit={r1['cache_hit']} ms={r1['latency_breakdown_ms']['end_to_end_ms']} | Repeat: hit={r2['cache_hit']} ms={r2['latency_breakdown_ms']['end_to_end_ms']}")
assert r2["cache_hit"] is True
cleared = pipe.cache_manager.sync_corpus_fingerprint("simulated_new_corpus_hash")
print("Invalidated on corpus hash change:", cleared)
assert cleared is True

