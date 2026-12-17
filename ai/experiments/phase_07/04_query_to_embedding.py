"""Experiment 04: Query Normalization & MiniLM 384-D Embedding Geometry."""

from _shared import PROJECT_ROOT, print_concept_guide
from ai.embeddings.model_loader import get_embedding_model_manager
from ai.rag.query_processor import analyze_standalone_query
from ai.retrieval.config import RetrievalConfig
from ai.retrieval.query_encoder import encode_search_query
import numpy as np


def main() -> None:
    print_concept_guide(
        "04",
        "Query Preprocessing & MiniLM Query Embedding",
        meaning="Converting cleaned employee text into a unit-normalized 384-dimensional vector in the same space as policy chunks.",
        why_needed="Preserves numbers, negations, and policy IDs while ensuring unit L2 norm for cosine similarity.",
        how_it_works="NFC Unicode + whitespace cleanup -> MiniLM WordPiece -> Transformer -> mean pooling -> L2 norm.",
        manual_impl="vec = model.encode(cleaned_query, normalize_embeddings=True).",
        common_mistakes="Stripping 'not' or numbers during cleaning, or encoding with a mismatched model revision.",
        limitations="384 dimensions compress nuance (e.g. 'not prohibited' vs 'prohibited' have close cosine angles).",
        execution_mode="REAL_MODEL_EXECUTION (all-MiniLM-L6-v2)",
    )
    raw = "  Does POL-SEC-001  NOT enforce   90-day password rotation? \n"
    analysis = analyze_standalone_query(raw)
    mgr = get_embedding_model_manager(PROJECT_ROOT / "storage/model_cache")
    vec, meta = encode_search_query(analysis.retrieval_query, mgr, RetrievalConfig())
    print("Normalized Query   :", repr(analysis.normalized_query))
    print("Preserved Entities :", analysis.preserved_entities)
    print("Vector Shape/Norm  :", vec.shape, round(float(np.linalg.norm(vec)), 6), "| Meta:", meta)
    assert "not" in analysis.normalized_query.lower() and abs(float(np.linalg.norm(vec)) - 1.0) < 1e-4


if __name__ == "__main__":
    main()

