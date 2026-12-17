"""
Experiment 19: Chunking Strategy & Input-Mode Retrieval Ablation

Concept:
Compare fixed_size, recursive, and structure_aware (both heading_plus_text and text_only)
in isolated temporary ChromaDB collections using identical 24 answerable queries.
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.chunking.tokenizer import MiniLMTokenizerManager
from ai.embeddings.model_loader import MiniLMEmbeddingModelManager
from ai.ingestion.storage import DocumentStorageRepository
from ai.retrieval.evaluation import run_chunking_strategy_ablation


def main() -> None:
    print("=== Experiment 19: Chunking Strategy Retrieval Comparison ===")
    doc_repo = DocumentStorageRepository(
        ROOT / "storage" / "database" / "enterprise_ai.db",
        ROOT / "storage" / "documents",
        ROOT / "storage" / "processed",
    )
    tok_mgr = MiniLMTokenizerManager(cache_dir=ROOT / "storage" / "tokenizer_cache")
    emb_mgr = MiniLMEmbeddingModelManager(cache_dir=ROOT / "storage" / "model_cache", device_preference="auto")
    eval_path = ROOT / "datasets" / "evaluation" / "eval_questions.json"

    res = run_chunking_strategy_ablation(doc_repo, tok_mgr, emb_mgr, eval_path)
    for row in res["strategies"]:
        print(
            f"{row['strategy']:16s} | {row['input_mode']:17s} | chunks={row['total_chunks']:2d} | "
            f"Hit@1={row['hit_rate_at_1']:.4f} | Hit@5={row['hit_rate_at_5']:.4f} | "
            f"Rec@5={row['recall_at_5']:.4f} | MRR={row['mrr']:.4f}"
        )


if __name__ == "__main__":
    main()

