"""
Experiment 02: Creating a Persistent ChromaDB Collection

Concept:
Creates a local PersistentClient with `anonymized_telemetry=False`, `embedding_function=None`,
and explicit HNSW `space='cosine'`.

Why Needed:
Prevents silent L2 metric defaults or accidental ONNX embedding model downloads.

Common Mistakes:
- Leaving `embedding_function` unset on old Chroma versions, silently triggering an external download.
"""

import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.retrieval.chroma_client import ChromaClientManager
from ai.retrieval.collection_manager import ChromaCollectionManager
from ai.retrieval.config import RetrievalConfig


def main() -> None:
    print("=== Experiment 02: Creating a Persistent ChromaDB Collection ===")
    with tempfile.TemporaryDirectory() as td:
        client_mgr = ChromaClientManager(pathlib.Path(td) / "chroma")
        col_mgr = ChromaCollectionManager(client_mgr, RetrievalConfig())
        col = col_mgr.get_or_create_collection(collection_name="exp02_cosine_demo")
        print("Collection name:", col.name)
        print("Configured HNSW:", col.configuration_json.get("hnsw"))
        print("Metadata:", col.metadata)
        client_mgr.reset_client()


if __name__ == "__main__":
    main()

