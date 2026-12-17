# Manual Implementation Guide — Phase 5 Retrieval & ChromaDB

Follow these steps to inspect or implement Phase 5 manually using Python inside `backend/.venv`.

## 1. Environment Check
```powershell
Set-Location "e:\Enterprise Ai Project\enterprise-ai-assistant"
& "backend\.venv\Scripts\python.exe" -c "import chromadb, torch; print(chromadb.__version__, torch.__version__, torch.cuda.is_available())"
```

## 2. Step-by-Step Standalone Pipeline (ChromaDB + SQLite Vectors)
```python
import pathlib, sqlite3, numpy as np, chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

root = pathlib.Path(r"e:\Enterprise Ai Project\enterprise-ai-assistant")
db_path = root / "storage" / "database" / "enterprise_ai.db"

# 1. Load precomputed 384-d float32 vectors from SQLite
with sqlite3.connect(str(db_path)) as conn:
    conn.row_factory = sqlite3.Row
    rows = conn.execute("""
        SELECT ce.embedding_id, ce.chunk_id, ce.embedding_vector, dc.chunk_text, d.policy_id
        FROM chunk_embeddings ce
        JOIN document_chunks dc ON dc.chunk_id = ce.chunk_id
        JOIN documents d ON d.document_id = ce.document_id
        WHERE ce.is_active = 1 AND ce.is_stale = 0
    """).fetchall()

ids = [r["embedding_id"] for r in rows]
vecs = [np.frombuffer(r["embedding_vector"], dtype="<f4").tolist() for r in rows]
docs = [r["chunk_text"] for r in rows]
metas = [{"chunk_id": r["chunk_id"], "policy_id": r["policy_id"] or ""} for r in rows]

# 2. Build an ephemeral cosine collection with embedding_function=None
client = chromadb.EphemeralClient(Settings(anonymized_telemetry=False))
col = client.create_collection(
    name="manual_practice",
    embedding_function=None,
    configuration={"hnsw": {"space": "cosine"}},
)
col.upsert(ids=ids, embeddings=vecs, documents=docs, metadatas=metas)

# 3. Encode query with pinned MiniLM model & search
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
q_vec = model.encode(["How many sick leave days do employees get?"], normalize_embeddings=True)[0]
res = col.query(query_embeddings=[q_vec.tolist()], n_results=3, include=["distances", "metadatas", "documents"])

for rank, (dist, meta, txt) in enumerate(zip(res["distances"][0], res["metadatas"][0], res["documents"][0]), 1):
    print(f"#{rank} [{meta['policy_id']}] cos_sim={1.0 - dist:.4f} -> {txt[:100]}...")
```

## 3. Run All 20 Educational Experiments
```powershell
& "backend\.venv\Scripts\python.exe" "ai\experiments\phase_05\run_all.py"
```

