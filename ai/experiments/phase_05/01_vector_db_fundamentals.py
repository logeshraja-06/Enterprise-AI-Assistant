"""
Experiment 01: Vector Database Fundamentals

Concept:
A relational database (SQLite) filters exact strings/numbers via B-trees; a vector database
(ChromaDB) stores N-dimensional float embeddings paired with metadata to find nearest meanings.

Why Needed:
Users ask "paid parental time off for dads", which does not match exact SQL substring "secondary caregiver".

Common Mistakes:
- Treating a vector index as the primary database of record instead of a rebuildable derived search index.
"""


def main() -> None:
    print("=== Experiment 01: Vector Database Fundamentals ===")
    sqlite_role = "Authoritative source for documents, chunks, hashes, sync jobs, and float32 BLOBs"
    chroma_role = "Derived cosine HNSW search index holding 384-d vectors + primitive metadata"
    print("SQLite role :", sqlite_role)
    print("Chroma role :", chroma_role)


if __name__ == "__main__":
    main()

