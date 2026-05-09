"""
Indexer — stores chunks in ChromaDB (vector) and builds a BM25 index (lexical).
"""
import pickle
import json
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi

from config import CHROMA_DIR, BM25_PATH, CHROMA_COLLECTION_NAME
from layer1_data.chunker import Chunk
from layer1_data.embedder import embed_texts


# ─── ChromaDB ───────────────────────────────────────────
_chroma_client: chromadb.PersistentClient | None = None


def _get_chroma_client() -> chromadb.PersistentClient:
    global _chroma_client
    if _chroma_client is None:
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        _chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return _chroma_client


def get_collection() -> chromadb.Collection:
    """Get or create the ChromaDB collection."""
    client = _get_chroma_client()
    return client.get_or_create_collection(
        name=CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def index_chunks(chunks: list[Chunk], batch_size: int = 100) -> int:
    """
    Index a list of chunks into ChromaDB and update the BM25 index.

    Returns the number of chunks indexed.
    """
    if not chunks:
        return 0

    collection = get_collection()

    # Process in batches
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]

        ids = [c.chunk_id for c in batch]
        texts = [c.text for c in batch]
        metadatas = [_sanitize_metadata(c.metadata) for c in batch]

        # Generate embeddings
        embeddings = embed_texts(texts)

        # Upsert into ChromaDB
        collection.upsert(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=metadatas,
        )

    # Rebuild BM25 index
    _rebuild_bm25_index()

    return len(chunks)


def remove_document(source: str) -> int:
    """Remove all chunks for a given document source. Returns count removed."""
    collection = get_collection()

    # Find all chunks with this source
    results = collection.get(
        where={"source": source},
        include=[],
    )

    if results["ids"]:
        collection.delete(ids=results["ids"])
        _rebuild_bm25_index()
        return len(results["ids"])

    return 0


def get_all_documents() -> list[dict]:
    """Get a summary of all indexed documents."""
    collection = get_collection()
    results = collection.get(include=["metadatas"])

    # Group by source
    docs = {}
    for meta in results["metadatas"]:
        source = meta.get("source", "unknown")
        if source not in docs:
            docs[source] = {
                "source": source,
                "title": meta.get("title", ""),
                "doc_type": meta.get("doc_type", ""),
                "chunk_count": 0,
            }
        docs[source]["chunk_count"] += 1

    return list(docs.values())


def get_index_stats() -> dict:
    """Get stats about the current index."""
    collection = get_collection()
    count = collection.count()
    docs = get_all_documents()
    return {
        "total_chunks": count,
        "total_documents": len(docs),
        "documents": docs,
    }


def _rebuild_bm25_index():
    """Rebuild the BM25 index from all chunks in ChromaDB."""
    collection = get_collection()
    all_data = collection.get(include=["documents", "metadatas"])

    if not all_data["documents"]:
        # Empty index
        bm25_data = {"corpus": [], "ids": [], "tokenized": []}
        BM25_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(BM25_PATH, "wb") as f:
            pickle.dump(bm25_data, f)
        return

    corpus = all_data["documents"]
    ids = all_data["ids"]

    # Tokenize for BM25
    tokenized = [_tokenize(doc) for doc in corpus]

    bm25_data = {
        "corpus": corpus,
        "ids": ids,
        "tokenized": tokenized,
        "metadatas": all_data["metadatas"],
    }

    BM25_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(BM25_PATH, "wb") as f:
        pickle.dump(bm25_data, f)


def _tokenize(text: str) -> list[str]:
    """Simple whitespace + lowercase tokenization for BM25."""
    import re
    text = text.lower()
    tokens = re.findall(r'\w+', text)
    return tokens


def _sanitize_metadata(metadata: dict) -> dict:
    """Ensure all metadata values are ChromaDB-compatible types."""
    sanitized = {}
    for k, v in metadata.items():
        if isinstance(v, (str, int, float, bool)):
            sanitized[k] = v
        elif v is None:
            sanitized[k] = ""
        else:
            sanitized[k] = json.dumps(v)
    return sanitized
