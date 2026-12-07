"""
Indexer — stores chunks in ChromaDB (vector) and maintains a BM25 corpus (lexical).
"""
import json
import re
from pathlib import Path
from threading import RLock

import chromadb

import config
from layer1_data.chunker import Chunk
from layer1_data.embedder import embed_texts

_chroma_client = None
# The bundled server runs one process. Serialize updates across its request threads.
document_lock = RLock()


def _get_chroma_client():
    global _chroma_client
    if _chroma_client is None:
        config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        _chroma_client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    return _chroma_client


def get_collection():
    """Get or create the ChromaDB collection for the configured embedding model."""
    return _get_chroma_client().get_or_create_collection(
        name=config.CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine", "embedding_model": config.EMBEDDING_MODEL},
    )


# Function words carry no lexical signal but dominate long questions; removing them
# improved BM25 on the benchmark dev split (both-gold@10: 0.733 → 0.800).
STOPWORDS = frozenset("""
a about above after again against all am an and any are as at be because been before
being below between both but by can could did do does doing down during each few for
from further had has have having he her here hers herself him himself his how i if in
into is it its itself just me more most my myself no nor not now of off on once only or
other our ours ourselves out over own same she should so some such than that the their
theirs them themselves then there these they this those through to too under until up
very was we were what when where which while who whom why will with would you your
yours yourself yourselves also did does many much one ones whose
""".split())


def tokenize(text: str) -> list[str]:
    """Lowercase word tokenization (stopwords removed) shared by BM25 indexing and querying."""
    return [w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS]


def index_chunks(chunks: list[Chunk], batch_size: int = 128, rebuild_bm25: bool = True) -> int:
    """
    Index chunks into ChromaDB and refresh the BM25 corpus.

    Args:
        chunks: Chunks to index (IDs are deterministic, so re-indexing upserts).
        batch_size: Embedding / upsert batch size.
        rebuild_bm25: Set False when bulk-indexing many documents, then call
            :func:`rebuild_bm25_index` once at the end.

    Returns:
        Number of chunks indexed.
    """
    if not chunks:
        return 0

    collection = get_collection()
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        texts = [c.text for c in batch]
        collection.upsert(
            ids=[c.chunk_id for c in batch],
            embeddings=embed_texts(texts).tolist(),
            documents=texts,
            metadatas=[_sanitize_metadata(c.metadata) for c in batch],
        )

    if rebuild_bm25:
        rebuild_bm25_index()
    return len(chunks)


def replace_document(source: str, chunks: list[Chunk], staged_file: Path | None = None) -> int:
    """Publish an upload after embedding succeeds. Restore the prior index on write failure."""
    if not chunks:
        raise ValueError("Document contains no indexable text")
    batches = []
    for start in range(0, len(chunks), 128):
        batch = chunks[start:start + 128]
        texts = [chunk.text for chunk in batch]
        batches.append(dict(ids=[chunk.chunk_id for chunk in batch], documents=texts,
                            embeddings=embed_texts(texts).tolist(),
                            metadatas=[_sanitize_metadata(chunk.metadata) for chunk in batch]))

    with document_lock:
        collection = get_collection()
        previous = collection.get(where={"source": source}, include=["documents", "metadatas", "embeddings"])
        old_ids = set(previous["ids"])
        new_ids = {chunk.chunk_id for chunk in chunks}
        try:
            for batch_data in batches:
                collection.upsert(**batch_data)
            if stale := old_ids - new_ids:
                collection.delete(ids=list(stale))
            rebuild_bm25_index()
            if staged_file is not None:
                staged_file.replace(source)
        except Exception:
            if added := new_ids - old_ids:
                collection.delete(ids=list(added))
            for start in range(0, len(previous["ids"]), 128):
                collection.upsert(**{
                    key: previous[key][start:start + 128]
                    for key in ("ids", "documents", "metadatas", "embeddings")
                })
            rebuild_bm25_index()
            raise
    return len(chunks)


def remove_document(source: str) -> int:
    """Remove all chunks for a given document source. Returns count removed."""
    collection = get_collection()
    results = collection.get(where={"source": source}, include=[])
    if results["ids"]:
        collection.delete(ids=results["ids"])
        rebuild_bm25_index()
        return len(results["ids"])
    return 0


def get_all_documents() -> list[dict]:
    """Get a summary of all indexed documents."""
    with document_lock:
        results = get_collection().get(include=["metadatas"])
    docs: dict[str, dict] = {}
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
    docs = get_all_documents()
    return {
        "total_chunks": sum(doc["chunk_count"] for doc in docs),
        "total_documents": len(docs),
        "documents": docs,
    }


def rebuild_bm25_index() -> None:
    """Rebuild the BM25 corpus file from all chunks in ChromaDB."""
    all_data = get_collection().get(include=["documents", "metadatas"])
    corpus = all_data["documents"] or []
    payload = {
        "ids": all_data["ids"] or [],
        "corpus": corpus,
        "metadatas": all_data["metadatas"] or [],
        "tokenized": [tokenize(doc) for doc in corpus],
    }
    config.BM25_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = config.BM25_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(config.BM25_PATH)  # atomic swap so readers never see a partial file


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
