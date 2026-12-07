"""
Vector search — semantic similarity search via ChromaDB.
"""
from config import VECTOR_TOP_K
from layer1_data.embedder import embed_query
from layer1_data.indexer import document_lock, get_collection
from layer2_retrieval.filters import to_chroma_where, validate_filter


def vector_search(
    query: str,
    top_k: int = VECTOR_TOP_K,
    metadata_filter: dict | None = None,
) -> list[dict]:
    """
    Search ChromaDB for semantically similar chunks.

    Args:
        query: The search query
        top_k: Number of results to return
        metadata_filter: Optional filter, e.g. {"doc_type": "pdf"} (validated)

    Returns:
        List of dicts: [{id, text, metadata, score}]
    """
    collection = get_collection()
    with document_lock:
        count = collection.count()
        if count == 0:
            return []
        results = collection.query(
            query_embeddings=[embed_query(query).tolist()],
            n_results=min(top_k, count),
            where=to_chroma_where(validate_filter(metadata_filter)),
            include=["documents", "metadatas", "distances"],
        )
    return [
        {
            "id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            # Chroma returns cosine distance; convert to similarity
            "score": 1.0 - results["distances"][0][i],
        }
        for i in range(len(results["ids"][0]))
    ]
