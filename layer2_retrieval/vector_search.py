"""
Vector search — semantic similarity search via ChromaDB.
"""
from layer1_data.embedder import embed_query
from layer1_data.indexer import get_collection
from config import VECTOR_TOP_K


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
        metadata_filter: Optional ChromaDB where-filter, e.g. {"doc_type": "pdf"}

    Returns:
        List of dicts: [{id, text, metadata, score}]
    """
    collection = get_collection()

    if collection.count() == 0:
        return []

    query_embedding = embed_query(query)

    kwargs = {
        "query_embeddings": [query_embedding.tolist()],
        "n_results": min(top_k, collection.count()),
        "include": ["documents", "metadatas", "distances"],
    }
    if metadata_filter:
        kwargs["where"] = metadata_filter

    results = collection.query(**kwargs)

    hits = []
    for i in range(len(results["ids"][0])):
        hits.append({
            "id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            # ChromaDB returns distances; convert to similarity
            "score": 1.0 - results["distances"][0][i],
        })

    return hits
