"""
Hybrid fusion — merge vector and BM25 results using Reciprocal Rank Fusion.
"""
from config import RRF_K, VECTOR_WEIGHT, BM25_WEIGHT


def reciprocal_rank_fusion(
    vector_results: list[dict],
    bm25_results: list[dict],
    k: int = RRF_K,
    vector_weight: float = VECTOR_WEIGHT,
    bm25_weight: float = BM25_WEIGHT,
) -> list[dict]:
    """
    Merge two ranked lists using weighted Reciprocal Rank Fusion (RRF).

    RRF score = Σ  weight / (k + rank_i)

    Args:
        vector_results: Results from vector search [{id, text, metadata, score}]
        bm25_results: Results from BM25 search [{id, text, metadata, score}]
        k: RRF constant (default 60)
        vector_weight: Weight for vector search results
        bm25_weight: Weight for BM25 results

    Returns:
        Merged, deduplicated, and re-sorted list of results
    """
    # Score accumulator: id -> {score, text, metadata}
    scores = {}

    # Process vector results
    for rank, result in enumerate(vector_results):
        doc_id = result["id"]
        rrf_score = vector_weight / (k + rank + 1)

        if doc_id not in scores:
            scores[doc_id] = {
                "id": doc_id,
                "text": result["text"],
                "metadata": result["metadata"],
                "rrf_score": 0.0,
                "vector_rank": rank + 1,
                "bm25_rank": None,
                "vector_score": result.get("score", 0.0),
                "bm25_score": 0.0,
            }
        scores[doc_id]["rrf_score"] += rrf_score

    # Process BM25 results
    for rank, result in enumerate(bm25_results):
        doc_id = result["id"]
        rrf_score = bm25_weight / (k + rank + 1)

        if doc_id not in scores:
            scores[doc_id] = {
                "id": doc_id,
                "text": result["text"],
                "metadata": result["metadata"],
                "rrf_score": 0.0,
                "vector_rank": None,
                "bm25_rank": rank + 1,
                "vector_score": 0.0,
                "bm25_score": result.get("score", 0.0),
            }
        else:
            scores[doc_id]["bm25_rank"] = rank + 1
            scores[doc_id]["bm25_score"] = result.get("score", 0.0)

        scores[doc_id]["rrf_score"] += rrf_score

    # Sort by RRF score descending
    merged = sorted(scores.values(), key=lambda x: x["rrf_score"], reverse=True)

    # Normalize output format
    results = []
    for item in merged:
        results.append({
            "id": item["id"],
            "text": item["text"],
            "metadata": item["metadata"],
            "score": item["rrf_score"],
            "vector_rank": item["vector_rank"],
            "bm25_rank": item["bm25_rank"],
        })

    return results
