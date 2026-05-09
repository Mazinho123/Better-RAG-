"""
Cross-encoder reranker — re-scores candidate chunks for precise relevance.
Single most effective technique for improving RAG accuracy.
"""
from sentence_transformers import CrossEncoder

from config import RERANKER_MODEL, RERANK_TOP_N

# Lazy-loaded singleton
_reranker: CrossEncoder | None = None


def _get_reranker() -> CrossEncoder:
    """Get or initialize the reranker model (singleton)."""
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANKER_MODEL)
    return _reranker


def rerank(
    query: str,
    candidates: list[dict],
    top_n: int = RERANK_TOP_N,
) -> list[dict]:
    """
    Re-score candidate chunks using a cross-encoder for precise relevance.

    The cross-encoder sees (query, document) pairs together, giving much more
    accurate relevance scores than embedding cosine similarity.

    Args:
        query: The user query
        candidates: List of candidate dicts [{id, text, metadata, score, ...}]
        top_n: Number of top results to return after reranking

    Returns:
        Reranked list of results, sorted by cross-encoder score
    """
    if not candidates:
        return []

    reranker = _get_reranker()

    # Limit candidates to avoid excessive computation
    candidates_to_rerank = candidates[:top_n * 2] if len(candidates) > top_n * 2 else candidates

    # Build query-document pairs
    pairs = [(query, c["text"]) for c in candidates_to_rerank]

    # Get cross-encoder scores
    scores = reranker.predict(pairs)

    # Attach scores and sort
    scored = []
    for candidate, ce_score in zip(candidates_to_rerank, scores):
        scored.append({
            **candidate,
            "rerank_score": float(ce_score),
            "original_score": candidate.get("score", 0.0),
        })

    scored.sort(key=lambda x: x["rerank_score"], reverse=True)

    return scored[:top_n]
