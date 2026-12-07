"""
Cross-encoder reranker — re-scores candidate chunks for precise relevance.

The cross-encoder reads (query, passage) pairs jointly, which is far more
accurate than comparing independently computed embeddings.
"""
from sentence_transformers import CrossEncoder

from config import RERANK_TOP_N, RERANKER_MODEL

_rerankers: dict[str, CrossEncoder] = {}

# How many fused candidates are scored by the cross-encoder
RERANK_POOL = 30


def _get_reranker(model_name: str = RERANKER_MODEL) -> CrossEncoder:
    if model_name not in _rerankers:
        _rerankers[model_name] = CrossEncoder(model_name)
    return _rerankers[model_name]


def rerank(
    query: str,
    candidates: list[dict],
    top_n: int = RERANK_TOP_N,
    pool: int = RERANK_POOL,
    model_name: str = RERANKER_MODEL,
) -> list[dict]:
    """
    Re-score the top ``pool`` candidates with a cross-encoder and return the best ``top_n``.

    Each returned dict gains ``rerank_score`` (raw cross-encoder logit) and
    ``original_score`` (the fused retrieval score).
    """
    if not candidates:
        return []

    to_score = candidates[:pool]
    scores = _get_reranker(model_name).predict(
        [(query, c["text"]) for c in to_score], show_progress_bar=False
    )
    scored = [
        {**c, "rerank_score": float(s), "original_score": c.get("score", 0.0)}
        for c, s in zip(to_score, scores)
    ]
    scored.sort(key=lambda x: x["rerank_score"], reverse=True)
    return scored[:top_n]
