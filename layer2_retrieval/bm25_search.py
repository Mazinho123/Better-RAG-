"""
BM25 lexical search — keyword-based retrieval using Okapi BM25.
"""
import pickle
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from config import BM25_PATH, BM25_TOP_K


def bm25_search(query: str, top_k: int = BM25_TOP_K) -> list[dict]:
    """
    Search the BM25 index for keyword-matching chunks.

    Args:
        query: The search query
        top_k: Number of results to return

    Returns:
        List of dicts: [{id, text, metadata, score}]
    """
    if not BM25_PATH.exists():
        return []

    with open(BM25_PATH, "rb") as f:
        bm25_data = pickle.load(f)

    corpus = bm25_data.get("corpus", [])
    ids = bm25_data.get("ids", [])
    tokenized = bm25_data.get("tokenized", [])
    metadatas = bm25_data.get("metadatas", [])

    if not corpus or not tokenized:
        return []

    # Build BM25 index from tokenized corpus
    bm25 = BM25Okapi(tokenized)

    # Tokenize query
    query_tokens = _tokenize(query)
    if not query_tokens:
        return []

    # Get scores for all documents
    scores = bm25.get_scores(query_tokens)

    # Get top-k indices
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

    hits = []
    for idx in top_indices:
        if scores[idx] > 0:  # Only include docs with non-zero score
            hits.append({
                "id": ids[idx],
                "text": corpus[idx],
                "metadata": metadatas[idx] if idx < len(metadatas) else {},
                "score": float(scores[idx]),
            })

    return hits


def _tokenize(text: str) -> list[str]:
    """Simple whitespace + lowercase tokenization for BM25."""
    text = text.lower()
    tokens = re.findall(r'\w+', text)
    return tokens
