"""
BM25 lexical search — keyword-based retrieval using Okapi BM25.

The index is built once and cached in memory; it is reloaded only when the
on-disk corpus changes (after an ingest or delete).
"""
import json
import threading

import numpy as np
from rank_bm25 import BM25Okapi

import config
from layer1_data.indexer import document_lock, tokenize
from layer2_retrieval.filters import matches, validate_filter

_lock = threading.Lock()
_cache: dict = {"mtime": None, "path": None, "bm25": None, "data": None}


def _load_index():
    """Return (bm25, data), rebuilding only if the corpus file changed."""
    path = config.BM25_PATH
    if not path.exists():
        return None, None
    mtime = path.stat().st_mtime_ns
    with _lock:
        if _cache["mtime"] != mtime or _cache["path"] != str(path):
            data = json.loads(path.read_text(encoding="utf-8"))
            tokenized = data.get("tokenized") or []
            # BM25Okapi cannot be built from an empty corpus
            bm25 = BM25Okapi(tokenized) if any(tokenized) else None
            _cache.update(mtime=mtime, path=str(path), bm25=bm25, data=data)
        return _cache["bm25"], _cache["data"]


def bm25_search(
    query: str,
    top_k: int = config.BM25_TOP_K,
    metadata_filter: dict | None = None,
) -> list[dict]:
    """
    Search the BM25 index for keyword-matching chunks.

    Returns:
        List of dicts: [{id, text, metadata, score}]
    """
    with document_lock:
        bm25, data = _load_index()
    if bm25 is None:
        return []

    query_tokens = tokenize(query)
    if not query_tokens:
        return []

    flt = validate_filter(metadata_filter)
    scores = bm25.get_scores(query_tokens)
    metadatas = data.get("metadatas", [])

    hits = []
    for idx in np.argsort(-scores):
        if scores[idx] <= 0 or len(hits) >= top_k:
            break
        meta = metadatas[idx] if idx < len(metadatas) else {}
        if not matches(meta, flt):
            continue
        hits.append({
            "id": data["ids"][idx],
            "text": data["corpus"][idx],
            "metadata": meta,
            "score": float(scores[idx]),
        })
    return hits
