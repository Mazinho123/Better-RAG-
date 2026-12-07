"""
Embedding generator — uses sentence-transformers for local embedding.
No API key required.
"""
import numpy as np
from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL, EMBEDDING_QUERY_PREFIX

# Lazy-loaded singletons, keyed by model name (the benchmark compares several)
_models: dict[str, SentenceTransformer] = {}


def _get_model(model_name: str = EMBEDDING_MODEL) -> SentenceTransformer:
    """Get or initialize an embedding model (cached per name)."""
    if model_name not in _models:
        _models[model_name] = SentenceTransformer(model_name)
    return _models[model_name]


def embed_texts(
    texts: list[str],
    batch_size: int = 64,
    normalize: bool = True,
    model_name: str = EMBEDDING_MODEL,
) -> np.ndarray:
    """
    Embed a batch of documents/passages.

    Returns:
        numpy array of shape (len(texts), embedding_dim)
    """
    embeddings = _get_model(model_name).encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=len(texts) > 500,
        normalize_embeddings=normalize,
    )
    return np.asarray(embeddings, dtype=np.float32)


def embed_query(
    query: str,
    normalize: bool = True,
    model_name: str = EMBEDDING_MODEL,
    query_prefix: str | None = None,
) -> np.ndarray:
    """
    Embed a single query. Retrieval models such as bge-v1.5 expect an
    instruction prefix on queries (not on passages). Returns shape (dim,).
    """
    prefix = EMBEDDING_QUERY_PREFIX if query_prefix is None else query_prefix
    embedding = _get_model(model_name).encode(prefix + query, normalize_embeddings=normalize)
    return np.asarray(embedding, dtype=np.float32)
