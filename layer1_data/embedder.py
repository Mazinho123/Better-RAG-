"""
Embedding generator — uses sentence-transformers for local embedding.
No API key required.
"""
import numpy as np
from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL

# Lazy-loaded singleton
_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    """Get or initialize the embedding model (singleton)."""
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def embed_texts(texts: list[str], batch_size: int = 64, normalize: bool = True) -> np.ndarray:
    """
    Generate embeddings for a batch of texts.

    Args:
        texts: List of text strings to embed
        batch_size: Batch size for encoding
        normalize: Whether to L2-normalize vectors (recommended for cosine similarity)

    Returns:
        numpy array of shape (len(texts), embedding_dim)
    """
    model = _get_model()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=len(texts) > 100,
        normalize_embeddings=normalize,
    )
    return np.array(embeddings, dtype=np.float32)


def embed_query(query: str, normalize: bool = True) -> np.ndarray:
    """Embed a single query string. Returns shape (embedding_dim,)."""
    model = _get_model()
    embedding = model.encode(
        query,
        normalize_embeddings=normalize,
    )
    return np.array(embedding, dtype=np.float32)
