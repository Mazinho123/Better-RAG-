"""
Metadata filters — one validated representation shared by vector and BM25 search.

Filters come from API clients and from the LLM planner, so they are untrusted:
only whitelisted keys with scalar values survive validation.
"""
from config import ALLOWED_FILTER_KEYS


def validate_filter(raw: dict | None) -> dict | None:
    """Return a clean ``{key: scalar}`` filter, or None if nothing valid remains."""
    if not isinstance(raw, dict):
        return None
    clean = {
        k: v for k, v in raw.items()
        if k in ALLOWED_FILTER_KEYS and isinstance(v, (str, int, float, bool)) and v != ""
    }
    return clean or None


def to_chroma_where(flt: dict | None) -> dict | None:
    """Convert a validated filter to ChromaDB's ``where`` syntax."""
    if not flt:
        return None
    if len(flt) == 1:
        return dict(flt)
    return {"$and": [{k: v} for k, v in flt.items()]}


def matches(metadata: dict, flt: dict | None) -> bool:
    """True if a chunk's metadata satisfies a validated filter."""
    if not flt:
        return True
    return all(metadata.get(k) == v for k, v in flt.items())
