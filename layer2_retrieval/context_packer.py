"""
Context packer — selects and formats chunks to fit within the LLM context budget.
"""
import tiktoken

from config import CONTEXT_TOKEN_BUDGET

_encoder = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_encoder.encode(text))


def pack_context(
    ranked_chunks: list[dict],
    token_budget: int = CONTEXT_TOKEN_BUDGET,
) -> tuple[str, list[dict]]:
    """
    Pack the top reranked chunks into a context string within the token budget.

    Each chunk is formatted with a citation marker [1], [2], etc.
    Returns both the formatted context string and the list of included chunks.

    Args:
        ranked_chunks: Reranked chunks sorted by relevance
        token_budget: Maximum tokens for the packed context

    Returns:
        (context_string, included_chunks)
    """
    if not ranked_chunks:
        return "", []

    included = []
    context_parts = []
    total_tokens = 0

    for i, chunk in enumerate(ranked_chunks):
        citation_num = i + 1
        source = chunk.get("metadata", {}).get("source", "unknown")
        page = chunk.get("metadata", {}).get("page_num", "")
        title = chunk.get("metadata", {}).get("title", "")

        # Format chunk header
        header_parts = [f"[Source {citation_num}]"]
        if title:
            header_parts.append(f"Title: {title}")
        if source:
            header_parts.append(f"File: {_basename(source)}")
        if page:
            header_parts.append(f"Page: {page}")

        header = " | ".join(header_parts)
        chunk_text = chunk["text"]
        formatted = f"{header}\n{chunk_text}\n"

        chunk_tokens = count_tokens(formatted)

        if total_tokens + chunk_tokens > token_budget:
            # Try to fit a truncated version
            remaining = token_budget - total_tokens
            if remaining > 100:  # Worth including a partial chunk
                truncated = _truncate_to_tokens(formatted, remaining)
                context_parts.append(truncated)
                chunk["was_truncated"] = True
                included.append({**chunk, "citation_num": citation_num})
            break

        context_parts.append(formatted)
        included.append({**chunk, "citation_num": citation_num})
        total_tokens += chunk_tokens

    context_string = "\n---\n".join(context_parts)
    return context_string, included


def _truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Truncate text to fit within max_tokens."""
    tokens = _encoder.encode(text)
    if len(tokens) <= max_tokens:
        return text
    truncated_tokens = tokens[:max_tokens]
    return _encoder.decode(truncated_tokens) + "..."


def _basename(path: str) -> str:
    """Extract filename from a path."""
    import os
    return os.path.basename(path)
