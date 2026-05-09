"""
Document chunker — splits parsed documents into retrieval-friendly chunks.
Uses recursive character splitting with semantic boundaries.
"""
import re
import uuid
from dataclasses import dataclass, field

import tiktoken

from config import CHUNK_SIZE, CHUNK_OVERLAP, MIN_CHUNK_SIZE


@dataclass
class Chunk:
    """A single chunk of text with metadata for retrieval."""
    chunk_id: str
    text: str
    metadata: dict = field(default_factory=dict)


# Use cl100k_base tokenizer (GPT-4 / Llama compatible token counting)
_encoder = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Count tokens in a text string."""
    return len(_encoder.encode(text))


def chunk_document(
    text: str,
    source: str = "",
    title: str = "",
    doc_type: str = "",
    page_num: int | None = None,
    extra_metadata: dict | None = None,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Chunk]:
    """
    Split text into overlapping chunks respecting semantic boundaries.

    Strategy:
    1. Split by paragraphs (double newlines)
    2. If a paragraph is too long, split by sentences
    3. If a sentence is too long, split by words
    4. Merge small fragments up to chunk_size
    5. Add overlap between consecutive chunks
    """
    if not text.strip():
        return []

    # Step 1: Split into paragraphs
    paragraphs = re.split(r'\n\s*\n', text)
    paragraphs = [p.strip() for p in paragraphs if p.strip()]

    # Step 2: Break large paragraphs into sentences
    fragments = []
    for para in paragraphs:
        if count_tokens(para) <= chunk_size:
            fragments.append(para)
        else:
            sentences = _split_into_sentences(para)
            for sent in sentences:
                if count_tokens(sent) <= chunk_size:
                    fragments.append(sent)
                else:
                    # Step 3: Break very long sentences by words
                    word_chunks = _split_by_words(sent, chunk_size)
                    fragments.extend(word_chunks)

    # Step 4: Merge small fragments into chunks
    chunks_text = _merge_fragments(fragments, chunk_size)

    # Step 5: Add overlap
    if chunk_overlap > 0 and len(chunks_text) > 1:
        chunks_text = _add_overlap(chunks_text, chunk_overlap)

    # Filter out tiny chunks
    chunks_text = [c for c in chunks_text if count_tokens(c) >= MIN_CHUNK_SIZE]

    # Step 6: Build Chunk objects with metadata
    # Prepend title for context
    context_prefix = f"Document: {title}\n" if title else ""

    base_metadata = {
        "source": source,
        "title": title,
        "doc_type": doc_type,
    }
    if page_num is not None:
        base_metadata["page_num"] = page_num
    if extra_metadata:
        base_metadata.update(extra_metadata)

    chunks = []
    for i, chunk_text in enumerate(chunks_text):
        chunk_id = str(uuid.uuid4())
        meta = {**base_metadata, "chunk_index": i, "total_chunks": len(chunks_text)}
        chunks.append(Chunk(
            chunk_id=chunk_id,
            text=context_prefix + chunk_text,
            metadata=meta,
        ))

    return chunks


def chunk_document_by_pages(
    pages: list[dict],
    source: str = "",
    title: str = "",
    doc_type: str = "",
    extra_metadata: dict | None = None,
) -> list[Chunk]:
    """
    Chunk a document page by page, preserving page number metadata.
    Best for PDFs where page boundaries matter.
    """
    all_chunks = []
    for page_info in pages:
        page_num = page_info.get("page_num", 0)
        page_text = page_info.get("text", "")

        page_chunks = chunk_document(
            text=page_text,
            source=source,
            title=title,
            doc_type=doc_type,
            page_num=page_num,
            extra_metadata=extra_metadata,
        )
        all_chunks.extend(page_chunks)

    return all_chunks


def _split_into_sentences(text: str) -> list[str]:
    """Split text into sentences using regex."""
    # Split on sentence-ending punctuation followed by space or newline
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if s.strip()]


def _split_by_words(text: str, max_tokens: int) -> list[str]:
    """Split long text into word-boundary chunks."""
    words = text.split()
    chunks = []
    current = []
    current_tokens = 0

    for word in words:
        word_tokens = count_tokens(word + " ")
        if current_tokens + word_tokens > max_tokens and current:
            chunks.append(" ".join(current))
            current = [word]
            current_tokens = word_tokens
        else:
            current.append(word)
            current_tokens += word_tokens

    if current:
        chunks.append(" ".join(current))

    return chunks


def _merge_fragments(fragments: list[str], max_tokens: int) -> list[str]:
    """Merge small fragments into larger chunks up to max_tokens."""
    merged = []
    current_parts = []
    current_tokens = 0

    for frag in fragments:
        frag_tokens = count_tokens(frag)

        if current_tokens + frag_tokens <= max_tokens:
            current_parts.append(frag)
            current_tokens += frag_tokens
        else:
            if current_parts:
                merged.append("\n\n".join(current_parts))
            current_parts = [frag]
            current_tokens = frag_tokens

    if current_parts:
        merged.append("\n\n".join(current_parts))

    return merged


def _add_overlap(chunks: list[str], overlap_tokens: int) -> list[str]:
    """Add overlap from the end of each chunk to the start of the next."""
    result = [chunks[0]]
    for i in range(1, len(chunks)):
        prev_text = chunks[i - 1]
        prev_words = prev_text.split()

        # Find overlap text from end of previous chunk
        overlap_words = []
        token_count = 0
        for word in reversed(prev_words):
            word_tok = count_tokens(word + " ")
            if token_count + word_tok > overlap_tokens:
                break
            overlap_words.insert(0, word)
            token_count += word_tok

        if overlap_words:
            overlap_text = " ".join(overlap_words)
            result.append(f"...{overlap_text}\n\n{chunks[i]}")
        else:
            result.append(chunks[i])

    return result
