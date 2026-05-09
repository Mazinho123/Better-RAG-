"""
Document parsers — extract text from PDF, DOCX, HTML, TXT, and URLs.
PDF is the primary supported format.
"""
import io
import re
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

import httpx
from bs4 import BeautifulSoup


@dataclass
class ParsedDocument:
    """Represents a parsed document with its text and metadata."""
    source: str                     # file path or URL
    doc_type: str                   # pdf, docx, html, txt, url
    title: str = ""
    text: str = ""
    pages: list[dict] = field(default_factory=list)   # [{page_num, text}]
    metadata: dict = field(default_factory=dict)


def parse_pdf(file_path: str | Path, file_bytes: bytes | None = None) -> ParsedDocument:
    """
    Parse a PDF file. Primary supported format.
    Extracts text page-by-page with page numbers.
    """
    from pypdf import PdfReader

    if file_bytes:
        reader = PdfReader(io.BytesIO(file_bytes))
    else:
        reader = PdfReader(str(file_path))

    pages = []
    full_text_parts = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        text = _clean_text(text)
        if text.strip():
            pages.append({"page_num": i + 1, "text": text})
            full_text_parts.append(text)

    # Try to extract title from metadata or first line
    title = ""
    if reader.metadata and reader.metadata.title:
        title = reader.metadata.title
    elif pages:
        first_line = pages[0]["text"].split("\n")[0].strip()
        if len(first_line) < 200:
            title = first_line

    metadata = {}
    if reader.metadata:
        metadata = {
            "author": reader.metadata.author or "",
            "subject": reader.metadata.subject or "",
            "creator": reader.metadata.creator or "",
            "num_pages": len(reader.pages),
        }

    return ParsedDocument(
        source=str(file_path),
        doc_type="pdf",
        title=title,
        text="\n\n".join(full_text_parts),
        pages=pages,
        metadata=metadata,
    )


def parse_txt(file_path: str | Path, file_bytes: bytes | None = None) -> ParsedDocument:
    """Parse a plain text file."""
    if file_bytes:
        text = file_bytes.decode("utf-8", errors="replace")
    else:
        text = Path(file_path).read_text(encoding="utf-8", errors="replace")

    text = _clean_text(text)
    title = text.split("\n")[0].strip()[:200] if text.strip() else ""

    return ParsedDocument(
        source=str(file_path),
        doc_type="txt",
        title=title,
        text=text,
        pages=[{"page_num": 1, "text": text}],
    )


def parse_docx(file_path: str | Path, file_bytes: bytes | None = None) -> ParsedDocument:
    """Parse a DOCX file."""
    from docx import Document

    if file_bytes:
        doc = Document(io.BytesIO(file_bytes))
    else:
        doc = Document(str(file_path))

    paragraphs = []
    full_text_parts = []

    for i, para in enumerate(doc.paragraphs):
        text = para.text.strip()
        if text:
            paragraphs.append({"page_num": i + 1, "text": text})
            full_text_parts.append(text)

    title = ""
    if doc.core_properties.title:
        title = doc.core_properties.title
    elif paragraphs:
        title = paragraphs[0]["text"][:200]

    return ParsedDocument(
        source=str(file_path),
        doc_type="docx",
        title=title,
        text="\n\n".join(full_text_parts),
        pages=paragraphs,
        metadata={"author": doc.core_properties.author or ""},
    )


def parse_html(file_path: str | Path = "", file_bytes: bytes | None = None, html_content: str = "") -> ParsedDocument:
    """Parse an HTML file or raw HTML string."""
    if file_bytes:
        html_content = file_bytes.decode("utf-8", errors="replace")
    elif file_path and not html_content:
        html_content = Path(file_path).read_text(encoding="utf-8", errors="replace")

    soup = BeautifulSoup(html_content, "html.parser")

    # Remove script and style elements
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    title = ""
    if soup.title:
        title = soup.title.string or ""

    text = soup.get_text(separator="\n")
    text = _clean_text(text)

    return ParsedDocument(
        source=str(file_path) if file_path else "html_input",
        doc_type="html",
        title=title.strip(),
        text=text,
        pages=[{"page_num": 1, "text": text}],
    )


async def parse_url(url: str) -> ParsedDocument:
    """Fetch and parse a web page."""
    async with httpx.AsyncClient(follow_redirects=True, timeout=30) as client:
        response = await client.get(url, headers={
            "User-Agent": "Mozilla/5.0 (compatible; RAGBot/1.0)"
        })
        response.raise_for_status()

    doc = parse_html(html_content=response.text)
    doc.source = url
    doc.doc_type = "url"
    return doc


def detect_and_parse(file_path: str | Path, file_bytes: bytes | None = None) -> ParsedDocument:
    """Auto-detect file type and parse accordingly."""
    path = Path(file_path)
    suffix = path.suffix.lower()

    parsers = {
        ".pdf": parse_pdf,
        ".txt": parse_txt,
        ".md": parse_txt,
        ".docx": parse_docx,
        ".html": parse_html,
        ".htm": parse_html,
    }

    parser_fn = parsers.get(suffix)
    if parser_fn is None:
        raise ValueError(f"Unsupported file type: {suffix}. Supported: {list(parsers.keys())}")

    return parser_fn(file_path, file_bytes=file_bytes)


def _clean_text(text: str) -> str:
    """Clean extracted text: normalize whitespace, remove control chars."""
    # Remove control characters except newlines and tabs
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
    # Normalize multiple newlines
    text = re.sub(r'\n{3,}', '\n\n', text)
    # Normalize spaces (but keep newlines)
    text = re.sub(r'[^\S\n]+', ' ', text)
    return text.strip()
