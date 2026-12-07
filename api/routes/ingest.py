"""
Ingest routes — upload and index documents.
"""
import logging
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from api.models import IngestResponse, IngestURLRequest
from config import DATA_DIR, MAX_UPLOAD_MB
from layer1_data.chunker import chunk_document, chunk_document_by_pages
from layer1_data.indexer import replace_document
from layer1_data.parsers import detect_and_parse, parse_url
from layer1_data.url_guard import UnsafeURLError

logger = logging.getLogger(__name__)
router = APIRouter()

SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md", ".docx", ".html", ".htm"}


def safe_filename(name: str) -> str:
    """
    Reduce a client-supplied filename to a safe basename.

    Strips any directory components (both / and \\), so names like
    ``../../etc/x`` or ``..\\..\\x`` can never escape the data directory.
    """
    base = Path(name.replace("\\", "/")).name
    base = re.sub(r"[^A-Za-z0-9._ -]", "_", base).strip(" .")
    if not base or base in {".", ".."}:
        raise ValueError("Invalid filename")
    return base[:200]


def _index_file(file_path: Path, file_bytes: bytes) -> tuple[int, str]:
    """Parse, chunk and index a saved file (blocking; run in a worker thread)."""
    parsed = detect_and_parse(str(file_path), file_bytes=file_bytes)
    logger.info(f"Parsed: {parsed.doc_type}, title='{parsed.title[:50]}', pages={len(parsed.pages)}")

    common = dict(source=str(file_path), title=parsed.title,
                  doc_type=parsed.doc_type, extra_metadata=parsed.metadata)
    if parsed.pages and parsed.doc_type == "pdf":
        chunks = chunk_document_by_pages(pages=parsed.pages, **common)
    else:
        chunks = chunk_document(text=parsed.text, **common)

    with NamedTemporaryFile(dir=file_path.parent, delete=False) as staging:
        staged = Path(staging.name)
    try:
        staged.write_bytes(file_bytes)
        return replace_document(str(file_path), chunks, staged), parsed.doc_type
    finally:
        staged.unlink(missing_ok=True)


@router.post("/ingest", response_model=IngestResponse)
async def ingest_file(file: UploadFile = File(...)):
    """
    Upload a file, parse it, chunk it, embed it, and index it.
    Supports: PDF, TXT, MD, DOCX, HTML.
    """
    try:
        filename = safe_filename(file.filename or "")
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid or missing filename") from None

    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {suffix}. Supported: {', '.join(sorted(SUPPORTED_SUFFIXES))}",
        )

    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    file_bytes = await file.read(max_bytes + 1)
    if not file_bytes:
        raise HTTPException(status_code=422, detail="File is empty")
    if len(file_bytes) > max_bytes:
        raise HTTPException(status_code=413, detail=f"File exceeds {MAX_UPLOAD_MB} MB limit") from None

    file_path = DATA_DIR / filename
    try:
        num_indexed, doc_type = await run_in_threadpool(_index_file, file_path, file_bytes)
    except Exception as e:
        logger.error(f"Ingest failed for {filename}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Ingest failed; see server logs") from e

    return IngestResponse(
        message=f"Successfully indexed '{filename}'",
        filename=filename,
        chunks_indexed=num_indexed,
        doc_type=doc_type,
    )


@router.post("/ingest/url", response_model=IngestResponse)
async def ingest_url(request: IngestURLRequest):
    """Ingest a public web page. Private, loopback and link-local addresses are refused."""
    url = request.url.strip()
    try:
        parsed = await parse_url(url)
    except UnsafeURLError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.error(f"URL fetch failed: {e}", exc_info=True)
        raise HTTPException(status_code=502, detail="Could not fetch that URL") from e

    def _index() -> int:
        chunks = chunk_document(text=parsed.text, source=url, title=parsed.title, doc_type="url")
        return replace_document(url, chunks)

    try:
        num_indexed = await run_in_threadpool(_index)
    except Exception as e:
        logger.error(f"URL ingest failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Ingest failed; see server logs") from e

    return IngestResponse(
        message=f"Successfully indexed URL: {url}",
        filename=url,
        chunks_indexed=num_indexed,
        doc_type="url",
    )
