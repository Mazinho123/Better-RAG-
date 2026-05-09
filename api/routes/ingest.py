"""
Ingest routes — upload and index documents.
"""
import os
import shutil
import logging
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException

from config import DATA_DIR
from api.models import IngestResponse
from layer1_data.parsers import detect_and_parse, parse_url
from layer1_data.chunker import chunk_document_by_pages, chunk_document
from layer1_data.indexer import index_chunks

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/ingest", response_model=IngestResponse)
async def ingest_file(file: UploadFile = File(...)):
    """
    Upload a file, parse it, chunk it, embed it, and index it.
    Supports: PDF (primary), TXT, DOCX, HTML
    """
    # Validate file
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    suffix = Path(file.filename).suffix.lower()
    supported = {".pdf", ".txt", ".md", ".docx", ".html", ".htm"}
    if suffix not in supported:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {suffix}. Supported: {', '.join(supported)}"
        )

    try:
        # Save file to data directory
        file_path = DATA_DIR / file.filename
        file_bytes = await file.read()

        with open(file_path, "wb") as f:
            f.write(file_bytes)

        logger.info(f"Saved file: {file_path} ({len(file_bytes)} bytes)")

        # Parse
        parsed = detect_and_parse(str(file_path), file_bytes=file_bytes)
        logger.info(f"Parsed: {parsed.doc_type}, title='{parsed.title[:50]}', pages={len(parsed.pages)}")

        # Chunk
        if parsed.pages and parsed.doc_type == "pdf":
            # PDF: chunk by page to preserve page numbers
            chunks = chunk_document_by_pages(
                pages=parsed.pages,
                source=str(file_path),
                title=parsed.title,
                doc_type=parsed.doc_type,
                extra_metadata=parsed.metadata,
            )
        else:
            chunks = chunk_document(
                text=parsed.text,
                source=str(file_path),
                title=parsed.title,
                doc_type=parsed.doc_type,
                extra_metadata=parsed.metadata,
            )

        logger.info(f"Created {len(chunks)} chunks")

        # Index
        num_indexed = index_chunks(chunks)
        logger.info(f"Indexed {num_indexed} chunks")

        return IngestResponse(
            message=f"Successfully indexed '{file.filename}'",
            filename=file.filename,
            chunks_indexed=num_indexed,
            doc_type=parsed.doc_type,
        )

    except Exception as e:
        logger.error(f"Ingest failed for {file.filename}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Ingest failed: {str(e)}")


@router.post("/ingest/url", response_model=IngestResponse)
async def ingest_url(request: dict):
    """Ingest a webpage from a URL."""
    url = request.get("url", "")
    if not url:
        raise HTTPException(status_code=400, detail="URL is required")

    try:
        parsed = await parse_url(url)
        chunks = chunk_document(
            text=parsed.text,
            source=url,
            title=parsed.title,
            doc_type="url",
        )

        num_indexed = index_chunks(chunks)

        return IngestResponse(
            message=f"Successfully indexed URL: {url}",
            filename=url,
            chunks_indexed=num_indexed,
            doc_type="url",
        )

    except Exception as e:
        logger.error(f"URL ingest failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"URL ingest failed: {str(e)}")
