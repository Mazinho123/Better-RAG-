"""
Document management routes.
"""
import logging
from fastapi import APIRouter, HTTPException

from api.models import DocumentInfo, IndexStatsResponse
from layer1_data.indexer import get_all_documents, get_index_stats, remove_document

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/documents", response_model=list[DocumentInfo])
async def list_documents():
    """List all indexed documents."""
    try:
        docs = get_all_documents()
        return [DocumentInfo(**d) for d in docs]
    except Exception as e:
        logger.error(f"Failed to list documents: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/documents/{source:path}")
async def delete_document(source: str):
    """Remove a document and all its chunks from the index."""
    try:
        removed = remove_document(source)
        if removed == 0:
            raise HTTPException(status_code=404, detail="Document not found")
        return {"message": f"Removed {removed} chunks", "source": source}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete document: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/stats", response_model=IndexStatsResponse)
async def index_stats():
    """Get index statistics."""
    try:
        stats = get_index_stats()
        return IndexStatsResponse(
            total_chunks=stats["total_chunks"],
            total_documents=stats["total_documents"],
            documents=[DocumentInfo(**d) for d in stats["documents"]],
        )
    except Exception as e:
        logger.error(f"Failed to get stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))
