"""
Health check route.
"""
from fastapi import APIRouter
from api.models import HealthResponse, IndexStatsResponse, DocumentInfo
from layer1_data.indexer import get_index_stats

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health():
    """System health check with index stats."""
    try:
        stats = get_index_stats()
        return HealthResponse(
            status="healthy",
            index_stats=IndexStatsResponse(
                total_chunks=stats["total_chunks"],
                total_documents=stats["total_documents"],
                documents=[DocumentInfo(**d) for d in stats["documents"]],
            ),
        )
    except Exception as e:
        return HealthResponse(
            status=f"degraded: {str(e)}",
            index_stats=IndexStatsResponse(
                total_chunks=0,
                total_documents=0,
                documents=[],
            ),
        )
