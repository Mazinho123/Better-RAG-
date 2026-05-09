"""
Query route — ask a question and get a grounded answer.
"""
import logging
from fastapi import APIRouter, HTTPException

from api.models import QueryRequest, QueryResponse
from layer4_answer.response_builder import build_response

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    Ask a question. The system will:
    1. Route the query (simple/complex/multi-hop)
    2. Plan sub-tasks if needed
    3. Retrieve relevant chunks (vector + BM25 + reranking)
    4. Judge context sufficiency (retry if insufficient)
    5. Generate a grounded answer with citations
    6. Verify and score confidence
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    try:
        response = build_response(request.query)
        return QueryResponse(**response)

    except Exception as e:
        logger.error(f"Query failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Query processing failed: {str(e)}")
