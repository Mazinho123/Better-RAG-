"""
Query route — ask a question and get a grounded answer.
"""
import logging

from fastapi import APIRouter, HTTPException

from api.models import QueryRequest, QueryResponse
from layer4_answer.response_builder import build_response

logger = logging.getLogger(__name__)
router = APIRouter()


# A plain `def` endpoint: FastAPI runs it in a worker thread, so the blocking
# pipeline (model inference + LLM calls) never stalls the event loop.
@router.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    """
    Ask a question. The system will:
    1. Retrieve (hybrid vector + BM25, cross-encoder rerank) and answer in one call
    2. Escalate to the agentic loop (plan → step-wise retrieval → gap detection)
       when adaptive mode judges the first pass uncertain
    3. Score claim support against the retrieved passages with a local NLI model
    4. Return the confidence method and decision, withholding low-scoring answers
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    try:
        response = build_response(request.query, request.metadata_filter, request.mode)
        return QueryResponse(**response)
    except Exception as e:
        logger.error(f"Query failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Query processing failed; see server logs") from e
