"""
Pydantic models for API request/response schemas.
"""
from pydantic import BaseModel, Field
from typing import Optional


# ─── Requests ───────────────────────────────────────────
class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="The question to ask")
    metadata_filter: Optional[dict] = Field(None, description="Optional metadata filter")


class IngestURLRequest(BaseModel):
    url: str = Field(..., description="URL to fetch and ingest")


# ─── Responses ──────────────────────────────────────────
class CitationResponse(BaseModel):
    marker: str
    citation_num: int
    source_file: str
    source_path: str = ""
    page: str | int = ""
    title: str = ""
    text_preview: str = ""


class ConfidenceResponse(BaseModel):
    score: float
    status: str  # "confident", "cautious", "abstained"
    reasoning: str
    signals: dict = {}


class VerificationResponse(BaseModel):
    supported_ratio: float = 0.0
    unsupported_claims: list[str] = []
    contradictions: list[str] = []


class GapInfo(BaseModel):
    type: str = ""
    description: str = ""


class EvidenceStepInfo(BaseModel):
    step: int = 0
    query: str = ""
    chunk_count: int = 0


class MetadataResponse(BaseModel):
    route: str = ""
    route_reasoning: str = ""
    intent: str = ""
    reasoning_pattern: str = ""
    retries: int = 0
    chunks_used: int = 0
    judge_verdict: str = ""
    judge_confidence: float = 0.0
    is_partial: bool = False
    queries_tried: list[str] = []
    reasoning_gaps: list[GapInfo] = []
    evidence_chain_steps: list[EvidenceStepInfo] = []


class QueryResponse(BaseModel):
    answer: str
    citations: list[CitationResponse] = []
    confidence: ConfidenceResponse
    verification: VerificationResponse = VerificationResponse()
    metadata: MetadataResponse = MetadataResponse()


class DocumentInfo(BaseModel):
    source: str
    title: str = ""
    doc_type: str = ""
    chunk_count: int = 0


class IngestResponse(BaseModel):
    message: str
    filename: str
    chunks_indexed: int
    doc_type: str


class IndexStatsResponse(BaseModel):
    total_chunks: int
    total_documents: int
    documents: list[DocumentInfo]


class HealthResponse(BaseModel):
    status: str
    index_stats: IndexStatsResponse
