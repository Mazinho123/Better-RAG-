"""
Central configuration for the RAG system.

Every tuneable parameter lives here and can be overridden with an environment
variable of the same name (e.g. ``EMBEDDING_MODEL=BAAI/bge-small-en-v1.5``).
"""
import os
import re
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _env_str(name: str, default: str) -> str:
    return os.getenv(name, default)


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


def _env_list(name: str, default: str) -> list[str]:
    return [v.strip() for v in os.getenv(name, default).split(",") if v.strip()]


# ─── Paths ───────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_DIR = Path(_env_str("RAG_DATA_DIR", str(BASE_DIR / "data")))
# RAG_STORAGE_DIR lets the benchmark use an isolated index
STORAGE_DIR = Path(_env_str("RAG_STORAGE_DIR", str(BASE_DIR / "storage")))
CHROMA_DIR = STORAGE_DIR / "chroma"
BM25_PATH = STORAGE_DIR / "bm25_index.json"
LLM_CACHE_PATH = Path(_env_str("LLM_CACHE_PATH", str(STORAGE_DIR / "llm_cache.sqlite")))

DATA_DIR.mkdir(parents=True, exist_ok=True)
STORAGE_DIR.mkdir(parents=True, exist_ok=True)

# ─── LLM (Groq primary, Ollama fallback) ────────────────
GROQ_API_KEY = _env_str("GROQ_API_KEY", "")
GROQ_MODEL = _env_str("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_TEMPERATURE = _env_float("GROQ_TEMPERATURE", 0.1)
GROQ_MAX_TOKENS = _env_int("GROQ_MAX_TOKENS", 2048)
# Reasoning models (gpt-oss, qwen3) bill hidden "thinking" tokens; keep effort low
# for pipeline stages that only classify, plan or extract. Empty = provider default.
LLM_REASONING_EFFORT = _env_str("LLM_REASONING_EFFORT", "low")
LLM_MAX_RETRIES = _env_int("LLM_MAX_RETRIES", 6)       # rate-limit / transient retries
LLM_CACHE_ENABLED = _env_str("LLM_CACHE_ENABLED", "0") == "1"
LLM_FALLBACK_TO_OLLAMA = _env_str("LLM_FALLBACK_TO_OLLAMA", "1") == "1"

OLLAMA_BASE_URL = _env_str("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = _env_str("OLLAMA_MODEL", "llama3.2")

# ─── Embedding ──────────────────────────────────────────
EMBEDDING_MODEL = _env_str("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
# Instruction prefix some retrieval models expect on queries (bge v1.5, e5, ...)
_DEFAULT_QUERY_PREFIX = (
    "Represent this sentence for searching relevant passages: "
    if "bge" in EMBEDDING_MODEL.lower() else ""
)
EMBEDDING_QUERY_PREFIX = os.getenv("EMBEDDING_QUERY_PREFIX", _DEFAULT_QUERY_PREFIX)

# ─── Chunking ───────────────────────────────────────────
CHUNK_SIZE = _env_int("CHUNK_SIZE", 512)          # tokens
CHUNK_OVERLAP = _env_int("CHUNK_OVERLAP", 64)     # tokens
MIN_CHUNK_SIZE = _env_int("MIN_CHUNK_SIZE", 50)   # tokens – tiny fragments are merged

# ─── Retrieval ──────────────────────────────────────────
VECTOR_TOP_K = _env_int("VECTOR_TOP_K", 30)
BM25_TOP_K = _env_int("BM25_TOP_K", 30)
RRF_K = _env_int("RRF_K", 60)
VECTOR_WEIGHT = _env_float("VECTOR_WEIGHT", 0.6)
BM25_WEIGHT = _env_float("BM25_WEIGHT", 0.4)
RERANK_TOP_N = _env_int("RERANK_TOP_N", 10)
RERANKER_MODEL = _env_str("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
# Metadata keys a client or the planner may filter on
ALLOWED_FILTER_KEYS = {"source", "title", "doc_type"}

# ─── Context Packing ───────────────────────────────────
CONTEXT_TOKEN_BUDGET = _env_int("CONTEXT_TOKEN_BUDGET", 3000)

# ─── Agentic Control ───────────────────────────────────
MAX_RETRIES = _env_int("MAX_RETRIES", 2)
JUDGE_SUFFICIENCY_THRESHOLD = _env_float("JUDGE_SUFFICIENCY_THRESHOLD", 0.6)

# ─── Grounding (NLI claim verification) ────────────────
NLI_MODEL = _env_str("NLI_MODEL", "cross-encoder/nli-deberta-v3-small")
# Entailment probability above which a claim counts as supported
NLI_SUPPORT_THRESHOLD = _env_float("NLI_SUPPORT_THRESHOLD", 0.5)

# ─── Answer Layer ───────────────────────────────────────
# Path to the fitted confidence calibrator (produced by `python -m benchmark.calibrate`)
CALIBRATOR_PATH = Path(_env_str("CALIBRATOR_PATH", str(BASE_DIR / "layer4_answer" / "calibrator.json")))
CONFIDENCE_HIGH = _env_float("CONFIDENCE_HIGH", 0.7)  # above → confident answer
CONFIDENCE_LOW = _env_float("CONFIDENCE_LOW", 0.4)    # below → abstain
# Adaptive compute: escalate the fast path to the agentic loop below this confidence
ESCALATION_THRESHOLD = _env_float("ESCALATION_THRESHOLD", 0.7)
# "adaptive" (fast path, escalate when unsure), "fast" or "agentic"
PIPELINE_MODE = _env_str("PIPELINE_MODE", "adaptive")
# Extra LLM pass that rewrites the agentic draft for presentation. Off by default:
# it costs one more call per query and only changes wording, not evidence.
POLISH_ANSWER = _env_str("POLISH_ANSWER", "0") == "1"

# ─── ChromaDB ───────────────────────────────────────────
_model_slug = re.sub(r"[^a-z0-9]+", "-", EMBEDDING_MODEL.lower()).strip("-")[-40:]
# One collection per embedding model, so switching models never mixes vector spaces
CHROMA_COLLECTION_NAME = _env_str("CHROMA_COLLECTION_NAME", f"rag-{_model_slug}")[:63]

# ─── API ────────────────────────────────────────────────
CORS_ORIGINS = _env_list("CORS_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000")
MAX_UPLOAD_MB = _env_int("MAX_UPLOAD_MB", 25)
ALLOW_PRIVATE_URLS = _env_str("ALLOW_PRIVATE_URLS", "0") == "1"
