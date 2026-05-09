"""
Central configuration for the RAG system.
All tuneable parameters in one place.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ─── Paths ───────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
STORAGE_DIR = BASE_DIR / "storage"
CHROMA_DIR = STORAGE_DIR / "chroma"
BM25_PATH = STORAGE_DIR / "bm25_index.pkl"

DATA_DIR.mkdir(exist_ok=True)
STORAGE_DIR.mkdir(exist_ok=True)

# ─── Groq LLM ───────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = "llama-3.3-70b-versatile"
GROQ_TEMPERATURE = 0.1
GROQ_MAX_TOKENS = 4096

# ─── Ollama Fallback ────────────────────────────────────
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

# ─── Embedding ──────────────────────────────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

# ─── Chunking ───────────────────────────────────────────
CHUNK_SIZE = 512          # tokens
CHUNK_OVERLAP = 64        # tokens
MIN_CHUNK_SIZE = 50       # tokens – discard tiny fragments

# ─── Retrieval ──────────────────────────────────────────
VECTOR_TOP_K = 30         # candidates from vector search
BM25_TOP_K = 30           # candidates from BM25
RRF_K = 60                # RRF constant
VECTOR_WEIGHT = 0.6       # hybrid fusion weight for vector
BM25_WEIGHT = 0.4         # hybrid fusion weight for BM25
RERANK_TOP_N = 20         # candidates sent to reranker
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# ─── Context Packing ───────────────────────────────────
CONTEXT_TOKEN_BUDGET = 4000  # max tokens in the context window

# ─── Agentic Control ───────────────────────────────────
MAX_RETRIES = 3           # retry budget for agentic loop
JUDGE_SUFFICIENCY_THRESHOLD = 0.6  # 0-1, above = sufficient

# ─── Answer Layer ───────────────────────────────────────
CONFIDENCE_HIGH = 0.7     # above → confident answer
CONFIDENCE_LOW = 0.4      # below → abstain/escalate

# ─── ChromaDB ───────────────────────────────────────────
CHROMA_COLLECTION_NAME = "rag_documents"
