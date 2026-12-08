# CPU image for the RAG API + frontend.
#   docker build -t agentic-rag .
#   docker run --env-file .env -p 8000:8000 -v rag-storage:/app/storage agentic-rag
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# CPU-only torch keeps the image ~1.5 GB smaller than the default CUDA build
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

# Bake the three local models into the image so the first query is not a download
COPY config.py .
RUN python -c "\
from sentence_transformers import SentenceTransformer, CrossEncoder; \
import config; \
SentenceTransformer(config.EMBEDDING_MODEL); \
CrossEncoder(config.RERANKER_MODEL); \
CrossEncoder(config.NLI_MODEL)"

COPY . .

RUN useradd --create-home app && mkdir -p /app/storage /app/data && chown -R app /app /models
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"

# Inside a container the server must listen on all interfaces
ENV CORS_ORIGINS=http://localhost:8000,http://127.0.0.1:8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
