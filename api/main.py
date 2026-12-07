"""
FastAPI application — main entry point.
"""
import logging
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.routes import documents, health, ingest, query
from config import CORS_ORIGINS

# ─── Logging ────────────────────────────────────────────
# Windows consoles default to cp1252; keep the box-drawing log format from crashing
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(name)-25s │ %(levelname)-7s │ %(message)s",
    datefmt="%H:%M:%S",
)

# ─── App ────────────────────────────────────────────────
app = FastAPI(
    title="Document QA",
    description="4-Layer Retrieval-Augmented Generation System with Agentic Control",
    version="2.0.0",
)

# ─── CORS ───────────────────────────────────────────────
# The bundled frontend is same-origin; list other origins in CORS_ORIGINS.
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)

# ─── API Routes ─────────────────────────────────────────
app.include_router(ingest.router, prefix="/api", tags=["Ingest"])
app.include_router(query.router, prefix="/api", tags=["Query"])
app.include_router(documents.router, prefix="/api", tags=["Documents"])
app.include_router(health.router, prefix="/api", tags=["Health"])

# ─── Static Frontend ───────────────────────────────────
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/")
    async def serve_frontend():
        return FileResponse(str(FRONTEND_DIR / "index.html"))
else:
    @app.get("/")
    async def root():
        return {"message": "RAG System API", "docs": "/docs"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="127.0.0.1", port=8000, reload=True)
