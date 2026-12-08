"""Capture the three handbook queries against a fresh, disposable app index."""
import json
import os
import tempfile
from pathlib import Path


def main():
    # Set paths before importing the API, which initializes its storage from the environment.
    run = Path(tempfile.mkdtemp(prefix="rag-handbook-"))
    os.environ.update(RAG_DATA_DIR=str(run / "data"), RAG_STORAGE_DIR=str(run / "index"),
                      LLM_CACHE_ENABLED="0", LLM_FALLBACK_TO_OLLAMA="0", PIPELINE_MODE="adaptive")
    from fastapi.testclient import TestClient

    import config
    from api.main import app
    from layer1_data.parsers import parse_pdf

    demo = Path(__file__).resolve().parents[1] / "frontend" / "demo"
    pdf = demo / "mit-grading-notes.pdf"
    pages = {p["page_num"]: p["text"] for p in parse_pdf(pdf).pages}
    questions = [
        "What scale does MIT use for its GPA?",
        "For B-level work in a first-year fall subject, what appears on the transcript and does it count toward GPA?",
        "How much does MIT charge to order an official transcript?",
    ]
    records = []
    with TestClient(app) as client:
        resp = client.post("/api/ingest", files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")})
        resp.raise_for_status()
        for question in questions:
            resp = client.post("/api/query", json={"query": question, "mode": "adaptive"})
            resp.raise_for_status()
            data = resp.json()
            evidence = []
            for citation in data["citations"]:
                page = citation.get("page")
                if page and int(page) in pages:
                    evidence.append(dict(number=citation["citation_num"], page=int(page),
                                         text=pages[int(page)].split("Source: MIT Registrar")[0].strip()))
            records.append(dict(question=question, answer=data["answer"], status=data["confidence"]["status"],
                                path=data["metadata"]["pipeline"], calls=data["metadata"]["usage"]["calls"],
                                evidence=evidence))
    payload = dict(model=config.GROQ_MODEL, examples=records)
    (demo / "responses.js").write_text("const capture = " + json.dumps(payload, ensure_ascii=True, indent=2)
                                       + ";\n", encoding="utf-8")


if __name__ == "__main__":
    main()
