import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.routes import ingest as ingest_route
from api.routes import query as query_route

client = TestClient(app)


def test_ingest_rejects_unsupported_type():
    r = client.post("/api/ingest", files={"file": ("x.exe", b"MZ", "application/octet-stream")})
    assert r.status_code == 400


def test_ingest_sanitises_path_traversal(monkeypatch):
    seen = {}

    def fake_index(path, data):
        seen["path"] = path
        return 1, "txt"

    monkeypatch.setattr(ingest_route, "_index_file", fake_index)
    r = client.post("/api/ingest", files={"file": ("../../evil.txt", b"hello", "text/plain")})
    assert r.status_code == 200
    assert seen["path"].parent == ingest_route.DATA_DIR
    assert seen["path"].name == "evil.txt"


def test_ingest_enforces_size_limit(monkeypatch):
    monkeypatch.setattr(ingest_route, "MAX_UPLOAD_MB", 0)
    r = client.post("/api/ingest", files={"file": ("a.txt", b"x" * 10, "text/plain")})
    assert r.status_code == 413


@pytest.mark.parametrize("failure", ["embedding", "lexical_index"])
def test_failed_replacement_preserves_searchable_original(monkeypatch, failure):
    import json

    import numpy as np

    import config
    from layer1_data import indexer

    name = f"replacement-{failure}.txt"
    path = ingest_route.DATA_DIR / name

    def embed(texts):
        return np.ones((len(texts), 384), dtype=np.float32)

    def upload(body):
        return client.post("/api/ingest", files={"file": (name, body, "text/plain")})

    monkeypatch.setattr(indexer, "embed_texts", embed)
    original = b"Members borrow telescopes for seven days."
    revised = b"Members borrow microscopes for two days."
    assert upload(original).status_code == 200
    collection = indexer.get_collection()
    original_chunks = collection.get(where={"source": str(path)})["documents"]
    assert len(original_chunks) == 1 and original.decode() in original_chunks[0]
    with monkeypatch.context() as patch:
        def fail_once(*args):
            patch.undo()
            raise RuntimeError("simulated indexing failure")

        patch.setattr(indexer, "embed_texts" if failure == "embedding" else "rebuild_bm25_index", fail_once)
        assert upload(revised).status_code == 500

    assert path.read_bytes() == original
    assert collection.get(where={"source": str(path)})["documents"] == original_chunks
    bm25 = json.loads(config.BM25_PATH.read_text(encoding="utf-8"))
    texts = [t for t, m in zip(bm25["corpus"], bm25["metadatas"]) if m["source"] == str(path)]
    assert texts == original_chunks
    assert upload(revised).status_code == 200
    assert path.read_bytes() == revised
    updated = collection.get(where={"source": str(path)})["documents"]
    assert len(updated) == 1 and revised.decode() in updated[0]


def test_url_ingest_refuses_private_address():
    r = client.post("/api/ingest/url", json={"url": "http://127.0.0.1:8000/api/documents"})
    assert r.status_code == 400


@pytest.mark.parametrize("body", [{"query": ""}, {"query": "q", "mode": "turbo"}])
def test_query_validation(body):
    assert client.post("/api/query", json=body).status_code == 422


def test_query_passes_filter_and_mode(monkeypatch):
    seen = {}

    def fake_build(query, metadata_filter=None, mode=None):
        seen.update(query=query, filter=metadata_filter, mode=mode)
        return {
            "answer": "a", "citations": [],
            "confidence": {"score": 0.9, "status": "confident", "reasoning": ""},
            "metadata": {"pipeline": "fast", "usage": {"calls": 1}},
        }

    monkeypatch.setattr(query_route, "build_response", fake_build)
    r = client.post("/api/query", json={"query": "q", "metadata_filter": {"doc_type": "pdf"}, "mode": "fast"})
    assert r.status_code == 200
    assert seen == {"query": "q", "filter": {"doc_type": "pdf"}, "mode": "fast"}
    assert r.json()["metadata"]["usage"] == {"calls": 1}  # extra metadata passes through
