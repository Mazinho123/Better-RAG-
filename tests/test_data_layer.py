from layer1_data.chunker import chunk_document, count_tokens
from layer2_retrieval.filters import matches, to_chroma_where, validate_filter
from layer2_retrieval.hybrid_fusion import reciprocal_rank_fusion


def test_short_document_is_not_dropped():
    chunks = chunk_document("A tiny note about Paris.", source="a.txt", title="Note")
    assert len(chunks) == 1
    assert "Paris" in chunks[0].text


def test_chunk_ids_are_deterministic():
    text = "Paragraph one is here.\n\nParagraph two is here."
    a = chunk_document(text, source="doc.txt", title="T")
    b = chunk_document(text, source="doc.txt", title="T")
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
    c = chunk_document(text, source="other.txt", title="T")
    assert a[0].chunk_id != c[0].chunk_id


def test_long_document_respects_chunk_size_and_merges_tiny_tail():
    para = " ".join(["word"] * 300)
    text = "\n\n".join([para, para, "Tiny tail."])
    chunks = chunk_document(text, source="d", title="", chunk_size=400, chunk_overlap=0)
    assert len(chunks) == 2
    assert all(count_tokens(c.text) <= 420 for c in chunks)
    assert chunks[-1].text.endswith("Tiny tail.")


def test_rrf_merges_and_rewards_agreement():
    vec = [{"id": "a", "text": "A", "metadata": {}}, {"id": "b", "text": "B", "metadata": {}}]
    bm = [{"id": "b", "text": "B", "metadata": {}}, {"id": "c", "text": "C", "metadata": {}}]
    fused = reciprocal_rank_fusion(vec, bm, k=60, vector_weight=0.5, bm25_weight=0.5)
    assert [r["id"] for r in fused][0] == "b"  # found by both retrievers
    assert {r["id"] for r in fused} == {"a", "b", "c"}
    b = next(r for r in fused if r["id"] == "b")
    assert b["vector_rank"] == 2 and b["bm25_rank"] == 1


def test_filter_validation_whitelists_keys_and_scalars():
    assert validate_filter({"doc_type": "pdf", "evil": "x", "title": {"$ne": 1}}) == {"doc_type": "pdf"}
    assert validate_filter({"evil": 1}) is None
    assert validate_filter("not a dict") is None
    assert to_chroma_where({"doc_type": "pdf"}) == {"doc_type": "pdf"}
    assert to_chroma_where({"doc_type": "pdf", "title": "T"}) == {
        "$and": [{"doc_type": "pdf"}, {"title": "T"}]
    }
    assert matches({"doc_type": "pdf", "title": "T"}, {"doc_type": "pdf"})
    assert not matches({"doc_type": "txt"}, {"doc_type": "pdf"})
