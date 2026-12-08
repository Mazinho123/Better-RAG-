"""Control-loop behaviour with every LLM / retrieval stage mocked."""
import pytest

from layer3_agentic import control_loop as cl
from layer3_agentic import evidence_chain
from layer3_agentic.retriever_agent import _topological_sort


def _chunk(cid, score=1.0):
    return {"id": cid, "text": f"text {cid}", "metadata": {"title": cid}, "rerank_score": score}


@pytest.fixture
def pipeline(monkeypatch):
    """Mock stages; tests set `verdicts` and inspect the evidence each round saw."""
    calls = {"verdicts": [], "evidence": [], "retrieved": iter([])}

    monkeypatch.setattr(cl, "analyse_query", lambda q: {
        "route": "complex", "intent": "factual", "reasoning_pattern": "synthesis",
        "search_queries": [q],
    })
    monkeypatch.setattr(cl, "create_retrieval_plan", lambda **kw: {
        "steps": [{"step": 1, "search_query": q, "mechanism": "balanced", "depends_on": None}
                  for q in kw["search_queries"]],
        "synthesis_instruction": "",
    })

    def retrieve(steps, metadata_filter=None):
        chunks = next(calls["retrieved"])
        return [{"step": 1, "query": steps[0]["search_query"], "mechanism": "balanced",
                 "chunks": chunks, "context": ""}]

    monkeypatch.setattr(cl, "retrieve_stepwise", retrieve)

    def reason(**kw):
        calls["evidence"].append(kw["evidence_chain"])
        return {"draft_answer": "draft", "reasoning_trace": [], "key_claims": [], "confidence_notes": ""}

    monkeypatch.setattr(cl, "run_reasoning_pass", reason)

    def judge(**kw):
        return calls["verdicts"].pop(0)

    monkeypatch.setattr(cl, "detect_gaps", judge)
    return calls


def _verdict(v, query=None):
    gaps = [{"type": "missing_link", "suggested_query": query}] if query else []
    return {"verdict": v, "confidence": 0.5, "reasoning_gaps": gaps, "overall_reasoning": ""}


def test_retry_keeps_earlier_evidence(pipeline):
    pipeline["retrieved"] = iter([[_chunk("A", 2.0)], [_chunk("B", 1.0)]])
    pipeline["verdicts"] = [_verdict("has_gaps", "find B"), _verdict("sufficient")]

    state = cl.run_control_loop("q")

    assert state.retries == 1
    assert state.gap_verdict == "sufficient" and not state.is_partial
    # The retry's evidence contains BOTH the original chunk and the gap-filling one
    assert "text A" in pipeline["evidence"][1] and "text B" in pipeline["evidence"][1]
    assert {c["id"] for c in state.included_chunks} == {"A", "B"}


def test_retry_stops_when_no_new_queries(pipeline):
    pipeline["retrieved"] = iter([[_chunk("A")]])
    pipeline["verdicts"] = [_verdict("has_gaps", "q")]  # suggests the query already tried

    state = cl.run_control_loop("q")
    assert state.retries == 0
    assert state.is_partial


def test_judge_error_is_not_retried_and_marks_partial(pipeline):
    pipeline["retrieved"] = iter([[_chunk("A")]])
    pipeline["verdicts"] = [_verdict("error")]

    state = cl.run_control_loop("q")
    assert state.retries == 0 and state.is_partial


def test_judge_fails_closed(monkeypatch):
    from layer3_agentic import judge

    def boom(**kw):
        raise RuntimeError("quota exhausted")

    monkeypatch.setattr(judge, "llm_json_call", boom)
    result = judge.detect_gaps("q", "evidence", "draft", [], [])
    assert result["verdict"] == "error"
    assert result["confidence"] == 0.0


def test_grouped_chain_dedupes_and_shares_budget():
    big = "word " * 400
    steps = [
        {"step": 1, "query": "a", "chunks": [{"id": f"a{i}", "text": big, "metadata": {}} for i in range(5)]},
        {"step": 2, "query": "b", "chunks": [{"id": "a0", "text": big, "metadata": {}},
                                              {"id": "b0", "text": big, "metadata": {}}]},
    ]
    out = evidence_chain.build_evidence_chain(steps, "comparison", token_budget=1800)
    ids = [c["id"] for c in out["all_chunks"]]
    assert "b0" in ids                   # step 2 is not crowded out by step 1
    assert ids.count("a0") == 1          # duplicate across steps cited once
    assert [c["citation_num"] for c in out["all_chunks"]] == list(range(1, len(ids) + 1))


def test_topological_sort_orders_and_breaks_cycles():
    steps = [{"step": 2, "depends_on": 1}, {"step": 1, "depends_on": None}]
    assert [s["step"] for s in _topological_sort(steps)] == [1, 2]

    cyc = [{"step": 1, "depends_on": 2}, {"step": 2, "depends_on": 1}]
    ordered = _topological_sort(cyc)  # must terminate
    assert sorted(s["step"] for s in ordered) == [1, 2]
