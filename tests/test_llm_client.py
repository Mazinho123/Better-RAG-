import pytest

import config
from layer3_agentic import llm_client


def test_parse_json_object_tolerates_prose():
    assert llm_client.parse_json_object('Sure! {"a": 1} hope that helps') == {"a": 1}
    with pytest.raises(ValueError):
        llm_client.parse_json_object("[1, 2]")
    with pytest.raises(ValueError):
        llm_client.parse_json_object("no json here")


def test_usage_tracking_and_cache(monkeypatch, tmp_path):
    calls = []

    def fake_chat(kwargs):
        calls.append(kwargs)
        return "hello", 10, 2

    monkeypatch.setattr(llm_client, "_groq_chat", fake_chat)
    monkeypatch.setattr(config, "LLM_CACHE_ENABLED", True)
    monkeypatch.setattr(config, "LLM_CACHE_PATH", tmp_path / "cache.sqlite")

    with llm_client.track_usage() as usage:
        assert llm_client.llm_call("sys", "user", stage="router") == "hello"
        assert llm_client.llm_call("sys", "user", stage="router") == "hello"  # cached

    assert len(calls) == 1
    assert usage.calls == 2 and usage.cached_calls == 1
    assert usage.total_tokens == 24
    assert usage.by_stage["router"]["calls"] == 2


def test_no_fallback_when_disabled(monkeypatch):
    def failing(kwargs):
        raise RuntimeError("groq down")

    monkeypatch.setattr(llm_client, "_groq_chat", failing)
    monkeypatch.setattr(config, "LLM_FALLBACK_TO_OLLAMA", False)
    with pytest.raises(RuntimeError, match="groq down"):
        llm_client.llm_call("s", "u")
