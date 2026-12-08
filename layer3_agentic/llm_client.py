"""
LLM Client — unified interface for Groq with an optional Ollama fallback.

Features:
  * Rate-limit aware retries (honours ``retry-after``).
  * Optional on-disk response cache (``LLM_CACHE_ENABLED=1``) so benchmark runs
    are resumable and reproducible without re-spending API quota.
  * Per-request usage tracking (calls, tokens, latency per stage) via
    :func:`track_usage`, surfaced in API responses and benchmark reports.
"""
from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

import config

logger = logging.getLogger(__name__)

_groq_client = None
_client_lock = threading.Lock()
_cache_lock = threading.Lock()


# ─── Usage tracking ─────────────────────────────────────────


@dataclass
class LLMUsage:
    """Accumulates LLM usage for one request / one benchmark question."""
    calls: int = 0
    cached_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    by_stage: dict = field(default_factory=dict)

    def record(self, stage: str, prompt_tokens: int, completion_tokens: int,
               latency: float, cached: bool) -> None:
        self.calls += 1
        self.cached_calls += int(cached)
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.latency_s += latency
        s = self.by_stage.setdefault(stage, {"calls": 0, "tokens": 0})
        s["calls"] += 1
        s["tokens"] += prompt_tokens + completion_tokens

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def as_dict(self) -> dict:
        return {
            "calls": self.calls,
            "cached_calls": self.cached_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "llm_latency_s": round(self.latency_s, 3),
            "by_stage": self.by_stage,
        }


_current_usage: contextvars.ContextVar[LLMUsage | None] = contextvars.ContextVar(
    "llm_usage", default=None
)


@contextmanager
def track_usage():
    """Context manager collecting LLM usage for everything run inside it."""
    usage = LLMUsage()
    token = _current_usage.set(usage)
    try:
        yield usage
    finally:
        _current_usage.reset(token)


def _record(stage: str, prompt_tokens: int, completion_tokens: int,
            latency: float, cached: bool) -> None:
    usage = _current_usage.get()
    if usage is not None:
        usage.record(stage, prompt_tokens, completion_tokens, latency, cached)


# ─── Response cache ─────────────────────────────────────────


def _cache_key(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def _cache_get(key: str) -> dict | None:
    if not config.LLM_CACHE_ENABLED or not config.LLM_CACHE_PATH.exists():
        return None
    with _cache_lock, sqlite3.connect(config.LLM_CACHE_PATH) as conn:
        row = conn.execute("SELECT value FROM cache WHERE key = ?", (key,)).fetchone()
    return json.loads(row[0]) if row else None


def _cache_put(key: str, value: dict) -> None:
    if not config.LLM_CACHE_ENABLED:
        return
    config.LLM_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _cache_lock, sqlite3.connect(config.LLM_CACHE_PATH) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT)")
        conn.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (key, json.dumps(value)))


# ─── Groq ───────────────────────────────────────────────────


def _get_groq_client():
    global _groq_client
    with _client_lock:
        if _groq_client is None:
            from groq import Groq

            api_key = os.getenv("GROQ_API_KEY", "") or config.GROQ_API_KEY
            if not api_key or api_key == "your_groq_api_key_here":
                raise ValueError("GROQ_API_KEY is not set in .env file")
            # We run our own rate-limit loop, so keep the SDK's retries short.
            _groq_client = Groq(api_key=api_key, max_retries=2)
    return _groq_client


def _retry_after_seconds(err: Exception, attempt: int) -> float:
    """Seconds to wait before retrying a rate-limited call."""
    headers = getattr(getattr(err, "response", None), "headers", {}) or {}
    raw = headers.get("retry-after")
    try:
        wait = float(raw) if raw is not None else 0.0
    except ValueError:
        wait = 0.0
    return max(wait, min(2 ** attempt, 30)) + 0.5


def _groq_chat(kwargs: dict) -> tuple[str, int, int]:
    from groq import APIConnectionError, APIStatusError, RateLimitError

    client = _get_groq_client()
    for attempt in range(config.LLM_MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(**kwargs)
            usage = response.usage
            return (
                (response.choices[0].message.content or "").strip(),
                getattr(usage, "prompt_tokens", 0) or 0,
                getattr(usage, "completion_tokens", 0) or 0,
            )
        except RateLimitError as e:
            if attempt == config.LLM_MAX_RETRIES:
                raise
            wait = _retry_after_seconds(e, attempt)
            if wait > 300:  # daily quota exhausted — waiting won't help
                raise
            logger.warning(f"Groq rate limit hit; retrying in {wait:.1f}s")
            time.sleep(wait)
        except (APIConnectionError, APIStatusError) as e:
            status = getattr(e, "status_code", 0) or 0
            if attempt == config.LLM_MAX_RETRIES or (status and status < 500):
                raise
            time.sleep(min(2 ** attempt, 30))
    raise RuntimeError("unreachable")


# ─── Public API ─────────────────────────────────────────────


def llm_call(
    system_prompt: str,
    user_prompt: str,
    temperature: float = config.GROQ_TEMPERATURE,
    max_tokens: int = config.GROQ_MAX_TOKENS,
    json_mode: bool = False,
    stage: str = "other",
) -> str:
    """
    Make an LLM call (Groq, with optional Ollama fallback).

    Args:
        system_prompt: System instructions
        user_prompt: User message
        temperature: Sampling temperature
        max_tokens: Max response tokens
        json_mode: If True, request a JSON object
        stage: Pipeline stage label used for usage accounting

    Returns:
        The model's response text.
    """
    model = config.GROQ_MODEL
    effort = config.LLM_REASONING_EFFORT
    key = _cache_key(model, system_prompt, user_prompt, temperature, max_tokens, json_mode, effort)
    cached = _cache_get(key)
    if cached is not None:
        _record(stage, cached["pt"], cached["ct"], 0.0, cached=True)
        return cached["text"]

    kwargs = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    kwargs.update(_reasoning_kwargs(model, effort))

    start = time.perf_counter()
    try:
        text, pt, ct = _groq_chat(kwargs)
    except Exception as e:
        logger.error(f"Groq API call failed: {e}")
        if not config.LLM_FALLBACK_TO_OLLAMA:
            raise
        text, pt, ct = _ollama_fallback(system_prompt, user_prompt, temperature,
                                        max_tokens, json_mode, str(e))
    latency = time.perf_counter() - start

    _record(stage, pt, ct, latency, cached=False)
    _cache_put(key, {"text": text, "pt": pt, "ct": ct})
    return text


def _reasoning_kwargs(model: str, effort: str) -> dict:
    """Provider parameters that cap hidden reasoning for reasoning-model families."""
    if not effort:
        return {}
    name = model.lower()
    if "gpt-oss" in name:
        return {"reasoning_effort": effort}  # low | medium | high
    if "qwen3" in name:
        # qwen3 only distinguishes thinking on/off; hide the trace from the content
        return {"reasoning_effort": "none" if effort == "low" else "default",
                "reasoning_format": "hidden"}
    return {}


def _ollama_fallback(
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
    json_mode: bool,
    groq_error: str = "",
) -> tuple[str, int, int]:
    """Fallback to a local Ollama model if Groq fails."""
    import httpx

    logger.info(f"Falling back to Ollama ({config.OLLAMA_MODEL})")
    payload = {
        "model": config.OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "options": {"temperature": temperature, "num_predict": max_tokens},
    }
    if json_mode:
        payload["format"] = "json"

    try:
        resp = httpx.post(f"{config.OLLAMA_BASE_URL}/api/chat", json=payload, timeout=180.0)
        resp.raise_for_status()
        data = resp.json()
        return (
            data["message"]["content"].strip(),
            data.get("prompt_eval_count", 0),
            data.get("eval_count", 0),
        )
    except Exception as e:
        raise RuntimeError(
            f"Both Groq and Ollama failed.\n  Groq error: {groq_error}\n  Ollama error: {e}"
        ) from e


def parse_json_object(raw: str) -> dict:
    """Parse a JSON object from model output, tolerating surrounding prose."""
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            raise ValueError(f"Failed to parse LLM response as JSON: {raw[:200]}") from None
        parsed = json.loads(match.group())
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected a JSON object, got {type(parsed).__name__}") from None
    return parsed


def llm_json_call(system_prompt: str, user_prompt: str, **kwargs) -> dict:
    """Make an LLM call in JSON mode and parse the response as a JSON object."""
    raw = llm_call(system_prompt, user_prompt, json_mode=True, **kwargs)
    return parse_json_object(raw)
