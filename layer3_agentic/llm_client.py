"""
LLM Client — unified interface for Groq API with Ollama fallback.
"""
import os
import json
import logging
from dotenv import load_dotenv
from groq import Groq

from config import GROQ_MODEL, GROQ_TEMPERATURE, GROQ_MAX_TOKENS

logger = logging.getLogger(__name__)

_groq_client: Groq | None = None


def _get_groq_client() -> Groq:
    global _groq_client
    if _groq_client is None:
        # Re-read .env to pick up any changes
        load_dotenv(override=True)
        api_key = os.getenv("GROQ_API_KEY", "")
        if not api_key or api_key == "your_groq_api_key_here":
            raise ValueError("GROQ_API_KEY is not set in .env file")
        logger.info(f"Initializing Groq client (key: {api_key[:8]}...)")
        _groq_client = Groq(api_key=api_key)
    return _groq_client


def llm_call(
    system_prompt: str,
    user_prompt: str,
    temperature: float = GROQ_TEMPERATURE,
    max_tokens: int = GROQ_MAX_TOKENS,
    json_mode: bool = False,
) -> str:
    """
    Make an LLM call via Groq API.

    Args:
        system_prompt: System instructions
        user_prompt: User message
        temperature: Sampling temperature
        max_tokens: Max response tokens
        json_mode: If True, request JSON output

    Returns:
        The LLM's response text
    """
    groq_error = None
    try:
        client = _get_groq_client()

        kwargs = {
            "model": GROQ_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        response = client.chat.completions.create(**kwargs)
        return response.choices[0].message.content.strip()

    except Exception as e:
        groq_error = str(e)
        logger.error(f"Groq API call failed: {groq_error}")
        # Try Ollama fallback
        return _ollama_fallback(system_prompt, user_prompt, temperature, max_tokens, json_mode, groq_error)


def _ollama_fallback(
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
    json_mode: bool,
    groq_error: str = "",
) -> str:
    """Fallback to local Ollama if Groq fails."""
    import httpx
    from config import OLLAMA_BASE_URL, OLLAMA_MODEL

    logger.info(f"Falling back to Ollama ({OLLAMA_MODEL})")

    try:
        payload = {
            "model": OLLAMA_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }

        if json_mode:
            payload["format"] = "json"

        resp = httpx.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json=payload,
            timeout=120.0,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["message"]["content"].strip()

    except Exception as e:
        logger.error(f"Ollama fallback also failed: {e}")
        raise RuntimeError(
            f"Both Groq and Ollama failed.\n"
            f"  Groq error: {groq_error}\n"
            f"  Ollama error: {e}"
        )


def llm_json_call(system_prompt: str, user_prompt: str, **kwargs) -> dict:
    """Make an LLM call and parse the response as JSON."""
    raw = llm_call(system_prompt, user_prompt, json_mode=True, **kwargs)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Try to extract JSON from the response
        import re
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        if match:
            return json.loads(match.group())
        raise ValueError(f"Failed to parse LLM response as JSON: {raw[:200]}")
