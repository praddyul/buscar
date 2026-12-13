"""Gemini API client with fail-fast fallback and a lightweight cooldown circuit breaker.

Why a shared module:
- Chat (Phase 2), resume scoring (Phase 3), and cover letters/tips (Phase 4) all call Gemini.
- Free-tier models occasionally return 503 (high demand) or 429 (rate limit).
- By default, google-genai retries 5 times with backoff *per model* (30s+ wasted per busy model).
  We disable SDK-level retries (`attempts=1`) and handle fallback across models ourselves,
  plus put busy models on a 5-minute cooldown so subsequent clicks stay fast.
"""
from __future__ import annotations

import time
from typing import Any

from google import genai
from google.genai import errors, types

from jobpilot import config

DEFAULT_FALLBACKS = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
]

# HTTP status codes worth failing over to another model
RETRYABLE_CODES = {404, 429, 500, 502, 503, 504}

COOLDOWN_SECONDS = 300  # skip a 503/429 model for 5 minutes before retrying it
_cooldown_until: dict[str, float] = {}


class LLMError(Exception):
    """Raised when Gemini is unconfigured or every fallback model fails."""


def reset_cooldowns() -> None:
    """Clear model cooldown memory (useful in tests or manual resets)."""
    _cooldown_until.clear()


def build_model_chain(preferred: str | None = None, *, now: float | None = None) -> list[str]:
    """Return ordered, deduplicated list of models to try, putting cooled-down models last."""
    raw = [preferred, config.GEMINI_MODEL, *DEFAULT_FALLBACKS]
    unique: list[str] = []
    for name in raw:
        if name and name not in unique:
            unique.append(name)

    ts = time.monotonic() if now is None else now
    healthy = [m for m in unique if _cooldown_until.get(m, 0.0) <= ts]
    cooling = [m for m in unique if _cooldown_until.get(m, 0.0) > ts]
    return healthy + cooling


def get_client(api_key: str | None = None) -> genai.Client:
    key = api_key if api_key is not None else config.GEMINI_API_KEY
    if not key:
        raise LLMError("GEMINI_API_KEY is missing in .env")
    return genai.Client(
        api_key=key,
        http_options=types.HttpOptions(
            timeout=30_000,  # 30s per request (ms)
            retry_options=types.HttpRetryOptions(attempts=1),  # fail fast -> try next model
        ),
    )


def generate_with_fallback(
    contents: Any,
    gen_config: types.GenerateContentConfig | None = None,
    *,
    preferred_model: str | None = None,
    models: list[str] | None = None,
    client: genai.Client | None = None,
) -> tuple[types.GenerateContentResponse, str]:
    """Call Gemini, falling back to backup Flash models on transient errors.

    Returns (response, model_name_used).
    """
    client = client or get_client()
    chain = models if models is not None else build_model_chain(preferred_model)
    if not chain:
        raise LLMError("No Gemini models configured")

    failures: list[str] = []
    for model in chain:
        try:
            resp = client.models.generate_content(
                model=model,
                contents=contents,
                config=gen_config,
            )
            _cooldown_until.pop(model, None)
            return resp, model
        except errors.APIError as e:
            code = getattr(e, "code", None)
            if code in RETRYABLE_CODES:
                _cooldown_until[model] = time.monotonic() + COOLDOWN_SECONDS
                failures.append(f"{model} ({code})")
                continue
            raise LLMError(f"Gemini error on {model} (HTTP {code}): {e}") from e
        except Exception as e:
            raise LLMError(f"Unexpected Gemini error on {model}: {e}") from e

    raise LLMError(
        "All Gemini models are currently unavailable or rate-limited: " + ", ".join(failures)
    )
