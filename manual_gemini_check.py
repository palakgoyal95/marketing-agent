"""Manual single-request Gemini API integration check at project root.

This file is intentionally NOT named test_*.py so pytest excludes it from
normal test discovery and never spends API quota during unit tests.

Run manually:
    .\\venv\\Scripts\\python.exe manual_gemini_check.py
"""

from __future__ import annotations

import os
from typing import Any

from agent.llm_provider import (
    GeminiLLMProvider,
    LLMAPIError,
    LLMConfigurationError,
    LLMResponseValidationError,
    load_project_env,
)

DEFAULT_TEST_PROMPT = "Reply with one short sentence confirming Gemini API connectivity."


def _redact_secrets(text: str) -> str:
    """Mask configured API key values if an underlying error echoes them."""
    sanitized = text
    for env_var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(env_var)
        if val and val.strip():
            sanitized = sanitized.replace(val.strip(), "[REDACTED]")
    return sanitized


def _classify_api_error(exc: Exception) -> tuple[str, str]:
    """Classify underlying SDK/network exceptions without exposing credentials."""
    cause: Any = exc.__cause__ if exc.__cause__ is not None else exc
    code = getattr(cause, "code", None)
    raw_msg = _redact_secrets(str(cause))
    lower_msg = raw_msg.lower()

    if isinstance(cause, (OSError, TimeoutError, ConnectionError)) or any(
        tok in lower_msg
        for tok in ("name resolution", "getaddrinfo", "connect", "timed out", "network")
    ):
        return "network_error", f"Network connectivity error reaching Gemini API: {raw_msg}"

    if code == 429 or any(
        tok in lower_msg for tok in ("quota", "resource_exhausted", "rate limit")
    ):
        return "quota_error", f"Gemini API quota or rate limit exceeded: {raw_msg}"

    if code in (401, 403) or any(
        tok in lower_msg
        for tok in ("api_key_invalid", "api key not valid", "unauthenticated", "permission_denied")
    ):
        return "invalid_api_key", f"Gemini API key was rejected or lacks permission: {raw_msg}"

    if code == 404 or (
        "model" in lower_msg
        and any(tok in lower_msg for tok in ("not found", "unsupported", "unavailable"))
    ):
        return "unavailable_model", f"Configured Gemini model is unavailable: {raw_msg}"

    return "api_error", f"Gemini API error (code={code}): {raw_msg}"


def run_manual_gemini_check(prompt: str = DEFAULT_TEST_PROMPT) -> int:
    """Load root .env and make exactly one real Gemini API request."""
    load_project_env(override=True)

    try:
        provider = GeminiLLMProvider()
    except LLMConfigurationError as exc:
        print(f"[FAIL: configuration_error] {_redact_secrets(str(exc))}")
        return 1

    print(f"Configured provider: {provider!r}")

    try:
        reply = provider.generate_text(prompt, max_output_tokens=64)
    except LLMResponseValidationError as exc:
        print(f"[FAIL: empty_or_invalid_response] {_redact_secrets(str(exc))}")
        return 1
    except LLMAPIError as exc:
        category, message = _classify_api_error(exc)
        print(f"[FAIL: {category}] {message}")
        return 1

    print("[PASS: connectivity_verified]")
    print(f"Model: {provider.model}")
    print(f"Response: {_redact_secrets(reply)}")
    return 0


def main() -> int:
    return run_manual_gemini_check()


if __name__ == "__main__":
    raise SystemExit(main())
