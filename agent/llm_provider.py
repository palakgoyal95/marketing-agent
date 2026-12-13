"""Provider-independent LLM integration interface and optional Gemini provider.

Credentials are read exclusively from environment variables (GEMINI_API_KEY or
GOOGLE_API_KEY) or Streamlit Secrets and are never hardcoded, logged, or exposed
in outputs.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Literal, NoReturn, Protocol

from pydantic import BaseModel, Field, ValidationError

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_ENV_PATH: Path = PROJECT_ROOT / ".env"

_GEMINI_MODEL_PATTERN = re.compile(r"^(?:models/)?[A-Za-z0-9][A-Za-z0-9._-]{1,127}$")
_API_KEY_QUERY_RE = re.compile(r"([?&](?:key|api_key)=)[^&\s\"']+", re.IGNORECASE)
_AUTH_HEADER_RE = re.compile(
    r"((?:x-goog-api-key|authorization)\s*[:=]\s*(?:Bearer\s+)?)[^\s,\"';}]+",
    re.IGNORECASE,
)
_GOOGLE_API_TOKEN_RE = re.compile(r"AIza[0-9A-Za-z_-]{12,}")

ALLOWED_TOOL_ARGUMENTS: dict[str, frozenset[str]] = {
    "get_client_brief": frozenset({"case_id"}),
    "query_performance": frozenset({"campaign_id", "ad_id", "market", "metric"}),
    "inspect_creative": frozenset({"ad_id", "version_id"}),
    "compare_ads": frozenset(),
    "build_evidence_report": frozenset(),
    "generate_budget_plan": frozenset(),
}

_TOOL_JSON_SCHEMAS: dict[str, dict[str, Any]] = {
    "get_client_brief": {
        "type": "object",
        "properties": {"case_id": {"type": "string"}},
        "required": ["case_id"],
    },
    "query_performance": {
        "type": "object",
        "properties": {
            "campaign_id": {"type": "string"},
            "ad_id": {"type": "string"},
            "market": {"type": "string"},
            "metric": {"type": "string"},
        },
        "required": ["campaign_id"],
    },
    "inspect_creative": {
        "type": "object",
        "properties": {
            "ad_id": {"type": "string"},
            "version_id": {"type": "string"},
        },
        "required": ["ad_id"],
    },
    "compare_ads": {"type": "object", "properties": {}},
    "build_evidence_report": {"type": "object", "properties": {}},
    "generate_budget_plan": {"type": "object", "properties": {}},
}


class LLMError(Exception):
    """Base error for LLM provider configuration, validation, or API failures."""


class LLMConfigurationError(LLMError):
    """Raised when an LLM provider is missing credentials or its SDK."""


class LLMResponseValidationError(LLMError):
    """Raised when an LLM response is malformed or requests unapproved tools/args."""


class LLMAPIError(LLMError):
    """Raised when an external LLM API call fails."""


class LLMRateLimitError(LLMAPIError):
    """Raised when the external LLM API returns a 429 rate-limit or quota error."""

    def __init__(
        self,
        message: str,
        *,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class LLMModelError(LLMAPIError):
    """Raised when the configured LLM model is invalid or unavailable (e.g. 404)."""


class ToolDefinition(BaseModel):
    """Metadata describing an approved registered agent tool."""

    name: str
    description: str


class LLMToolRequest(BaseModel):
    """Tool invocation requested by an external LLM provider."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""


class LLMInterpretation(BaseModel):
    """Structured LLM synthesis separating observed evidence from hypotheses."""

    question_summary: str = ""
    evidence_backed_findings: list[str] = Field(default_factory=list)
    hypotheses_and_open_questions: list[str] = Field(default_factory=list)


class LLMStepDecision(BaseModel):
    """Structured step decision returned by any LLMProvider implementation."""

    action: Literal["call_tool", "finalize"]
    tool_request: LLMToolRequest | None = None
    summary_note: str | None = None
    interpretation: LLMInterpretation | None = None


class LLMProvider(Protocol):
    """Provider-independent interface for optional LLM-guided tool orchestration."""

    def decide_next_step(
        self,
        *,
        case_id: str,
        available_tools: list[ToolDefinition],
        trace: list[Any],
        context: dict[str, Any],
    ) -> LLMStepDecision:
        """Choose the next approved tool call or finalize the investigation."""


def _read_streamlit_secret(name: str) -> str | None:
    """Safely read a string secret from Streamlit st.secrets when configured."""
    try:
        import streamlit as st
    except Exception:
        return None

    try:
        secrets = st.secrets
        if name in secrets:
            val = secrets[name]
            if isinstance(val, str) and val.strip():
                return val.strip()
        if "gemini" in secrets:
            section = secrets["gemini"]
            mapped_key = {
                "GEMINI_API_KEY": "api_key",
                "GOOGLE_API_KEY": "api_key",
                "GEMINI_MODEL": "model",
            }.get(name)
            if mapped_key and hasattr(section, "get"):
                val = section.get(mapped_key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
    except Exception:
        return None
    return None


def redact_secrets(text: str) -> str:
    """Mask configured API keys and token-like patterns in text or error messages."""
    sanitized = text
    candidates: list[str] = []
    for env_var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        raw = os.environ.get(env_var)
        if raw and raw.strip():
            candidates.append(raw.strip())
            if raw != raw.strip():
                candidates.append(raw)
        secret_val = _read_streamlit_secret(env_var)
        if secret_val:
            candidates.append(secret_val)

    for candidate in dict.fromkeys(candidates):
        sanitized = sanitized.replace(candidate, "[REDACTED]")

    sanitized = _API_KEY_QUERY_RE.sub(r"\1[REDACTED]", sanitized)
    sanitized = _AUTH_HEADER_RE.sub(r"\1[REDACTED]", sanitized)
    sanitized = _GOOGLE_API_TOKEN_RE.sub("[REDACTED]", sanitized)
    return sanitized


def load_project_env(
    env_path: str | Path | None = None,
    *,
    override: bool = False,
) -> bool:
    """Safely load environment variables from a .env file without exposing values."""
    target = Path(env_path) if env_path is not None else DEFAULT_ENV_PATH
    if not target.is_file():
        return False
    try:
        from dotenv import load_dotenv
    except ImportError:
        return False
    return bool(load_dotenv(dotenv_path=target, override=override))


def resolve_gemini_api_key(
    *,
    env_path: str | Path | None = None,
) -> str | None:
    """Read Gemini API key exclusively from environment variables or Streamlit Secrets."""
    if env_path is not None:
        load_project_env(env_path, override=True)
    for env_var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        raw = os.environ.get(env_var)
        if raw and raw.strip():
            return raw.strip()
    if env_path is None:
        for secret_var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            secret_val = _read_streamlit_secret(secret_var)
            if secret_val:
                return secret_val
    return None


def resolve_gemini_model_info(
    model: str | None = None,
    *,
    env_path: str | Path | None = None,
) -> tuple[str | None, str, str | None]:
    """Resolve and validate Gemini model configuration with clear source and fallback info.

    Returns ``(resolved_model, source_label, error_reason)``.
    Missing or blank overrides fall back safely to ``DEFAULT_GEMINI_MODEL``;
    non-empty syntactically invalid model names return ``(None, source, error_reason)``.
    """
    if env_path is not None:
        load_project_env(env_path, override=True)

    candidate: str | None = None
    source = "default"

    if model is not None:
        if not isinstance(model, str):
            return (
                None,
                "explicit",
                f"Invalid Gemini model configuration type '{type(model).__name__}'; "
                f"expected a model string such as '{DEFAULT_GEMINI_MODEL}'.",
            )
        if model.strip():
            candidate = model.strip()
            source = "explicit"

    if candidate is None:
        env_model = os.environ.get("GEMINI_MODEL", "").strip()
        if env_model:
            candidate = env_model
            source = "env"

    if candidate is None and env_path is None:
        secret_model = _read_streamlit_secret("GEMINI_MODEL")
        if secret_model:
            candidate = secret_model
            source = "secrets"

    if candidate is None:
        candidate = DEFAULT_GEMINI_MODEL
        source = "default"

    if not _GEMINI_MODEL_PATTERN.match(candidate):
        safe_candidate = redact_secrets(candidate)
        return (
            None,
            source,
            f"Invalid Gemini model configuration '{safe_candidate}' (source={source}); "
            f"expected an identifier like '{DEFAULT_GEMINI_MODEL}'.",
        )

    return candidate, source, None


def resolve_gemini_model(model: str | None = None) -> str:
    """Resolve the Gemini model or raise LLMConfigurationError if invalid."""
    resolved, _, error_reason = resolve_gemini_model_info(model)
    if error_reason is not None or resolved is None:
        raise LLMConfigurationError(
            error_reason or f"Invalid Gemini model configuration; expected '{DEFAULT_GEMINI_MODEL}'."
        )
    return resolved


def validate_llm_step_decision(
    decision: LLMStepDecision,
    available_tools: list[ToolDefinition],
) -> LLMStepDecision:
    """Enforce approved tool names and argument allowlists on LLM step outputs."""
    approved_names = {tool.name for tool in available_tools}

    if decision.action == "call_tool":
        if decision.tool_request is None:
            raise LLMResponseValidationError(
                "LLM returned action='call_tool' without tool_request."
            )
        tool_name = decision.tool_request.tool_name
        if tool_name not in approved_names or tool_name not in ALLOWED_TOOL_ARGUMENTS:
            raise LLMResponseValidationError(
                f"LLM requested unapproved tool '{tool_name}'."
            )

        allowed_args = ALLOWED_TOOL_ARGUMENTS[tool_name]
        disallowed = set(decision.tool_request.arguments.keys()) - allowed_args
        if disallowed:
            raise LLMResponseValidationError(
                f"LLM passed disallowed arguments {sorted(disallowed)} for tool '{tool_name}'."
            )

    return decision


class GeminiLLMProvider:
    """Optional Gemini provider built on the official google-genai SDK."""

    provider_name = "gemini"

    def __init__(
        self,
        *,
        model: str | None = None,
        temperature: float = 0.0,
        client: Any | None = None,
    ) -> None:
        resolved_model, model_source, model_error = resolve_gemini_model_info(model)
        if model_error is not None or resolved_model is None:
            logger.warning("%s", model_error)
            raise LLMConfigurationError(
                model_error or "Invalid Gemini model configuration."
            )

        self.model = resolved_model
        self.model_source = model_source
        self.temperature = temperature

        if client is not None:
            self._client = client
            return

        api_key = resolve_gemini_api_key()
        if api_key is None:
            raise LLMConfigurationError(
                "No Gemini API key configured. Set GEMINI_API_KEY or GOOGLE_API_KEY "
                "in environment variables or Streamlit Secrets."
            )

        try:
            from google import genai
        except ImportError as exc:
            raise LLMConfigurationError(
                "google-genai package is not installed. Install with `pip install google-genai`."
            ) from exc

        self._client = genai.Client(api_key=api_key)

    def __repr__(self) -> str:
        return f"GeminiLLMProvider(model={self.model!r}, configured=True)"

    @staticmethod
    def _build_gemini_tools(available_tools: list[ToolDefinition]) -> list[Any]:
        from google.genai import types

        declarations = []
        for tool in available_tools:
            if tool.name not in ALLOWED_TOOL_ARGUMENTS:
                continue
            declarations.append(
                types.FunctionDeclaration(
                    name=tool.name,
                    description=tool.description,
                    parameters_json_schema=_TOOL_JSON_SCHEMAS.get(
                        tool.name, {"type": "object", "properties": {}}
                    ),
                )
            )
        return [types.Tool(function_declarations=declarations)] if declarations else []

    @staticmethod
    def _build_prompt(
        case_id: str,
        available_tools: list[ToolDefinition],
        trace: list[Any],
        context: dict[str, Any],
    ) -> str:
        serialized_trace = [
            step.model_dump() if isinstance(step, BaseModel) else step
            for step in trace
        ]
        tool_list = [t.model_dump() for t in available_tools]
        return (
            "You are orchestrating a marketing budget investigation.\n"
            "Rules:\n"
            "- Call ONLY approved tools listed below using a function call, OR return JSON "
            'matching {"action":"finalize","summary_note":"...","interpretation":{"question_summary":"...",'
            '"evidence_backed_findings":[...],"hypotheses_and_open_questions":[...]}}.\n'
            "- Follow this minimal workflow without repeating completed queries:\n"
            "  1) get_client_brief when has_brief is false;\n"
            "  2) query_performance ONCE using campaign_id when has_performance is false (do not re-query with guessed market or metric names);\n"
            "  3) inspect_creative for key ads in performance_ad_ids when creative_inspected_count == 0;\n"
            "  4) compare_ads when has_ad_comparison is false;\n"
            "  5) build_evidence_report when has_evidence_report is false;\n"
            "  6) finalize with JSON so the deterministic decision engine computes final allocations.\n"
            "- Never invent performance data, ad results, causal claims, or missing metrics.\n"
            "- Never override deterministic budget or guardrail calculations.\n"
            "- Separate verified evidence_backed_findings from hypotheses_and_open_questions.\n\n"
            f"Target case_id: {case_id}\n"
            f"Current context: {json.dumps(context, default=str)}\n"
            f"Available tools: {json.dumps(tool_list)}\n"
            f"Investigation trace so far: {json.dumps(serialized_trace, default=str)}\n"
        )

    @staticmethod
    def _parse_response(
        response: Any,
        available_tools: list[ToolDefinition],
    ) -> LLMStepDecision:
        function_calls = getattr(response, "function_calls", None)
        if function_calls:
            fc = function_calls[0]
            name = getattr(fc, "name", None)
            raw_args = getattr(fc, "args", None) or {}
            if not isinstance(name, str) or not isinstance(raw_args, dict):
                raise LLMResponseValidationError(
                    "Invalid function call payload returned by Gemini."
                )
            decision = LLMStepDecision(
                action="call_tool",
                tool_request=LLMToolRequest(
                    tool_name=name,
                    arguments=dict(raw_args),
                    reason="Gemini tool call based on brief and investigation state.",
                ),
            )
            return validate_llm_step_decision(decision, available_tools)

        raw_text = getattr(response, "text", None)
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise LLMResponseValidationError(
                "Gemini returned neither a function call nor JSON step text."
            )

        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if len(lines) >= 3 and lines[-1].strip().startswith("```"):
                cleaned = "\n".join(lines[1:-1]).strip()

        try:
            payload = json.loads(cleaned)
            decision = LLMStepDecision.model_validate(payload)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise LLMResponseValidationError(
                f"Failed to parse structured LLMStepDecision from Gemini response: {exc}"
            ) from exc

        return validate_llm_step_decision(decision, available_tools)

    @staticmethod
    def _extract_http_code(exc: Exception) -> int | None:
        for obj in (exc, getattr(exc, "response", None)):
            if obj is None:
                continue
            for attr in ("code", "status_code"):
                val = getattr(obj, attr, None)
                if isinstance(val, int):
                    return val
        return None

    @staticmethod
    def _extract_retry_after_seconds(exc: Exception, safe_msg: str) -> float | None:
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None) if response is not None else None
        if headers is not None and hasattr(headers, "get"):
            raw_header = headers.get("retry-after") or headers.get("Retry-After")
            if raw_header is not None:
                try:
                    return float(str(raw_header).strip())
                except ValueError:
                    pass

        match = re.search(
            r"retry(?:\s+(?:after|in))?\s*[:=]?\s*(\d+(?:\.\d+)?)\s*s",
            safe_msg,
            re.IGNORECASE,
        )
        if match:
            try:
                return float(match.group(1))
            except ValueError:
                return None
        return None

    def _raise_mapped_api_error(self, exc: Exception) -> NoReturn:
        code = self._extract_http_code(exc)
        safe_msg = redact_secrets(str(exc))
        lower_msg = safe_msg.lower()

        is_rate_limit = code == 429 or any(
            token in lower_msg
            for token in (
                "resource_exhausted",
                "rate limit",
                "rate_limit",
                "too many requests",
                "quota exceeded",
            )
        )
        if is_rate_limit:
            retry_after = self._extract_retry_after_seconds(exc, safe_msg)
            retry_hint = (
                f" Retry after ~{retry_after:g}s or use deterministic mode."
                if retry_after is not None
                else " Wait briefly before retrying or continue in deterministic mode."
            )
            logger.warning(
                "Gemini 429 rate-limit error for model '%s'%s: %s",
                self.model,
                f" (retry_after={retry_after:g}s)" if retry_after is not None else "",
                safe_msg,
            )
            raise LLMRateLimitError(
                f"Gemini API rate limit exceeded (429) for model '{self.model}'.{retry_hint} ({safe_msg})",
                retry_after_seconds=retry_after,
            ) from exc

        is_model_error = code == 404 or (
            "model" in lower_msg
            and any(
                token in lower_msg
                for token in ("not found", "unsupported", "unavailable", "invalid model")
            )
        )
        if is_model_error:
            logger.warning(
                "Invalid or unavailable Gemini model '%s' (code=%s): %s",
                self.model,
                code,
                safe_msg,
            )
            raise LLMModelError(
                f"Configured Gemini model '{self.model}' is invalid or unavailable (code={code or 'unknown'}): {safe_msg}"
            ) from exc

        is_auth_error = code in (401, 403) or any(
            token in lower_msg
            for token in (
                "api_key_invalid",
                "api key not valid",
                "unauthenticated",
                "permission_denied",
            )
        )
        if is_auth_error:
            logger.warning(
                "Gemini API authentication failure for model '%s' (code=%s): %s",
                self.model,
                code,
                safe_msg,
            )
            raise LLMAPIError(
                f"Gemini API authentication failed (code={code or 'auth'}): {safe_msg}"
            ) from exc

        logger.warning(
            "Gemini API call failed for model '%s' (code=%s): %s",
            self.model,
            code,
            safe_msg,
        )
        raise LLMAPIError(f"Gemini API call failed: {safe_msg}") from exc

    def decide_next_step(
        self,
        *,
        case_id: str,
        available_tools: list[ToolDefinition],
        trace: list[Any],
        context: dict[str, Any],
    ) -> LLMStepDecision:
        """Request the next approved tool call or final synthesis from Gemini."""
        from google.genai import types

        tools = self._build_gemini_tools(available_tools)
        prompt = self._build_prompt(case_id, available_tools, trace, context)
        config = types.GenerateContentConfig(
            temperature=self.temperature,
            tools=tools or None,
        )

        try:
            response = self._client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config,
            )
        except LLMError:
            raise
        except Exception as exc:
            self._raise_mapped_api_error(exc)

        return self._parse_response(response, available_tools)

    def generate_text(
        self,
        prompt: str,
        *,
        max_output_tokens: int = 64,
    ) -> str:
        """Send one simple text prompt to Gemini and return trimmed response text."""
        from google.genai import types

        config = types.GenerateContentConfig(
            temperature=self.temperature,
            max_output_tokens=max_output_tokens,
        )
        try:
            response = self._client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config,
            )
        except LLMError:
            raise
        except Exception as exc:
            self._raise_mapped_api_error(exc)

        text = getattr(response, "text", None)
        if not isinstance(text, str) or not text.strip():
            raise LLMResponseValidationError("Gemini returned an empty text response.")
        return text.strip()


def resolve_optional_llm_provider(
    *,
    model: str | None = None,
    env_path: str | Path | None = None,
) -> tuple[GeminiLLMProvider | None, str | None]:
    """Return ``(provider, fallback_reason)`` for optional env/Secrets Gemini setup."""
    _, _, model_error = resolve_gemini_model_info(model, env_path=env_path)
    api_key = resolve_gemini_api_key(env_path=env_path)

    if api_key is None:
        if model_error is not None:
            return (
                None,
                f"No Gemini API key configured and {model_error} Running in deterministic mode.",
            )
        return (
            None,
            "No Gemini API key configured in environment or Streamlit Secrets; running in deterministic mode.",
        )

    if model_error is not None:
        logger.warning("%s Falling back to deterministic mode.", model_error)
        return None, f"{model_error} Running in deterministic mode."

    try:
        return GeminiLLMProvider(model=model), None
    except LLMConfigurationError as exc:
        safe_reason = redact_secrets(str(exc))
        logger.warning(
            "Gemini provider initialization failed (%s); running in deterministic mode.",
            safe_reason,
        )
        return None, f"{safe_reason} Running in deterministic mode."


def create_optional_llm_provider(
    *,
    model: str | None = None,
    env_path: str | Path | None = None,
) -> GeminiLLMProvider | None:
    """Return a configured GeminiLLMProvider when an API key exists, else None."""
    provider, _ = resolve_optional_llm_provider(model=model, env_path=env_path)
    return provider


# Load root .env once on module import so os.environ picks up local config automatically.
load_project_env()
