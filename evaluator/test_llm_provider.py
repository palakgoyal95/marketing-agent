"""Unit tests for optional LLM provider integration and deterministic fallback.

All Gemini client interactions are mocked; no real API keys or network calls are used.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from agent.agent import MarketingAgent
from agent.llm_provider import (
    DEFAULT_GEMINI_MODEL,
    GeminiLLMProvider,
    LLMAPIError,
    LLMConfigurationError,
    LLMInterpretation,
    LLMModelError,
    LLMRateLimitError,
    LLMResponseValidationError,
    LLMStepDecision,
    LLMToolRequest,
    ToolDefinition,
    create_optional_llm_provider,
    redact_secrets,
    resolve_gemini_api_key,
    resolve_gemini_model,
    resolve_gemini_model_info,
    resolve_optional_llm_provider,
)


def _approved_tools() -> list[ToolDefinition]:
    return [
        ToolDefinition(name="get_client_brief", description="Get brief."),
        ToolDefinition(name="query_performance", description="Query perf."),
        ToolDefinition(name="inspect_creative", description="Inspect creative."),
        ToolDefinition(name="compare_ads", description="Compare ads."),
        ToolDefinition(name="build_evidence_report", description="Build report."),
        ToolDefinition(name="generate_budget_plan", description="Budget plan."),
    ]


def _synthetic_brief_csv(tmp_path: Path) -> Path:
    csv_path = tmp_path / "briefs.csv"
    pd.DataFrame(
        [
            {
                "case_id": "synth_llm_1",
                "campaign_id": "synth_camp_1",
                "question": "Which ad yields lower cost per outcome?",
                "as_of": "2026-08-20",
                "decision_deadline": "2026-08-24",
                "budget_usd": 100.0,
                "objective": "cost_per_outcome",
                "success_event": "synth_order",
                "outcome_value_usd": None,
                "incentive_cost_usd": None,
                "secondary_metric": "synth_cancel_rate",
                "secondary_operator": "<=",
                "secondary_limit_pct": 10.0,
            }
        ]
    ).to_csv(csv_path, index=False)
    return csv_path


def _synthetic_perf_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "campaign_id": "synth_camp_1",
                "ad_id": "ad_winner",
                "market": "TestCity",
                "metric": "synth_order",
                "status": "settled",
                "spend_usd": 100.0,
                "outcomes": 25.0,
                "secondary_metric": "synth_cancel_rate",
                "secondary_rate_pct": 4.0,
                "delivery_id": "del_1",
                "as_of": "2026-08-19",
            }
        ]
    )


def test_missing_api_key_raises_config_error_and_auto_falls_back(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    assert resolve_gemini_api_key() is None
    assert create_optional_llm_provider() is None

    with pytest.raises(LLMConfigurationError, match="No Gemini API key configured"):
        GeminiLLMProvider()

    agent = MarketingAgent.from_env(briefs_csv_path=_synthetic_brief_csv(tmp_path))
    assert agent.mode == "deterministic"
    assert agent.llm_provider is None
    assert agent.initial_fallback_reason is not None

    res = agent.analyze_case("synth_llm_1", performance_data=_synthetic_perf_df())
    assert res.mode == "deterministic"
    assert res.fallback_used is True
    assert res.total_allocated_usd == 100.0


def test_default_model_and_streamlit_secrets_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import streamlit as st

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    assert DEFAULT_GEMINI_MODEL == "gemini-3.5-flash-lite"
    model_name, source, err = resolve_gemini_model_info()
    assert model_name == "gemini-3.5-flash-lite"
    assert source == "default"
    assert err is None

    # Whitespace-only model overrides safely fall back to DEFAULT_GEMINI_MODEL
    monkeypatch.setenv("GEMINI_MODEL", "   ")
    assert resolve_gemini_model("  ") == "gemini-3.5-flash-lite"

    # Streamlit Secrets override when env vars are absent
    fake_secrets = {
        "GEMINI_API_KEY": "synth-streamlit-secret-abc",
        "GEMINI_MODEL": "gemini-2.5-pro",
    }
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setattr(st, "secrets", fake_secrets)
    assert resolve_gemini_api_key() == "synth-streamlit-secret-abc"
    sec_model, sec_source, sec_err = resolve_gemini_model_info()
    assert sec_model == "gemini-2.5-pro"
    assert sec_source == "secrets"
    assert sec_err is None

    # Explicit environment variable overrides Streamlit Secrets
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    env_model, env_source, env_err = resolve_gemini_model_info()
    assert env_model == "gemini-3.5-flash-lite"
    assert env_source == "env"
    assert env_err is None


def test_invalid_model_config_and_404_produce_safe_clear_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "synth-invalid-model-secret-456"
    monkeypatch.setenv("GEMINI_API_KEY", secret)
    monkeypatch.setenv("GEMINI_MODEL", "invalid model with spaces!!")

    with pytest.raises(LLMConfigurationError, match="Invalid Gemini model configuration"):
        GeminiLLMProvider()

    provider, reason = resolve_optional_llm_provider()
    assert provider is None
    assert reason is not None
    assert "Invalid Gemini model configuration" in reason
    assert "No Gemini API key configured" not in reason
    assert secret not in reason

    agent = MarketingAgent.from_env(briefs_csv_path=_synthetic_brief_csv(tmp_path))
    assert agent.mode == "deterministic"
    assert agent.initial_fallback_reason is not None
    assert "Invalid Gemini model configuration" in agent.initial_fallback_reason

    res = agent.analyze_case("synth_llm_1", performance_data=_synthetic_perf_df())
    assert res.mode == "deterministic"
    assert res.fallback_used is True
    assert res.fallback_reason is not None
    assert "Invalid Gemini model configuration" in res.fallback_reason
    assert res.total_allocated_usd == 100.0

    # Runtime 404 unavailable model also wraps as LLMModelError and falls back cleanly
    monkeypatch.setenv("GEMINI_MODEL", "models/nonexistent-model-xyz")

    class FakeModel404(RuntimeError):
        code = 404

    def raise_404(**kwargs: Any) -> Any:
        raise FakeModel404(f"Model models/nonexistent-model-xyz is not found for ?key={secret}")

    bad_client = SimpleNamespace(models=SimpleNamespace(generate_content=raise_404))
    provider_404 = GeminiLLMProvider(client=bad_client)
    with caplog.at_level("WARNING"):
        with pytest.raises(LLMModelError, match="invalid or unavailable"):
            provider_404.generate_text("ping")
    assert secret not in caplog.text

    agent_404 = MarketingAgent(
        mode="llm",
        llm_provider=provider_404,
        briefs_csv_path=_synthetic_brief_csv(tmp_path),
    )
    res_404 = agent_404.analyze_case("synth_llm_1", performance_data=_synthetic_perf_df())
    assert res_404.mode == "deterministic"
    assert res_404.fallback_used is True
    assert res_404.fallback_reason is not None
    assert "Invalid or unavailable Gemini model" in res_404.fallback_reason
    assert secret not in res_404.model_dump_json()


def test_rate_limit_429_handling_logging_and_secret_redaction(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "AIzaSyntheticSecretKey9876543210"
    monkeypatch.setenv("GEMINI_API_KEY", secret)
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    assert secret not in redact_secrets(
        f"GET https://example.test?key={secret} Bearer {secret} x-goog-api-key={secret}"
    )

    class FakeRateLimitError(RuntimeError):
        code = 429

    def raise_429(**kwargs: Any) -> Any:
        raise FakeRateLimitError(
            f"429 RESOURCE_EXHAUSTED for ?key={secret}; please retry in 18s."
        )

    rate_limited_client = SimpleNamespace(models=SimpleNamespace(generate_content=raise_429))
    provider = GeminiLLMProvider(client=rate_limited_client)

    caplog.clear()
    with caplog.at_level("WARNING"):
        with pytest.raises(LLMRateLimitError) as exc_info:
            provider.decide_next_step(
                case_id="synth_llm_1",
                available_tools=_approved_tools(),
                trace=[],
                context={},
            )

    assert isinstance(exc_info.value, LLMAPIError)
    assert exc_info.value.retry_after_seconds == 18.0
    assert "rate limit exceeded (429)" in str(exc_info.value)
    assert secret not in str(exc_info.value)
    assert "Gemini 429 rate-limit error" in caplog.text
    assert secret not in caplog.text

    # Also verify agent deterministic fallback cleanly reports 429 without secret exposure
    agent = MarketingAgent(
        mode="llm",
        llm_provider=provider,
        briefs_csv_path=_synthetic_brief_csv(tmp_path),
    )
    caplog.clear()
    with caplog.at_level("WARNING"):
        res = agent.analyze_case("synth_llm_1", performance_data=_synthetic_perf_df())

    assert res.mode == "deterministic"
    assert res.fallback_used is True
    assert res.fallback_reason is not None
    assert "429 rate limit" in res.fallback_reason
    assert res.total_allocated_usd == 100.0
    assert secret not in res.model_dump_json()
    assert secret not in caplog.text


def test_provider_initialization_from_env_never_exposes_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_value = "test-secret-env-key-12345"
    monkeypatch.setenv("GEMINI_API_KEY", f"  {secret_value}  ")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    assert resolve_gemini_api_key() == secret_value
    provider = GeminiLLMProvider(model="gemini-2.5-flash")
    assert provider.model == "gemini-2.5-flash"
    assert secret_value not in repr(provider)

    auto_provider = create_optional_llm_provider()
    assert isinstance(auto_provider, GeminiLLMProvider)
    assert secret_value not in repr(auto_provider)


def test_gemini_provider_tool_calling_and_final_interpretation_with_mock_client() -> None:
    responses = [
        SimpleNamespace(
            function_calls=[
                SimpleNamespace(
                    name="get_client_brief",
                    args={"case_id": "synth_llm_1"},
                )
            ],
            text=None,
        ),
        SimpleNamespace(
            function_calls=[
                SimpleNamespace(
                    name="query_performance",
                    args={"campaign_id": "synth_camp_1"},
                )
            ],
            text=None,
        ),
        SimpleNamespace(
            function_calls=None,
            text=(
                '{"action": "finalize", "summary_note": "Ready for deterministic plan.", '
                '"interpretation": {"question_summary": "Find lowest CPO ad.", '
                '"evidence_backed_findings": ["ad_winner settled with 25 outcomes."], '
                '"hypotheses_and_open_questions": ["Test creative headline variation next."]}}'
            ),
        ),
    ]

    class FakeModels:
        def __init__(self) -> None:
            self.calls = 0

        def generate_content(self, **kwargs: Any) -> Any:
            resp = responses[self.calls]
            self.calls += 1
            return resp

    fake_client = SimpleNamespace(models=FakeModels())
    provider = GeminiLLMProvider(client=fake_client)

    step1 = provider.decide_next_step(
        case_id="synth_llm_1",
        available_tools=_approved_tools(),
        trace=[],
        context={"has_brief": False},
    )
    assert step1.action == "call_tool"
    assert step1.tool_request is not None
    assert step1.tool_request.tool_name == "get_client_brief"

    step2 = provider.decide_next_step(
        case_id="synth_llm_1",
        available_tools=_approved_tools(),
        trace=[],
        context={"has_brief": True},
    )
    assert step2.action == "call_tool"
    assert step2.tool_request is not None
    assert step2.tool_request.tool_name == "query_performance"

    step3 = provider.decide_next_step(
        case_id="synth_llm_1",
        available_tools=_approved_tools(),
        trace=[],
        context={"has_brief": True, "has_performance": True},
    )
    assert step3.action == "finalize"
    assert step3.interpretation is not None
    assert "Test creative headline variation next." in step3.interpretation.hypotheses_and_open_questions


@pytest.mark.parametrize(
    "bad_response",
    [
        # Unapproved / arbitrary tool
        SimpleNamespace(
            function_calls=[SimpleNamespace(name="run_shell_command", args={"cmd": "dir"})],
            text=None,
        ),
        # Disallowed argument attempting file path override
        SimpleNamespace(
            function_calls=[
                SimpleNamespace(
                    name="get_client_brief",
                    args={"case_id": "c1", "file_path": "/etc/passwd"},
                )
            ],
            text=None,
        ),
        # Malformed non-JSON text
        SimpleNamespace(function_calls=None, text="Not valid JSON"),
        # Empty response
        SimpleNamespace(function_calls=None, text=""),
        # Missing tool_request when action='call_tool'
        SimpleNamespace(function_calls=None, text='{"action": "call_tool"}'),
    ],
)
def test_gemini_provider_rejects_invalid_and_unsafe_responses(
    bad_response: SimpleNamespace,
) -> None:
    fake_client = SimpleNamespace(
        models=SimpleNamespace(generate_content=lambda **kwargs: bad_response)
    )
    provider = GeminiLLMProvider(client=fake_client)

    with pytest.raises(LLMResponseValidationError):
        provider.decide_next_step(
            case_id="c1",
            available_tools=_approved_tools(),
            trace=[],
            context={},
        )


def test_gemini_provider_wraps_api_errors_and_agent_falls_back_safely(
    tmp_path: Path,
) -> None:
    def raise_api_error(**kwargs: Any) -> Any:
        raise RuntimeError("Simulated 503 service unavailable")

    fake_client = SimpleNamespace(
        models=SimpleNamespace(generate_content=raise_api_error)
    )
    provider = GeminiLLMProvider(client=fake_client)

    with pytest.raises(LLMAPIError, match="Gemini API call failed"):
        provider.decide_next_step(
            case_id="synth_llm_1",
            available_tools=_approved_tools(),
            trace=[],
            context={},
        )

    briefs_csv = _synthetic_brief_csv(tmp_path)

    # With fallback_to_deterministic=True (default), agent safely executes deterministic flow
    agent = MarketingAgent(
        mode="llm",
        llm_provider=provider,
        fallback_to_deterministic=True,
        briefs_csv_path=briefs_csv,
    )
    result = agent.analyze_case("synth_llm_1", performance_data=_synthetic_perf_df())
    assert result.fallback_used is True
    assert result.fallback_reason is not None
    assert "Gemini API call failed" in result.fallback_reason
    assert result.status == "recommended"
    assert result.total_allocated_usd == 100.0
    assert result.unallocated_budget_usd == 0.0

    # With fallback_to_deterministic=False, error propagates
    strict_agent = MarketingAgent(
        mode="llm",
        llm_provider=provider,
        fallback_to_deterministic=False,
        briefs_csv_path=briefs_csv,
    )
    with pytest.raises(LLMAPIError):
        strict_agent.analyze_case("synth_llm_1", performance_data=_synthetic_perf_df())


def test_llm_cannot_override_deterministic_decision_engine(tmp_path: Path) -> None:
    class ScriptedProvider:
        def __init__(self) -> None:
            self.step = 0

        def decide_next_step(
            self,
            *,
            case_id: str,
            available_tools: list[ToolDefinition],
            trace: list[Any],
            context: dict[str, Any],
        ) -> LLMStepDecision:
            self.step += 1
            if self.step == 1:
                return LLMStepDecision(
                    action="call_tool",
                    tool_request=LLMToolRequest(
                        tool_name="get_client_brief",
                        arguments={"case_id": case_id},
                        reason="Fetch brief",
                    ),
                )
            if self.step == 2:
                return LLMStepDecision(
                    action="call_tool",
                    tool_request=LLMToolRequest(
                        tool_name="query_performance",
                        arguments={"campaign_id": context["campaign_id"]},
                        reason="Query perf",
                    ),
                )
            return LLMStepDecision(
                action="finalize",
                summary_note="LLM suggests allocating $9999 to ad_violator.",
                interpretation=LLMInterpretation(
                    question_summary="Cost per outcome optimization.",
                    evidence_backed_findings=["Queried performance for synth_camp_1."],
                    hypotheses_and_open_questions=["Consider running a creative follow-up test."],
                ),
            )

    briefs_csv = _synthetic_brief_csv(tmp_path)
    # Include an ad that violates <= 10% guardrail (15%)
    perf_df = pd.DataFrame(
        [
            {
                "campaign_id": "synth_camp_1",
                "ad_id": "ad_violator",
                "market": "TestCity",
                "metric": "synth_order",
                "status": "settled",
                "spend_usd": 100.0,
                "outcomes": 50.0,
                "secondary_metric": "synth_cancel_rate",
                "secondary_rate_pct": 15.0,
                "delivery_id": "del_bad",
                "as_of": "2026-08-19",
            }
        ]
    )

    agent = MarketingAgent(
        mode="llm",
        llm_provider=ScriptedProvider(),
        briefs_csv_path=briefs_csv,
    )
    res = agent.analyze_case("synth_llm_1", performance_data=perf_df)

    # Deterministic engine remains authoritative: 0 allocated, violator rejected!
    assert res.status == "no_eligible_candidates"
    assert res.total_allocated_usd == 0.0
    assert res.unallocated_budget_usd == 100.0
    assert [c.ad_id for c in res.rejected_options] == ["ad_violator"]
    assert "Consider running a creative follow-up test." in res.hypotheses_and_open_questions


def test_dotenv_loading_and_missing_key_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from agent.llm_provider import load_project_env

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    # Missing .env file returns False and falls back to deterministic
    missing_env = tmp_path / "missing.env"
    assert load_project_env(missing_env) is False
    fallback_agent = MarketingAgent.from_env(
        env_path=missing_env,
        briefs_csv_path=_synthetic_brief_csv(tmp_path),
    )
    assert fallback_agent.mode == "deterministic"
    assert fallback_agent.llm_provider is None

    # Empty key in .env falls back to deterministic
    empty_env = tmp_path / "empty.env"
    empty_env.write_text('GEMINI_API_KEY=""\nGEMINI_MODEL=gemini-2.5-flash\n', encoding="utf-8")
    empty_agent = MarketingAgent.from_env(
        env_path=empty_env,
        briefs_csv_path=_synthetic_brief_csv(tmp_path),
    )
    assert empty_agent.mode == "deterministic"
    assert empty_agent.llm_provider is None

    # Valid synthetic .env populates GEMINI_API_KEY and GEMINI_MODEL without exposing key
    valid_env = tmp_path / ".env"
    synthetic_key = "synth-dotenv-key-99999"
    valid_env.write_text(
        f"GEMINI_API_KEY={synthetic_key}\nGEMINI_MODEL=gemini-2.5-pro\n",
        encoding="utf-8",
    )
    llm_agent = MarketingAgent.from_env(
        env_path=valid_env,
        briefs_csv_path=_synthetic_brief_csv(tmp_path),
    )
    assert llm_agent.mode == "llm"
    assert isinstance(llm_agent.llm_provider, GeminiLLMProvider)
    assert llm_agent.llm_provider.model == "gemini-2.5-pro"
    assert synthetic_key not in repr(llm_agent.llm_provider)


def test_manual_gemini_check_error_classification_and_redaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google.genai import errors as genai_errors

    from evaluator.manual_gemini_check import _classify_api_error, _redact_secrets

    secret = "fake-secret-token-xyz"
    monkeypatch.setenv("GEMINI_API_KEY", secret)
    assert secret not in _redact_secrets(f"Failure with key {secret}")

    quota_exc = LLMAPIError("wrapped")
    quota_exc.__cause__ = genai_errors.ClientError(
        429, {"error": {"message": "Quota exceeded for RESOURCE_EXHAUSTED"}}
    )
    cat, _ = _classify_api_error(quota_exc)
    assert cat == "quota_error"

    auth_exc = LLMAPIError("wrapped")
    auth_exc.__cause__ = genai_errors.ClientError(
        403, {"error": {"message": f"API_KEY_INVALID for {secret}"}}
    )
    cat, msg = _classify_api_error(auth_exc)
    assert cat == "invalid_api_key"
    assert secret not in msg

    model_exc = LLMAPIError("wrapped")
    model_exc.__cause__ = genai_errors.ClientError(
        404, {"error": {"message": "Model models/bad-model is not found"}}
    )
    cat, _ = _classify_api_error(model_exc)
    assert cat == "unavailable_model"

    net_exc = LLMAPIError("wrapped")
    net_exc.__cause__ = OSError("getaddrinfo failed")
    cat, _ = _classify_api_error(net_exc)
    assert cat == "network_error"


def test_generate_text_returns_text_or_rejects_empty() -> None:
    ok_client = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda **kwargs: SimpleNamespace(text="  Connected.  ")
        )
    )
    provider = GeminiLLMProvider(client=ok_client)
    assert provider.generate_text("Say connected.") == "Connected."

    empty_client = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda **kwargs: SimpleNamespace(text="   ")
        )
    )
    empty_provider = GeminiLLMProvider(client=empty_client)
    with pytest.raises(LLMResponseValidationError, match="empty text response"):
        empty_provider.generate_text("Say connected.")


def test_llm_narrower_empty_performance_query_does_not_overwrite_broader_results(
    tmp_path: Path,
) -> None:
    class ProbeProvider:
        def __init__(self) -> None:
            self.step = 0

        def decide_next_step(
            self,
            *,
            case_id: str,
            available_tools: list[ToolDefinition],
            trace: list[Any],
            context: dict[str, Any],
        ) -> LLMStepDecision:
            self.step += 1
            if self.step == 1:
                return LLMStepDecision(
                    action="call_tool",
                    tool_request=LLMToolRequest(
                        tool_name="get_client_brief",
                        arguments={"case_id": case_id},
                    ),
                )
            if self.step == 2:
                return LLMStepDecision(
                    action="call_tool",
                    tool_request=LLMToolRequest(
                        tool_name="query_performance",
                        arguments={"campaign_id": context["campaign_id"]},
                    ),
                )
            if self.step == 3:
                # Narrower probe matching 0 rows must not erase Step 2 evidence
                return LLMStepDecision(
                    action="call_tool",
                    tool_request=LLMToolRequest(
                        tool_name="query_performance",
                        arguments={"campaign_id": context["campaign_id"], "market": "Nonexistent"},
                    ),
                )
            return LLMStepDecision(action="finalize")

    briefs_csv = _synthetic_brief_csv(tmp_path)
    agent = MarketingAgent(
        mode="llm",
        llm_provider=ProbeProvider(),
        briefs_csv_path=briefs_csv,
    )
    res = agent.analyze_case("synth_llm_1", performance_data=_synthetic_perf_df())
    assert res.status == "recommended"
    assert res.total_allocated_usd == 100.0
    assert [c.ad_id for c in res.eligible_options] == ["ad_winner"]
