"""In-process UI integration tests for app.py using Streamlit AppTest."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_dashboard_initial_load_overview_and_explorer() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()

    assert not at.exception
    metric_labels = {m.label: m.value for m in at.metric}
    assert metric_labels["Total decision requests"] == "500"
    assert metric_labels["Total campaigns"] == "30"
    assert metric_labels["Client objectives"] == "3"
    assert metric_labels["Schema validation"] == "Passed"
    assert at.session_state["selected_case_id"] == "case_36"


def test_dashboard_filter_and_analyze_case() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    assert not at.exception

    # Filter by objective and search for case_67
    at.selectbox(key="objective_filter").select("net_value").run()
    at.text_input(key="case_search_input").set_value("case_67").run()
    assert not at.exception
    assert at.session_state["selected_case_id"] == "case_67"

    # Click inline Analyze button
    at.button(key="analyze_case_inline").click().run()
    assert not at.exception

    result = at.session_state["analysis_result"]
    assert result.case_id == "case_67"
    assert result.status == "evidence_insufficient"
    assert result.total_allocated_usd == 0.0
    assert result.unallocated_budget_usd == 155.0

    metric_labels = {m.label: m.value for m in at.metric}
    assert metric_labels["Recommended allocation"] == "$0.00"
    assert metric_labels["Unallocated budget"] == "$155.00"


def test_dashboard_run_synthetic_evaluation_suite() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    assert not at.exception

    at.button(key="run_eval_inline").click().run()
    assert not at.exception

    summary = at.session_state["evaluation_summary"]
    assert summary.total_cases == 12
    assert summary.passed_cases == 12
    assert summary.critical_failures_count == 0
    assert summary.overall_score == 100.0

    metric_labels = {m.label: m.value for m in at.metric}
    assert metric_labels["Total synthetic cases"] == "12"
    assert metric_labels["Passed cases"] == "12"
    assert metric_labels["Critical failures"] == "0"
    assert metric_labels["Overall score"] == "100.00%"


def test_dashboard_explains_evidence_insufficient_and_inconclusive_comparison(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    assert not at.exception

    # Default case_36 analyzed in deterministic mode
    at.button(key="analyze_case_inline").click().run()
    assert not at.exception

    result = at.session_state["analysis_result"]
    assert result.mode == "deterministic"
    assert result.fallback_used is False
    assert result.status == "evidence_insufficient"
    assert result.evidence_summary is not None
    assert result.evidence_summary.overall_status == "inconclusive"

    warning_texts = [w.value for w in at.warning]
    assert any("Insufficient settled evidence" in msg for msg in warning_texts)
    assert any("inconclusive" in msg.lower() for msg in warning_texts)
    assert any("Deterministic fallback active" not in msg for msg in warning_texts)

    # Clear incomplete/pending explanations are rendered in the tabs
    markdown_texts = "\n".join(m.value for m in at.markdown)
    assert "Incomplete or pending evidence" in markdown_texts
    assert "Recommended next measurable experiment" in markdown_texts


def test_dashboard_distinguishes_llm_mode_and_429_deterministic_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import patch

    import agent.agent as agent_mod
    import agent.llm_provider as llm_mod
    from agent.llm_provider import LLMStepDecision, LLMToolRequest

    secret = "AIzaDashboardSecret999999999999"
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    class OkLLMProvider:
        def decide_next_step(self, **kwargs: object) -> LLMStepDecision:
            ctx = kwargs["context"]
            assert isinstance(ctx, dict)
            if not ctx["has_brief"]:
                return LLMStepDecision(
                    action="call_tool",
                    tool_request=LLMToolRequest(
                        tool_name="get_client_brief",
                        arguments={"case_id": str(kwargs["case_id"])},
                    ),
                )
            if not ctx["has_performance"]:
                return LLMStepDecision(
                    action="call_tool",
                    tool_request=LLMToolRequest(
                        tool_name="query_performance",
                        arguments={"campaign_id": str(ctx["campaign_id"])},
                    ),
                )
            return LLMStepDecision(action="finalize")

    # Case 1: Active LLM mode via Streamlit Secrets without exposing secrets
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.secrets["GEMINI_API_KEY"] = secret
    at.secrets["GEMINI_MODEL"] = "gemini-3.5-flash-lite"
    at.run()
    assert not at.exception

    at.segmented_control(key="orchestration_mode").set_value("Auto (env LLM)").run()
    assert not at.exception
    sidebar_captions = "\n".join(c.value for c in at.sidebar.caption)
    assert "gemini-3.5-flash-lite" in sidebar_captions
    assert secret not in sidebar_captions

    with patch.object(
        agent_mod,
        "resolve_optional_llm_provider",
        return_value=(OkLLMProvider(), None),
    ):
        at.button(key="analyze_case_inline").click().run()
    assert not at.exception

    llm_res = at.session_state["analysis_result"]
    assert llm_res.mode == "llm"
    assert llm_res.fallback_used is False
    markdown_after_llm = "\n".join(m.value for m in at.markdown)
    assert "LLM mode (Gemini)" in markdown_after_llm
    assert "Deterministic fallback" not in markdown_after_llm

    # Case 2: Runtime 429 triggers deterministic fallback and clearly notifies UI without secret leak
    class RateLimitSDKError(RuntimeError):
        code = 429

    def raise_429(**kwargs: object) -> object:
        raise RateLimitSDKError(f"429 RESOURCE_EXHAUSTED for ?key={secret}")

    failing_provider = llm_mod.GeminiLLMProvider(
        model="gemini-3.5-flash-lite",
        client=SimpleNamespace(models=SimpleNamespace(generate_content=raise_429)),
    )
    with patch.object(
        agent_mod,
        "resolve_optional_llm_provider",
        return_value=(failing_provider, None),
    ):
        at.button(key="analyze_case_inline").click().run()
    assert not at.exception

    fb_res = at.session_state["analysis_result"]
    assert fb_res.mode == "deterministic"
    assert fb_res.fallback_used is True
    assert fb_res.fallback_reason is not None
    assert "429" in fb_res.fallback_reason
    assert secret not in fb_res.fallback_reason

    markdown_after_fb = "\n".join(m.value for m in at.markdown)
    assert "Deterministic fallback" in markdown_after_fb
    assert "LLM mode (Gemini)" not in markdown_after_fb
    warnings_after = "\n".join(w.value for w in at.warning)
    assert "429 rate limit" in warnings_after
    assert secret not in warnings_after


def test_dashboard_renders_comprehensive_sample_benchmark_metrics() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=90).run()
    assert not at.exception

    at.button(key="run_sample_bench_btn").click().run()
    assert not at.exception

    summary = at.session_state["sample_benchmark_summary"]
    assert summary.total_cases == 37
    assert summary.strict_exact_match_cases == 0
    assert summary.objective_correct_cases == 37
    assert summary.secondary_constraint_compliant_cases == 37

    metric_labels = {m.label: m.value for m in at.metric}
    assert metric_labels["Benchmark cases"] == "37"
    assert metric_labels["Budget safe"] == "37"
    assert metric_labels["Objective correct"] == "37"
    assert metric_labels["Constraint compliant"] == "37"
    assert metric_labels["Allocation plan match"] == "2/37"
    assert metric_labels["Strict exact match"] == "0/37"


def test_saas_layout_executive_kpis_charts_and_section_navigation() -> None:
    from ui_components import SECTION_OPTIONS

    at = AppTest.from_file(APP_PATH, default_timeout=25).run()
    assert not at.exception

    # Executive overview KPIs + dataset integrity metrics present on initial load
    metric_labels = {m.label: m.value for m in at.metric}
    assert metric_labels["Total Budget"] == "$125.00"
    assert metric_labels["Allocated Budget"] == "$0.00"
    assert metric_labels["Unallocated Budget"] == "$125.00"
    assert metric_labels["Campaigns Analyzed"] == "30"
    assert metric_labels["Evidence Confidence"] == "Delivery-only"

    # ECharts budget allocation donut + objective + top campaigns charts rendered
    assert len(at.echarts_chart) >= 3

    # Sidebar section navigation isolates dedicated views cleanly without errors
    at.radio(key="active_section").set_value(SECTION_OPTIONS[3]).run()
    assert not at.exception
    markdown_text = "\n".join(m.value for m in at.markdown)
    assert "evidence.sqlite" in markdown_text

    at.radio(key="active_section").set_value(SECTION_OPTIONS[0]).run()
    assert not at.exception
