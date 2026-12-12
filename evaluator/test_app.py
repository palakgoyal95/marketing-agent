"""In-process UI integration tests for app.py using Streamlit AppTest."""

from __future__ import annotations

from pathlib import Path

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
