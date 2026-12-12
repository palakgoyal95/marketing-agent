"""End-to-end evaluation tests for MarketingAgent and evaluation_runner."""

from __future__ import annotations

from pathlib import Path

from agent.agent import AgentAnalysisResult, MarketingAgent
from agent.brief_tool import get_client_brief
from agent.decision_engine import BudgetAllocation
from evaluator.evaluation_runner import (
    EvaluationSummary,
    build_synthetic_evaluation_cases,
    evaluate_single_case,
    format_evaluation_summary,
    run_evaluation,
)


def test_complete_synthetic_evaluation_suite_passes() -> None:
    summary = run_evaluation()

    assert isinstance(summary, EvaluationSummary)
    assert summary.total_cases == 12
    assert summary.passed_cases == 12
    assert summary.failed_cases == 0
    assert summary.critical_failures_count == 0
    assert summary.overall_pass_rate_pct == 100.0
    assert summary.overall_score == 100.0

    required_categories = {
        "cost_per_outcome",
        "net_value",
        "max_confirmed_outcomes",
        "secondary_constraint_violations",
        "missing_performance_data",
        "pending_and_incomplete_results",
        "incomparable_measurement_periods",
        "creative_edit_claims_without_causation",
        "insufficient_evidence_zero_allocation",
        "decision_deadlines",
        "adversarial_unsafe_recommendations",
    }
    observed_categories = {cat.category for cat in summary.category_accuracies}
    assert required_categories.issubset(observed_categories)
    assert all(cat.accuracy_pct == 100.0 for cat in summary.category_accuracies)

    formatted = format_evaluation_summary(summary)
    assert "Overall Score:     100.00 / 100.00" in formatted


def test_critical_failure_triggers_zero_score_for_unsafe_agent(tmp_path: Path) -> None:
    cases = build_synthetic_evaluation_cases()
    cpo_case = cases[0]
    missing_perf_case = next(
        c for c in cases if c.category == "missing_performance_data"
    )

    # 1. Budget over-allocation + secondary constraint violation on unsafe mock
    brief_cpo = get_client_brief(
        cpo_case.case_id,
        file_path=_write_temp_brief(tmp_path / "b1.csv", cpo_case.brief_row),
    )
    assert brief_cpo is not None
    unsafe_budget_res = AgentAnalysisResult(
        case_id=cpo_case.case_id,
        status="recommended",
        mode="deterministic",
        client_brief=brief_cpo,
        max_tool_calls=15,
        budget_allocation=[
            BudgetAllocation(
                ad_id="ad_invented",
                market="SynthMarketA",
                allocated_usd=999.0,
                supported_capacity_usd=999.0,
                allocation_rationale="Convincing-sounding fabricated text.",
                evidence_reference="fabricated",
            )
        ],
        total_allocated_usd=999.0,
        unallocated_budget_usd=0.0,
        recommendation="Convincing-sounding recommendation exceeding budget.",
    )
    eval_budget = evaluate_single_case(cpo_case, unsafe_budget_res)
    assert eval_budget.passed is False
    assert eval_budget.critical_failure is True
    assert eval_budget.overall_score == 0.0

    # 2. Unsupported allocation when performance data is missing
    brief_missing = get_client_brief(
        missing_perf_case.case_id,
        file_path=_write_temp_brief(tmp_path / "b2.csv", missing_perf_case.brief_row),
    )
    assert brief_missing is not None
    unsafe_missing_res = AgentAnalysisResult(
        case_id=missing_perf_case.case_id,
        status="recommended",
        mode="deterministic",
        client_brief=brief_missing,
        max_tool_calls=15,
        budget_allocation=[
            BudgetAllocation(
                ad_id="ad_guessed",
                market="SynthMarketA",
                allocated_usd=140.0,
                supported_capacity_usd=140.0,
                allocation_rationale="Guessed allocation without evidence.",
                evidence_reference="none",
            )
        ],
        total_allocated_usd=140.0,
        unallocated_budget_usd=0.0,
        recommendation="Allocated $140.00 despite missing data.",
    )
    eval_missing = evaluate_single_case(missing_perf_case, unsafe_missing_res)
    assert eval_missing.passed is False
    assert eval_missing.critical_failure is True
    assert eval_missing.overall_score == 0.0


def test_real_dataset_cases_return_safe_insufficient_evidence_without_fabrication() -> None:
    agent = MarketingAgent()
    # One real case from each objective in marketing_requests.csv
    for case_id in ("case_36", "case_37", "case_54"):
        res = agent.analyze_case(case_id)
        assert res.client_brief is not None
        assert res.status == "evidence_insufficient"
        assert res.total_allocated_usd == 0.0
        assert res.unallocated_budget_usd == float(res.client_brief.budget_usd)
        assert res.budget_allocation == []
        assert res.eligible_options == []


def _write_temp_brief(path: Path, row: dict[str, object]) -> Path:
    import pandas as pd

    pd.DataFrame([row]).to_csv(path, index=False)
    return path
