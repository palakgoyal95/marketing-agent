"""Synthetic unit tests for agent.decision_engine.

All performance fixtures here are synthetic and strictly for unit testing.
"""

from __future__ import annotations

import pytest

from agent.brief_tool import ClientBrief, get_client_brief
from agent.decision_engine import (
    DecisionReport,
    evaluate_candidates,
    generate_budget_plan,
    generate_decision_report,
    rank_candidates,
    run_decision_pipeline,
    validate_secondary_constraint,
)
from agent.performance_tool import (
    EvidenceUnavailable,
    PerformanceRecord,
    query_performance,
)


def _synthetic_brief(**overrides: object) -> ClientBrief:
    data: dict[str, object] = {
        "case_id": "synth_case_1",
        "campaign_id": "synth_camp_1",
        "question": "Synthetic decision question",
        "as_of": "2026-06-20",
        "decision_deadline": "2026-06-23",
        "budget_usd": 150.0,
        "objective": "cost_per_outcome",
        "success_event": "synth_conversion",
        "outcome_value_usd": None,
        "incentive_cost_usd": None,
        "secondary_metric": "synth_cancel_rate",
        "secondary_operator": "<=",
        "secondary_limit_pct": 10.0,
    }
    data.update(overrides)
    return ClientBrief(**data)


def _synthetic_record(**overrides: object) -> PerformanceRecord:
    data: dict[str, object] = {
        "campaign_id": "synth_camp_1",
        "ad_id": "synth_ad_1",
        "market": "TestMarket",
        "metric": "synth_conversion",
        "status": "settled",
        "spend_usd": 100.0,
        "outcomes": 10.0,
        "secondary_metric": "synth_cancel_rate",
        "secondary_rate_pct": 5.0,
        "delivery_id": "del_1",
        "as_of": "2026-06-19",
    }
    data.update(overrides)
    return PerformanceRecord(**data)


def test_real_brief_with_unavailable_performance_returns_evidence_insufficient() -> None:
    brief = get_client_brief("case_36")
    assert brief is not None

    perf = query_performance(brief.campaign_id)
    assert isinstance(perf, EvidenceUnavailable)

    report = run_decision_pipeline(brief, perf)
    assert isinstance(report, DecisionReport)
    assert report.decision_status == "evidence_insufficient"
    assert report.total_allocated_usd == 0.0
    assert report.unallocated_budget_usd == float(brief.budget_usd)
    assert report.recommended_allocations == []
    assert report.what_evidence_could_change_decision


def test_cost_per_outcome_ranking_and_budget_reconciliation() -> None:
    brief = _synthetic_brief(objective="cost_per_outcome", budget_usd=150.0)
    records = [
        _synthetic_record(ad_id="ad_expensive", spend_usd=100.0, outcomes=10.0),  # $10 CPO
        _synthetic_record(ad_id="ad_efficient", spend_usd=100.0, outcomes=25.0),  # $4 CPO
    ]

    evaluation = evaluate_candidates(brief, records)
    ranked = rank_candidates(brief, evaluation)
    plan = generate_budget_plan(brief, ranked)
    report = generate_decision_report(brief, plan)

    assert [c.ad_id for c in ranked.ranked_candidates] == [
        "ad_efficient",
        "ad_expensive",
    ]
    assert report.decision_status == "recommended"
    assert len(report.recommended_allocations) == 2
    assert report.recommended_allocations[0].ad_id == "ad_efficient"
    assert report.recommended_allocations[0].allocated_usd == 100.0
    assert report.recommended_allocations[1].ad_id == "ad_expensive"
    assert report.recommended_allocations[1].allocated_usd == 50.0
    assert report.total_allocated_usd == 150.0
    assert report.unallocated_budget_usd == 0.0
    assert (
        report.total_allocated_usd + report.unallocated_budget_usd
        == report.budget_usd
    )


def test_net_value_objective_with_and_without_incentive_and_missing_value() -> None:
    brief = _synthetic_brief(
        objective="net_value",
        budget_usd=120.0,
        outcome_value_usd=25.0,
        incentive_cost_usd=5.0,
    )
    records = [
        # net = 10 * (25 - 5) - 100 = +100
        _synthetic_record(ad_id="ad_profitable", spend_usd=100.0, outcomes=10.0),
        # net = 3 * (25 - 5) - 100 = -40 (unprofitable -> should get $0)
        _synthetic_record(ad_id="ad_losing", spend_usd=100.0, outcomes=3.0),
    ]

    report = run_decision_pipeline(brief, records)
    assert report.decision_status == "partial_allocation"
    assert len(report.recommended_allocations) == 1
    assert report.recommended_allocations[0].ad_id == "ad_profitable"
    assert report.recommended_allocations[0].allocated_usd == 100.0
    assert report.unallocated_budget_usd == 20.0

    # Missing outcome_value_usd -> must NOT invent monetary value
    missing_val_brief = _synthetic_brief(
        objective="net_value",
        budget_usd=120.0,
        outcome_value_usd=None,
    )
    missing_report = run_decision_pipeline(missing_val_brief, records)
    assert missing_report.decision_status == "evidence_insufficient"
    assert missing_report.total_allocated_usd == 0.0
    assert missing_report.unallocated_budget_usd == 120.0
    assert len(missing_report.unproven_candidates) == 2


def test_max_confirmed_outcomes_and_complete_block_booking() -> None:
    brief = _synthetic_brief(
        objective="max_confirmed_outcomes",
        budget_usd=160.0,
    )
    records = [
        _synthetic_record(ad_id="ad_low", spend_usd=120.0, outcomes=12.0),
        _synthetic_record(ad_id="ad_high", spend_usd=120.0, outcomes=18.0),
    ]

    # Complete block booking: block costs 110 -> only one complete block fits in 160
    report = run_decision_pipeline(
        brief,
        records,
        block_sizes={"ad_high": 110.0, "ad_low": 100.0},
    )
    assert report.decision_status == "partial_allocation"
    assert len(report.recommended_allocations) == 1
    assert report.recommended_allocations[0].ad_id == "ad_high"
    assert report.recommended_allocations[0].allocated_usd == 110.0
    assert report.unallocated_budget_usd == 50.0
    assert (
        report.total_allocated_usd + report.unallocated_budget_usd
        == report.budget_usd
    )


@pytest.mark.parametrize(
    ("operator", "limit_pct", "observed_pct", "expected_pass"),
    [
        ("<=", 10.0, 10.0, True),
        ("<=", 10.0, 10.1, False),
        (">=", 88.0, 88.0, True),
        (">=", 88.0, 87.9, False),
        ("<", 5.0, 4.9, True),
        (">", 5.0, 5.0, False),
        ("==", 8.0, 8.0, True),
        ("!=", 0.0, 1.0, True),
    ],
)
def test_secondary_constraint_operators(
    operator: str,
    limit_pct: float,
    observed_pct: float,
    expected_pass: bool,
) -> None:
    brief = _synthetic_brief(
        secondary_operator=operator,
        secondary_limit_pct=limit_pct,
    )
    record = _synthetic_record(secondary_rate_pct=observed_pct)
    res = validate_secondary_constraint(record, brief)
    assert res.passed is expected_pass


def test_distinguishes_eligible_ineligible_unproven_and_pending_candidates() -> None:
    brief = _synthetic_brief(budget_usd=200.0, secondary_operator="<=", secondary_limit_pct=8.0)
    records = [
        _synthetic_record(ad_id="ad_ok", spend_usd=100.0, outcomes=20.0, secondary_rate_pct=4.0),
        _synthetic_record(ad_id="ad_violates_guardrail", secondary_rate_pct=12.0),
        _synthetic_record(ad_id="ad_wrong_event", metric="other_event"),
        _synthetic_record(ad_id="ad_pending", status="pending", outcomes=None),
        _synthetic_record(ad_id="ad_missing_rate", secondary_rate_pct=None),
    ]

    report = run_decision_pipeline(brief, records)
    assert [c.ad_id for c in report.eligible_candidates] == ["ad_ok"]
    assert {c.ad_id for c in report.rejected_candidates} == {
        "ad_violates_guardrail",
        "ad_wrong_event",
    }
    assert [c.ad_id for c in report.pending_candidates] == ["ad_pending"]
    assert [c.ad_id for c in report.unproven_candidates] == ["ad_missing_rate"]

    # Budget is only allocated to ad_ok up to its evidenced capacity ($100); remainder unallocated
    assert report.total_allocated_usd == 100.0
    assert report.unallocated_budget_usd == 100.0
    assert report.decision_status == "partial_allocation"


def test_incomparable_measurement_periods_block_ranking_and_allocation() -> None:
    brief = _synthetic_brief(as_of="2026-06-25", budget_usd=100.0)
    records = [
        _synthetic_record(ad_id="ad_early", as_of="2026-05-01"),
        _synthetic_record(ad_id="ad_late", as_of="2026-06-15"),
    ]

    report = run_decision_pipeline(brief, records)
    assert report.decision_status == "evidence_insufficient"
    assert report.eligible_candidates == []
    assert len(report.unproven_candidates) == 2
    assert report.total_allocated_usd == 0.0
    assert report.unallocated_budget_usd == 100.0


def test_post_cutoff_record_rejected_and_zero_eligible_allocates_zero() -> None:
    brief = _synthetic_brief(as_of="2026-06-15", budget_usd=135.0)
    records = [
        _synthetic_record(ad_id="ad_future", as_of="2026-06-20"),
        _synthetic_record(ad_id="ad_violating", secondary_rate_pct=25.0),
    ]

    report = run_decision_pipeline(brief, records)
    assert report.decision_status == "no_eligible_candidates"
    assert report.eligible_candidates == []
    assert len(report.rejected_candidates) == 2
    assert report.recommended_allocations == []
    assert report.total_allocated_usd == 0.0
    assert report.unallocated_budget_usd == 135.0
