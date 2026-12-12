"""Synthetic unit tests for agent.comparison_tool.

All fixtures here are synthetic and strictly for unit testing.
"""

from __future__ import annotations

import pandas as pd

from agent.brief_tool import ClientBrief
from agent.comparison_tool import (
    AdComparisonResult,
    CreativePerformanceComparisonResult,
    EvidenceReport,
    MarketComparisonResult,
    NextTestRecommendation,
    build_evidence_report,
    compare_ads,
    compare_creative_performance,
    compare_markets,
    suggest_next_test,
)
from agent.creative_tool import (
    EvidenceUnavailable as CreativeEvidenceUnavailable,
    compare_creative_versions,
)
from agent.performance_tool import (
    EvidenceUnavailable as PerfEvidenceUnavailable,
    PerformanceRecord,
)


def _synthetic_brief(**overrides: object) -> ClientBrief:
    data: dict[str, object] = {
        "case_id": "synth_case_1",
        "campaign_id": "synth_camp_1",
        "question": "Which ad should receive budget?",
        "as_of": "2026-08-20",
        "decision_deadline": "2026-08-25",
        "budget_usd": 140.0,
        "objective": "cost_per_outcome",
        "success_event": "synth_order",
        "outcome_value_usd": None,
        "incentive_cost_usd": None,
        "secondary_metric": "synth_cancel_rate",
        "secondary_operator": "<=",
        "secondary_limit_pct": 10.0,
    }
    data.update(overrides)
    return ClientBrief(**data)


def _synthetic_perf(**overrides: object) -> PerformanceRecord:
    data: dict[str, object] = {
        "campaign_id": "synth_camp_1",
        "ad_id": "synth_ad_1",
        "market": "TestCity",
        "metric": "synth_order",
        "status": "settled",
        "spend_usd": 100.0,
        "outcomes": 20.0,
        "secondary_metric": "synth_cancel_rate",
        "secondary_rate_pct": 4.0,
        "delivery_id": "synth_del_1",
        "as_of": "2026-08-19",
    }
    data.update(overrides)
    return PerformanceRecord(**data)


def test_compatible_ad_and_market_comparisons_and_provenance() -> None:
    brief = _synthetic_brief()
    records = [
        _synthetic_perf(ad_id="ad_a", spend_usd=100.0, outcomes=10.0, delivery_id="del_a"),
        _synthetic_perf(ad_id="ad_b", spend_usd=100.0, outcomes=25.0, delivery_id="del_b"),
    ]

    ad_cmp = compare_ads(brief, records)
    assert isinstance(ad_cmp, AdComparisonResult)
    assert ad_cmp.status == "comparable"
    assert ad_cmp.comparable is True
    assert ad_cmp.ranked_ad_ids == ["ad_b", "ad_a"]
    assert len(ad_cmp.observed_facts) == 2
    assert len(ad_cmp.calculated_metrics) == 2
    assert any("delivery=del_a" in sid for sid in ad_cmp.source_identifiers)
    assert any("delivery=del_b" in sid for sid in ad_cmp.source_identifiers)
    assert ad_cmp.next_test is None

    market_records = [
        _synthetic_perf(market="MarketNorth", spend_usd=100.0, outcomes=10.0, delivery_id="del_n"),
        _synthetic_perf(market="MarketSouth", spend_usd=100.0, outcomes=20.0, delivery_id="del_s"),
    ]
    mkt_cmp = compare_markets(market_records)
    assert isinstance(mkt_cmp, MarketComparisonResult)
    assert mkt_cmp.status == "comparable"
    assert mkt_cmp.comparable is True
    assert mkt_cmp.ranked_markets == ["MarketSouth", "MarketNorth"]
    assert len(mkt_cmp.source_identifiers) == 2


def test_incompatible_metrics_and_periods_block_comparison() -> None:
    brief = _synthetic_brief()
    bad_metric_records = [
        _synthetic_perf(ad_id="ad_1", metric="synth_order"),
        _synthetic_perf(ad_id="ad_2", metric="different_event"),
    ]
    ad_cmp = compare_ads(brief, bad_metric_records)
    assert ad_cmp.comparable is False
    assert ad_cmp.status in ("inconclusive", "incompatible")
    assert len(ad_cmp.incompatibility_reasons) == 1
    assert ad_cmp.next_test is not None

    diff_period_records = [
        _synthetic_perf(ad_id="ad_1", as_of="2026-07-01"),
        _synthetic_perf(ad_id="ad_2", as_of="2026-08-10"),
    ]
    period_cmp = compare_ads(brief, diff_period_records)
    assert period_cmp.comparable is False
    assert period_cmp.status == "incompatible"
    assert any("Incomparable measurement periods" in r for r in period_cmp.incompatibility_reasons)

    mkt_incompat = compare_markets(
        [
            _synthetic_perf(market="M1", metric="clicks"),
            _synthetic_perf(market="M2", metric="purchases"),
        ]
    )
    assert mkt_incompat.comparable is False
    assert mkt_incompat.status == "incompatible"
    assert mkt_incompat.ranked_markets == []


def test_incomplete_and_pending_results_identified() -> None:
    brief = _synthetic_brief()
    records = [
        _synthetic_perf(ad_id="ad_settled", spend_usd=100.0, outcomes=20.0),
        _synthetic_perf(ad_id="ad_pending", status="pending", outcomes=None),
    ]

    ad_cmp = compare_ads(brief, records)
    assert ad_cmp.comparable is False
    assert ad_cmp.status == "inconclusive"
    assert len(ad_cmp.incomplete_or_pending_notes) >= 1
    pending_calc = next(m for m in ad_cmp.calculated_metrics if m.entity_id == "ad_pending")
    assert pending_calc.cost_per_outcome is None
    assert ad_cmp.next_test is not None

    mkt_cmp = compare_markets(
        [
            _synthetic_perf(market="M1", status="settled"),
            _synthetic_perf(market="M2", status="pending", outcomes=None),
        ]
    )
    assert mkt_cmp.comparable is False
    assert mkt_cmp.status == "inconclusive"
    assert any("M2" in note for note in mkt_cmp.incomplete_or_pending_notes)


def test_creative_performance_comparison_never_claims_before_after_causation() -> None:
    creative_df = pd.DataFrame(
        [
            {
                "campaign_id": "synth_camp_1",
                "ad_id": "synth_ad_1",
                "creative_version_id": "v1",
                "creative_type": "image",
                "headline": "Before Headline",
                "primary_text": "Copy",
                "description": "Desc",
                "media_path": None,
                "change_description": "Baseline",
                "created_at": "2026-08-01",
            },
            {
                "campaign_id": "synth_camp_1",
                "ad_id": "synth_ad_1",
                "creative_version_id": "v2",
                "creative_type": "image",
                "headline": "After Headline",
                "primary_text": "Copy",
                "description": "Desc",
                "media_path": None,
                "change_description": "Edited headline",
                "created_at": "2026-08-10",
            },
        ]
    )
    creative_cmp = compare_creative_versions("synth_ad_1", "v1", "v2", data=creative_df)

    # Sequential before-and-after snapshots
    perf_records = [
        _synthetic_perf(ad_id="synth_ad_1", as_of="2026-08-05", outcomes=10.0, delivery_id="del_before"),
        _synthetic_perf(ad_id="synth_ad_1", as_of="2026-08-15", outcomes=20.0, delivery_id="del_after"),
    ]

    cp_res = compare_creative_performance(creative_cmp, perf_records)
    assert isinstance(cp_res, CreativePerformanceComparisonResult)
    assert cp_res.causation_proven is False
    assert "headline" in cp_res.field_diffs
    assert len(cp_res.observed_facts) == 2
    assert any("before-and-after" in rec.lower() for rec in cp_res.recommendations)
    assert any("creative_ad=synth_ad_1" in sid for sid in cp_res.source_identifiers)
    assert any("delivery=del_after" in sid for sid in cp_res.source_identifiers)


def test_missing_datasets_return_evidence_unavailable_and_build_report() -> None:
    brief = _synthetic_brief()
    perf_unavail = PerfEvidenceUnavailable(reason="No external performance CSV.")
    creative_unavail = CreativeEvidenceUnavailable(reason="No external creative CSV.")

    ad_cmp = compare_ads(brief, perf_unavail)
    assert ad_cmp.status == "evidence_unavailable"
    assert ad_cmp.comparable is False
    assert ad_cmp.next_test is not None

    mkt_cmp = compare_markets(perf_unavail)
    assert mkt_cmp.status == "evidence_unavailable"
    assert mkt_cmp.comparable is False

    cp_cmp = compare_creative_performance(creative_unavail, perf_unavail)
    assert cp_cmp.status == "evidence_unavailable"
    assert cp_cmp.causation_proven is False

    report = build_evidence_report(brief, [ad_cmp, mkt_cmp, cp_cmp])
    assert isinstance(report, EvidenceReport)
    assert report.overall_status == "evidence_unavailable"
    assert report.next_test_suggestion is not None
    assert report.next_test_suggestion.primary_metric == brief.success_event
    assert brief.secondary_metric in report.next_test_suggestion.guardrail_metric


def test_suggest_next_test_and_build_evidence_report_on_mixed_comparisons() -> None:
    brief = _synthetic_brief(objective="net_value", budget_usd=175.0)
    next_test = suggest_next_test(brief, "Only single-arm data available.")

    assert isinstance(next_test, NextTestRecommendation)
    assert next_test.campaign_id == brief.campaign_id
    assert next_test.primary_metric == brief.success_event
    assert "$175.00" in next_test.budget_note
    assert brief.decision_deadline in " ".join(next_test.measurement_requirements)

    empty_report = build_evidence_report(brief, None)
    assert empty_report.overall_status == "evidence_unavailable"
    assert empty_report.next_test_suggestion is not None
