"""Synthetic unit tests for agent.performance_tool.

All fixtures here are synthetic and strictly for unit testing—never real campaign evidence.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from agent import performance_tool
from agent.performance_tool import (
    PERFORMANCE_SCHEMA,
    REQUIRED_PERFORMANCE_COLUMNS,
    EvidenceUnavailable,
    PerformanceQueryResult,
    get_performance_summary,
    load_performance_data,
    query_performance,
    validate_performance_data,
)


def _synthetic_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "campaign_id": "synth_camp_1",
        "ad_id": "synth_ad_1",
        "market": "TestMarketA",
        "metric": "test_conversions",
        "status": "settled",
        "spend_usd": 100.0,
        "outcomes": 10.0,
        "secondary_metric": "test_cancel_rate",
        "secondary_rate_pct": 2.5,
    }
    row.update(overrides)
    return row


def test_schema_is_defined_and_tool_is_independent_of_brief_tool() -> None:
    for col in REQUIRED_PERFORMANCE_COLUMNS:
        assert col in PERFORMANCE_SCHEMA
    assert "agent.brief_tool" not in performance_tool.__dict__


def test_missing_dataset_returns_evidence_unavailable(tmp_path: Path) -> None:
    default_res = load_performance_data()
    assert isinstance(default_res, EvidenceUnavailable)
    assert default_res.status == "evidence_unavailable"

    missing_file = tmp_path / "nonexistent_performance.csv"
    explicit_res = load_performance_data(missing_file)
    assert isinstance(explicit_res, EvidenceUnavailable)
    assert explicit_res.status == "evidence_unavailable"

    query_res = query_performance("synth_camp_1", ad_id="synth_ad_1", file_path=missing_file)
    assert isinstance(query_res, EvidenceUnavailable)
    assert query_res.campaign_id == "synth_camp_1"
    assert query_res.ad_id == "synth_ad_1"


def test_valid_records_load_validate_and_comparable_ranking(tmp_path: Path) -> None:
    csv_path = tmp_path / "perf.csv"
    df = pd.DataFrame(
        [
            _synthetic_row(ad_id="synth_ad_a", spend_usd=100.0, outcomes=10.0),
            _synthetic_row(ad_id="synth_ad_b", spend_usd=100.0, outcomes=20.0),
        ]
    )
    df.to_csv(csv_path, index=False)

    loaded = load_performance_data(csv_path)
    assert not isinstance(loaded, EvidenceUnavailable)
    assert loaded.validation.is_valid is True
    assert loaded.validation.row_count == 2

    res = query_performance("synth_camp_1", file_path=csv_path)
    assert isinstance(res, PerformanceQueryResult)
    assert res.total_matched == 2
    assert res.summary.comparable_for_ranking is True
    assert res.summary.ranking_status == "comparable"
    assert [ad.ad_id for ad in res.summary.ranked_ads] == ["synth_ad_b", "synth_ad_a"]
    assert res.summary.ranked_ads[0].cost_per_outcome == 5.0
    assert res.summary.ranked_ads[1].cost_per_outcome == 10.0


def test_filtering_by_campaign_ad_market_and_metric(tmp_path: Path) -> None:
    csv_path = tmp_path / "perf_filters.csv"
    df = pd.DataFrame(
        [
            _synthetic_row(campaign_id="c1", ad_id="a1", market="M1", metric="m_conv"),
            _synthetic_row(campaign_id="c1", ad_id="a2", market="M1", metric="m_conv"),
            _synthetic_row(campaign_id="c1", ad_id="a1", market="M2", metric="m_conv"),
            _synthetic_row(campaign_id="c1", ad_id="a1", market="M1", metric="m_clicks"),
            _synthetic_row(campaign_id="c2", ad_id="a1", market="M1", metric="m_conv"),
        ]
    )
    df.to_csv(csv_path, index=False)

    by_campaign = query_performance("c1", file_path=csv_path)
    assert isinstance(by_campaign, PerformanceQueryResult)
    assert by_campaign.total_matched == 4

    by_ad = query_performance("c1", ad_id="a1", file_path=csv_path)
    assert isinstance(by_ad, PerformanceQueryResult)
    assert by_ad.total_matched == 3

    by_market = query_performance("c1", ad_id="a1", market="M1", file_path=csv_path)
    assert isinstance(by_market, PerformanceQueryResult)
    assert by_market.total_matched == 2

    by_all = query_performance(
        "c1", ad_id="a1", market="M1", metric="m_conv", file_path=csv_path
    )
    assert isinstance(by_all, PerformanceQueryResult)
    assert by_all.total_matched == 1
    assert by_all.records[0].metric == "m_conv"


def test_distinguishes_missing_values_from_zero(tmp_path: Path) -> None:
    csv_path = tmp_path / "perf_missing_vs_zero.csv"
    df = pd.DataFrame(
        [
            _synthetic_row(
                ad_id="ad_zero",
                status="settled",
                spend_usd=50.0,
                outcomes=0.0,
                secondary_rate_pct=0.0,
            ),
            _synthetic_row(
                ad_id="ad_missing",
                status="pending",
                spend_usd=None,
                outcomes=None,
                secondary_metric=None,
                secondary_rate_pct=None,
            ),
        ]
    )
    df.to_csv(csv_path, index=False)

    res = query_performance("synth_camp_1", file_path=csv_path)
    assert isinstance(res, PerformanceQueryResult)

    ad_zero = next(r for r in res.records if r.ad_id == "ad_zero")
    ad_missing = next(r for r in res.records if r.ad_id == "ad_missing")

    assert ad_zero.outcomes == 0.0
    assert ad_zero.secondary_rate_pct == 0.0
    assert ad_missing.spend_usd is None
    assert ad_missing.outcomes is None
    assert ad_missing.secondary_metric is None
    assert ad_missing.secondary_rate_pct is None

    assert res.summary.missing_value_counts == {
        "spend_usd": 1,
        "outcomes": 1,
        "secondary_metric": 1,
        "secondary_rate_pct": 1,
    }
    assert res.summary.zero_value_counts == {
        "spend_usd": 0,
        "outcomes": 1,
        "secondary_rate_pct": 1,
    }

    # When all outcomes are missing, total_outcomes must be None (not 0.0)
    missing_only_summary = get_performance_summary([ad_missing])
    assert missing_only_summary.total_outcomes is None
    assert missing_only_summary.total_spend_usd is None


def test_pending_incomplete_and_incomparable_never_rank_ads() -> None:
    # Pending record mixed with settled record -> ranking blocked, pending preserved
    mixed_df = pd.DataFrame(
        [
            _synthetic_row(ad_id="ad_settled", status="settled", outcomes=12.0),
            _synthetic_row(ad_id="ad_pending", status="pending", outcomes=None),
        ]
    )
    mixed_res = query_performance("synth_camp_1", data=mixed_df)
    assert isinstance(mixed_res, PerformanceQueryResult)
    assert mixed_res.summary.settled_count == 1
    assert mixed_res.summary.incomplete_or_pending_count == 1
    assert mixed_res.summary.status_counts == {"settled": 1, "pending": 1}
    assert mixed_res.summary.comparable_for_ranking is False
    assert mixed_res.summary.ranking_status == "blocked"
    assert mixed_res.summary.ranked_ads == []

    # Different metrics -> incomparable, never rank
    diff_metrics_df = pd.DataFrame(
        [
            _synthetic_row(ad_id="ad_1", metric="clicks"),
            _synthetic_row(ad_id="ad_2", metric="purchases"),
        ]
    )
    diff_metrics_res = query_performance("synth_camp_1", data=diff_metrics_df)
    assert isinstance(diff_metrics_res, PerformanceQueryResult)
    assert diff_metrics_res.summary.comparable_for_ranking is False
    assert diff_metrics_res.summary.ranked_ads == []

    # Different markets -> incomparable, never rank
    diff_markets_df = pd.DataFrame(
        [
            _synthetic_row(ad_id="ad_1", market="MarketA"),
            _synthetic_row(ad_id="ad_2", market="MarketB"),
        ]
    )
    diff_markets_res = query_performance("synth_camp_1", data=diff_markets_df)
    assert isinstance(diff_markets_res, PerformanceQueryResult)
    assert diff_markets_res.summary.comparable_for_ranking is False
    assert diff_markets_res.summary.ranked_ads == []


def test_invalid_schema_and_values_rejected() -> None:
    # Missing required columns & unexpected extra column
    bad_schema_df = pd.DataFrame([{"campaign_id": "c1", "rogue_col": 1}])
    bad_schema_val = validate_performance_data(bad_schema_df)
    assert bad_schema_val.is_valid is False
    assert "ad_id" in bad_schema_val.missing_columns
    assert bad_schema_val.extra_columns == ["rogue_col"]

    with pytest.raises(ValueError, match="Invalid performance dataset"):
        query_performance("c1", data=bad_schema_df)

    # Empty DataFrame (0 rows)
    empty_df = pd.DataFrame(columns=list(REQUIRED_PERFORMANCE_COLUMNS))
    empty_val = validate_performance_data(empty_df)
    assert empty_val.is_valid is False
    assert empty_val.is_empty is True

    # Negative and non-numeric spend_usd
    bad_num_df = pd.DataFrame(
        [
            _synthetic_row(spend_usd=-5.0),
            _synthetic_row(outcomes="not_a_num"),
        ]
    )
    bad_num_val = validate_performance_data(bad_num_df)
    assert bad_num_val.is_valid is False
    assert any("negative value" in err for err in bad_num_val.errors)
    assert any("non-numeric value" in err for err in bad_num_val.errors)


def test_empty_query_results_on_valid_dataset(tmp_path: Path) -> None:
    csv_path = tmp_path / "perf_valid.csv"
    pd.DataFrame([_synthetic_row()]).to_csv(csv_path, index=False)

    res = query_performance("nonexistent_campaign", file_path=csv_path)
    assert isinstance(res, PerformanceQueryResult)
    assert res.status == "ok"
    assert res.total_matched == 0
    assert res.records == []
    assert res.summary.total_records == 0
    assert res.summary.comparable_for_ranking is False
    assert res.summary.ranking_status == "unavailable"
    assert res.summary.ranked_ads == []
