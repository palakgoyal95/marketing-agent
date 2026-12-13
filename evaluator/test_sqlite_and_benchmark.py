"""Tests for read-only SQLite data access, tool integrations, and sample benchmark."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from agent import agent as agent_module
from agent import creative_tool, performance_tool
from agent.agent import MarketingAgent
from agent.creative_tool import inspect_creative, list_ads_for_campaign
from agent.performance_tool import query_delivery_performance, query_performance
from agent.sqlite_store import (
    SQLiteUnavailable,
    get_sqlite_database_status,
    load_ads_table,
    load_delivery_report_table,
    query_joined_delivery_records,
)
from evaluator.sample_benchmark import (
    get_sample_benchmark_status,
    load_sample_benchmark,
    run_sample_benchmark,
)


def _create_temp_sqlite_dbs(
    tmp_path: Path,
    *,
    ads_rows: list[tuple[object, ...]],
    delivery_rows: list[tuple[object, ...]],
    no_pk_ads: bool = False,
    no_pk_del: bool = False,
) -> tuple[Path, Path]:
    ads_db = tmp_path / "ads.sqlite"
    del_db = tmp_path / "delivery_report.sqlite"

    with sqlite3.connect(ads_db) as conn:
        pk_clause = "" if no_pk_ads else "PRIMARY KEY"
        conn.execute(
            f"""
            CREATE TABLE ads (
                ad_id TEXT {pk_clause} NOT NULL,
                campaign_id TEXT NOT NULL,
                ad_copy TEXT,
                cta TEXT,
                media_path TEXT NOT NULL DEFAULT '',
                ad_source TEXT NOT NULL,
                brand TEXT NOT NULL
            )
            """
        )
        conn.executemany(
            "INSERT INTO ads VALUES (?, ?, ?, ?, ?, ?, ?)", ads_rows
        )

    with sqlite3.connect(del_db) as conn:
        pk_clause = "" if no_pk_del else "PRIMARY KEY"
        conn.execute(
            f"""
            CREATE TABLE delivery_report (
                delivery_id TEXT {pk_clause} NOT NULL,
                scope_id TEXT NOT NULL,
                delivery_date TEXT NOT NULL,
                impressions INTEGER NOT NULL,
                clicks INTEGER NOT NULL,
                interactions INTEGER,
                video_starts REAL,
                spend_usd REAL NOT NULL,
                ad_id TEXT NOT NULL
            )
            """
        )
        conn.executemany(
            "INSERT INTO delivery_report VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            delivery_rows,
        )

    return ads_db, del_db


def test_real_sqlite_databases_readonly_and_counts() -> None:
    status = get_sqlite_database_status()
    assert status.ads_available is True
    assert status.ads_row_count == 221
    assert status.delivery_available is True
    assert status.delivery_row_count == 2155

    ads_loaded = load_ads_table()
    assert not isinstance(ads_loaded, SQLiteUnavailable)
    ads_rows, ads_val = ads_loaded
    assert ads_val.is_valid is True
    assert len(ads_rows) == 221
    # Nulls and empty media_path preserved as None
    assert ads_val.missing_values_by_column["ad_copy"] == 3
    assert ads_val.missing_values_by_column["cta"] == 18
    assert ads_val.missing_values_by_column["media_path"] == 8

    del_loaded = load_delivery_report_table()
    assert not isinstance(del_loaded, SQLiteUnavailable)
    del_rows, del_val = del_loaded
    assert del_val.is_valid is True
    assert del_val.orphan_join_count == 0
    assert len(del_rows) == 2155
    # Missing video_starts preserved as None (1,252 rows), never converted to zero
    assert del_val.missing_values_by_column["video_starts"] == 1252
    assert sum(1 for r in del_rows if r.video_starts is None) == 1252


def test_sqlite_connection_is_strictly_readonly(tmp_path: Path) -> None:
    ads_db, _ = _create_temp_sqlite_dbs(
        tmp_path,
        ads_rows=[("ad_1", "camp_1", "copy", "cta", "", "campaign", "Brand")],
        delivery_rows=[],
    )
    from agent.sqlite_store import _open_readonly_connection

    with _open_readonly_connection(ads_db) as conn:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM ads")


def test_missing_sqlite_files_return_unavailable(tmp_path: Path) -> None:
    missing_ads = tmp_path / "missing_ads.sqlite"
    missing_del = tmp_path / "missing_del.sqlite"

    assert isinstance(load_ads_table(missing_ads), SQLiteUnavailable)
    assert isinstance(
        load_delivery_report_table(missing_del, ads_db_path=missing_ads),
        SQLiteUnavailable,
    )
    assert isinstance(
        inspect_creative("ad_1", ads_db_path=missing_ads),
        creative_tool.EvidenceUnavailable,
    )
    assert isinstance(
        query_delivery_performance(
            "camp_1", delivery_db_path=missing_del, ads_db_path=missing_ads
        ),
        performance_tool.EvidenceUnavailable,
    )


def test_invalid_joins_and_duplicate_records_rejected(tmp_path: Path) -> None:
    # Orphan delivery record referencing unknown ad_id
    ads_db, del_db = _create_temp_sqlite_dbs(
        tmp_path,
        ads_rows=[("ad_1", "camp_1", "copy", "cta", "", "campaign", "Brand")],
        delivery_rows=[
            ("del_1", "scope_1", "2026-05-01", 100, 5, 10, None, 20.0, "orphan_ad")
        ],
    )
    del_loaded = load_delivery_report_table(del_db, ads_db_path=ads_db)
    assert not isinstance(del_loaded, SQLiteUnavailable)
    _, del_val = del_loaded
    assert del_val.is_valid is False
    assert del_val.orphan_join_count == 1

    with pytest.raises(ValueError, match="Invalid delivery_report SQLite database"):
        query_joined_delivery_records(ads_db_path=ads_db, delivery_db_path=del_db)

    # Duplicate primary keys in ads and delivery_report
    dup_dir = tmp_path / "dups"
    dup_dir.mkdir()
    dup_ads_db, dup_del_db = _create_temp_sqlite_dbs(
        dup_dir,
        ads_rows=[
            ("ad_dup", "camp_1", "c1", None, "", "campaign", "Brand"),
            ("ad_dup", "camp_1", "c2", None, "", "campaign", "Brand"),
        ],
        delivery_rows=[
            ("del_dup", "scope_1", "2026-05-01", 10, 1, 1, None, 5.0, "ad_dup"),
            ("del_dup", "scope_1", "2026-05-01", 10, 1, 1, None, 5.0, "ad_dup"),
        ],
        no_pk_ads=True,
        no_pk_del=True,
    )
    ads_dup_res = load_ads_table(dup_ads_db)
    assert not isinstance(ads_dup_res, SQLiteUnavailable)
    assert ads_dup_res[1].is_valid is False
    assert ads_dup_res[1].duplicate_primary_keys == 1


def test_incomplete_delivery_and_creative_integration_preserve_nulls(
    tmp_path: Path,
) -> None:
    ads_db, del_db = _create_temp_sqlite_dbs(
        tmp_path,
        ads_rows=[
            ("ad_camp", "camp_x", None, None, "", "campaign", "BrandX"),
            ("ad_peer", "camp_x", "Peer copy", "Learn More", "a.mp4", "peer", "PeerBrand"),
        ],
        delivery_rows=[
            ("del_1", "scope_10", "2026-06-01", 500, 12, None, None, 40.0, "ad_camp"),
            ("del_2", "scope_11", "2026-06-01", 300, 9, 15, 0.0, 25.0, "ad_peer"),
        ],
    )

    # Creative tool excludes peer ads by default and includes when requested
    camp_ads = list_ads_for_campaign("camp_x", ads_db_path=ads_db)
    assert not isinstance(camp_ads, creative_tool.EvidenceUnavailable)
    assert [a.ad_id for a in camp_ads] == ["ad_camp"]
    assert camp_ads[0].primary_text is None
    assert camp_ads[0].cta is None
    assert camp_ads[0].media_path is None

    all_ads = list_ads_for_campaign("camp_x", include_peer=True, ads_db_path=ads_db)
    assert not isinstance(all_ads, creative_tool.EvidenceUnavailable)
    assert [a.ad_id for a in all_ads] == ["ad_camp", "ad_peer"]

    # Performance tool preserves None vs 0.0 and separates delivery_only from settled outcomes
    perf_res = query_performance(
        "camp_x",
        use_sqlite=True,
        ads_db_path=ads_db,
        delivery_db_path=del_db,
    )
    assert isinstance(perf_res, performance_tool.PerformanceQueryResult)
    assert perf_res.total_matched == 1
    rec = perf_res.records[0]
    assert rec.scope_id == "scope_10"
    assert rec.interactions is None
    assert rec.video_starts is None
    assert rec.outcomes is None
    assert rec.status == "delivery_only"
    assert perf_res.summary.comparable_for_ranking is False


def test_agent_with_real_sqlite_retrieves_evidence_safely() -> None:
    agent = MarketingAgent(use_sqlite=True)
    res = agent.analyze_case("case_36")

    assert res.client_brief is not None
    assert res.status == "evidence_insufficient"
    assert res.total_allocated_usd == 0.0
    assert res.unallocated_budget_usd == float(res.client_brief.budget_usd)
    assert res.evidence_summary is not None
    assert len(res.evidence_summary.observed_facts) > 0
    assert len(res.creative_inspections) > 0


def test_sample_benchmark_loading_isolation_and_run() -> None:
    # Ensure agent modules never import sample_benchmark or reference sample_output.csv
    assert "evaluator.sample_benchmark" not in agent_module.__dict__

    records, status = load_sample_benchmark()
    assert status.available is True
    assert status.requests_count == 37
    assert status.outputs_count == 37
    assert status.aligned_cases == 37
    assert status.budget_reconciled_count == 37
    assert len(records) == 37

    bench_status = get_sample_benchmark_status()
    assert bench_status.aligned_cases == 37

    summary = run_sample_benchmark(use_sqlite=True)
    assert summary.total_cases == 37
    assert summary.budget_safe_cases == 37
    assert summary.budget_reconciled_cases == 37
    assert summary.cases_with_delivery_evidence == 37
    assert summary.objective_correct_cases == 37
    assert summary.secondary_constraint_compliant_cases == 37
    # Only case_13 and case_34 expect $0 allocation, while SQLite lacks outcomes/guardrails for all 37
    assert summary.allocated_budget_match_cases == 2
    assert summary.unallocated_budget_match_cases == 2
    assert summary.allocation_plan_exact_match_cases == 2
    assert summary.classification_exact_match_cases == 0
    assert summary.strict_exact_match_cases == 0
    assert summary.mismatch_category_counts["missing_outcome_evidence"] == 37
    assert summary.mismatch_category_counts["missing_secondary_guardrail_evidence"] == 37
    assert summary.mismatch_category_counts["missing_scope_capacity_and_cap_metadata"] == 35
    assert set(summary.per_metric_accuracy_pct.keys()) == set(
        summary.metric_definitions.keys()
    )
    # Without outcome/guardrail settlement tables, agent must not fabricate allocations
    assert all(r.agent_allocated_usd == 0.0 for r in summary.results)


def test_benchmark_case_evaluator_regression_checks() -> None:
    import pandas as pd

    from evaluator.sample_benchmark import SampleBenchmarkRecord, evaluate_benchmark_case

    req_path = Path(__file__).resolve().parent.parent / "data" / "sample_marketing_requests.csv"
    rec = SampleBenchmarkRecord(
        case_id="case_01",
        campaign_id="campaign_03",
        objective="cost_per_outcome",
        budget_usd=180.0,
        secondary_metric="seven_day_uninstall_rate",
        secondary_operator="<=",
        secondary_limit_pct=10.0,
        expected_allocated_usd=165.0,
        expected_unallocated_usd=15.0,
        expected_allocations=[
            {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 55},
            {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_29"}, "allocation_usd": 110},
        ],
        expected_eligible_pairs=[("ad_12", "scope_110"), ("ad_13", "scope_29")],
        expected_rejected_pairs=[("ad_13", "scope_110")],
        expected_pending_pairs=[("ad_12", "scope_29")],
        expected_decision_objectives=["cost_per_outcome"],
        expected_has_outcome_reports=True,
        expected_has_secondary_reports=True,
        has_scope_or_ad_cap_refs=True,
        expected_rationale="Synthetic unit check.",
    )

    # 1. Exact synthetic match when evidence matches expected outcome, guardrail, and cap rows
    matching_perf = pd.DataFrame(
        [
            {
                "campaign_id": "campaign_03",
                "ad_id": "ad_13",
                "market": "scope_110",
                "metric": "first_fulfilled_attributed_app_order",
                "status": "settled",
                "spend_usd": 72.0,
                "outcomes": 12.0,
                "secondary_metric": "seven_day_uninstall_rate",
                "secondary_rate_pct": 12.0,
                "as_of": "2026-06-05",
            },
            {
                "campaign_id": "campaign_03",
                "ad_id": "ad_12",
                "market": "scope_110",
                "metric": "first_fulfilled_attributed_app_order",
                "status": "settled",
                "spend_usd": 55.0,
                "outcomes": 6.0,
                "secondary_metric": "seven_day_uninstall_rate",
                "secondary_rate_pct": 4.0,
                "as_of": "2026-06-05",
            },
            {
                "campaign_id": "campaign_03",
                "ad_id": "ad_13",
                "market": "scope_29",
                "metric": "first_fulfilled_attributed_app_order",
                "status": "settled",
                "spend_usd": 110.0,
                "outcomes": 18.0,
                "secondary_metric": "seven_day_uninstall_rate",
                "secondary_rate_pct": 3.33,
                "as_of": "2026-06-05",
            },
            {
                "campaign_id": "campaign_03",
                "ad_id": "ad_12",
                "market": "scope_29",
                "metric": "first_fulfilled_attributed_app_order",
                "status": "pending",
                "spend_usd": 90.0,
                "outcomes": 9.0,
                "secondary_metric": "seven_day_uninstall_rate",
                "secondary_rate_pct": None,
                "as_of": "2026-06-05",
            },
        ]
    )
    agent = MarketingAgent(mode="deterministic", briefs_csv_path=req_path)
    exact_agent_res = agent.analyze_case("case_01", performance_data=matching_perf)
    exact_eval = evaluate_benchmark_case(rec, exact_agent_res)
    assert exact_eval.case_exact_match is True
    assert exact_eval.classification_exact_match is True
    assert exact_eval.allocation_plan_exact_match is True
    assert exact_eval.mismatch_categories == []

    # 2. Regression: evaluator flags unsafe allocation to a rejected/pending pair and wrong objective
    unsafe_res = exact_agent_res.model_copy(
        update={
            "budget_allocation": [
                exact_agent_res.budget_allocation[0].model_copy(
                    update={"ad_id": "ad_13", "market": "scope_110", "allocated_usd": 200.0}
                )
            ],
            "total_allocated_usd": 200.0,
            "unallocated_budget_usd": 0.0,
            "brief_understanding": exact_agent_res.brief_understanding.model_copy(
                update={"objective": "net_value"}
            ),
        }
    )
    bad_eval = evaluate_benchmark_case(rec, unsafe_res)
    assert bad_eval.case_exact_match is False
    assert bad_eval.budget_safe is False
    assert bad_eval.budget_reconciled is False
    assert bad_eval.objective_correct is False
    assert bad_eval.secondary_constraints_respected is False
    assert "objective_mismatch" in bad_eval.mismatch_categories
    assert "budget_limit_or_reconciliation_error" in bad_eval.mismatch_categories
    assert "secondary_constraint_violation" in bad_eval.mismatch_categories
    assert "allocation_or_unallocated_mismatch" in bad_eval.mismatch_categories


def test_compare_request_datasets_non_destructive(tmp_path: Path) -> None:
    import pandas as pd

    from agent.brief_tool import get_request_dataset_status
    from agent.data_loader import EXPECTED_COLUMNS, compare_request_datasets

    # When marketing_requests_full.csv is absent, default comparison retains primary
    default_cmp = get_request_dataset_status()
    assert default_cmp.primary_exists is True
    assert default_cmp.primary_row_count == 500
    assert default_cmp.candidate_exists is False
    assert default_cmp.recommended_action == "retain_primary"

    # When two CSVs exist, compare without modifying either
    row = {
        "case_id": "c1",
        "campaign_id": "camp_1",
        "question": "Q?",
        "as_of": "2026-08-01",
        "decision_deadline": "2026-08-05",
        "budget_usd": 100,
        "objective": "cost_per_outcome",
        "success_event": "evt",
        "outcome_value_usd": None,
        "incentive_cost_usd": None,
        "secondary_metric": "sec",
        "secondary_operator": "<=",
        "secondary_limit_pct": 10,
    }
    p1 = tmp_path / "req1.csv"
    p2 = tmp_path / "req2.csv"
    pd.DataFrame([row], columns=list(EXPECTED_COLUMNS)).to_csv(p1, index=False)
    row2 = dict(row, case_id="c2")
    pd.DataFrame([row, row2], columns=list(EXPECTED_COLUMNS)).to_csv(p2, index=False)

    cmp_res = compare_request_datasets(p1, p2)
    assert cmp_res.identical_content is False
    assert cmp_res.shared_case_ids == 1
    assert cmp_res.only_in_candidate_count == 1
    assert cmp_res.recommended_action == "prefer_candidate_more_cases"


def test_ambiguous_scope_and_negative_delivery_metrics_rejected(tmp_path: Path) -> None:
    # scope_id spanning two different campaigns -> invalid relationship
    ads_db, del_db = _create_temp_sqlite_dbs(
        tmp_path,
        ads_rows=[
            ("ad_1", "camp_1", "c1", None, "", "campaign", "B1"),
            ("ad_2", "camp_2", "c2", None, "", "campaign", "B2"),
        ],
        delivery_rows=[
            ("del_1", "shared_scope", "2026-05-01", 100, 5, 10, None, 20.0, "ad_1"),
            ("del_2", "shared_scope", "2026-05-02", 100, 5, 10, None, 20.0, "ad_2"),
        ],
    )
    loaded = load_delivery_report_table(del_db, ads_db_path=ads_db)
    assert not isinstance(loaded, SQLiteUnavailable)
    _, val = loaded
    assert val.is_valid is False
    assert val.ambiguous_scope_count == 1

    # Negative impressions / spend rejected
    neg_dir = tmp_path / "neg"
    neg_dir.mkdir()
    neg_ads, neg_del = _create_temp_sqlite_dbs(
        neg_dir,
        ads_rows=[("ad_1", "camp_1", "c1", None, "", "campaign", "B1")],
        delivery_rows=[
            ("del_1", "scope_1", "2026-05-01", -10, 5, 10, None, -5.0, "ad_1")
        ],
    )
    neg_loaded = load_delivery_report_table(neg_del, ads_db_path=neg_ads)
    assert not isinstance(neg_loaded, SQLiteUnavailable)
    assert neg_loaded[1].is_valid is False
    assert any("negative value" in err for err in neg_loaded[1].errors)


def test_clicks_and_impressions_never_treated_as_outcomes() -> None:
    agent = MarketingAgent(use_sqlite=True)
    res = agent.analyze_case("case_36")

    assert res.evidence_summary is not None
    facts = res.evidence_summary.observed_facts
    assert len(facts) > 0
    assert any((f.impressions or 0) > 0 and (f.clicks or 0) > 0 for f in facts)
    assert all(f.outcomes is None for f in facts)
    assert res.total_allocated_usd == 0.0
