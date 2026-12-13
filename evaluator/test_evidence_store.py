"""Unit tests for read-only Phase 1 evidence.sqlite schema and loader.

All SQLite fixtures here are strictly synthetic and created inside pytest tmp_path.
Original workspace CSV and SQLite files are never modified.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from agent.evidence_store import (
    DEFAULT_EVIDENCE_DB_PATH,
    EVIDENCE_TABLES,
    EvidenceUnavailable,
    _open_evidence_readonly,
    get_evidence_database_status,
    init_evidence_schema,
    is_in_half_open_window,
    load_ad_limits_table,
    load_evidence_database,
    load_outcome_reports_table,
    load_scopes_table,
    load_secondary_reports_table,
)


def _create_ads_db(tmp_path: Path) -> Path:
    ads_db = tmp_path / "ads.sqlite"
    with sqlite3.connect(ads_db) as conn:
        conn.execute(
            """
            CREATE TABLE ads (
                ad_id TEXT PRIMARY KEY NOT NULL,
                campaign_id TEXT NOT NULL,
                ad_copy TEXT,
                cta TEXT,
                media_path TEXT NOT NULL DEFAULT '',
                ad_source TEXT NOT NULL,
                brand TEXT NOT NULL,
                UNIQUE (campaign_id, ad_id)
            )
            """
        )
        conn.executemany(
            "INSERT INTO ads VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                ("ad_1", "camp_1", "Copy 1", "Shop", "", "campaign", "SynthBrand"),
                ("ad_2", "camp_1", "Copy 2", "Learn", "", "campaign", "SynthBrand"),
            ],
        )
    return ads_db


def _seed_valid_evidence_db(tmp_path: Path) -> tuple[Path, Path]:
    ads_db = _create_ads_db(tmp_path)
    ev_db = init_evidence_schema(tmp_path / "evidence.sqlite")
    with sqlite3.connect(ev_db) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executemany(
            "INSERT INTO scopes VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("scope_open", "camp_1", "Seattle", "active", 1, 110.0, "2026-06-01", "2026-06-15"),
                ("scope_zero", "camp_1", "Boston", "closed", 0, 0.0, "2026-06-01", None),
                ("scope_unknown_cap", "camp_1", "Austin", "active", 1, None, "2026-06-01", None),
            ],
        )
        conn.executemany(
            "INSERT INTO outcome_reports VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    "out_1",
                    "camp_1",
                    "ad_1",
                    "scope_open",
                    "synth_order",
                    0.0,  # explicit zero confirmed outcomes
                    25.0,
                    0.0,  # explicit zero incentive cost
                    "settled",
                    "2026-06-05",
                    "2026-06-05",
                    None,
                ),
                (
                    "out_2",
                    "camp_1",
                    "ad_2",
                    "scope_open",
                    "synth_order",
                    None,  # NULL missing outcome count for pending report
                    None,
                    None,
                    "pending",
                    "2026-06-05",
                    None,
                    "2026-06-08",
                ),
            ],
        )
        conn.executemany(
            "INSERT INTO secondary_reports VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    "sec_1",
                    "camp_1",
                    "ad_1",
                    "scope_open",
                    "cancel_rate",
                    0.0,
                    25.0,
                    0.0,  # explicit zero rate
                    "confirmed",
                    "2026-06-05",
                    "2026-06-05",
                    None,
                ),
                (
                    "sec_2",
                    "camp_1",
                    "ad_2",
                    "scope_open",
                    "cancel_rate",
                    None,
                    None,
                    None,
                    "pending",
                    "2026-06-05",
                    None,
                    "2026-06-08",
                ),
            ],
        )
        conn.executemany(
            "INSERT INTO ad_limits VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                # Adjacent half-open windows [June 1, June 8) and [June 8, June 15) must both be valid
                ("camp_1", "ad_1", "scope_open", 0.0, None, "closed", "2026-06-01", "2026-06-08"),
                ("camp_1", "ad_1", "scope_open", 75.0, 25.0, "active", "2026-06-08", "2026-06-15"),
                ("camp_1", "ad_2", "scope_unknown_cap", None, None, "active", "2026-06-01", None),
            ],
        )
    return ev_db, ads_db


def test_missing_evidence_sqlite_returns_unavailable(tmp_path: Path) -> None:
    missing_path = tmp_path / "does_not_exist.sqlite"

    # Default workspace evidence.sqlite does not exist unless explicitly added
    if not DEFAULT_EVIDENCE_DB_PATH.exists():
        default_status = get_evidence_database_status()
        assert default_status.available is False
        assert isinstance(load_evidence_database(), EvidenceUnavailable)

    status = get_evidence_database_status(missing_path)
    assert status.available is False
    assert status.missing_tables == list(EVIDENCE_TABLES)

    assert isinstance(load_scopes_table(missing_path), EvidenceUnavailable)
    assert isinstance(load_outcome_reports_table(missing_path), EvidenceUnavailable)
    assert isinstance(load_secondary_reports_table(missing_path), EvidenceUnavailable)
    assert isinstance(load_ad_limits_table(missing_path), EvidenceUnavailable)
    assert isinstance(load_evidence_database(missing_path), EvidenceUnavailable)
    assert not missing_path.exists()


def test_valid_schema_explicit_zero_vs_null_and_readonly(tmp_path: Path) -> None:
    ev_db, ads_db = _seed_valid_evidence_db(tmp_path)

    status = get_evidence_database_status(ev_db)
    assert status.available is True
    assert status.table_row_counts == {
        "scopes": 3,
        "outcome_reports": 2,
        "secondary_reports": 2,
        "ad_limits": 3,
    }

    bundle = load_evidence_database(ev_db, ads_db_path=ads_db)
    assert not isinstance(bundle, EvidenceUnavailable)
    assert bundle.is_valid is True
    assert bundle.errors == []

    # Preserve explicit zero vs None on scopes
    by_scope = {s.scope_id: s for s in bundle.scopes}
    assert by_scope["scope_zero"].scope_spend_cap_usd == 0.0
    assert by_scope["scope_zero"].is_eligible is False
    assert by_scope["scope_unknown_cap"].scope_spend_cap_usd is None
    assert bundle.validations["scopes"].zero_values_by_column["scope_spend_cap_usd"] == 1
    assert bundle.validations["scopes"].missing_values_by_column["scope_spend_cap_usd"] == 1

    # Preserve explicit zero vs None + expected_available_at on outcome_reports
    by_out = {o.source_report_id: o for o in bundle.outcome_reports}
    assert by_out["out_1"].outcome_count == 0.0
    assert by_out["out_1"].incentive_cost_usd == 0.0
    assert by_out["out_1"].expected_available_at is None
    assert by_out["out_2"].outcome_count is None
    assert by_out["out_2"].outcome_value_usd is None
    assert by_out["out_2"].incentive_cost_usd is None
    assert by_out["out_2"].expected_available_at == "2026-06-08"

    # Preserve explicit zero vs None on secondary_reports & ad_limits
    by_sec = {s.source_report_id: s for s in bundle.secondary_reports}
    assert by_sec["sec_1"].numerator == 0.0
    assert by_sec["sec_1"].secondary_rate_pct == 0.0
    assert by_sec["sec_2"].secondary_rate_pct is None
    assert by_sec["sec_2"].expected_available_at == "2026-06-08"

    assert bundle.ad_limits[0].max_spend_cap_usd == 0.0
    assert bundle.ad_limits[0].block_size_usd is None
    assert bundle.ad_limits[1].block_size_usd == 25.0
    assert bundle.ad_limits[2].max_spend_cap_usd is None

    # Read-only connection cannot mutate database
    with _open_evidence_readonly(ev_db) as conn:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM scopes")


def test_half_open_windows_and_overlapping_or_inverted_rejection(tmp_path: Path) -> None:
    assert is_in_half_open_window("2026-06-01", "2026-06-01", "2026-06-15") is True
    assert is_in_half_open_window("2026-06-14", "2026-06-01", "2026-06-15") is True
    assert is_in_half_open_window("2026-06-15", "2026-06-01", "2026-06-15") is False
    assert is_in_half_open_window("2026-06-15", "2026-06-01", None) is True

    ads_db = _create_ads_db(tmp_path)
    ev_db = tmp_path / "overlap.sqlite"
    with sqlite3.connect(ev_db) as conn:
        conn.execute(
            "CREATE TABLE scopes (scope_id TEXT, campaign_id TEXT, market TEXT, status TEXT, is_eligible INTEGER, scope_spend_cap_usd REAL, effective_from TEXT, effective_until TEXT)"
        )
        conn.execute(
            "INSERT INTO scopes VALUES ('s1', 'camp_1', 'Seattle', 'active', 1, 100.0, '2026-06-10', '2026-06-10')"
        )
        conn.execute(
            "CREATE TABLE ad_limits (campaign_id TEXT, ad_id TEXT, scope_id TEXT, max_spend_cap_usd REAL, block_size_usd REAL, status TEXT, effective_from TEXT, effective_until TEXT)"
        )
        conn.executemany(
            "INSERT INTO ad_limits VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("camp_1", "ad_1", "s1", 50.0, None, "active", "2026-06-01", "2026-06-10"),
                ("camp_1", "ad_1", "s1", 40.0, None, "active", "2026-06-09", "2026-06-20"),
            ],
        )

    scopes_res = load_scopes_table(ev_db)
    assert not isinstance(scopes_res, EvidenceUnavailable)
    assert scopes_res[1].is_valid is False
    assert any("half-open window" in e for e in scopes_res[1].errors)

    limits_res = load_ad_limits_table(
        ev_db, ads_db_path=ads_db, known_scopes={("camp_1", "s1")}
    )
    assert not isinstance(limits_res, EvidenceUnavailable)
    assert limits_res[1].is_valid is False
    assert limits_res[1].overlapping_window_count == 1


def test_sqlite_schema_enforces_foreign_keys_and_check_constraints(tmp_path: Path) -> None:
    ev_db = init_evidence_schema(tmp_path / "fk_enforced.sqlite")
    with sqlite3.connect(ev_db) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        # Orphan scope FK fails in SQLite itself
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO outcome_reports VALUES ('o1', 'camp_1', 'ad_1', 'missing_scope', 'evt', 5, NULL, NULL, 'settled', '2026-06-01', '2026-06-01', NULL)"
            )
        conn.execute(
            "INSERT INTO scopes VALUES ('s1', 'camp_1', 'Seattle', 'active', 1, 50.0, '2026-06-01', NULL)"
        )
        # Non-positive block_size_usd=0 fails CHECK constraint
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO ad_limits VALUES ('camp_1', 'ad_1', 's1', 50.0, 0.0, 'active', '2026-06-01', NULL)"
            )


def test_validation_rejects_bad_schema_fks_timestamps_and_conflicts(tmp_path: Path) -> None:
    ads_db = _create_ads_db(tmp_path)

    # 1. Missing columns / invalid schema
    bad_schema_db = tmp_path / "bad_schema.sqlite"
    with sqlite3.connect(bad_schema_db) as conn:
        conn.execute("CREATE TABLE scopes (scope_id TEXT, campaign_id TEXT)")
    bad_res = load_scopes_table(bad_schema_db)
    assert not isinstance(bad_res, EvidenceUnavailable)
    assert bad_res[1].is_valid is False
    assert "market" in bad_res[1].missing_columns

    # 2. Unconstrained table with orphan FKs, bad timestamps, settled NULLs, rate mismatch & conflicts
    dirty_db = tmp_path / "dirty.sqlite"
    with sqlite3.connect(dirty_db) as conn:
        conn.execute(
            "CREATE TABLE scopes (scope_id TEXT, campaign_id TEXT, market TEXT, status TEXT, is_eligible INTEGER, scope_spend_cap_usd REAL, effective_from TEXT, effective_until TEXT)"
        )
        conn.execute(
            "INSERT INTO scopes VALUES ('s1', 'camp_1', 'Seattle', 'active', 1, 100.0, '2026-06-01', NULL)"
        )
        conn.execute(
            "CREATE TABLE outcome_reports (source_report_id TEXT, campaign_id TEXT, ad_id TEXT, scope_id TEXT, success_event TEXT, outcome_count REAL, outcome_value_usd REAL, incentive_cost_usd REAL, status TEXT, reported_at TEXT, settled_at TEXT, expected_available_at TEXT)"
        )
        conn.executemany(
            "INSERT INTO outcome_reports VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                # Conflicting duplicate snapshot sharing reported_at + missing settled_at on settled
                ("o1", "camp_1", "ad_1", "s1", "evt", None, None, None, "settled", "2026-06-05", None, "bad-date"),
                ("o2", "camp_1", "ad_1", "s1", "evt", 5.0, None, None, "settled", "2026-06-05", "2026-06-05", None),
                # Orphan scope_id and orphan ad_id + malformed reported_at
                ("o3", "camp_1", "unknown_ad", "unknown_scope", "evt", 1.0, None, None, "pending", "06/05/2026", None, None),
            ],
        )
        conn.execute(
            "CREATE TABLE secondary_reports (source_report_id TEXT, campaign_id TEXT, ad_id TEXT, scope_id TEXT, secondary_metric TEXT, numerator REAL, denominator REAL, secondary_rate_pct REAL, status TEXT, reported_at TEXT, reviewed_at TEXT, expected_available_at TEXT)"
        )
        conn.executemany(
            "INSERT INTO secondary_reports VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                # Indeterminate 0 denominator with non-null rate + inconsistent ratio + duplicate PK
                ("sec_dup", "camp_1", "ad_1", "s1", "ret_rate", 1.0, 0.0, 12.0, "confirmed", "2026-06-05", "2026-06-05", None),
                ("sec_dup", "camp_1", "ad_1", "s1", "ret_rate", 1.0, 10.0, 50.0, "confirmed", "2026-06-06", "2026-06-06", None),
            ],
        )
        conn.execute(
            "CREATE TABLE ad_limits (campaign_id TEXT, ad_id TEXT, scope_id TEXT, max_spend_cap_usd REAL, block_size_usd REAL, status TEXT, effective_from TEXT, effective_until TEXT)"
        )
        conn.execute(
            "INSERT INTO ad_limits VALUES ('camp_1', 'ad_1', 's1', -10.0, 0.0, 'active', '2026-06-01', NULL)"
        )

    bundle = load_evidence_database(dirty_db, ads_db_path=ads_db)
    assert not isinstance(bundle, EvidenceUnavailable)
    assert bundle.is_valid is False

    out_val = bundle.validations["outcome_reports"]
    assert out_val.conflicting_duplicate_count == 1
    assert out_val.orphan_scope_fk_count == 1
    assert out_val.orphan_ad_fk_count == 1
    assert any("Malformed 'reported_at'" in e for e in out_val.errors)
    assert any("Malformed 'expected_available_at'" in e for e in out_val.errors)
    assert any("NULL outcome_count" in e for e in out_val.errors)
    assert any("missing settled_at" in e for e in out_val.errors)

    sec_val = bundle.validations["secondary_reports"]
    assert sec_val.duplicate_primary_keys == 1
    assert any("Indeterminate zero denominator" in e for e in sec_val.errors)
    assert any("Secondary rate inconsistency" in e for e in sec_val.errors)

    lim_val = bundle.validations["ad_limits"]
    assert any("negative value" in e for e in lim_val.errors)
    assert any("strictly positive" in e for e in lim_val.errors)
