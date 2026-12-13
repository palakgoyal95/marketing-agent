"""Read-only evidence.sqlite data contracts, validation, and loader (Phase 1).

Defines schemas and strict read-only loaders for:
- scopes
- outcome_reports
- secondary_reports
- ad_limits

IMPORTANT: This module never creates data/evidence.sqlite automatically,
never writes fabricated or synthetic operational data, and preserves NULL vs
explicit zero values across all numeric fields.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import re
import sqlite3
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from agent.sqlite_store import (
    DEFAULT_ADS_DB_PATH,
    SQLiteUnavailable,
    _clean_optional_number,
    _clean_optional_text,
    _open_readonly_connection,
    _table_exists,
    load_ads_table,
)

DEFAULT_EVIDENCE_DB_PATH: Path = (
    Path(__file__).resolve().parent.parent / "data" / "evidence.sqlite"
)

EVIDENCE_TABLES: tuple[str, ...] = (
    "scopes",
    "outcome_reports",
    "secondary_reports",
    "ad_limits",
)

SCOPE_STATUSES: tuple[str, ...] = (
    "active",
    "closed",
    "suspended",
    "pending_approval",
)
SETTLED_EVIDENCE_STATUSES: frozenset[str] = frozenset(
    {"settled", "confirmed", "complete", "completed", "final"}
)
PENDING_EVIDENCE_STATUSES: frozenset[str] = frozenset(
    {"pending", "in_progress", "provisional", "unsettled"}
)
REPORT_STATUSES: tuple[str, ...] = (
    "settled",
    "confirmed",
    "complete",
    "completed",
    "final",
    "pending",
    "in_progress",
    "provisional",
    "unsettled",
    "incomplete",
    "void",
)
AD_LIMIT_STATUSES: tuple[str, ...] = (
    "active",
    "paused",
    "closed",
    "expired",
)

EXPECTED_SCOPE_COLUMNS: tuple[str, ...] = (
    "scope_id",
    "campaign_id",
    "market",
    "status",
    "is_eligible",
    "scope_spend_cap_usd",
    "effective_from",
    "effective_until",
)
EXPECTED_OUTCOME_REPORT_COLUMNS: tuple[str, ...] = (
    "source_report_id",
    "campaign_id",
    "ad_id",
    "scope_id",
    "success_event",
    "outcome_count",
    "outcome_value_usd",
    "incentive_cost_usd",
    "status",
    "reported_at",
    "settled_at",
    "expected_available_at",
)
EXPECTED_SECONDARY_REPORT_COLUMNS: tuple[str, ...] = (
    "source_report_id",
    "campaign_id",
    "ad_id",
    "scope_id",
    "secondary_metric",
    "numerator",
    "denominator",
    "secondary_rate_pct",
    "status",
    "reported_at",
    "reviewed_at",
    "expected_available_at",
)
EXPECTED_AD_LIMIT_COLUMNS: tuple[str, ...] = (
    "campaign_id",
    "ad_id",
    "scope_id",
    "max_spend_cap_usd",
    "block_size_usd",
    "status",
    "effective_from",
    "effective_until",
)

EVIDENCE_SCHEMA_SQL: str = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS scopes (
    scope_id TEXT PRIMARY KEY NOT NULL,
    campaign_id TEXT NOT NULL,
    market TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('active', 'closed', 'suspended', 'pending_approval')),
    is_eligible INTEGER NOT NULL CHECK (is_eligible IN (0, 1)),
    scope_spend_cap_usd REAL CHECK (scope_spend_cap_usd IS NULL OR scope_spend_cap_usd >= 0),
    effective_from TEXT NOT NULL,
    effective_until TEXT CHECK (effective_until IS NULL OR effective_until > effective_from),
    UNIQUE (campaign_id, scope_id)
);
CREATE INDEX IF NOT EXISTS idx_scopes_campaign_market
    ON scopes(campaign_id, market);
CREATE INDEX IF NOT EXISTS idx_scopes_status
    ON scopes(campaign_id, status, is_eligible);

CREATE TABLE IF NOT EXISTS outcome_reports (
    source_report_id TEXT PRIMARY KEY NOT NULL,
    campaign_id TEXT NOT NULL,
    ad_id TEXT NOT NULL,
    scope_id TEXT NOT NULL,
    success_event TEXT NOT NULL,
    outcome_count REAL CHECK (outcome_count IS NULL OR outcome_count >= 0),
    outcome_value_usd REAL CHECK (outcome_value_usd IS NULL OR outcome_value_usd >= 0),
    incentive_cost_usd REAL CHECK (incentive_cost_usd IS NULL OR incentive_cost_usd >= 0),
    status TEXT NOT NULL CHECK (status IN (
        'settled', 'confirmed', 'complete', 'completed', 'final',
        'pending', 'in_progress', 'provisional', 'unsettled',
        'incomplete', 'void'
    )),
    reported_at TEXT NOT NULL,
    settled_at TEXT,
    expected_available_at TEXT,
    FOREIGN KEY (campaign_id, scope_id) REFERENCES scopes(campaign_id, scope_id)
);
CREATE UNIQUE INDEX IF NOT EXISTS uq_outcome_snapshot
    ON outcome_reports(campaign_id, ad_id, scope_id, success_event, reported_at, source_report_id);
CREATE INDEX IF NOT EXISTS idx_outcome_lookup
    ON outcome_reports(campaign_id, success_event, ad_id, scope_id, reported_at);
CREATE INDEX IF NOT EXISTS idx_outcome_status
    ON outcome_reports(status, settled_at);

CREATE TABLE IF NOT EXISTS secondary_reports (
    source_report_id TEXT PRIMARY KEY NOT NULL,
    campaign_id TEXT NOT NULL,
    ad_id TEXT NOT NULL,
    scope_id TEXT NOT NULL,
    secondary_metric TEXT NOT NULL,
    numerator REAL CHECK (numerator IS NULL OR numerator >= 0),
    denominator REAL CHECK (denominator IS NULL OR denominator >= 0),
    secondary_rate_pct REAL CHECK (
        secondary_rate_pct IS NULL OR (secondary_rate_pct >= 0 AND secondary_rate_pct <= 100)
    ),
    status TEXT NOT NULL CHECK (status IN (
        'settled', 'confirmed', 'complete', 'completed', 'final',
        'pending', 'in_progress', 'provisional', 'unsettled',
        'incomplete', 'void'
    )),
    reported_at TEXT NOT NULL,
    reviewed_at TEXT,
    expected_available_at TEXT,
    FOREIGN KEY (campaign_id, scope_id) REFERENCES scopes(campaign_id, scope_id)
);
CREATE UNIQUE INDEX IF NOT EXISTS uq_secondary_snapshot
    ON secondary_reports(campaign_id, ad_id, scope_id, secondary_metric, reported_at, source_report_id);
CREATE INDEX IF NOT EXISTS idx_secondary_lookup
    ON secondary_reports(campaign_id, secondary_metric, ad_id, scope_id, reported_at);
CREATE INDEX IF NOT EXISTS idx_secondary_status
    ON secondary_reports(status, reviewed_at);

CREATE TABLE IF NOT EXISTS ad_limits (
    campaign_id TEXT NOT NULL,
    ad_id TEXT NOT NULL,
    scope_id TEXT NOT NULL,
    max_spend_cap_usd REAL CHECK (max_spend_cap_usd IS NULL OR max_spend_cap_usd >= 0),
    block_size_usd REAL CHECK (block_size_usd IS NULL OR block_size_usd > 0),
    status TEXT NOT NULL CHECK (status IN ('active', 'paused', 'closed', 'expired')),
    effective_from TEXT NOT NULL,
    effective_until TEXT CHECK (effective_until IS NULL OR effective_until > effective_from),
    PRIMARY KEY (campaign_id, ad_id, scope_id, effective_from),
    FOREIGN KEY (campaign_id, scope_id) REFERENCES scopes(campaign_id, scope_id)
);
CREATE INDEX IF NOT EXISTS idx_ad_limits_lookup
    ON ad_limits(campaign_id, ad_id, scope_id, status, effective_from, effective_until);
"""

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ISO_DATETIME_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2})?$"
)


class EvidenceUnavailable(BaseModel):
    """Returned when evidence.sqlite does not exist."""

    status: Literal["evidence_unavailable"] = "evidence_unavailable"
    reason: str
    db_path: str


class ScopeRecord(BaseModel):
    """Validated row from evidence.sqlite 'scopes' table."""

    scope_id: str
    campaign_id: str
    market: str
    status: Literal["active", "closed", "suspended", "pending_approval"]
    is_eligible: bool
    scope_spend_cap_usd: float | None = None
    effective_from: str
    effective_until: str | None = None


class OutcomeReportRecord(BaseModel):
    """Validated row from evidence.sqlite 'outcome_reports' table."""

    source_report_id: str
    campaign_id: str
    ad_id: str
    scope_id: str
    success_event: str
    outcome_count: float | None = None
    outcome_value_usd: float | None = None
    incentive_cost_usd: float | None = None
    status: str
    reported_at: str
    settled_at: str | None = None
    expected_available_at: str | None = None


class SecondaryReportRecord(BaseModel):
    """Validated row from evidence.sqlite 'secondary_reports' table."""

    source_report_id: str
    campaign_id: str
    ad_id: str
    scope_id: str
    secondary_metric: str
    numerator: float | None = None
    denominator: float | None = None
    secondary_rate_pct: float | None = None
    status: str
    reported_at: str
    reviewed_at: str | None = None
    expected_available_at: str | None = None


class AdLimitRecord(BaseModel):
    """Validated row from evidence.sqlite 'ad_limits' table."""

    campaign_id: str
    ad_id: str
    scope_id: str
    max_spend_cap_usd: float | None = None
    block_size_usd: float | None = None
    status: Literal["active", "paused", "closed", "expired"]
    effective_from: str
    effective_until: str | None = None


class EvidenceTableValidation(BaseModel):
    """Validation summary for a single evidence.sqlite table."""

    is_valid: bool
    table_name: str
    row_count: int
    columns: list[str] = Field(default_factory=list)
    missing_columns: list[str] = Field(default_factory=list)
    duplicate_primary_keys: int = 0
    conflicting_duplicate_count: int = 0
    orphan_scope_fk_count: int = 0
    orphan_ad_fk_count: int = 0
    overlapping_window_count: int = 0
    missing_values_by_column: dict[str, int] = Field(default_factory=dict)
    zero_values_by_column: dict[str, int] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)


class EvidenceDatabaseStatus(BaseModel):
    """Availability and row counts for evidence.sqlite."""

    available: bool
    db_path: str
    table_row_counts: dict[str, int] = Field(default_factory=dict)
    missing_tables: list[str] = Field(default_factory=list)
    detail: str


class EvidenceDatabaseBundle(BaseModel):
    """Validated read-only bundle of all four evidence.sqlite tables."""

    db_path: str
    is_valid: bool
    scopes: list[ScopeRecord] = Field(default_factory=list)
    outcome_reports: list[OutcomeReportRecord] = Field(default_factory=list)
    secondary_reports: list[SecondaryReportRecord] = Field(default_factory=list)
    ad_limits: list[AdLimitRecord] = Field(default_factory=list)
    validations: dict[str, EvidenceTableValidation] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)


def init_evidence_schema(db_path: str | Path) -> Path:
    """Create an empty evidence.sqlite schema at an explicit target path."""
    target = Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(target) as conn:
        conn.executescript(EVIDENCE_SCHEMA_SQL)
    return target


def parse_iso_timestamp(value: Any) -> datetime | None:
    """Parse an ISO-8601 date or UTC/offset datetime; return None if invalid."""
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None

    if _ISO_DATE_RE.match(text):
        try:
            dt = datetime.fromisoformat(text)
            return dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return None

    if _ISO_DATETIME_RE.match(text):
        normalized = f"{text[:-1]}+00:00" if text.endswith("Z") else text
        try:
            dt = datetime.fromisoformat(normalized)
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    return None


def is_in_half_open_window(
    target: str,
    effective_from: str,
    effective_until: str | None,
) -> bool:
    """Check half-open interval membership [effective_from, effective_until)."""
    ts_target = parse_iso_timestamp(target)
    ts_from = parse_iso_timestamp(effective_from)
    if ts_target is None or ts_from is None:
        return False
    if ts_target < ts_from:
        return False
    if effective_until is None:
        return True
    ts_until = parse_iso_timestamp(effective_until)
    if ts_until is None:
        return False
    return ts_target < ts_until


def _windows_overlap(
    start_a: datetime,
    end_a: datetime | None,
    start_b: datetime,
    end_b: datetime | None,
) -> bool:
    """Return True when two half-open windows [start, end) intersect."""
    cond_a = end_b is None or start_a < end_b
    cond_b = end_a is None or start_b < end_a
    return cond_a and cond_b


def _check_required_text(
    df: pd.DataFrame,
    columns: tuple[str, ...],
    table_name: str,
) -> list[str]:
    errors: list[str] = []
    for col in columns:
        if col not in df.columns or df.empty:
            continue
        null_cnt = int(df[col].isna().sum())
        blank_cnt = int(df[col].dropna().astype(str).str.strip().eq("").sum())
        if null_cnt + blank_cnt > 0:
            errors.append(
                f"Required column '{col}' in '{table_name}' has {null_cnt + blank_cnt} empty value(s)."
            )
    return errors


def _validate_optional_number_series(
    series: pd.Series,
    column_name: str,
    table_name: str,
    *,
    strictly_positive: bool = False,
    max_value: float | None = None,
) -> tuple[int, list[str]]:
    """Validate optional finite numbers while preserving NULL and distinguishing zero."""
    missing_mask = series.isna()
    if pd.api.types.is_bool_dtype(series):
        bool_mask = ~missing_mask
    elif series.dtype == object:
        bool_mask = series.map(lambda v: isinstance(v, bool))
    else:
        bool_mask = pd.Series(False, index=series.index)

    coerced = pd.to_numeric(series, errors="coerce")
    non_finite_mask = coerced.notna() & ~np.isfinite(coerced)
    non_numeric_mask = (~missing_mask) & (coerced.isna() | bool_mask | non_finite_mask)
    valid_mask = (~missing_mask) & (~non_numeric_mask)

    zero_count = int((valid_mask & (coerced == 0)).sum())
    errors: list[str] = []

    bad_num = int(non_numeric_mask.sum())
    if bad_num > 0:
        errors.append(
            f"Column '{column_name}' in '{table_name}' has {bad_num} non-numeric value(s)."
        )

    if strictly_positive:
        non_pos = int((valid_mask & (coerced <= 0)).sum())
        if non_pos > 0:
            errors.append(
                f"Column '{column_name}' in '{table_name}' requires strictly positive values (> 0); found {non_pos} invalid value(s)."
            )
    else:
        neg_cnt = int((valid_mask & (coerced < 0)).sum())
        if neg_cnt > 0:
            errors.append(
                f"Column '{column_name}' in '{table_name}' has {neg_cnt} negative value(s)."
            )

    if max_value is not None:
        above_max = int((valid_mask & (coerced > max_value)).sum())
        if above_max > 0:
            errors.append(
                f"Column '{column_name}' in '{table_name}' exceeds maximum {max_value} in {above_max} row(s)."
            )

    return zero_count, errors


def _clean_optional_float(value: Any) -> float | None:
    cleaned = _clean_optional_number(value)
    if cleaned is None:
        return None
    return float(cleaned)


def _open_evidence_readonly(db_path: Path) -> sqlite3.Connection:
    conn = _open_readonly_connection(db_path)
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def get_evidence_database_status(
    evidence_db_path: str | Path | None = None,
) -> EvidenceDatabaseStatus:
    """Inspect read-only existence and row counts for evidence.sqlite."""
    resolved = (
        Path(evidence_db_path)
        if evidence_db_path is not None
        else DEFAULT_EVIDENCE_DB_PATH
    )
    if not resolved.is_file():
        return EvidenceDatabaseStatus(
            available=False,
            db_path=str(resolved),
            missing_tables=list(EVIDENCE_TABLES),
            detail=f"Evidence SQLite database not found: {resolved}",
        )

    counts: dict[str, int] = {}
    missing_tables: list[str] = []
    try:
        with _open_evidence_readonly(resolved) as conn:
            for tbl in EVIDENCE_TABLES:
                if _table_exists(conn, tbl):
                    counts[tbl] = int(
                        conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
                    )
                else:
                    missing_tables.append(tbl)
    except sqlite3.Error as exc:
        return EvidenceDatabaseStatus(
            available=False,
            db_path=str(resolved),
            missing_tables=list(EVIDENCE_TABLES),
            detail=f"SQLite error reading {resolved.name}: {exc}",
        )

    if missing_tables:
        return EvidenceDatabaseStatus(
            available=False,
            db_path=str(resolved),
            table_row_counts=counts,
            missing_tables=missing_tables,
            detail=f"Missing table(s) in {resolved.name}: {', '.join(missing_tables)}",
        )

    summary_parts = ", ".join(f"{tbl}={counts[tbl]}" for tbl in EVIDENCE_TABLES)
    return EvidenceDatabaseStatus(
        available=True,
        db_path=str(resolved),
        table_row_counts=counts,
        detail=f"{resolved.name} available (read-only: {summary_parts})",
    )


def _read_table_df(
    db_path: Path,
    table_name: str,
    expected_columns: tuple[str, ...],
) -> tuple[pd.DataFrame | None, EvidenceTableValidation | None]:
    with _open_evidence_readonly(db_path) as conn:
        if not _table_exists(conn, table_name):
            return None, EvidenceTableValidation(
                is_valid=False,
                table_name=table_name,
                row_count=0,
                missing_columns=list(expected_columns),
                errors=[f"Table '{table_name}' does not exist in {db_path.name}."],
            )
        df = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
    return df, None


def load_scopes_table(
    evidence_db_path: str | Path | None = None,
) -> tuple[list[ScopeRecord], EvidenceTableValidation] | EvidenceUnavailable:
    """Load and validate 'scopes' table strictly in read-only mode."""
    resolved = (
        Path(evidence_db_path)
        if evidence_db_path is not None
        else DEFAULT_EVIDENCE_DB_PATH
    )
    if not resolved.is_file():
        return EvidenceUnavailable(
            reason=f"Evidence SQLite database not found: {resolved}",
            db_path=str(resolved),
        )

    df, missing_val = _read_table_df(resolved, "scopes", EXPECTED_SCOPE_COLUMNS)
    if missing_val is not None or df is None:
        assert missing_val is not None
        return [], missing_val

    columns = [str(c) for c in df.columns]
    missing_cols = [c for c in EXPECTED_SCOPE_COLUMNS if c not in columns]
    errors: list[str] = []
    if missing_cols:
        errors.append(f"Missing required columns in 'scopes': {', '.join(missing_cols)}.")

    errors.extend(
        _check_required_text(
            df,
            ("scope_id", "campaign_id", "market", "status", "effective_from"),
            "scopes",
        )
    )

    dup_pks = 0
    if "scope_id" in df.columns and not df.empty:
        dup_pks = int(
            df["scope_id"].dropna().astype(str).str.strip().duplicated(keep="first").sum()
        )
        if dup_pks > 0:
            errors.append(f"Found {dup_pks} duplicate scope_id row(s) in 'scopes'.")

    if "status" in df.columns and not df.empty:
        bad_status = [
            s
            for s in df["status"].dropna().astype(str).str.strip().tolist()
            if s not in SCOPE_STATUSES
        ]
        if bad_status:
            errors.append(
                f"Invalid scope status value(s) in 'scopes': {sorted(set(bad_status))}."
            )

    if "is_eligible" in df.columns and not df.empty:
        elig_nulls = int(df["is_eligible"].isna().sum())
        if elig_nulls > 0:
            errors.append(f"Column 'is_eligible' in 'scopes' has {elig_nulls} NULL value(s).")
        for raw_val in df["is_eligible"].dropna().tolist():
            if isinstance(raw_val, bool):
                continue
            try:
                if int(raw_val) not in (0, 1) or float(raw_val) not in (0.0, 1.0):
                    raise ValueError
            except (TypeError, ValueError):
                errors.append(
                    f"Invalid is_eligible value '{raw_val}' in 'scopes' (expected 0/1)."
                )
                break

    zero_vals: dict[str, int] = {}
    if "scope_spend_cap_usd" in df.columns:
        z_cnt, num_errs = _validate_optional_number_series(
            df["scope_spend_cap_usd"], "scope_spend_cap_usd", "scopes"
        )
        zero_vals["scope_spend_cap_usd"] = z_cnt
        errors.extend(num_errs)

    if {"effective_from", "effective_until"}.issubset(df.columns) and not df.empty:
        for idx, row in df.iterrows():
            ts_from = parse_iso_timestamp(row["effective_from"])
            if ts_from is None:
                errors.append(
                    f"Malformed 'effective_from' timestamp '{row['effective_from']}' in 'scopes' row {idx}."
                )
                continue
            if pd.notna(row["effective_until"]) and str(row["effective_until"]).strip():
                ts_until = parse_iso_timestamp(row["effective_until"])
                if ts_until is None:
                    errors.append(
                        f"Malformed 'effective_until' timestamp '{row['effective_until']}' in 'scopes' row {idx}."
                    )
                elif ts_until <= ts_from:
                    errors.append(
                        f"Invalid half-open window [effective_from, effective_until) in 'scopes' row {idx}: "
                        f"'{row['effective_until']}' <= '{row['effective_from']}'."
                    )

    missing_vals = {str(c): int(df[c].isna().sum()) for c in df.columns}
    validation = EvidenceTableValidation(
        is_valid=len(errors) == 0,
        table_name="scopes",
        row_count=int(len(df)),
        columns=columns,
        missing_columns=missing_cols,
        duplicate_primary_keys=dup_pks,
        missing_values_by_column=missing_vals,
        zero_values_by_column=zero_vals,
        errors=errors,
    )
    if not validation.is_valid:
        return [], validation

    records = [
        ScopeRecord(
            scope_id=str(row["scope_id"]).strip(),
            campaign_id=str(row["campaign_id"]).strip(),
            market=str(row["market"]).strip(),
            status=str(row["status"]).strip(),  # type: ignore[arg-type]
            is_eligible=bool(int(row["is_eligible"])),
            scope_spend_cap_usd=_clean_optional_float(row["scope_spend_cap_usd"]),
            effective_from=str(row["effective_from"]).strip(),
            effective_until=_clean_optional_text(row["effective_until"]),
        )
        for _, row in df.iterrows()
    ]
    return records, validation


def _resolve_known_ad_pairs(
    ads_db_path: str | Path | None,
) -> tuple[set[tuple[str, str]] | None, list[str]]:
    """Return known (campaign_id, ad_id) pairs from ads.sqlite when available."""
    resolved_ads = Path(ads_db_path) if ads_db_path is not None else DEFAULT_ADS_DB_PATH
    if ads_db_path is not None and not resolved_ads.is_file():
        return None, [f"Referenced ads SQLite database not found: {resolved_ads}"]
    if not resolved_ads.is_file():
        return None, []
    loaded = load_ads_table(resolved_ads)
    if isinstance(loaded, SQLiteUnavailable):
        return None, [loaded.reason]
    ads_rows, ads_val = loaded
    if not ads_val.is_valid:
        return None, ["Invalid ads SQLite database: " + " ".join(ads_val.errors)]
    return {(a.campaign_id, a.ad_id) for a in ads_rows}, []


def _check_foreign_keys(
    df: pd.DataFrame,
    table_name: str,
    known_scopes: set[tuple[str, str]] | None,
    known_ads: set[tuple[str, str]] | None,
) -> tuple[int, int, list[str]]:
    orphan_scopes = 0
    orphan_ads = 0
    errors: list[str] = []

    if df.empty or not {"campaign_id", "scope_id"}.issubset(df.columns):
        return orphan_scopes, orphan_ads, errors

    if known_scopes is not None:
        for _, row in df.iterrows():
            pair = (str(row["campaign_id"]).strip(), str(row["scope_id"]).strip())
            if pair not in known_scopes:
                orphan_scopes += 1
        if orphan_scopes > 0:
            errors.append(
                f"Found {orphan_scopes} foreign-key violation(s) in '{table_name}' referencing scopes(campaign_id, scope_id)."
            )

    if known_ads is not None and "ad_id" in df.columns:
        for _, row in df.iterrows():
            pair = (str(row["campaign_id"]).strip(), str(row["ad_id"]).strip())
            if pair not in known_ads:
                orphan_ads += 1
        if orphan_ads > 0:
            errors.append(
                f"Found {orphan_ads} foreign-key violation(s) in '{table_name}' referencing ads(campaign_id, ad_id)."
            )

    return orphan_scopes, orphan_ads, errors


def load_outcome_reports_table(
    evidence_db_path: str | Path | None = None,
    *,
    ads_db_path: str | Path | None = None,
    known_scopes: set[tuple[str, str]] | None = None,
    known_ads: set[tuple[str, str]] | None = None,
) -> tuple[list[OutcomeReportRecord], EvidenceTableValidation] | EvidenceUnavailable:
    """Load and validate 'outcome_reports' table strictly in read-only mode."""
    resolved = (
        Path(evidence_db_path)
        if evidence_db_path is not None
        else DEFAULT_EVIDENCE_DB_PATH
    )
    if not resolved.is_file():
        return EvidenceUnavailable(
            reason=f"Evidence SQLite database not found: {resolved}",
            db_path=str(resolved),
        )

    df, missing_val = _read_table_df(
        resolved, "outcome_reports", EXPECTED_OUTCOME_REPORT_COLUMNS
    )
    if missing_val is not None or df is None:
        assert missing_val is not None
        return [], missing_val

    if known_scopes is None:
        scopes_res = load_scopes_table(resolved)
        if isinstance(scopes_res, EvidenceUnavailable):
            return scopes_res
        scope_rows, scope_val = scopes_res
        if scope_val.is_valid:
            known_scopes = {(s.campaign_id, s.scope_id) for s in scope_rows}

    extra_fk_errs: list[str] = []
    if known_ads is None:
        known_ads, extra_fk_errs = _resolve_known_ad_pairs(ads_db_path)

    columns = [str(c) for c in df.columns]
    missing_cols = [c for c in EXPECTED_OUTCOME_REPORT_COLUMNS if c not in columns]
    errors: list[str] = list(extra_fk_errs)
    if missing_cols:
        errors.append(
            f"Missing required columns in 'outcome_reports': {', '.join(missing_cols)}."
        )

    errors.extend(
        _check_required_text(
            df,
            (
                "source_report_id",
                "campaign_id",
                "ad_id",
                "scope_id",
                "success_event",
                "status",
                "reported_at",
            ),
            "outcome_reports",
        )
    )

    dup_pks = 0
    if "source_report_id" in df.columns and not df.empty:
        dup_pks = int(
            df["source_report_id"]
            .dropna()
            .astype(str)
            .str.strip()
            .duplicated(keep="first")
            .sum()
        )
        if dup_pks > 0:
            errors.append(
                f"Found {dup_pks} duplicate source_report_id row(s) in 'outcome_reports'."
            )

    if "status" in df.columns and not df.empty:
        bad_status = [
            s
            for s in df["status"].dropna().astype(str).str.strip().str.lower().tolist()
            if s not in REPORT_STATUSES
        ]
        if bad_status:
            errors.append(
                f"Invalid status value(s) in 'outcome_reports': {sorted(set(bad_status))}."
            )

    zero_vals: dict[str, int] = {}
    for col in ("outcome_count", "outcome_value_usd", "incentive_cost_usd"):
        if col in df.columns:
            z_cnt, num_errs = _validate_optional_number_series(
                df[col], col, "outcome_reports"
            )
            zero_vals[col] = z_cnt
            errors.extend(num_errs)

    if {"status", "reported_at", "settled_at", "expected_available_at", "outcome_count"}.issubset(
        df.columns
    ) and not df.empty:
        for idx, row in df.iterrows():
            ts_rep = parse_iso_timestamp(row["reported_at"])
            if ts_rep is None:
                errors.append(
                    f"Malformed 'reported_at' timestamp '{row['reported_at']}' in 'outcome_reports' row {idx}."
                )
            for ts_col in ("settled_at", "expected_available_at"):
                raw_ts = row[ts_col]
                if pd.notna(raw_ts) and str(raw_ts).strip():
                    if parse_iso_timestamp(raw_ts) is None:
                        errors.append(
                            f"Malformed '{ts_col}' timestamp '{raw_ts}' in 'outcome_reports' row {idx}."
                        )

            norm_status = str(row["status"]).strip().lower()
            if norm_status in SETTLED_EVIDENCE_STATUSES:
                if pd.isna(row["outcome_count"]):
                    errors.append(
                        f"Settled row in 'outcome_reports' (row {idx}) has NULL outcome_count."
                    )
                if pd.isna(row["settled_at"]) or not str(row["settled_at"]).strip():
                    errors.append(
                        f"Settled row in 'outcome_reports' (row {idx}) is missing settled_at."
                    )

    # Detect duplicate/conflicting snapshots sharing (campaign_id, ad_id, scope_id, success_event, reported_at)
    conflicts = 0
    snapshot_key_cols = ["campaign_id", "ad_id", "scope_id", "success_event", "reported_at"]
    if set(snapshot_key_cols).issubset(df.columns) and not df.empty:
        norm_df = df.copy()
        for col in snapshot_key_cols:
            norm_df[col] = norm_df[col].fillna("").astype(str).str.strip()
        grouped = norm_df.groupby(snapshot_key_cols, dropna=False)
        for key, grp in grouped:
            if len(grp) > 1:
                conflicts += len(grp) - 1
                errors.append(
                    f"Conflicting/duplicate outcome snapshot(s) for key {key}: {len(grp)} rows share reported_at."
                )

    orphan_scopes, orphan_ads, fk_errs = _check_foreign_keys(
        df, "outcome_reports", known_scopes, known_ads
    )
    errors.extend(fk_errs)

    missing_vals = {str(c): int(df[c].isna().sum()) for c in df.columns}
    validation = EvidenceTableValidation(
        is_valid=len(errors) == 0,
        table_name="outcome_reports",
        row_count=int(len(df)),
        columns=columns,
        missing_columns=missing_cols,
        duplicate_primary_keys=dup_pks,
        conflicting_duplicate_count=conflicts,
        orphan_scope_fk_count=orphan_scopes,
        orphan_ad_fk_count=orphan_ads,
        missing_values_by_column=missing_vals,
        zero_values_by_column=zero_vals,
        errors=errors,
    )
    if not validation.is_valid:
        return [], validation

    records = [
        OutcomeReportRecord(
            source_report_id=str(row["source_report_id"]).strip(),
            campaign_id=str(row["campaign_id"]).strip(),
            ad_id=str(row["ad_id"]).strip(),
            scope_id=str(row["scope_id"]).strip(),
            success_event=str(row["success_event"]).strip(),
            outcome_count=_clean_optional_float(row["outcome_count"]),
            outcome_value_usd=_clean_optional_float(row["outcome_value_usd"]),
            incentive_cost_usd=_clean_optional_float(row["incentive_cost_usd"]),
            status=str(row["status"]).strip().lower(),
            reported_at=str(row["reported_at"]).strip(),
            settled_at=_clean_optional_text(row["settled_at"]),
            expected_available_at=_clean_optional_text(row["expected_available_at"]),
        )
        for _, row in df.iterrows()
    ]
    return records, validation


def load_secondary_reports_table(
    evidence_db_path: str | Path | None = None,
    *,
    ads_db_path: str | Path | None = None,
    known_scopes: set[tuple[str, str]] | None = None,
    known_ads: set[tuple[str, str]] | None = None,
) -> tuple[list[SecondaryReportRecord], EvidenceTableValidation] | EvidenceUnavailable:
    """Load and validate 'secondary_reports' table strictly in read-only mode."""
    resolved = (
        Path(evidence_db_path)
        if evidence_db_path is not None
        else DEFAULT_EVIDENCE_DB_PATH
    )
    if not resolved.is_file():
        return EvidenceUnavailable(
            reason=f"Evidence SQLite database not found: {resolved}",
            db_path=str(resolved),
        )

    df, missing_val = _read_table_df(
        resolved, "secondary_reports", EXPECTED_SECONDARY_REPORT_COLUMNS
    )
    if missing_val is not None or df is None:
        assert missing_val is not None
        return [], missing_val

    if known_scopes is None:
        scopes_res = load_scopes_table(resolved)
        if isinstance(scopes_res, EvidenceUnavailable):
            return scopes_res
        scope_rows, scope_val = scopes_res
        if scope_val.is_valid:
            known_scopes = {(s.campaign_id, s.scope_id) for s in scope_rows}

    extra_fk_errs: list[str] = []
    if known_ads is None:
        known_ads, extra_fk_errs = _resolve_known_ad_pairs(ads_db_path)

    columns = [str(c) for c in df.columns]
    missing_cols = [c for c in EXPECTED_SECONDARY_REPORT_COLUMNS if c not in columns]
    errors: list[str] = list(extra_fk_errs)
    if missing_cols:
        errors.append(
            f"Missing required columns in 'secondary_reports': {', '.join(missing_cols)}."
        )

    errors.extend(
        _check_required_text(
            df,
            (
                "source_report_id",
                "campaign_id",
                "ad_id",
                "scope_id",
                "secondary_metric",
                "status",
                "reported_at",
            ),
            "secondary_reports",
        )
    )

    dup_pks = 0
    if "source_report_id" in df.columns and not df.empty:
        dup_pks = int(
            df["source_report_id"]
            .dropna()
            .astype(str)
            .str.strip()
            .duplicated(keep="first")
            .sum()
        )
        if dup_pks > 0:
            errors.append(
                f"Found {dup_pks} duplicate source_report_id row(s) in 'secondary_reports'."
            )

    if "status" in df.columns and not df.empty:
        bad_status = [
            s
            for s in df["status"].dropna().astype(str).str.strip().str.lower().tolist()
            if s not in REPORT_STATUSES
        ]
        if bad_status:
            errors.append(
                f"Invalid status value(s) in 'secondary_reports': {sorted(set(bad_status))}."
            )

    zero_vals: dict[str, int] = {}
    for col, max_v in (("numerator", None), ("denominator", None), ("secondary_rate_pct", 100.0)):
        if col in df.columns:
            z_cnt, num_errs = _validate_optional_number_series(
                df[col], col, "secondary_reports", max_value=max_v
            )
            zero_vals[col] = z_cnt
            errors.extend(num_errs)

    if {
        "status",
        "reported_at",
        "reviewed_at",
        "expected_available_at",
        "numerator",
        "denominator",
        "secondary_rate_pct",
    }.issubset(df.columns) and not df.empty:
        for idx, row in df.iterrows():
            if parse_iso_timestamp(row["reported_at"]) is None:
                errors.append(
                    f"Malformed 'reported_at' timestamp '{row['reported_at']}' in 'secondary_reports' row {idx}."
                )
            for ts_col in ("reviewed_at", "expected_available_at"):
                raw_ts = row[ts_col]
                if pd.notna(raw_ts) and str(raw_ts).strip():
                    if parse_iso_timestamp(raw_ts) is None:
                        errors.append(
                            f"Malformed '{ts_col}' timestamp '{raw_ts}' in 'secondary_reports' row {idx}."
                        )

            num_v = _clean_optional_float(row["numerator"])
            den_v = _clean_optional_float(row["denominator"])
            rate_v = _clean_optional_float(row["secondary_rate_pct"])

            if den_v is not None and den_v == 0.0 and rate_v is not None:
                errors.append(
                    f"Indeterminate zero denominator has non-null secondary_rate_pct ({rate_v}) in 'secondary_reports' row {idx}."
                )
            if (
                num_v is not None
                and den_v is not None
                and den_v > 0
                and rate_v is not None
            ):
                computed = (num_v / den_v) * 100.0
                if abs(computed - rate_v) > 0.1:
                    errors.append(
                        f"Secondary rate inconsistency in row {idx}: {num_v}/{den_v}={computed:.2f}% != {rate_v}%."
                    )

            norm_status = str(row["status"]).strip().lower()
            if norm_status in SETTLED_EVIDENCE_STATUSES:
                if rate_v is None:
                    errors.append(
                        f"Confirmed row in 'secondary_reports' (row {idx}) has NULL secondary_rate_pct."
                    )
                if pd.isna(row["reviewed_at"]) or not str(row["reviewed_at"]).strip():
                    errors.append(
                        f"Confirmed row in 'secondary_reports' (row {idx}) is missing reviewed_at."
                    )

    conflicts = 0
    snapshot_key_cols = ["campaign_id", "ad_id", "scope_id", "secondary_metric", "reported_at"]
    if set(snapshot_key_cols).issubset(df.columns) and not df.empty:
        norm_df = df.copy()
        for col in snapshot_key_cols:
            norm_df[col] = norm_df[col].fillna("").astype(str).str.strip()
        grouped = norm_df.groupby(snapshot_key_cols, dropna=False)
        for key, grp in grouped:
            if len(grp) > 1:
                conflicts += len(grp) - 1
                errors.append(
                    f"Conflicting/duplicate secondary snapshot(s) for key {key}: {len(grp)} rows share reported_at."
                )

    orphan_scopes, orphan_ads, fk_errs = _check_foreign_keys(
        df, "secondary_reports", known_scopes, known_ads
    )
    errors.extend(fk_errs)

    missing_vals = {str(c): int(df[c].isna().sum()) for c in df.columns}
    validation = EvidenceTableValidation(
        is_valid=len(errors) == 0,
        table_name="secondary_reports",
        row_count=int(len(df)),
        columns=columns,
        missing_columns=missing_cols,
        duplicate_primary_keys=dup_pks,
        conflicting_duplicate_count=conflicts,
        orphan_scope_fk_count=orphan_scopes,
        orphan_ad_fk_count=orphan_ads,
        missing_values_by_column=missing_vals,
        zero_values_by_column=zero_vals,
        errors=errors,
    )
    if not validation.is_valid:
        return [], validation

    records = [
        SecondaryReportRecord(
            source_report_id=str(row["source_report_id"]).strip(),
            campaign_id=str(row["campaign_id"]).strip(),
            ad_id=str(row["ad_id"]).strip(),
            scope_id=str(row["scope_id"]).strip(),
            secondary_metric=str(row["secondary_metric"]).strip(),
            numerator=_clean_optional_float(row["numerator"]),
            denominator=_clean_optional_float(row["denominator"]),
            secondary_rate_pct=_clean_optional_float(row["secondary_rate_pct"]),
            status=str(row["status"]).strip().lower(),
            reported_at=str(row["reported_at"]).strip(),
            reviewed_at=_clean_optional_text(row["reviewed_at"]),
            expected_available_at=_clean_optional_text(row["expected_available_at"]),
        )
        for _, row in df.iterrows()
    ]
    return records, validation


def load_ad_limits_table(
    evidence_db_path: str | Path | None = None,
    *,
    ads_db_path: str | Path | None = None,
    known_scopes: set[tuple[str, str]] | None = None,
    known_ads: set[tuple[str, str]] | None = None,
) -> tuple[list[AdLimitRecord], EvidenceTableValidation] | EvidenceUnavailable:
    """Load and validate 'ad_limits' table strictly in read-only mode."""
    resolved = (
        Path(evidence_db_path)
        if evidence_db_path is not None
        else DEFAULT_EVIDENCE_DB_PATH
    )
    if not resolved.is_file():
        return EvidenceUnavailable(
            reason=f"Evidence SQLite database not found: {resolved}",
            db_path=str(resolved),
        )

    df, missing_val = _read_table_df(resolved, "ad_limits", EXPECTED_AD_LIMIT_COLUMNS)
    if missing_val is not None or df is None:
        assert missing_val is not None
        return [], missing_val

    if known_scopes is None:
        scopes_res = load_scopes_table(resolved)
        if isinstance(scopes_res, EvidenceUnavailable):
            return scopes_res
        scope_rows, scope_val = scopes_res
        if scope_val.is_valid:
            known_scopes = {(s.campaign_id, s.scope_id) for s in scope_rows}

    extra_fk_errs: list[str] = []
    if known_ads is None:
        known_ads, extra_fk_errs = _resolve_known_ad_pairs(ads_db_path)

    columns = [str(c) for c in df.columns]
    missing_cols = [c for c in EXPECTED_AD_LIMIT_COLUMNS if c not in columns]
    errors: list[str] = list(extra_fk_errs)
    if missing_cols:
        errors.append(
            f"Missing required columns in 'ad_limits': {', '.join(missing_cols)}."
        )

    errors.extend(
        _check_required_text(
            df,
            ("campaign_id", "ad_id", "scope_id", "status", "effective_from"),
            "ad_limits",
        )
    )

    pk_cols = ["campaign_id", "ad_id", "scope_id", "effective_from"]
    dup_pks = 0
    if set(pk_cols).issubset(df.columns) and not df.empty:
        norm_pk_df = df[pk_cols].fillna("").astype(str).apply(lambda s: s.str.strip())
        dup_pks = int(norm_pk_df.duplicated(keep="first").sum())
        if dup_pks > 0:
            errors.append(
                f"Found {dup_pks} duplicate (campaign_id, ad_id, scope_id, effective_from) key(s) in 'ad_limits'."
            )

    if "status" in df.columns and not df.empty:
        bad_status = [
            s
            for s in df["status"].dropna().astype(str).str.strip().tolist()
            if s not in AD_LIMIT_STATUSES
        ]
        if bad_status:
            errors.append(
                f"Invalid status value(s) in 'ad_limits': {sorted(set(bad_status))}."
            )

    zero_vals: dict[str, int] = {}
    if "max_spend_cap_usd" in df.columns:
        z_cap, cap_errs = _validate_optional_number_series(
            df["max_spend_cap_usd"], "max_spend_cap_usd", "ad_limits"
        )
        zero_vals["max_spend_cap_usd"] = z_cap
        errors.extend(cap_errs)
    if "block_size_usd" in df.columns:
        z_blk, blk_errs = _validate_optional_number_series(
            df["block_size_usd"], "block_size_usd", "ad_limits", strictly_positive=True
        )
        zero_vals["block_size_usd"] = z_blk
        errors.extend(blk_errs)

    overlapping_windows = 0
    if {"campaign_id", "ad_id", "scope_id", "effective_from", "effective_until"}.issubset(
        df.columns
    ) and not df.empty:
        by_target: dict[tuple[str, str, str], list[tuple[datetime, datetime | None]]] = {}
        for idx, row in df.iterrows():
            ts_from = parse_iso_timestamp(row["effective_from"])
            if ts_from is None:
                errors.append(
                    f"Malformed 'effective_from' timestamp '{row['effective_from']}' in 'ad_limits' row {idx}."
                )
                continue
            ts_until: datetime | None = None
            if pd.notna(row["effective_until"]) and str(row["effective_until"]).strip():
                ts_until = parse_iso_timestamp(row["effective_until"])
                if ts_until is None:
                    errors.append(
                        f"Malformed 'effective_until' timestamp '{row['effective_until']}' in 'ad_limits' row {idx}."
                    )
                    continue
                if ts_until <= ts_from:
                    errors.append(
                        f"Invalid half-open window [effective_from, effective_until) in 'ad_limits' row {idx}: "
                        f"'{row['effective_until']}' <= '{row['effective_from']}'."
                    )
                    continue

            tkey = (
                str(row["campaign_id"]).strip(),
                str(row["ad_id"]).strip(),
                str(row["scope_id"]).strip(),
            )
            for prev_from, prev_until in by_target.get(tkey, []):
                if _windows_overlap(prev_from, prev_until, ts_from, ts_until):
                    overlapping_windows += 1
                    errors.append(
                        f"Overlapping half-open effective windows in 'ad_limits' for {tkey}."
                    )
                    break
            by_target.setdefault(tkey, []).append((ts_from, ts_until))

    orphan_scopes, orphan_ads, fk_errs = _check_foreign_keys(
        df, "ad_limits", known_scopes, known_ads
    )
    errors.extend(fk_errs)

    missing_vals = {str(c): int(df[c].isna().sum()) for c in df.columns}
    validation = EvidenceTableValidation(
        is_valid=len(errors) == 0,
        table_name="ad_limits",
        row_count=int(len(df)),
        columns=columns,
        missing_columns=missing_cols,
        duplicate_primary_keys=dup_pks,
        orphan_scope_fk_count=orphan_scopes,
        orphan_ad_fk_count=orphan_ads,
        overlapping_window_count=overlapping_windows,
        missing_values_by_column=missing_vals,
        zero_values_by_column=zero_vals,
        errors=errors,
    )
    if not validation.is_valid:
        return [], validation

    records = [
        AdLimitRecord(
            campaign_id=str(row["campaign_id"]).strip(),
            ad_id=str(row["ad_id"]).strip(),
            scope_id=str(row["scope_id"]).strip(),
            max_spend_cap_usd=_clean_optional_float(row["max_spend_cap_usd"]),
            block_size_usd=_clean_optional_float(row["block_size_usd"]),
            status=str(row["status"]).strip(),  # type: ignore[arg-type]
            effective_from=str(row["effective_from"]).strip(),
            effective_until=_clean_optional_text(row["effective_until"]),
        )
        for _, row in df.iterrows()
    ]
    return records, validation


def load_evidence_database(
    evidence_db_path: str | Path | None = None,
    *,
    ads_db_path: str | Path | None = None,
) -> EvidenceDatabaseBundle | EvidenceUnavailable:
    """Load and validate all four tables in evidence.sqlite strictly read-only."""
    resolved = (
        Path(evidence_db_path)
        if evidence_db_path is not None
        else DEFAULT_EVIDENCE_DB_PATH
    )
    if not resolved.is_file():
        return EvidenceUnavailable(
            reason=f"Evidence SQLite database not found: {resolved}",
            db_path=str(resolved),
        )

    scopes_res = load_scopes_table(resolved)
    if isinstance(scopes_res, EvidenceUnavailable):
        return scopes_res
    scopes, scopes_val = scopes_res
    known_scopes = (
        {(s.campaign_id, s.scope_id) for s in scopes} if scopes_val.is_valid else None
    )

    known_ads, ads_errs = _resolve_known_ad_pairs(ads_db_path)

    outcomes_res = load_outcome_reports_table(
        resolved,
        ads_db_path=ads_db_path,
        known_scopes=known_scopes,
        known_ads=known_ads,
    )
    if isinstance(outcomes_res, EvidenceUnavailable):
        return outcomes_res
    outcomes, outcomes_val = outcomes_res

    sec_res = load_secondary_reports_table(
        resolved,
        ads_db_path=ads_db_path,
        known_scopes=known_scopes,
        known_ads=known_ads,
    )
    if isinstance(sec_res, EvidenceUnavailable):
        return sec_res
    secondaries, sec_val = sec_res

    limits_res = load_ad_limits_table(
        resolved,
        ads_db_path=ads_db_path,
        known_scopes=known_scopes,
        known_ads=known_ads,
    )
    if isinstance(limits_res, EvidenceUnavailable):
        return limits_res
    limits, limits_val = limits_res

    validations = {
        "scopes": scopes_val,
        "outcome_reports": outcomes_val,
        "secondary_reports": sec_val,
        "ad_limits": limits_val,
    }
    combined_errors = list(dict.fromkeys([*ads_errs, *[e for v in validations.values() for e in v.errors]]))
    is_valid = all(v.is_valid for v in validations.values()) and not ads_errs

    return EvidenceDatabaseBundle(
        db_path=str(resolved),
        is_valid=is_valid,
        scopes=scopes if is_valid else [],
        outcome_reports=outcomes if is_valid else [],
        secondary_reports=secondaries if is_valid else [],
        ad_limits=limits if is_valid else [],
        validations=validations,
        errors=combined_errors,
    )
