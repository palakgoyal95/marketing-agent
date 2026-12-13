"""Performance evidence retrieval, validation, and summarization tool.

Expected external performance CSV schema
--------------------------------------
Required columns:
    - campaign_id (str): Campaign identifier (e.g., "campaign_02").
    - ad_id (str): Creative / ad identifier (e.g., "ad_09").
    - market (str): Market or geography name (e.g., "California").
    - metric (str): Primary outcome metric name.
    - status (str): Settlement status (e.g., "settled", "pending", "incomplete").
    - spend_usd (float | null): Ad spend in USD; non-negative when present.
    - outcomes (float | null): Qualifying outcome count; non-negative when present.
    - secondary_metric (str | null): Guardrail metric name, if tracked.
    - secondary_rate_pct (float | null): Guardrail metric percentage; non-negative when present.

Optional columns:
    - delivery_id (str | null): Delivery or extract identifier.
    - as_of (str | null): Reporting cutoff date.
    - notes (str | null): Observation or audit notes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

REQUIRED_PERFORMANCE_COLUMNS: tuple[str, ...] = (
    "campaign_id",
    "ad_id",
    "market",
    "metric",
    "status",
    "spend_usd",
    "outcomes",
    "secondary_metric",
    "secondary_rate_pct",
)

OPTIONAL_PERFORMANCE_COLUMNS: tuple[str, ...] = (
    "delivery_id",
    "as_of",
    "notes",
)

PERFORMANCE_SCHEMA: dict[str, dict[str, Any]] = {
    "campaign_id": {"type": "str", "required": True, "nullable": False},
    "ad_id": {"type": "str", "required": True, "nullable": False},
    "market": {"type": "str", "required": True, "nullable": False},
    "metric": {"type": "str", "required": True, "nullable": False},
    "status": {"type": "str", "required": True, "nullable": False},
    "spend_usd": {"type": "float", "required": True, "nullable": True, "non_negative": True},
    "outcomes": {"type": "float", "required": True, "nullable": True, "non_negative": True},
    "secondary_metric": {"type": "str", "required": True, "nullable": True},
    "secondary_rate_pct": {
        "type": "float",
        "required": True,
        "nullable": True,
        "non_negative": True,
    },
    "delivery_id": {"type": "str", "required": False, "nullable": True},
    "as_of": {"type": "str", "required": False, "nullable": True},
    "notes": {"type": "str", "required": False, "nullable": True},
}

DEFAULT_PERFORMANCE_CSV_PATH: Path = (
    Path(__file__).resolve().parent.parent / "data" / "performance_evidence.csv"
)

SETTLED_STATUSES: frozenset[str] = frozenset(
    {"settled", "complete", "completed", "final"}
)

_NON_NULL_TEXT_COLUMNS: tuple[str, ...] = (
    "campaign_id",
    "ad_id",
    "market",
    "metric",
    "status",
)
_NUMERIC_NON_NEGATIVE_COLUMNS: tuple[str, ...] = (
    "spend_usd",
    "outcomes",
    "secondary_rate_pct",
)


class EvidenceUnavailable(BaseModel):
    """Returned when no external performance dataset exists."""

    status: Literal["evidence_unavailable"] = "evidence_unavailable"
    reason: str
    file_path: str | None = None
    campaign_id: str | None = None
    ad_id: str | None = None
    market: str | None = None
    metric: str | None = None


class PerformanceValidationResult(BaseModel):
    """Structured validation result for an external performance dataset."""

    is_valid: bool
    row_count: int
    column_count: int
    columns: list[str] = Field(default_factory=list)
    missing_columns: list[str] = Field(default_factory=list)
    extra_columns: list[str] = Field(default_factory=list)
    is_empty: bool
    missing_values_by_column: dict[str, int] = Field(default_factory=dict)
    zero_values_by_column: dict[str, int] = Field(default_factory=dict)
    status_counts: dict[str, int] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class PerformanceLoadResult:
    """Container for a loaded performance DataFrame and its validation report."""

    df: pd.DataFrame
    validation: PerformanceValidationResult
    file_path: str


class PerformanceRecord(BaseModel):
    """Single performance evidence record preserving status and missing values."""

    campaign_id: str
    ad_id: str
    market: str
    metric: str
    status: str
    spend_usd: float | None = None
    outcomes: float | None = None
    secondary_metric: str | None = None
    secondary_rate_pct: float | None = None
    delivery_id: str | None = None
    as_of: str | None = None
    notes: str | None = None
    scope_id: str | None = None
    impressions: int | None = None
    clicks: int | None = None
    interactions: int | None = None
    video_starts: int | float | None = None
    ad_source: Literal["campaign", "peer"] | None = None
    brand: str | None = None

    @property
    def is_settled(self) -> bool:
        """Return True when the record status indicates settled evidence."""
        return self.status.strip().lower() in SETTLED_STATUSES

    @property
    def is_complete(self) -> bool:
        """Return True when status is settled and primary numeric fields exist."""
        return (
            self.is_settled
            and self.spend_usd is not None
            and self.outcomes is not None
        )


class AdPerformanceSummary(BaseModel):
    """Aggregated summary for a single ad within a performance slice."""

    ad_id: str
    record_count: int
    statuses: list[str] = Field(default_factory=list)
    has_incomplete_or_pending: bool
    spend_usd: float | None = None
    outcomes: float | None = None
    cost_per_outcome: float | None = None


class PerformanceSummary(BaseModel):
    """Structured summary of queried performance evidence records."""

    total_records: int
    settled_count: int
    incomplete_or_pending_count: int
    status_counts: dict[str, int] = Field(default_factory=dict)
    unique_campaigns: list[str] = Field(default_factory=list)
    unique_ads: list[str] = Field(default_factory=list)
    unique_markets: list[str] = Field(default_factory=list)
    unique_metrics: list[str] = Field(default_factory=list)
    total_spend_usd: float | None = None
    total_outcomes: float | None = None
    missing_value_counts: dict[str, int] = Field(default_factory=dict)
    zero_value_counts: dict[str, int] = Field(default_factory=dict)
    comparable_for_ranking: bool
    ranking_status: Literal["comparable", "blocked", "unavailable"]
    ranking_blocked_reason: str | None = None
    ad_summaries: list[AdPerformanceSummary] = Field(default_factory=list)
    ranked_ads: list[AdPerformanceSummary] = Field(default_factory=list)


class PerformanceQueryResult(BaseModel):
    """Structured query result returned when a performance dataset is available."""

    status: Literal["ok"] = "ok"
    filters: dict[str, str | None]
    total_matched: int
    records: list[PerformanceRecord] = Field(default_factory=list)
    summary: PerformanceSummary
    validation: PerformanceValidationResult


def _clean_value(value: Any) -> Any:
    """Convert missing values to None and numpy scalars to native Python types."""
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def _validate_numeric_column(
    series: pd.Series,
    column_name: str,
) -> tuple[int, list[str]]:
    """Validate finite, non-negative numeric values while allowing missing values."""
    missing_mask = series.isna()

    if pd.api.types.is_bool_dtype(series):
        bool_mask = ~missing_mask
    elif series.dtype == object:
        bool_mask = series.map(lambda val: isinstance(val, bool))
    else:
        bool_mask = pd.Series(False, index=series.index)

    coerced = pd.to_numeric(series, errors="coerce")
    non_finite_mask = coerced.notna() & ~np.isfinite(coerced)
    non_numeric_mask = (~missing_mask) & (coerced.isna() | bool_mask | non_finite_mask)
    valid_numeric_mask = (~missing_mask) & (~non_numeric_mask)
    negative_mask = valid_numeric_mask & (coerced < 0)
    zero_count = int((valid_numeric_mask & (coerced == 0)).sum())

    errors: list[str] = []
    non_numeric_count = int(non_numeric_mask.sum())
    negative_count = int(negative_mask.sum())
    if non_numeric_count > 0:
        errors.append(
            f"'{column_name}' has {non_numeric_count} non-numeric value(s)."
        )
    if negative_count > 0:
        errors.append(f"'{column_name}' has {negative_count} negative value(s).")
    return zero_count, errors


def validate_performance_data(data: pd.DataFrame) -> PerformanceValidationResult:
    """Validate performance DataFrame schema and numeric/status integrity."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Performance data must be a pandas DataFrame.")

    columns = [str(col) for col in data.columns]
    column_set = set(columns)
    allowed_set = set(REQUIRED_PERFORMANCE_COLUMNS) | set(OPTIONAL_PERFORMANCE_COLUMNS)

    missing_columns = [col for col in REQUIRED_PERFORMANCE_COLUMNS if col not in column_set]
    extra_columns = [col for col in columns if col not in allowed_set]
    is_empty = bool(data.empty)

    missing_values = {str(col): int(data[col].isna().sum()) for col in data.columns}
    zero_values: dict[str, int] = {}
    errors: list[str] = []

    if missing_columns:
        errors.append(f"Missing required columns: {', '.join(missing_columns)}.")
    if extra_columns:
        errors.append(f"Unexpected extra columns: {', '.join(extra_columns)}.")
    if is_empty:
        errors.append("Performance dataset is empty (0 rows).")

    for col in _NON_NULL_TEXT_COLUMNS:
        if col in data.columns and not data.empty:
            null_count = int(data[col].isna().sum())
            blank_count = int(
                data[col].dropna().astype(str).str.strip().eq("").sum()
            )
            if null_count > 0 or blank_count > 0:
                errors.append(
                    f"Required identifier '{col}' has {null_count + blank_count} empty value(s)."
                )

    for col in _NUMERIC_NON_NEGATIVE_COLUMNS:
        if col in data.columns:
            zero_count, col_errors = _validate_numeric_column(data[col], col)
            zero_values[col] = zero_count
            errors.extend(col_errors)

    status_counts: dict[str, int] = {}
    if "status" in data.columns and not data.empty:
        counts = data["status"].dropna().astype(str).str.strip().value_counts()
        status_counts = {str(k): int(v) for k, v in counts.items()}

    return PerformanceValidationResult(
        is_valid=len(errors) == 0,
        row_count=int(len(data)),
        column_count=len(columns),
        columns=columns,
        missing_columns=missing_columns,
        extra_columns=extra_columns,
        is_empty=is_empty,
        missing_values_by_column=missing_values,
        zero_values_by_column=zero_values,
        status_counts=status_counts,
        errors=errors,
    )


def load_performance_data(
    file_path: str | Path | None = None,
) -> PerformanceLoadResult | EvidenceUnavailable:
    """Load an optional external performance CSV, or return EvidenceUnavailable."""
    resolved_path = (
        Path(file_path) if file_path is not None else DEFAULT_PERFORMANCE_CSV_PATH
    )
    if not resolved_path.exists():
        reason = (
            "No external performance dataset is available."
            if file_path is None
            else f"Performance dataset file not found: {resolved_path}"
        )
        return EvidenceUnavailable(reason=reason, file_path=str(resolved_path))

    try:
        df = pd.read_csv(resolved_path)
    except pd.errors.EmptyDataError:
        df = pd.DataFrame()

    validation = validate_performance_data(df)
    return PerformanceLoadResult(
        df=df,
        validation=validation,
        file_path=str(resolved_path),
    )


def _row_to_record(row: pd.Series) -> PerformanceRecord:
    """Convert a DataFrame row to a PerformanceRecord without imputing NaNs."""
    cleaned = {str(col): _clean_value(val) for col, val in row.items()}
    for text_col in _NON_NULL_TEXT_COLUMNS:
        if cleaned.get(text_col) is not None:
            cleaned[text_col] = str(cleaned[text_col]).strip()
    if cleaned.get("secondary_metric") is not None:
        cleaned["secondary_metric"] = str(cleaned["secondary_metric"]).strip()
    return PerformanceRecord(**cleaned)


def _sum_optional_floats(values: list[float | None]) -> float | None:
    """Return sum of non-null values, or None when every value is missing."""
    present = [v for v in values if v is not None]
    if not present:
        return None
    return float(sum(present))


def _coerce_records(
    records: list[PerformanceRecord] | pd.DataFrame,
) -> list[PerformanceRecord]:
    """Normalize input into a list of PerformanceRecord models."""
    if isinstance(records, pd.DataFrame):
        return [_row_to_record(row) for _, row in records.iterrows()]
    return list(records)


def _summarize_by_ad(records: list[PerformanceRecord]) -> list[AdPerformanceSummary]:
    """Aggregate records per ad_id while preserving status and missingness."""
    grouped: dict[str, list[PerformanceRecord]] = {}
    for rec in records:
        grouped.setdefault(rec.ad_id, []).append(rec)

    summaries: list[AdPerformanceSummary] = []
    for ad_id, ad_records in grouped.items():
        statuses = sorted({rec.status for rec in ad_records})
        has_incomplete = any(not rec.is_complete for rec in ad_records)
        spend_total = _sum_optional_floats([rec.spend_usd for rec in ad_records])
        outcomes_total = _sum_optional_floats([rec.outcomes for rec in ad_records])

        cpo: float | None = None
        if (
            not has_incomplete
            and spend_total is not None
            and outcomes_total is not None
            and outcomes_total > 0
        ):
            cpo = round(spend_total / outcomes_total, 6)

        summaries.append(
            AdPerformanceSummary(
                ad_id=ad_id,
                record_count=len(ad_records),
                statuses=statuses,
                has_incomplete_or_pending=has_incomplete,
                spend_usd=spend_total,
                outcomes=outcomes_total,
                cost_per_outcome=cpo,
            )
        )
    return summaries


def _evaluate_ranking(
    records: list[PerformanceRecord],
    ad_summaries: list[AdPerformanceSummary],
    unique_metrics: list[str],
    unique_markets: list[str],
    incomplete_count: int,
) -> tuple[bool, Literal["comparable", "blocked", "unavailable"], str | None, list[AdPerformanceSummary]]:
    """Determine if evidence is complete and comparable; never rank otherwise."""
    if not records:
        return False, "unavailable", "No performance records available to rank.", []

    block_reasons: list[str] = []
    if incomplete_count > 0:
        block_reasons.append(
            f"{incomplete_count} record(s) are pending, incomplete, or missing required metrics."
        )
    if len(unique_metrics) > 1:
        block_reasons.append(
            f"Records span multiple incomparable metrics: {', '.join(unique_metrics)}."
        )
    if len(unique_markets) > 1:
        block_reasons.append(
            f"Records span multiple markets: {', '.join(unique_markets)}."
        )
    if any(rec.spend_usd is not None and rec.spend_usd <= 0 for rec in records):
        block_reasons.append(
            "One or more records have non-positive spend_usd, making efficiency ratios incomparable."
        )

    if block_reasons:
        return False, "blocked", " ".join(block_reasons), []

    ranked = sorted(
        ad_summaries,
        key=lambda item: (
            -(item.outcomes or 0.0) / item.spend_usd if item.spend_usd else 0.0,
            item.ad_id,
        ),
    )
    return True, "comparable", None, ranked


def get_performance_summary(
    records: list[PerformanceRecord] | pd.DataFrame,
) -> PerformanceSummary:
    """Summarize performance records without inventing missing values or unsafe rankings."""
    record_list = _coerce_records(records)
    total_records = len(record_list)

    status_counts: dict[str, int] = {}
    for rec in record_list:
        status_counts[rec.status] = status_counts.get(rec.status, 0) + 1

    settled_count = sum(1 for rec in record_list if rec.is_complete)
    incomplete_count = total_records - settled_count

    unique_campaigns = sorted({rec.campaign_id for rec in record_list})
    unique_ads = sorted({rec.ad_id for rec in record_list})
    unique_markets = sorted({rec.market for rec in record_list})
    unique_metrics = sorted({rec.metric for rec in record_list})

    missing_value_counts = {
        "spend_usd": sum(1 for rec in record_list if rec.spend_usd is None),
        "outcomes": sum(1 for rec in record_list if rec.outcomes is None),
        "secondary_metric": sum(
            1 for rec in record_list if rec.secondary_metric is None
        ),
        "secondary_rate_pct": sum(
            1 for rec in record_list if rec.secondary_rate_pct is None
        ),
    }
    zero_value_counts = {
        "spend_usd": sum(1 for rec in record_list if rec.spend_usd == 0),
        "outcomes": sum(1 for rec in record_list if rec.outcomes == 0),
        "secondary_rate_pct": sum(
            1 for rec in record_list if rec.secondary_rate_pct == 0
        ),
    }

    ad_summaries = _summarize_by_ad(record_list)
    comparable, ranking_status, blocked_reason, ranked_ads = _evaluate_ranking(
        record_list,
        ad_summaries,
        unique_metrics,
        unique_markets,
        incomplete_count,
    )

    return PerformanceSummary(
        total_records=total_records,
        settled_count=settled_count,
        incomplete_or_pending_count=incomplete_count,
        status_counts=status_counts,
        unique_campaigns=unique_campaigns,
        unique_ads=unique_ads,
        unique_markets=unique_markets,
        unique_metrics=unique_metrics,
        total_spend_usd=_sum_optional_floats([rec.spend_usd for rec in record_list]),
        total_outcomes=_sum_optional_floats([rec.outcomes for rec in record_list]),
        missing_value_counts=missing_value_counts,
        zero_value_counts=zero_value_counts,
        comparable_for_ranking=comparable,
        ranking_status=ranking_status,
        ranking_blocked_reason=blocked_reason,
        ad_summaries=ad_summaries,
        ranked_ads=ranked_ads,
    )


def query_delivery_performance(
    campaign_id: str,
    ad_id: str | None = None,
    scope_id: str | None = None,
    metric: str | None = None,
    *,
    include_peer: bool = False,
    delivery_db_path: str | Path | None = None,
    ads_db_path: str | Path | None = None,
) -> PerformanceQueryResult | EvidenceUnavailable:
    """Query verified delivery records joined from delivery_report.sqlite and ads.sqlite."""
    from agent.sqlite_store import (
        SQLiteUnavailable,
        query_joined_delivery_records,
    )

    filters: dict[str, str | None] = {
        "campaign_id": campaign_id,
        "ad_id": ad_id,
        "market": scope_id,
        "metric": metric,
    }

    if not isinstance(campaign_id, str) or not campaign_id.strip():
        empty_summary = get_performance_summary([])
        return PerformanceQueryResult(
            filters=filters,
            total_matched=0,
            records=[],
            summary=empty_summary,
            validation=PerformanceValidationResult(
                is_valid=True,
                row_count=0,
                column_count=0,
                is_empty=True,
            ),
        )

    joined_res = query_joined_delivery_records(
        campaign_id=campaign_id,
        ad_id=ad_id,
        scope_id=scope_id,
        include_peer=include_peer,
        ads_db_path=ads_db_path,
        delivery_db_path=delivery_db_path,
    )
    if isinstance(joined_res, SQLiteUnavailable):
        return EvidenceUnavailable(
            reason=joined_res.reason,
            file_path=joined_res.db_path,
            campaign_id=campaign_id,
            ad_id=ad_id,
            market=scope_id,
            metric=metric,
        )

    joined_rows, table_val = joined_res
    if metric is not None and metric.strip() != "delivery_metrics":
        joined_rows = []

    records = [
        PerformanceRecord(
            campaign_id=rec.campaign_id,
            ad_id=rec.ad_id,
            market=rec.scope_id,
            metric="delivery_metrics",
            status="delivery_only",
            spend_usd=rec.spend_usd,
            outcomes=None,
            secondary_metric=None,
            secondary_rate_pct=None,
            delivery_id=rec.delivery_id,
            as_of=rec.delivery_date,
            scope_id=rec.scope_id,
            impressions=rec.impressions,
            clicks=rec.clicks,
            interactions=rec.interactions,
            video_starts=rec.video_starts,
            ad_source=rec.ad_source,
            brand=rec.brand,
            notes=(
                f"ad_source={rec.ad_source}, impressions={rec.impressions}, "
                f"clicks={rec.clicks}, interactions={rec.interactions}, "
                f"video_starts={rec.video_starts}"
            ),
        )
        for rec in joined_rows
    ]

    summary = get_performance_summary(records)
    validation = PerformanceValidationResult(
        is_valid=table_val.is_valid,
        row_count=table_val.row_count,
        column_count=len(table_val.columns),
        columns=table_val.columns,
        missing_columns=table_val.missing_columns,
        is_empty=table_val.row_count == 0,
        missing_values_by_column=table_val.missing_values_by_column,
        status_counts={"delivery_only": len(records)} if records else {},
        errors=table_val.errors,
    )

    return PerformanceQueryResult(
        filters=filters,
        total_matched=len(records),
        records=records,
        summary=summary,
        validation=validation,
    )


def query_performance(
    campaign_id: str,
    ad_id: str | None = None,
    market: str | None = None,
    metric: str | None = None,
    *,
    file_path: str | Path | None = None,
    data: pd.DataFrame | None = None,
    use_sqlite: bool = False,
    delivery_db_path: str | Path | None = None,
    ads_db_path: str | Path | None = None,
    include_peer: bool = False,
) -> PerformanceQueryResult | EvidenceUnavailable:
    """Query performance evidence filtered by campaign, ad, market, and metric."""
    if data is None and file_path is None and (use_sqlite or delivery_db_path is not None):
        return query_delivery_performance(
            campaign_id=campaign_id,
            ad_id=ad_id,
            scope_id=market,
            metric=metric,
            include_peer=include_peer,
            delivery_db_path=delivery_db_path,
            ads_db_path=ads_db_path,
        )

    if data is not None:
        validation = validate_performance_data(data)
        df = data
    else:
        loaded = load_performance_data(file_path)
        if isinstance(loaded, EvidenceUnavailable):
            return EvidenceUnavailable(
                reason=loaded.reason,
                file_path=loaded.file_path,
                campaign_id=campaign_id,
                ad_id=ad_id,
                market=market,
                metric=metric,
            )
        validation = loaded.validation
        df = loaded.df

    if not validation.is_valid:
        raise ValueError(
            "Invalid performance dataset: " + " ".join(validation.errors)
        )

    filters: dict[str, str | None] = {
        "campaign_id": campaign_id,
        "ad_id": ad_id,
        "market": market,
        "metric": metric,
    }

    if not isinstance(campaign_id, str) or not campaign_id.strip():
        empty_summary = get_performance_summary([])
        return PerformanceQueryResult(
            filters=filters,
            total_matched=0,
            records=[],
            summary=empty_summary,
            validation=validation,
        )

    filtered = df[df["campaign_id"].astype(str).str.strip() == campaign_id.strip()]
    for col, value in (("ad_id", ad_id), ("market", market), ("metric", metric)):
        if value is not None:
            if not isinstance(value, str) or not value.strip():
                filtered = filtered.iloc[0:0]
                break
            filtered = filtered[
                filtered[col].astype(str).str.strip() == value.strip()
            ]

    records = [_row_to_record(row) for _, row in filtered.iterrows()]
    summary = get_performance_summary(records)

    return PerformanceQueryResult(
        filters=filters,
        total_matched=len(records),
        records=records,
        summary=summary,
        validation=validation,
    )
