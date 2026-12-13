"""Read-only SQLite data access layer for ads.sqlite and delivery_report.sqlite."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field

DEFAULT_ADS_DB_PATH: Path = (
    Path(__file__).resolve().parent.parent / "data" / "ads.sqlite"
)
DEFAULT_DELIVERY_DB_PATH: Path = (
    Path(__file__).resolve().parent.parent / "data" / "delivery_report.sqlite"
)

EXPECTED_ADS_COLUMNS: tuple[str, ...] = (
    "ad_id",
    "campaign_id",
    "ad_copy",
    "cta",
    "media_path",
    "ad_source",
    "brand",
)

EXPECTED_DELIVERY_COLUMNS: tuple[str, ...] = (
    "delivery_id",
    "scope_id",
    "delivery_date",
    "impressions",
    "clicks",
    "interactions",
    "video_starts",
    "spend_usd",
    "ad_id",
)


class SQLiteUnavailable(BaseModel):
    """Returned when a SQLite database file does not exist."""

    status: Literal["evidence_unavailable"] = "evidence_unavailable"
    reason: str
    db_path: str


class SQLiteTableValidation(BaseModel):
    """Validation summary for a read-only SQLite table."""

    is_valid: bool
    table_name: str
    row_count: int
    columns: list[str] = Field(default_factory=list)
    missing_columns: list[str] = Field(default_factory=list)
    duplicate_primary_keys: int = 0
    orphan_join_count: int = 0
    ambiguous_scope_count: int = 0
    missing_values_by_column: dict[str, int] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)


class AdMetadataRow(BaseModel):
    """Single verified row from ads.sqlite."""

    ad_id: str
    campaign_id: str
    ad_copy: str | None = None
    cta: str | None = None
    media_path: str | None = None
    ad_source: Literal["campaign", "peer"]
    brand: str


class DeliveryReportRow(BaseModel):
    """Single verified row from delivery_report.sqlite."""

    delivery_id: str
    scope_id: str
    delivery_date: str
    impressions: int
    clicks: int
    interactions: int | None = None
    video_starts: int | float | None = None
    spend_usd: float
    ad_id: str


class JoinedDeliveryRecord(BaseModel):
    """Verified join of delivery_report and ads on ad_id."""

    delivery_id: str
    scope_id: str
    delivery_date: str
    campaign_id: str
    ad_id: str
    ad_source: Literal["campaign", "peer"]
    brand: str
    impressions: int
    clicks: int
    interactions: int | None = None
    video_starts: int | float | None = None
    spend_usd: float


class SQLiteDatabaseStatus(BaseModel):
    """Availability and row-count status for both SQLite databases."""

    ads_available: bool
    ads_row_count: int = 0
    ads_detail: str
    delivery_available: bool
    delivery_row_count: int = 0
    delivery_detail: str


def _open_readonly_connection(db_path: Path) -> sqlite3.Connection:
    """Open a strict read-only SQLite connection without modifying the file."""
    resolved = db_path.resolve()
    conn = sqlite3.connect(f"file:{resolved.as_posix()}?mode=ro", uri=True)
    conn.execute("PRAGMA query_only = ON;")
    return conn


def _clean_optional_text(value: Any) -> str | None:
    """Normalize NaN/None/empty strings to None without inventing content."""
    if pd.isna(value):
        return None
    text = str(value).strip()
    return text if text else None


def _clean_optional_number(value: Any) -> int | float | None:
    """Preserve missing numeric values as None rather than converting to zero."""
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


def get_sqlite_database_status(
    *,
    ads_db_path: str | Path | None = None,
    delivery_db_path: str | Path | None = None,
) -> SQLiteDatabaseStatus:
    """Inspect read-only availability and row counts for ads and delivery DBs."""
    ads_path = Path(ads_db_path) if ads_db_path is not None else DEFAULT_ADS_DB_PATH
    del_path = (
        Path(delivery_db_path)
        if delivery_db_path is not None
        else DEFAULT_DELIVERY_DB_PATH
    )

    ads_avail = False
    ads_count = 0
    ads_detail = f"Not found: {ads_path}"
    if ads_path.is_file():
        try:
            with _open_readonly_connection(ads_path) as conn:
                if _table_exists(conn, "ads"):
                    ads_count = int(conn.execute("SELECT COUNT(*) FROM ads").fetchone()[0])
                    ads_avail = True
                    ads_detail = f"{ads_count} ads in {ads_path.name} (read-only)"
                else:
                    ads_detail = f"Missing 'ads' table in {ads_path.name}"
        except sqlite3.Error as exc:
            ads_detail = f"SQLite error reading {ads_path.name}: {exc}"

    del_avail = False
    del_count = 0
    del_detail = f"Not found: {del_path}"
    if del_path.is_file():
        try:
            with _open_readonly_connection(del_path) as conn:
                if _table_exists(conn, "delivery_report"):
                    del_count = int(
                        conn.execute("SELECT COUNT(*) FROM delivery_report").fetchone()[0]
                    )
                    del_avail = True
                    del_detail = f"{del_count} delivery rows in {del_path.name} (read-only)"
                else:
                    del_detail = f"Missing 'delivery_report' table in {del_path.name}"
        except sqlite3.Error as exc:
            del_detail = f"SQLite error reading {del_path.name}: {exc}"

    return SQLiteDatabaseStatus(
        ads_available=ads_avail,
        ads_row_count=ads_count,
        ads_detail=ads_detail,
        delivery_available=del_avail,
        delivery_row_count=del_count,
        delivery_detail=del_detail,
    )


def load_ads_table(
    ads_db_path: str | Path | None = None,
) -> tuple[list[AdMetadataRow], SQLiteTableValidation] | SQLiteUnavailable:
    """Load and validate all rows from ads.sqlite in read-only mode."""
    resolved = Path(ads_db_path) if ads_db_path is not None else DEFAULT_ADS_DB_PATH
    if not resolved.is_file():
        return SQLiteUnavailable(
            reason=f"Ads SQLite database not found: {resolved}",
            db_path=str(resolved),
        )

    with _open_readonly_connection(resolved) as conn:
        if not _table_exists(conn, "ads"):
            validation = SQLiteTableValidation(
                is_valid=False,
                table_name="ads",
                row_count=0,
                missing_columns=list(EXPECTED_ADS_COLUMNS),
                errors=["Table 'ads' does not exist."],
            )
            return [], validation
        df = pd.read_sql_query("SELECT * FROM ads", conn)

    columns = [str(c) for c in df.columns]
    missing_cols = [c for c in EXPECTED_ADS_COLUMNS if c not in columns]
    errors: list[str] = []
    if missing_cols:
        errors.append(f"Missing required columns in 'ads': {', '.join(missing_cols)}.")

    dup_pks = 0
    if "ad_id" in df.columns and not df.empty:
        dup_pks = int(df["ad_id"].dropna().astype(str).duplicated(keep="first").sum())
        if dup_pks > 0:
            errors.append(f"Found {dup_pks} duplicate ad_id row(s) in 'ads'.")

    if {"campaign_id", "ad_id"}.issubset(df.columns) and not df.empty:
        pair_dups = int(
            df[["campaign_id", "ad_id"]].astype(str).duplicated(keep="first").sum()
        )
        if pair_dups > 0:
            errors.append(
                f"Found {pair_dups} duplicate (campaign_id, ad_id) pair(s) in 'ads'."
            )

    missing_vals = {str(c): int(df[c].isna().sum()) for c in df.columns}
    if "media_path" in df.columns:
        empty_media = int(df["media_path"].dropna().astype(str).str.strip().eq("").sum())
        missing_vals["media_path"] = missing_vals.get("media_path", 0) + empty_media

    validation = SQLiteTableValidation(
        is_valid=len(errors) == 0,
        table_name="ads",
        row_count=int(len(df)),
        columns=columns,
        missing_columns=missing_cols,
        duplicate_primary_keys=dup_pks,
        missing_values_by_column=missing_vals,
        errors=errors,
    )
    if not validation.is_valid:
        return [], validation

    rows = [
        AdMetadataRow(
            ad_id=str(row["ad_id"]).strip(),
            campaign_id=str(row["campaign_id"]).strip(),
            ad_copy=_clean_optional_text(row["ad_copy"]),
            cta=_clean_optional_text(row["cta"]),
            media_path=_clean_optional_text(row["media_path"]),
            ad_source=str(row["ad_source"]).strip(),  # type: ignore[arg-type]
            brand=str(row["brand"]).strip(),
        )
        for _, row in df.iterrows()
    ]
    return rows, validation


def load_delivery_report_table(
    delivery_db_path: str | Path | None = None,
    *,
    ads_db_path: str | Path | None = None,
) -> tuple[list[DeliveryReportRow], SQLiteTableValidation] | SQLiteUnavailable:
    """Load and validate delivery_report.sqlite in read-only mode."""
    resolved = (
        Path(delivery_db_path)
        if delivery_db_path is not None
        else DEFAULT_DELIVERY_DB_PATH
    )
    if not resolved.is_file():
        return SQLiteUnavailable(
            reason=f"Delivery report SQLite database not found: {resolved}",
            db_path=str(resolved),
        )

    with _open_readonly_connection(resolved) as conn:
        if not _table_exists(conn, "delivery_report"):
            validation = SQLiteTableValidation(
                is_valid=False,
                table_name="delivery_report",
                row_count=0,
                missing_columns=list(EXPECTED_DELIVERY_COLUMNS),
                errors=["Table 'delivery_report' does not exist."],
            )
            return [], validation
        df = pd.read_sql_query("SELECT * FROM delivery_report", conn)

    columns = [str(c) for c in df.columns]
    missing_cols = [c for c in EXPECTED_DELIVERY_COLUMNS if c not in columns]
    errors: list[str] = []
    if missing_cols:
        errors.append(
            f"Missing required columns in 'delivery_report': {', '.join(missing_cols)}."
        )

    dup_pks = 0
    if "delivery_id" in df.columns and not df.empty:
        dup_pks = int(
            df["delivery_id"].dropna().astype(str).duplicated(keep="first").sum()
        )
        if dup_pks > 0:
            errors.append(
                f"Found {dup_pks} duplicate delivery_id row(s) in 'delivery_report'."
            )

    for num_col in ("impressions", "clicks", "interactions", "video_starts", "spend_usd"):
        if num_col in df.columns and not df.empty:
            numeric_vals = pd.to_numeric(df[num_col], errors="coerce")
            neg_count = int((numeric_vals.notna() & (numeric_vals < 0)).sum())
            if neg_count > 0:
                errors.append(
                    f"Column '{num_col}' in 'delivery_report' has {neg_count} negative value(s)."
                )

    orphan_joins = 0
    ambiguous_scopes = 0
    ads_loaded = load_ads_table(ads_db_path)
    if not isinstance(ads_loaded, SQLiteUnavailable):
        ads_rows, ads_val = ads_loaded
        if ads_val.is_valid and "ad_id" in df.columns:
            known_ad_ids = {a.ad_id for a in ads_rows}
            orphan_joins = int(
                (~df["ad_id"].dropna().astype(str).str.strip().isin(known_ad_ids)).sum()
            )
            if orphan_joins > 0:
                errors.append(
                    f"Found {orphan_joins} delivery record(s) with ad_id missing from 'ads'."
                )
            if "scope_id" in df.columns and orphan_joins == 0 and not df.empty:
                ad_to_campaign = {a.ad_id: a.campaign_id for a in ads_rows}
                scope_campaigns: dict[str, set[str]] = {}
                for _, drow in df.iterrows():
                    sid = str(drow["scope_id"]).strip()
                    aid = str(drow["ad_id"]).strip()
                    cid = ad_to_campaign.get(aid)
                    if cid is not None:
                        scope_campaigns.setdefault(sid, set()).add(cid)
                ambiguous_scopes = sum(
                    1 for cids in scope_campaigns.values() if len(cids) > 1
                )
                if ambiguous_scopes > 0:
                    errors.append(
                        f"Found {ambiguous_scopes} scope_id value(s) spanning multiple campaigns."
                    )

    missing_vals = {str(c): int(df[c].isna().sum()) for c in df.columns}
    validation = SQLiteTableValidation(
        is_valid=len(errors) == 0,
        table_name="delivery_report",
        row_count=int(len(df)),
        columns=columns,
        missing_columns=missing_cols,
        duplicate_primary_keys=dup_pks,
        orphan_join_count=orphan_joins,
        ambiguous_scope_count=ambiguous_scopes,
        missing_values_by_column=missing_vals,
        errors=errors,
    )
    if not validation.is_valid:
        return [], validation

    rows = [
        DeliveryReportRow(
            delivery_id=str(row["delivery_id"]).strip(),
            scope_id=str(row["scope_id"]).strip(),
            delivery_date=str(row["delivery_date"]).strip(),
            impressions=int(row["impressions"]),
            clicks=int(row["clicks"]),
            interactions=_clean_optional_number(row["interactions"]),  # type: ignore[arg-type]
            video_starts=_clean_optional_number(row["video_starts"]),
            spend_usd=float(row["spend_usd"]),
            ad_id=str(row["ad_id"]).strip(),
        )
        for _, row in df.iterrows()
    ]
    return rows, validation


def query_joined_delivery_records(
    *,
    campaign_id: str | None = None,
    ad_id: str | None = None,
    scope_id: str | None = None,
    include_peer: bool = False,
    ads_db_path: str | Path | None = None,
    delivery_db_path: str | Path | None = None,
) -> tuple[list[JoinedDeliveryRecord], SQLiteTableValidation] | SQLiteUnavailable:
    """Join delivery_report and ads strictly via verified ad_id/campaign_id/scope_id."""
    ads_loaded = load_ads_table(ads_db_path)
    if isinstance(ads_loaded, SQLiteUnavailable):
        return ads_loaded
    ads_rows, ads_val = ads_loaded
    if not ads_val.is_valid:
        raise ValueError("Invalid ads SQLite database: " + " ".join(ads_val.errors))

    del_loaded = load_delivery_report_table(delivery_db_path, ads_db_path=ads_db_path)
    if isinstance(del_loaded, SQLiteUnavailable):
        return del_loaded
    del_rows, del_val = del_loaded
    if not del_val.is_valid:
        raise ValueError(
            "Invalid delivery_report SQLite database: " + " ".join(del_val.errors)
        )

    ads_by_id = {ad.ad_id: ad for ad in ads_rows}
    joined: list[JoinedDeliveryRecord] = []

    norm_campaign = campaign_id.strip() if isinstance(campaign_id, str) else None
    norm_ad = ad_id.strip() if isinstance(ad_id, str) else None
    norm_scope = scope_id.strip() if isinstance(scope_id, str) else None

    for d in del_rows:
        ad = ads_by_id.get(d.ad_id)
        if ad is None:
            continue
        if not include_peer and ad.ad_source != "campaign":
            continue
        if norm_campaign is not None and ad.campaign_id != norm_campaign:
            continue
        if norm_ad is not None and d.ad_id != norm_ad:
            continue
        if norm_scope is not None and d.scope_id != norm_scope:
            continue

        joined.append(
            JoinedDeliveryRecord(
                delivery_id=d.delivery_id,
                scope_id=d.scope_id,
                delivery_date=d.delivery_date,
                campaign_id=ad.campaign_id,
                ad_id=d.ad_id,
                ad_source=ad.ad_source,
                brand=ad.brand,
                impressions=d.impressions,
                clicks=d.clicks,
                interactions=d.interactions,
                video_starts=d.video_starts,
                spend_usd=d.spend_usd,
            )
        )

    return joined, del_val
