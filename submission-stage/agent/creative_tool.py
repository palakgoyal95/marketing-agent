"""Creative metadata inspection and version comparison tool.

Expected external creative metadata CSV schema
----------------------------------------------
Required columns:
    - campaign_id (str): Campaign identifier.
    - ad_id (str): Creative / ad identifier.
    - creative_version_id (str): Version identifier for the creative.
    - creative_type (str | null): One of "image", "video", or "text".
    - headline (str | null): Creative headline text.
    - primary_text (str | null): Primary ad copy.
    - description (str | null): Secondary description copy.
    - change_description (str | null): Description of what changed in this version.
    - created_at (str | null): Creation timestamp or date string.

Optional columns:
    - media_path (str | null): Optional local path to creative media asset.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field

REQUIRED_CREATIVE_COLUMNS: tuple[str, ...] = (
    "campaign_id",
    "ad_id",
    "creative_version_id",
    "creative_type",
    "headline",
    "primary_text",
    "description",
    "change_description",
    "created_at",
)

OPTIONAL_CREATIVE_COLUMNS: tuple[str, ...] = ("media_path",)

VALID_CREATIVE_TYPES: frozenset[str] = frozenset({"image", "video", "text"})

CREATIVE_SCHEMA: dict[str, dict[str, Any]] = {
    "campaign_id": {"type": "str", "required": True, "nullable": False},
    "ad_id": {"type": "str", "required": True, "nullable": False},
    "creative_version_id": {"type": "str", "required": True, "nullable": False},
    "creative_type": {
        "type": "str",
        "required": True,
        "nullable": True,
        "allowed_values": sorted(VALID_CREATIVE_TYPES),
    },
    "headline": {"type": "str", "required": True, "nullable": True},
    "primary_text": {"type": "str", "required": True, "nullable": True},
    "description": {"type": "str", "required": True, "nullable": True},
    "media_path": {"type": "str", "required": False, "nullable": True},
    "change_description": {"type": "str", "required": True, "nullable": True},
    "created_at": {"type": "str", "required": True, "nullable": True},
}

DEFAULT_CREATIVE_CSV_PATH: Path = (
    Path(__file__).resolve().parent.parent / "data" / "creative_metadata.csv"
)

_NON_NULL_ID_COLUMNS: tuple[str, ...] = (
    "campaign_id",
    "ad_id",
    "creative_version_id",
)
_COMPLETENESS_FIELDS: tuple[str, ...] = (
    "creative_type",
    "headline",
    "primary_text",
    "description",
    "change_description",
    "created_at",
)
_COMPARABLE_CONTENT_FIELDS: tuple[str, ...] = (
    "creative_type",
    "headline",
    "primary_text",
    "description",
    "media_path",
)


class EvidenceUnavailable(BaseModel):
    """Returned when no external creative metadata dataset exists."""

    status: Literal["evidence_unavailable"] = "evidence_unavailable"
    reason: str
    file_path: str | None = None
    ad_id: str | None = None
    version_id: str | None = None


class CreativeValidationResult(BaseModel):
    """Structured validation result for a creative metadata dataset."""

    is_valid: bool
    row_count: int
    column_count: int
    columns: list[str] = Field(default_factory=list)
    missing_columns: list[str] = Field(default_factory=list)
    extra_columns: list[str] = Field(default_factory=list)
    is_empty: bool
    duplicate_version_count: int = 0
    incomplete_row_count: int = 0
    missing_values_by_column: dict[str, int] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class CreativeLoadResult:
    """Container for a loaded creative metadata DataFrame and validation report."""

    df: pd.DataFrame
    validation: CreativeValidationResult
    file_path: str


class CreativeRecord(BaseModel):
    """Structured creative version metadata without invented content."""

    campaign_id: str
    ad_id: str
    creative_version_id: str
    creative_type: str | None = None
    headline: str | None = None
    primary_text: str | None = None
    description: str | None = None
    media_path: str | None = None
    change_description: str | None = None
    created_at: str | None = None
    cta: str | None = None
    ad_source: Literal["campaign", "peer"] | None = None
    brand: str | None = None
    media_status: Literal["not_provided", "available", "missing_file"]
    media_exists: bool | None = None
    is_metadata_complete: bool
    missing_fields: list[str] = Field(default_factory=list)


class CreativeFieldDiff(BaseModel):
    """Observed field-level difference between two creative versions."""

    field: str
    version_a_value: str | None = None
    version_b_value: str | None = None


class CreativeInspectionResult(BaseModel):
    """Structured result for inspecting one ad or a specific creative version."""

    status: Literal["ok", "not_found"]
    ad_id: str | None = None
    version_id: str | None = None
    selected_record: CreativeRecord | None = None
    records: list[CreativeRecord] = Field(default_factory=list)
    message: str | None = None


class CreativeComparisonResult(BaseModel):
    """Observed differences between two creative versions without causal claims."""

    status: Literal["ok", "not_found"]
    ad_id: str | None = None
    version_a: str | None = None
    version_b: str | None = None
    record_a: CreativeRecord | None = None
    record_b: CreativeRecord | None = None
    field_diffs: dict[str, CreativeFieldDiff] = Field(default_factory=dict)
    observed_changes: list[str] = Field(default_factory=list)
    incomplete_metadata_warnings: list[str] = Field(default_factory=list)
    performance_impact_proven: bool = False
    performance_evidence_note: str = (
        "Observed creative differences only; creative metadata alone does not "
        "establish whether an edit improved performance without comparative delivery evidence."
    )
    message: str | None = None


class CreativeHistoryResult(BaseModel):
    """Chronological version history for an ad."""

    status: Literal["ok", "not_found"]
    ad_id: str | None = None
    total_versions: int = 0
    versions: list[CreativeRecord] = Field(default_factory=list)
    performance_impact_proven: bool = False
    message: str | None = None


def _clean_text(value: Any) -> str | None:
    """Convert missing or blank values to None and strip non-empty strings."""
    if pd.isna(value):
        return None
    text = str(value).strip()
    return text if text else None


def _resolve_media_status(
    media_path: str | None,
    base_dir: Path | None,
) -> tuple[Literal["not_provided", "available", "missing_file"], bool | None]:
    """Check whether an optional media file exists without raising on missing paths."""
    if media_path is None:
        return "not_provided", None

    candidate = Path(media_path)
    if candidate.is_file():
        return "available", True

    if not candidate.is_absolute() and base_dir is not None:
        relative_candidate = base_dir / candidate
        if relative_candidate.is_file():
            return "available", True

    return "missing_file", False


def _row_to_creative_record(
    row: pd.Series,
    base_dir: Path | None = None,
) -> CreativeRecord:
    """Convert a DataFrame row to CreativeRecord while preserving missing fields."""
    raw = {str(col): _clean_text(val) for col, val in row.items()}
    creative_type = raw.get("creative_type")
    if creative_type is not None:
        creative_type = creative_type.lower()

    media_path = raw.get("media_path")
    media_status, media_exists = _resolve_media_status(media_path, base_dir)

    missing_fields = [
        field for field in _COMPLETENESS_FIELDS if raw.get(field) is None
    ]

    return CreativeRecord(
        campaign_id=raw["campaign_id"] or "",
        ad_id=raw["ad_id"] or "",
        creative_version_id=raw["creative_version_id"] or "",
        creative_type=creative_type,
        headline=raw.get("headline"),
        primary_text=raw.get("primary_text"),
        description=raw.get("description"),
        media_path=media_path,
        change_description=raw.get("change_description"),
        created_at=raw.get("created_at"),
        media_status=media_status,
        media_exists=media_exists,
        is_metadata_complete=len(missing_fields) == 0,
        missing_fields=missing_fields,
    )


def validate_creative_data(data: pd.DataFrame) -> CreativeValidationResult:
    """Validate creative metadata DataFrame schema and identifier integrity."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Creative data must be a pandas DataFrame.")

    columns = [str(col) for col in data.columns]
    column_set = set(columns)
    allowed_set = set(REQUIRED_CREATIVE_COLUMNS) | set(OPTIONAL_CREATIVE_COLUMNS)

    missing_columns = [col for col in REQUIRED_CREATIVE_COLUMNS if col not in column_set]
    extra_columns = [col for col in columns if col not in allowed_set]
    is_empty = bool(data.empty)
    missing_values = {str(col): int(data[col].isna().sum()) for col in data.columns}
    errors: list[str] = []

    if missing_columns:
        errors.append(f"Missing required columns: {', '.join(missing_columns)}.")
    if extra_columns:
        errors.append(f"Unexpected extra columns: {', '.join(extra_columns)}.")
    if is_empty:
        errors.append("Creative dataset is empty (0 rows).")

    for col in _NON_NULL_ID_COLUMNS:
        if col in data.columns and not data.empty:
            null_count = int(data[col].isna().sum())
            blank_count = int(data[col].dropna().astype(str).str.strip().eq("").sum())
            if null_count + blank_count > 0:
                errors.append(
                    f"Required identifier '{col}' has {null_count + blank_count} empty value(s)."
                )

    if "creative_type" in data.columns and not data.empty:
        types = data["creative_type"].dropna().astype(str).str.strip().str.lower()
        invalid_types = sorted({t for t in types if t and t not in VALID_CREATIVE_TYPES})
        if invalid_types:
            errors.append(
                f"Invalid creative_type value(s): {', '.join(invalid_types)}. "
                f"Expected one of: {', '.join(sorted(VALID_CREATIVE_TYPES))}."
            )

    duplicate_version_count = 0
    if {"ad_id", "creative_version_id"}.issubset(column_set) and not data.empty:
        key_df = data[["ad_id", "creative_version_id"]].dropna().astype(str)
        duplicate_version_count = int(key_df.duplicated(keep="first").sum())
        if duplicate_version_count > 0:
            errors.append(
                f"Found {duplicate_version_count} duplicate (ad_id, creative_version_id) pair(s)."
            )

    incomplete_row_count = 0
    if not data.empty and not missing_columns:
        incomplete_mask = pd.Series(False, index=data.index)
        for field in _COMPLETENESS_FIELDS:
            field_missing = data[field].isna() | data[field].astype(str).str.strip().eq("")
            incomplete_mask = incomplete_mask | field_missing
        incomplete_row_count = int(incomplete_mask.sum())

    return CreativeValidationResult(
        is_valid=len(errors) == 0,
        row_count=int(len(data)),
        column_count=len(columns),
        columns=columns,
        missing_columns=missing_columns,
        extra_columns=extra_columns,
        is_empty=is_empty,
        duplicate_version_count=duplicate_version_count,
        incomplete_row_count=incomplete_row_count,
        missing_values_by_column=missing_values,
        errors=errors,
    )


def load_creative_data(
    file_path: str | Path | None = None,
) -> CreativeLoadResult | EvidenceUnavailable:
    """Load an optional external creative metadata CSV or return EvidenceUnavailable."""
    resolved_path = (
        Path(file_path) if file_path is not None else DEFAULT_CREATIVE_CSV_PATH
    )
    if not resolved_path.exists():
        reason = (
            "No external creative metadata dataset is available."
            if file_path is None
            else f"Creative metadata file not found: {resolved_path}"
        )
        return EvidenceUnavailable(reason=reason, file_path=str(resolved_path))

    try:
        df = pd.read_csv(resolved_path)
    except pd.errors.EmptyDataError:
        df = pd.DataFrame()

    validation = validate_creative_data(df)
    return CreativeLoadResult(
        df=df,
        validation=validation,
        file_path=str(resolved_path),
    )


def _load_valid_dataframe(
    *,
    file_path: str | Path | None = None,
    data: pd.DataFrame | None = None,
    ad_id: str | None = None,
    version_id: str | None = None,
) -> tuple[pd.DataFrame, Path | None] | EvidenceUnavailable:
    """Load and validate creative data from DataFrame or CSV path."""
    if data is not None:
        validation = validate_creative_data(data)
        if not validation.is_valid:
            raise ValueError(
                "Invalid creative dataset: " + " ".join(validation.errors)
            )
        return data, None

    loaded = load_creative_data(file_path)
    if isinstance(loaded, EvidenceUnavailable):
        return EvidenceUnavailable(
            reason=loaded.reason,
            file_path=loaded.file_path,
            ad_id=ad_id,
            version_id=version_id,
        )

    if not loaded.validation.is_valid:
        raise ValueError(
            "Invalid creative dataset: " + " ".join(loaded.validation.errors)
        )
    return loaded.df, Path(loaded.file_path).parent


def _sort_records_chronologically(
    records: list[CreativeRecord],
) -> list[CreativeRecord]:
    """Order creative versions by created_at (missing timestamps last), then version ID."""
    return sorted(
        records,
        key=lambda rec: (
            rec.created_at is None,
            rec.created_at or "",
            rec.creative_version_id,
        ),
    )


def _infer_media_type(media_path: str | None) -> str | None:
    """Infer image/video type from file extension without inventing missing values."""
    if not media_path:
        return None
    suffix = Path(media_path).suffix.lower()
    if suffix in {".mp4", ".mov", ".webm", ".avi"}:
        return "video"
    if suffix in {".jpg", ".jpeg", ".png", ".webp", ".gif"}:
        return "image"
    return None


def _sqlite_ad_to_creative_record(
    ad: Any,
    base_dir: Path | None,
) -> CreativeRecord:
    """Convert an AdMetadataRow from ads.sqlite into a CreativeRecord."""
    media_status, media_exists = _resolve_media_status(ad.media_path, base_dir)
    creative_type = _infer_media_type(ad.media_path)
    missing_fields: list[str] = []
    if creative_type is None:
        missing_fields.append("creative_type")
    if ad.ad_copy is None:
        missing_fields.append("primary_text")
    if ad.cta is None:
        missing_fields.append("cta")
    if ad.media_path is None:
        missing_fields.append("media_path")

    return CreativeRecord(
        campaign_id=ad.campaign_id,
        ad_id=ad.ad_id,
        creative_version_id="sqlite_current",
        creative_type=creative_type,
        headline=None,
        primary_text=ad.ad_copy,
        description=None,
        media_path=ad.media_path,
        change_description=None,
        created_at=None,
        cta=ad.cta,
        ad_source=ad.ad_source,
        brand=ad.brand,
        media_status=media_status,
        media_exists=media_exists,
        is_metadata_complete=len(missing_fields) == 0,
        missing_fields=missing_fields,
    )


def list_ads_for_campaign(
    campaign_id: str,
    *,
    include_peer: bool = False,
    ads_db_path: str | Path | None = None,
) -> list[CreativeRecord] | EvidenceUnavailable:
    """Retrieve verified ad metadata for a campaign from read-only ads.sqlite."""
    from agent.sqlite_store import (
        DEFAULT_ADS_DB_PATH,
        SQLiteUnavailable,
        load_ads_table,
    )

    loaded = load_ads_table(ads_db_path)
    if isinstance(loaded, SQLiteUnavailable):
        return EvidenceUnavailable(
            reason=loaded.reason,
            file_path=loaded.db_path,
        )
    ads_rows, ads_val = loaded
    if not ads_val.is_valid:
        raise ValueError("Invalid ads SQLite database: " + " ".join(ads_val.errors))

    norm_camp = campaign_id.strip() if isinstance(campaign_id, str) else ""
    if not norm_camp:
        return []

    resolved_path = Path(ads_db_path) if ads_db_path is not None else DEFAULT_ADS_DB_PATH
    base_dir = resolved_path.parent
    matched = [
        _sqlite_ad_to_creative_record(ad, base_dir)
        for ad in ads_rows
        if ad.campaign_id == norm_camp and (include_peer or ad.ad_source == "campaign")
    ]
    return sorted(matched, key=lambda r: r.ad_id)


def inspect_ad_from_sqlite(
    ad_id: str,
    *,
    campaign_id: str | None = None,
    ads_db_path: str | Path | None = None,
) -> CreativeInspectionResult | EvidenceUnavailable:
    """Inspect a single ad from read-only ads.sqlite by ad_id."""
    from agent.sqlite_store import (
        DEFAULT_ADS_DB_PATH,
        SQLiteUnavailable,
        load_ads_table,
    )

    loaded = load_ads_table(ads_db_path)
    if isinstance(loaded, SQLiteUnavailable):
        return EvidenceUnavailable(
            reason=loaded.reason,
            file_path=loaded.db_path,
            ad_id=ad_id if isinstance(ad_id, str) else None,
        )
    ads_rows, ads_val = loaded
    if not ads_val.is_valid:
        raise ValueError("Invalid ads SQLite database: " + " ".join(ads_val.errors))

    norm_ad = _clean_text(ad_id) if isinstance(ad_id, str) else None
    if norm_ad is None:
        return CreativeInspectionResult(
            status="not_found",
            ad_id=None,
            message="Invalid or empty ad_id.",
        )

    norm_camp = _clean_text(campaign_id) if isinstance(campaign_id, str) else None
    resolved_path = Path(ads_db_path) if ads_db_path is not None else DEFAULT_ADS_DB_PATH
    base_dir = resolved_path.parent

    matches = [
        ad
        for ad in ads_rows
        if ad.ad_id == norm_ad and (norm_camp is None or ad.campaign_id == norm_camp)
    ]
    if not matches:
        return CreativeInspectionResult(
            status="not_found",
            ad_id=norm_ad,
            message=f"No ad metadata found in ads.sqlite for ad_id '{norm_ad}'.",
        )

    records = [_sqlite_ad_to_creative_record(ad, base_dir) for ad in matches]
    return CreativeInspectionResult(
        status="ok",
        ad_id=norm_ad,
        version_id="sqlite_current",
        selected_record=records[0],
        records=records,
    )


def inspect_creative(
    ad_id: str,
    version_id: str | None = None,
    *,
    file_path: str | Path | None = None,
    data: pd.DataFrame | None = None,
    use_sqlite: bool = False,
    ads_db_path: str | Path | None = None,
    campaign_id: str | None = None,
) -> CreativeInspectionResult | EvidenceUnavailable:
    """Inspect creative metadata for an ad_id and optional creative_version_id."""
    if data is None and file_path is None and (use_sqlite or ads_db_path is not None):
        return inspect_ad_from_sqlite(
            ad_id,
            campaign_id=campaign_id,
            ads_db_path=ads_db_path,
        )

    loaded = _load_valid_dataframe(
        file_path=file_path,
        data=data,
        ad_id=ad_id if isinstance(ad_id, str) else None,
        version_id=version_id if isinstance(version_id, str) else None,
    )
    if isinstance(loaded, EvidenceUnavailable):
        return loaded

    df, base_dir = loaded
    normalized_ad = _clean_text(ad_id) if isinstance(ad_id, str) else None
    if normalized_ad is None:
        return CreativeInspectionResult(
            status="not_found",
            ad_id=None,
            version_id=version_id,
            message="Invalid or empty ad_id.",
        )

    ad_rows = df[df["ad_id"].astype(str).str.strip() == normalized_ad]
    if ad_rows.empty:
        return CreativeInspectionResult(
            status="not_found",
            ad_id=normalized_ad,
            version_id=version_id,
            message=f"No creative metadata found for ad_id '{normalized_ad}'.",
        )

    records = _sort_records_chronologically(
        [_row_to_creative_record(row, base_dir) for _, row in ad_rows.iterrows()]
    )

    if version_id is not None:
        normalized_ver = _clean_text(version_id) if isinstance(version_id, str) else None
        if normalized_ver is None:
            return CreativeInspectionResult(
                status="not_found",
                ad_id=normalized_ad,
                version_id=None,
                message="Invalid or empty version_id.",
            )
        matching = [r for r in records if r.creative_version_id == normalized_ver]
        if not matching:
            return CreativeInspectionResult(
                status="not_found",
                ad_id=normalized_ad,
                version_id=normalized_ver,
                message=(
                    f"Creative version '{normalized_ver}' not found for ad_id "
                    f"'{normalized_ad}'."
                ),
            )
        return CreativeInspectionResult(
            status="ok",
            ad_id=normalized_ad,
            version_id=normalized_ver,
            selected_record=matching[0],
            records=[matching[0]],
        )

    return CreativeInspectionResult(
        status="ok",
        ad_id=normalized_ad,
        version_id=None,
        selected_record=records[-1],
        records=records,
    )


def compare_creative_versions(
    ad_id: str,
    version_a: str,
    version_b: str,
    *,
    file_path: str | Path | None = None,
    data: pd.DataFrame | None = None,
) -> CreativeComparisonResult | EvidenceUnavailable:
    """Compare two creative versions on observed metadata without asserting causality."""
    res_a = inspect_creative(ad_id, version_a, file_path=file_path, data=data)
    if isinstance(res_a, EvidenceUnavailable):
        return res_a

    res_b = inspect_creative(ad_id, version_b, file_path=file_path, data=data)
    if isinstance(res_b, EvidenceUnavailable):
        return res_b

    if res_a.status != "ok" or res_a.selected_record is None:
        return CreativeComparisonResult(
            status="not_found",
            ad_id=ad_id if isinstance(ad_id, str) else None,
            version_a=version_a,
            version_b=version_b,
            message=res_a.message,
        )
    if res_b.status != "ok" or res_b.selected_record is None:
        return CreativeComparisonResult(
            status="not_found",
            ad_id=ad_id if isinstance(ad_id, str) else None,
            version_a=version_a,
            version_b=version_b,
            message=res_b.message,
        )

    rec_a = res_a.selected_record
    rec_b = res_b.selected_record

    field_diffs: dict[str, CreativeFieldDiff] = {}
    observed_changes: list[str] = []
    for field in _COMPARABLE_CONTENT_FIELDS:
        val_a = getattr(rec_a, field)
        val_b = getattr(rec_b, field)
        if val_a != val_b:
            field_diffs[field] = CreativeFieldDiff(
                field=field,
                version_a_value=val_a,
                version_b_value=val_b,
            )
            observed_changes.append(
                f"{field} changed from {val_a!r} to {val_b!r}."
            )

    warnings: list[str] = []
    for label, rec in ((version_a, rec_a), (version_b, rec_b)):
        if not rec.is_metadata_complete:
            warnings.append(
                f"Version '{label}' has incomplete metadata (missing: {', '.join(rec.missing_fields)})."
            )
        if rec.media_status == "missing_file":
            warnings.append(
                f"Version '{label}' references missing media file: {rec.media_path}."
            )

    return CreativeComparisonResult(
        status="ok",
        ad_id=rec_a.ad_id,
        version_a=rec_a.creative_version_id,
        version_b=rec_b.creative_version_id,
        record_a=rec_a,
        record_b=rec_b,
        field_diffs=field_diffs,
        observed_changes=observed_changes,
        incomplete_metadata_warnings=warnings,
        performance_impact_proven=False,
    )


def get_creative_history(
    ad_id: str,
    *,
    file_path: str | Path | None = None,
    data: pd.DataFrame | None = None,
) -> CreativeHistoryResult | EvidenceUnavailable:
    """Return chronological creative version history for an ad_id."""
    inspection = inspect_creative(ad_id, version_id=None, file_path=file_path, data=data)
    if isinstance(inspection, EvidenceUnavailable):
        return inspection

    if inspection.status != "ok":
        return CreativeHistoryResult(
            status="not_found",
            ad_id=inspection.ad_id,
            total_versions=0,
            versions=[],
            message=inspection.message,
        )

    return CreativeHistoryResult(
        status="ok",
        ad_id=inspection.ad_id,
        total_versions=len(inspection.records),
        versions=inspection.records,
        performance_impact_proven=False,
    )
