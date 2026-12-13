"""CSV loader and schema/data validator for marketing_requests.csv."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

EXPECTED_COLUMNS: tuple[str, ...] = (
    "case_id",
    "campaign_id",
    "question",
    "as_of",
    "decision_deadline",
    "budget_usd",
    "objective",
    "success_event",
    "outcome_value_usd",
    "incentive_cost_usd",
    "secondary_metric",
    "secondary_operator",
    "secondary_limit_pct",
)

DEFAULT_CSV_PATH: Path = (
    Path(__file__).resolve().parent.parent / "data" / "marketing_requests.csv"
)
FULL_REQUESTS_CSV_PATH: Path = (
    Path(__file__).resolve().parent.parent / "data" / "marketing_requests_full.csv"
)


class DatasetComparisonResult(BaseModel):
    """Non-destructive comparison between two marketing request CSV files."""

    primary_exists: bool
    candidate_exists: bool
    primary_row_count: int = 0
    candidate_row_count: int = 0
    identical_content: bool = False
    shared_case_ids: int = 0
    only_in_primary_count: int = 0
    only_in_candidate_count: int = 0
    recommended_action: str
    detail: str


class BudgetValidationResult(BaseModel):
    """Structured validation outcome for the budget_usd column."""

    is_valid: bool
    missing_count: int = 0
    non_numeric_count: int = 0
    negative_count: int = 0


class ValidationResult(BaseModel):
    """Structured validation report for marketing request datasets."""

    is_valid: bool
    row_count: int
    column_count: int
    columns: list[str] = Field(default_factory=list)
    missing_columns: list[str] = Field(default_factory=list)
    extra_columns: list[str] = Field(default_factory=list)
    is_empty: bool
    duplicate_case_id_count: int = 0
    duplicate_case_ids: list[str] = Field(default_factory=list)
    missing_values_by_column: dict[str, int] = Field(default_factory=dict)
    objective_counts: dict[str, int] = Field(default_factory=dict)
    campaign_counts: dict[str, int] = Field(default_factory=dict)
    budget_validation: BudgetValidationResult
    errors: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class DataLoadResult:
    """Container holding the unmodified DataFrame and its validation report."""

    df: pd.DataFrame
    validation: ValidationResult


def _validate_columns(columns: list[str]) -> tuple[list[str], list[str]]:
    """Return missing expected columns and unexpected extra columns."""
    column_set = set(columns)
    expected_set = set(EXPECTED_COLUMNS)
    missing = [col for col in EXPECTED_COLUMNS if col not in column_set]
    extra = [col for col in columns if col not in expected_set]
    return missing, extra


def _find_duplicate_case_ids(df: pd.DataFrame) -> tuple[int, list[str]]:
    """Return duplicate count (extra rows) and sorted duplicated case_id values."""
    if "case_id" not in df.columns or df.empty:
        return 0, []

    non_null_ids = df["case_id"].dropna().astype(str)
    duplicate_count = int(non_null_ids.duplicated(keep="first").sum())
    if duplicate_count == 0:
        return 0, []

    duplicated_values = sorted(
        non_null_ids[non_null_ids.duplicated(keep=False)].unique().tolist()
    )
    return duplicate_count, duplicated_values


def _count_by_column(df: pd.DataFrame, column: str) -> dict[str, int]:
    """Return non-null value counts for a categorical column."""
    if column not in df.columns or df.empty:
        return {}

    counts = df[column].dropna().astype(str).value_counts()
    return {str(key): int(val) for key, val in counts.items()}


def _validate_budget(df: pd.DataFrame) -> tuple[BudgetValidationResult, list[str]]:
    """Validate that budget_usd exists and contains only finite, non-negative numbers."""
    if "budget_usd" not in df.columns:
        return (
            BudgetValidationResult(is_valid=False),
            ["Cannot validate 'budget_usd': column is missing."],
        )

    series = df["budget_usd"]
    missing_mask = series.isna()
    missing_count = int(missing_mask.sum())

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

    non_numeric_count = int(non_numeric_mask.sum())
    negative_count = int(negative_mask.sum())

    errors: list[str] = []
    if missing_count > 0:
        errors.append(f"'budget_usd' has {missing_count} missing value(s).")
    if non_numeric_count > 0:
        errors.append(f"'budget_usd' has {non_numeric_count} non-numeric value(s).")
    if negative_count > 0:
        errors.append(f"'budget_usd' has {negative_count} negative value(s).")

    result = BudgetValidationResult(
        is_valid=len(errors) == 0,
        missing_count=missing_count,
        non_numeric_count=non_numeric_count,
        negative_count=negative_count,
    )
    return result, errors


def validate_marketing_requests(df: pd.DataFrame) -> ValidationResult:
    """Validate a marketing requests DataFrame without mutating or imputing values."""
    columns = [str(col) for col in df.columns]
    missing_columns, extra_columns = _validate_columns(columns)
    is_empty = bool(df.empty)
    duplicate_count, duplicate_ids = _find_duplicate_case_ids(df)
    missing_values = {str(col): int(df[col].isna().sum()) for col in df.columns}
    objective_counts = _count_by_column(df, "objective")
    campaign_counts = _count_by_column(df, "campaign_id")
    budget_validation, budget_errors = _validate_budget(df)

    errors: list[str] = []
    if missing_columns:
        errors.append(f"Missing expected columns: {', '.join(missing_columns)}.")
    if extra_columns:
        errors.append(f"Unexpected extra columns: {', '.join(extra_columns)}.")
    if is_empty:
        errors.append("Dataset is empty (0 rows).")
    if duplicate_count > 0:
        errors.append(
            f"Duplicate case_id values found ({duplicate_count} duplicate row(s)): "
            f"{', '.join(duplicate_ids)}."
        )
    errors.extend(budget_errors)

    return ValidationResult(
        is_valid=len(errors) == 0,
        row_count=int(len(df)),
        column_count=len(columns),
        columns=columns,
        missing_columns=missing_columns,
        extra_columns=extra_columns,
        is_empty=is_empty,
        duplicate_case_id_count=duplicate_count,
        duplicate_case_ids=duplicate_ids,
        missing_values_by_column=missing_values,
        objective_counts=objective_counts,
        campaign_counts=campaign_counts,
        budget_validation=budget_validation,
        errors=errors,
    )


def load_marketing_requests(
    file_path: str | Path | None = None,
    *,
    strict: bool = False,
) -> DataLoadResult:
    """Load marketing requests CSV via Pandas and return data with validation results.

    Missing values are preserved as NaN and never replaced with zero or synthetic values.
    """
    resolved_path = Path(file_path) if file_path is not None else DEFAULT_CSV_PATH
    if not resolved_path.exists():
        raise FileNotFoundError(f"CSV file not found: {resolved_path}")

    try:
        df = pd.read_csv(resolved_path)
    except pd.errors.EmptyDataError:
        df = pd.DataFrame()

    validation = validate_marketing_requests(df)
    if strict and not validation.is_valid:
        raise ValueError("Marketing requests validation failed: " + " ".join(validation.errors))

    return DataLoadResult(df=df, validation=validation)


def compare_request_datasets(
    primary_path: str | Path | None = None,
    candidate_path: str | Path | None = None,
) -> DatasetComparisonResult:
    """Compare marketing_requests.csv with an optional full CSV without modifying either."""
    p_path = Path(primary_path) if primary_path is not None else DEFAULT_CSV_PATH
    c_path = (
        Path(candidate_path) if candidate_path is not None else FULL_REQUESTS_CSV_PATH
    )

    if not p_path.is_file() or not c_path.is_file():
        p_rows = len(load_marketing_requests(p_path).df) if p_path.is_file() else 0
        c_rows = len(load_marketing_requests(c_path).df) if c_path.is_file() else 0
        return DatasetComparisonResult(
            primary_exists=p_path.is_file(),
            candidate_exists=c_path.is_file(),
            primary_row_count=p_rows,
            candidate_row_count=c_rows,
            recommended_action="retain_primary" if p_path.is_file() else "missing_primary",
            detail=(
                f"{c_path.name} is not present; retaining {p_path.name} ({p_rows} rows)."
                if p_path.is_file() and not c_path.is_file()
                else f"Missing dataset file(s): primary={p_path.is_file()}, candidate={c_path.is_file()}."
            ),
        )

    primary_res = load_marketing_requests(p_path, strict=False)
    candidate_res = load_marketing_requests(c_path, strict=False)
    p_ids = (
        set(primary_res.df["case_id"].dropna().astype(str))
        if "case_id" in primary_res.df.columns
        else set()
    )
    c_ids = (
        set(candidate_res.df["case_id"].dropna().astype(str))
        if "case_id" in candidate_res.df.columns
        else set()
    )
    identical = bool(primary_res.df.equals(candidate_res.df))

    if identical:
        action = "retain_primary_identical"
        detail = f"{p_path.name} and {c_path.name} are identical ({len(primary_res.df)} rows)."
    elif len(c_ids) > len(p_ids) and candidate_res.validation.is_valid:
        action = "prefer_candidate_more_cases"
        detail = (
            f"{c_path.name} has {len(candidate_res.df)} rows vs {len(primary_res.df)} in {p_path.name}."
        )
    else:
        action = "retain_primary_both_preserved"
        detail = (
            f"{p_path.name} ({len(primary_res.df)} rows) and {c_path.name} ({len(candidate_res.df)} rows) differ; both preserved."
        )

    return DatasetComparisonResult(
        primary_exists=True,
        candidate_exists=True,
        primary_row_count=int(len(primary_res.df)),
        candidate_row_count=int(len(candidate_res.df)),
        identical_content=identical,
        shared_case_ids=len(p_ids & c_ids),
        only_in_primary_count=len(p_ids - c_ids),
        only_in_candidate_count=len(c_ids - p_ids),
        recommended_action=action,
        detail=detail,
    )
