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
