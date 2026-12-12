"""Client brief retrieval and filtering tools backed by data_loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel

from agent.data_loader import load_marketing_requests


class ClientBrief(BaseModel):
    """Structured representation of a single marketing request row."""

    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: int | float
    objective: str
    success_event: str
    outcome_value_usd: float | None = None
    incentive_cost_usd: float | None = None
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: int | float


def _load_validated_dataframe(file_path: str | Path | None = None) -> pd.DataFrame:
    """Load and validate the marketing requests CSV via data_loader."""
    return load_marketing_requests(file_path, strict=True).df


def _clean_row_value(value: Any) -> Any:
    """Convert pandas/numpy scalars and missing values to native Python types."""
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def _row_to_brief(row: pd.Series) -> ClientBrief:
    """Convert a DataFrame row into a ClientBrief model without inventing values."""
    cleaned = {str(col): _clean_row_value(val) for col, val in row.items()}
    return ClientBrief(**cleaned)


def get_client_brief(
    case_id: str | None,
    *,
    file_path: str | Path | None = None,
) -> ClientBrief | None:
    """Retrieve a single client request by case_id, or None if invalid/missing."""
    if not isinstance(case_id, str):
        return None

    normalized_id = case_id.strip()
    if not normalized_id:
        return None

    df = _load_validated_dataframe(file_path)
    matches = df[df["case_id"].astype(str) == normalized_id]
    if matches.empty:
        return None

    return _row_to_brief(matches.iloc[0])


def get_all_case_ids(
    *,
    file_path: str | Path | None = None,
) -> list[str]:
    """Return all available case_id values in dataset order."""
    df = _load_validated_dataframe(file_path)
    return [str(cid) for cid in df["case_id"].dropna().tolist()]


def search_cases(
    campaign_id: str | None = None,
    objective: str | None = None,
    *,
    file_path: str | Path | None = None,
) -> list[ClientBrief]:
    """Filter client requests by campaign_id and/or objective."""
    if campaign_id is not None and (
        not isinstance(campaign_id, str) or not campaign_id.strip()
    ):
        return []
    if objective is not None and (
        not isinstance(objective, str) or not objective.strip()
    ):
        return []

    df = _load_validated_dataframe(file_path)
    filtered = df

    if campaign_id is not None:
        filtered = filtered[filtered["campaign_id"].astype(str) == campaign_id.strip()]
    if objective is not None:
        filtered = filtered[filtered["objective"].astype(str) == objective.strip()]

    return [_row_to_brief(row) for _, row in filtered.iterrows()]
