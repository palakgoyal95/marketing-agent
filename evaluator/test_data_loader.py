"""Pytest suite for agent.data_loader."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from agent.data_loader import (
    EXPECTED_COLUMNS,
    DataLoadResult,
    ValidationResult,
    load_marketing_requests,
    validate_marketing_requests,
)


def _sample_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "case_id": "case_1",
        "campaign_id": "campaign_01",
        "question": "Sample question?",
        "as_of": "2026-12-01",
        "decision_deadline": "2026-12-05",
        "budget_usd": 150,
        "objective": "cost_per_outcome",
        "success_event": "sample_event",
        "outcome_value_usd": None,
        "incentive_cost_usd": None,
        "secondary_metric": "sample_rate",
        "secondary_operator": "<=",
        "secondary_limit_pct": 10,
    }
    row.update(overrides)
    return row


def test_load_default_marketing_requests_csv() -> None:
    result = load_marketing_requests()

    assert isinstance(result, DataLoadResult)
    assert isinstance(result.validation, ValidationResult)

    v = result.validation
    assert v.is_valid is True
    assert v.errors == []
    assert v.row_count == 500
    assert v.column_count == 13
    assert tuple(v.columns) == EXPECTED_COLUMNS
    assert v.missing_columns == []
    assert v.extra_columns == []
    assert v.is_empty is False
    assert v.duplicate_case_id_count == 0
    assert v.duplicate_case_ids == []

    # Missing values reported column-wise and never filled with zero
    assert v.missing_values_by_column["outcome_value_usd"] == 464
    assert v.missing_values_by_column["incentive_cost_usd"] == 490
    assert result.df["outcome_value_usd"].isna().sum() == 464
    assert result.df["incentive_cost_usd"].isna().sum() == 490
    assert (result.df["outcome_value_usd"] == 0).sum() == 0
    assert (result.df["incentive_cost_usd"] == 0).sum() == 0

    # Objective and campaign breakdowns
    assert v.objective_counts == {
        "cost_per_outcome": 418,
        "net_value": 52,
        "max_confirmed_outcomes": 30,
    }
    assert sum(v.objective_counts.values()) == 500
    assert len(v.campaign_counts) == 30
    assert sum(v.campaign_counts.values()) == 500

    # Budget validation
    assert v.budget_validation.is_valid is True
    assert v.budget_validation.missing_count == 0
    assert v.budget_validation.non_numeric_count == 0
    assert v.budget_validation.negative_count == 0


def test_load_configurable_file_path_str_and_path(tmp_path: Path) -> None:
    csv_path = tmp_path / "custom_requests.csv"
    df_in = pd.DataFrame(
        [
            _sample_row(case_id="c1", campaign_id="camp_a", objective="net_value", budget_usd=0),
            _sample_row(case_id="c2", campaign_id="camp_b", objective="cost_per_outcome", budget_usd=250.5),
        ]
    )
    df_in.to_csv(csv_path, index=False)

    res_path = load_marketing_requests(csv_path)
    res_str = load_marketing_requests(str(csv_path))

    assert res_path.validation.is_valid is True
    assert res_str.validation.is_valid is True
    assert res_path.validation.row_count == 2
    assert res_path.validation.objective_counts == {"net_value": 1, "cost_per_outcome": 1}
    assert res_path.validation.campaign_counts == {"camp_a": 1, "camp_b": 1}
    assert res_path.df["outcome_value_usd"].isna().all()
    assert res_path.df["incentive_cost_usd"].isna().all()


def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    missing_path = tmp_path / "does_not_exist.csv"
    with pytest.raises(FileNotFoundError):
        load_marketing_requests(missing_path)


def test_missing_and_extra_columns_detected(tmp_path: Path) -> None:
    csv_path = tmp_path / "bad_schema.csv"
    row = _sample_row()
    del row["secondary_limit_pct"]
    row["invented_roas"] = 3.5
    pd.DataFrame([row]).to_csv(csv_path, index=False)

    res = load_marketing_requests(csv_path)
    assert res.validation.is_valid is False
    assert res.validation.missing_columns == ["secondary_limit_pct"]
    assert res.validation.extra_columns == ["invented_roas"]
    assert any("Missing expected columns" in err for err in res.validation.errors)
    assert any("Unexpected extra columns" in err for err in res.validation.errors)


def test_empty_dataset_header_only_and_zero_bytes(tmp_path: Path) -> None:
    header_only_path = tmp_path / "header_only.csv"
    pd.DataFrame(columns=list(EXPECTED_COLUMNS)).to_csv(header_only_path, index=False)

    res_header_only = load_marketing_requests(header_only_path)
    assert res_header_only.validation.is_valid is False
    assert res_header_only.validation.is_empty is True
    assert res_header_only.validation.row_count == 0
    assert res_header_only.validation.missing_columns == []

    zero_byte_path = tmp_path / "empty.csv"
    zero_byte_path.write_text("", encoding="utf-8")

    res_zero_bytes = load_marketing_requests(zero_byte_path)
    assert res_zero_bytes.validation.is_valid is False
    assert res_zero_bytes.validation.is_empty is True
    assert res_zero_bytes.validation.missing_columns == list(EXPECTED_COLUMNS)


def test_duplicate_case_ids_detected(tmp_path: Path) -> None:
    csv_path = tmp_path / "dup_cases.csv"
    df_in = pd.DataFrame(
        [
            _sample_row(case_id="case_dup"),
            _sample_row(case_id="case_dup"),
            _sample_row(case_id="case_ok"),
        ]
    )
    df_in.to_csv(csv_path, index=False)

    res = load_marketing_requests(csv_path)
    assert res.validation.is_valid is False
    assert res.validation.duplicate_case_id_count == 1
    assert res.validation.duplicate_case_ids == ["case_dup"]


@pytest.mark.parametrize(
    ("budgets", "expected_missing", "expected_non_numeric", "expected_negative"),
    [
        ([-10, 100], 0, 0, 1),
        (["not_a_number", 100], 0, 1, 0),
        ([None, 100], 1, 0, 0),
        ([True, 100], 0, 1, 0),
        ([float("inf"), 100], 0, 1, 0),
    ],
)
def test_budget_validation_failures(
    budgets: list[object],
    expected_missing: int,
    expected_non_numeric: int,
    expected_negative: int,
) -> None:
    df_in = pd.DataFrame(
        [_sample_row(case_id=f"c_{i}", budget_usd=b) for i, b in enumerate(budgets)]
    )
    validation = validate_marketing_requests(df_in)

    assert validation.is_valid is False
    assert validation.budget_validation.is_valid is False
    assert validation.budget_validation.missing_count == expected_missing
    assert validation.budget_validation.non_numeric_count == expected_non_numeric
    assert validation.budget_validation.negative_count == expected_negative


def test_strict_mode_raises_on_invalid_dataset(tmp_path: Path) -> None:
    csv_path = tmp_path / "invalid_budget.csv"
    pd.DataFrame([_sample_row(budget_usd=-5)]).to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="Marketing requests validation failed"):
        load_marketing_requests(csv_path, strict=True)


def test_validation_result_serializable_dict() -> None:
    df_in = pd.DataFrame([_sample_row()])
    validation = validate_marketing_requests(df_in)
    payload = validation.model_dump()

    assert payload["is_valid"] is True
    assert payload["row_count"] == 1
    assert payload["budget_validation"]["is_valid"] is True
