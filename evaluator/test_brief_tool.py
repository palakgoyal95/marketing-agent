"""Pytest suite for agent.brief_tool."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from agent.brief_tool import (
    ClientBrief,
    get_all_case_ids,
    get_client_brief,
    search_cases,
)
from agent.data_loader import EXPECTED_COLUMNS


def test_get_client_brief_valid_case_preserves_all_fields() -> None:
    brief = get_client_brief("case_36")

    assert isinstance(brief, ClientBrief)
    assert brief.case_id == "case_36"
    assert brief.campaign_id == "campaign_02"
    assert brief.as_of == "2026-12-16"
    assert brief.decision_deadline == "2026-12-19"
    assert brief.budget_usd == 125
    assert brief.objective == "net_value"
    assert brief.success_event == "net_fulfilled_featured_apple_unit"
    assert brief.secondary_metric == "late_gift_fulfillment_rate"
    assert brief.secondary_operator == "<="
    assert brief.secondary_limit_pct == 6
    assert tuple(brief.model_dump().keys()) == EXPECTED_COLUMNS


def test_get_client_brief_trims_whitespace() -> None:
    brief = get_client_brief("  case_36  ")
    assert brief is not None
    assert brief.case_id == "case_36"


@pytest.mark.parametrize(
    "invalid_case_id",
    [
        "case_does_not_exist",
        "",
        "   ",
        None,
        123,
    ],
)
def test_get_client_brief_invalid_or_missing_case_id(invalid_case_id: object) -> None:
    assert get_client_brief(invalid_case_id) is None  # type: ignore[arg-type]


def test_get_all_case_ids() -> None:
    case_ids = get_all_case_ids()

    assert len(case_ids) == 500
    assert len(set(case_ids)) == 500
    assert case_ids[0] == "case_36"
    assert "case_67" in case_ids


def test_search_cases_by_campaign_id() -> None:
    results = search_cases(campaign_id="campaign_02")

    assert len(results) == 20
    assert all(isinstance(item, ClientBrief) for item in results)
    assert all(item.campaign_id == "campaign_02" for item in results)

    assert search_cases(campaign_id="campaign_999") == []
    assert search_cases(campaign_id="   ") == []


def test_search_cases_by_objective() -> None:
    net_value_cases = search_cases(objective="net_value")
    cpo_cases = search_cases(objective="cost_per_outcome")
    max_cases = search_cases(objective="max_confirmed_outcomes")

    assert len(net_value_cases) == 52
    assert len(cpo_cases) == 418
    assert len(max_cases) == 30
    assert all(item.objective == "net_value" for item in net_value_cases)

    assert search_cases(objective="unknown_objective") == []
    assert search_cases(objective="") == []


def test_search_cases_combined_and_unfiltered() -> None:
    combined = search_cases(campaign_id="campaign_02", objective="max_confirmed_outcomes")
    assert len(combined) > 0
    assert all(
        item.campaign_id == "campaign_02" and item.objective == "max_confirmed_outcomes"
        for item in combined
    )

    all_cases = search_cases()
    assert len(all_cases) == 500


def test_missing_optional_values_are_preserved_as_none() -> None:
    both_missing = get_client_brief("case_36")
    assert both_missing is not None
    assert both_missing.outcome_value_usd is None
    assert both_missing.incentive_cost_usd is None

    only_incentive_missing = get_client_brief("case_67")
    assert only_incentive_missing is not None
    assert only_incentive_missing.outcome_value_usd == 42.0
    assert only_incentive_missing.incentive_cost_usd is None

    only_outcome_missing = get_client_brief("case_59")
    assert only_outcome_missing is not None
    assert only_outcome_missing.outcome_value_usd is None
    assert only_outcome_missing.incentive_cost_usd == 0.55


def test_brief_tool_uses_data_loader_validation_on_custom_csv(tmp_path: Path) -> None:
    invalid_csv = tmp_path / "invalid.csv"
    pd.DataFrame([{"case_id": "c1", "campaign_id": "camp_1"}]).to_csv(
        invalid_csv, index=False
    )

    with pytest.raises(ValueError, match="Marketing requests validation failed"):
        get_client_brief("c1", file_path=invalid_csv)
