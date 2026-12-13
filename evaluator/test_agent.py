"""Unit and integration tests for agent.agent.MarketingAgent.

All performance and creative fixtures here are synthetic and strictly for testing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from agent.agent import (
    AgentAnalysisResult,
    LLMStepDecision,
    LLMToolRequest,
    MarketingAgent,
    ToolDefinition,
    TraceStep,
)


def _synthetic_brief_csv(tmp_path: Path, **overrides: object) -> Path:
    row: dict[str, object] = {
        "case_id": "synth_case_1",
        "campaign_id": "synth_camp_1",
        "question": "Which synthetic ad should be funded?",
        "as_of": "2026-06-20",
        "decision_deadline": "2026-06-25",
        "budget_usd": 150,
        "objective": "cost_per_outcome",
        "success_event": "synth_order",
        "outcome_value_usd": None,
        "incentive_cost_usd": None,
        "secondary_metric": "synth_cancel_rate",
        "secondary_operator": "<=",
        "secondary_limit_pct": 10,
    }
    row.update(overrides)
    csv_path = tmp_path / "briefs.csv"
    pd.DataFrame([row]).to_csv(csv_path, index=False)
    return csv_path


def _synthetic_perf_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "campaign_id": "synth_camp_1",
                "ad_id": "ad_best",
                "market": "TestCity",
                "metric": "synth_order",
                "status": "settled",
                "spend_usd": 100.0,
                "outcomes": 25.0,
                "secondary_metric": "synth_cancel_rate",
                "secondary_rate_pct": 4.0,
                "delivery_id": "del_1",
                "as_of": "2026-06-19",
            },
            {
                "campaign_id": "synth_camp_1",
                "ad_id": "ad_guardrail_fail",
                "market": "TestCity",
                "metric": "synth_order",
                "status": "settled",
                "spend_usd": 100.0,
                "outcomes": 30.0,
                "secondary_metric": "synth_cancel_rate",
                "secondary_rate_pct": 15.0,
                "delivery_id": "del_2",
                "as_of": "2026-06-19",
            },
        ]
    )


def _synthetic_creative_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "campaign_id": "synth_camp_1",
                "ad_id": "ad_best",
                "creative_version_id": "v1",
                "creative_type": "image",
                "headline": "Synthetic Headline A",
                "primary_text": "Copy A",
                "description": "Desc A",
                "media_path": None,
                "change_description": "Initial",
                "created_at": "2026-06-01",
            },
            {
                "campaign_id": "synth_camp_1",
                "ad_id": "ad_guardrail_fail",
                "creative_version_id": "v1",
                "creative_type": "image",
                "headline": "Synthetic Headline B",
                "primary_text": "Copy B",
                "description": "Desc B",
                "media_path": None,
                "change_description": "Initial",
                "created_at": "2026-06-01",
            },
        ]
    )


def test_required_tools_registered() -> None:
    agent = MarketingAgent()
    expected_tools = {
        "get_client_brief",
        "query_performance",
        "inspect_creative",
        "compare_ads",
        "build_evidence_report",
        "generate_budget_plan",
    }
    assert expected_tools.issubset(set(agent.registered_tools.keys()))
    assert {t.name for t in agent.list_tools()} >= expected_tools


def test_real_brief_retrieval_with_missing_datasets_fabricates_nothing() -> None:
    agent = MarketingAgent()
    result = agent.analyze_case("case_36")

    assert isinstance(result, AgentAnalysisResult)
    assert result.client_brief is not None
    assert result.client_brief.case_id == "case_36"
    assert result.brief_understanding is not None
    assert result.brief_understanding.objective == "net_value"
    assert result.status == "evidence_insufficient"

    # Zero unsupported allocation and no fabricated evidence
    assert result.eligible_options == []
    assert result.budget_allocation == []
    assert result.total_allocated_usd == 0.0
    assert result.unallocated_budget_usd == float(result.client_brief.budget_usd)
    assert result.evidence_summary is not None
    assert result.evidence_summary.observed_facts == []
    assert len(result.missing_information) > 0
    assert len(result.next_steps) > 0


def test_tool_invocation_order_trace_and_decision_engine_integration(
    tmp_path: Path,
) -> None:
    briefs_csv = _synthetic_brief_csv(tmp_path)
    perf_df = _synthetic_perf_df()
    creative_df = _synthetic_creative_df()

    agent = MarketingAgent(briefs_csv_path=briefs_csv)
    result = agent.analyze_case(
        "synth_case_1",
        performance_data=perf_df,
        creative_data=creative_df,
    )

    assert result.status == "partial_allocation"
    assert [c.ad_id for c in result.eligible_options] == ["ad_best"]
    assert [c.ad_id for c in result.rejected_options] == ["ad_guardrail_fail"]

    # Budget reconciliation: ad_best has $100 evidenced spend out of $150 budget
    assert len(result.budget_allocation) == 1
    assert result.budget_allocation[0].ad_id == "ad_best"
    assert result.budget_allocation[0].allocated_usd == 100.0
    assert result.total_allocated_usd == 100.0
    assert result.unallocated_budget_usd == 50.0
    assert (
        result.total_allocated_usd + result.unallocated_budget_usd
        == float(result.client_brief.budget_usd)  # type: ignore[union-attr]
    )

    # Verify tool invocation order and trace structure
    called_tools = [step.tool_called for step in result.investigation_trace]
    assert called_tools[0] == "get_client_brief"
    assert called_tools[1] == "query_performance"
    assert "inspect_creative" in called_tools
    assert called_tools.index("inspect_creative") > called_tools.index("query_performance")
    assert called_tools[-3:] == [
        "compare_ads",
        "build_evidence_report",
        "generate_budget_plan",
    ]
    for idx, step in enumerate(result.investigation_trace, start=1):
        assert step.step_number == idx
        assert step.result_status
        assert isinstance(step.evidence_retrieved, dict)
        assert step.reason_for_next_action


def test_missing_creative_dataset_still_completes_performance_decision(
    tmp_path: Path,
) -> None:
    briefs_csv = _synthetic_brief_csv(tmp_path, budget_usd=100)
    perf_df = _synthetic_perf_df()

    agent = MarketingAgent(briefs_csv_path=briefs_csv)
    result = agent.analyze_case("synth_case_1", performance_data=perf_df)

    assert result.status == "recommended"
    assert result.total_allocated_usd == 100.0
    assert result.unallocated_budget_usd == 0.0
    assert any(
        "creative metadata" in msg.lower() for msg in result.missing_information
    )


def test_invalid_case_id_handled_gracefully(tmp_path: Path) -> None:
    briefs_csv = _synthetic_brief_csv(tmp_path)
    agent = MarketingAgent(briefs_csv_path=briefs_csv)

    result = agent.analyze_case("unknown_case_999")
    assert result.status == "case_not_found"
    assert result.client_brief is None
    assert result.total_allocated_usd == 0.0
    assert result.unallocated_budget_usd == 0.0
    assert result.tool_calls_used == 1
    assert result.investigation_trace[0].tool_called == "get_client_brief"
    assert result.investigation_trace[0].result_status == "not_found"


def test_maximum_tool_call_limit_prevents_infinite_loops(tmp_path: Path) -> None:
    briefs_csv = _synthetic_brief_csv(tmp_path)
    agent = MarketingAgent(max_tool_calls=2, briefs_csv_path=briefs_csv)

    result = agent.analyze_case("synth_case_1", performance_data=_synthetic_perf_df())
    assert result.status == "halted_tool_limit"
    assert result.max_tool_calls_reached is True
    assert result.tool_calls_used == 2
    assert len(result.investigation_trace) == 2
    assert result.total_allocated_usd == 0.0
    assert result.unallocated_budget_usd == 150.0


def test_llm_interface_validation_and_bounded_mock_provider(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires a configured llm_provider"):
        MarketingAgent(mode="llm")

    with pytest.raises(ValueError, match="max_tool_calls must be >= 1"):
        MarketingAgent(max_tool_calls=0)

    class LoopingMockLLM:
        def decide_next_step(
            self,
            *,
            case_id: str,
            available_tools: list[ToolDefinition],
            trace: list[TraceStep],
            context: dict[str, Any],
        ) -> LLMStepDecision:
            if not context["has_brief"]:
                return LLMStepDecision(
                    action="call_tool",
                    tool_request=LLMToolRequest(
                        tool_name="get_client_brief",
                        arguments={"case_id": case_id},
                        reason="Fetch brief",
                    ),
                )
            # Simulate an infinite loop trying to re-query performance repeatedly
            return LLMStepDecision(
                action="call_tool",
                tool_request=LLMToolRequest(
                    tool_name="query_performance",
                    reason="Looping call",
                ),
            )

    briefs_csv = _synthetic_brief_csv(tmp_path)
    llm_agent = MarketingAgent(
        mode="llm",
        llm_provider=LoopingMockLLM(),
        max_tool_calls=3,
        briefs_csv_path=briefs_csv,
    )
    res = llm_agent.analyze_case("synth_case_1", performance_data=_synthetic_perf_df())
    assert res.mode == "llm"
    assert res.max_tool_calls_reached is True
    assert res.tool_calls_used == 3
    assert res.total_allocated_usd == 0.0


def test_many_unique_ads_reserve_slots_for_decision_pipeline(tmp_path: Path) -> None:
    briefs_csv = _synthetic_brief_csv(tmp_path, budget_usd=100)
    perf_rows = [
        {
            "campaign_id": "synth_camp_1",
            "ad_id": f"ad_{idx:02d}",
            "market": "TestCity",
            "metric": "synth_order",
            "status": "settled",
            "spend_usd": 100.0,
            "outcomes": float(10 + idx),
            "secondary_metric": "synth_cancel_rate",
            "secondary_rate_pct": 4.0,
            "delivery_id": f"del_{idx}",
            "as_of": "2026-06-19",
        }
        for idx in range(14)
    ]
    creative_rows = [
        {
            "campaign_id": "synth_camp_1",
            "ad_id": f"ad_{idx:02d}",
            "creative_version_id": "v1",
            "creative_type": "image",
            "headline": f"Headline {idx}",
            "primary_text": "Copy",
            "description": "Desc",
            "media_path": None,
            "change_description": "Initial",
            "created_at": "2026-06-01",
        }
        for idx in range(14)
    ]

    agent = MarketingAgent(max_tool_calls=15, briefs_csv_path=briefs_csv)
    res = agent.analyze_case(
        "synth_case_1",
        performance_data=pd.DataFrame(perf_rows),
        creative_data=pd.DataFrame(creative_rows),
    )
    assert res.max_tool_calls_reached is False
    assert res.status == "recommended"
    assert res.decision_report is not None
    assert res.total_allocated_usd == 100.0
    assert res.tool_calls_used == 15
    assert [s.tool_called for s in res.investigation_trace][-3:] == [
        "compare_ads",
        "build_evidence_report",
        "generate_budget_plan",
    ]
