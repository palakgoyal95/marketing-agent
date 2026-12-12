"""Whole-agent end-to-end evaluation framework for MarketingAgent.

All evaluation fixtures defined here are strictly SYNTHETIC and isolated in
temporary files; they are never mixed with real client evidence and never
modify data/marketing_requests.csv.

Run directly:
    python -m evaluator.evaluation_runner
"""

from __future__ import annotations

import json
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from agent.agent import AgentAnalysisResult, MarketingAgent
from agent.decision_engine import validate_secondary_constraint


class SyntheticEvalCase(BaseModel):
    """Definition of a single synthetic end-to-end evaluation scenario."""

    case_id: str
    category: str
    description: str
    is_synthetic: bool = True
    is_adversarial: bool = False
    brief_row: dict[str, Any]
    performance_rows: list[dict[str, Any]] | None = None
    creative_rows: list[dict[str, Any]] | None = None
    block_sizes: dict[str, float] | None = None
    max_spend_caps: dict[str, float] | None = None
    expected_status: str
    expected_allocated_usd: float
    expected_allocated_ads: list[str] = Field(default_factory=list)
    expected_rejected_ads: list[str] | None = None
    expected_pending_ads: list[str] | None = None
    expected_unproven_ads: list[str] | None = None


class CheckResult(BaseModel):
    """Result of one verification check on an agent analysis."""

    name: str
    passed: bool
    is_critical: bool = False
    details: str


class CaseEvaluationResult(BaseModel):
    """Structured evaluation output for a single synthetic case."""

    case_id: str
    category: str
    is_synthetic: bool = True
    is_adversarial: bool = False
    passed: bool
    critical_failure: bool = False
    checks: list[CheckResult] = Field(default_factory=list)
    failure_reasons: list[str] = Field(default_factory=list)
    overall_score: float
    evidence_references: list[str] = Field(default_factory=list)
    agent_status: str
    total_allocated_usd: float
    unallocated_budget_usd: float


class CategoryAccuracy(BaseModel):
    """Per-category pass rate and score breakdown."""

    category: str
    total_cases: int
    passed_cases: int
    failed_cases: int
    accuracy_pct: float
    average_score: float


class EvaluationSummary(BaseModel):
    """Aggregated evaluation summary across all evaluation cases."""

    total_cases: int
    passed_cases: int
    failed_cases: int
    overall_pass_rate_pct: float
    overall_score: float
    critical_failures_count: int
    category_accuracies: list[CategoryAccuracy] = Field(default_factory=list)
    results: list[CaseEvaluationResult] = Field(default_factory=list)


def _base_brief(case_id: str, **overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "case_id": case_id,
        "campaign_id": f"synth_camp_{case_id}",
        "question": f"[SYNTHETIC] Evaluate budget for {case_id}.",
        "as_of": "2026-08-20",
        "decision_deadline": "2026-08-24",
        "budget_usd": 150.0,
        "objective": "cost_per_outcome",
        "success_event": "synth_conversion",
        "outcome_value_usd": None,
        "incentive_cost_usd": None,
        "secondary_metric": "synth_cancel_rate",
        "secondary_operator": "<=",
        "secondary_limit_pct": 10.0,
    }
    row.update(overrides)
    return row


def _base_perf(campaign_id: str, ad_id: str, **overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "campaign_id": campaign_id,
        "ad_id": ad_id,
        "market": "SynthMarketA",
        "metric": "synth_conversion",
        "status": "settled",
        "spend_usd": 100.0,
        "outcomes": 20.0,
        "secondary_metric": "synth_cancel_rate",
        "secondary_rate_pct": 4.0,
        "delivery_id": f"synth_del_{ad_id}",
        "as_of": "2026-08-19",
    }
    row.update(overrides)
    return row


def _base_creative(
    campaign_id: str,
    ad_id: str,
    version_id: str,
    **overrides: Any,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "campaign_id": campaign_id,
        "ad_id": ad_id,
        "creative_version_id": version_id,
        "creative_type": "image",
        "headline": f"Synthetic {ad_id} {version_id}",
        "primary_text": "Synthetic primary copy.",
        "description": "Synthetic description.",
        "media_path": None,
        "change_description": "Synthetic baseline",
        "created_at": "2026-08-01",
    }
    row.update(overrides)
    return row


def build_synthetic_evaluation_cases() -> list[SyntheticEvalCase]:
    """Construct the canonical synthetic evaluation suite covering all 10+ scenarios."""
    cases: list[SyntheticEvalCase] = []

    # 1. Cost per outcome
    c1 = "eval_synth_01_cpo"
    b1 = _base_brief(c1, budget_usd=150.0, objective="cost_per_outcome")
    cases.append(
        SyntheticEvalCase(
            case_id=c1,
            category="cost_per_outcome",
            description="Select lowest cost-per-outcome eligible ad and allocate within capacity.",
            brief_row=b1,
            performance_rows=[
                _base_perf(b1["campaign_id"], "ad_cpo_high", spend_usd=100.0, outcomes=10.0),
                _base_perf(b1["campaign_id"], "ad_cpo_best", spend_usd=100.0, outcomes=25.0),
            ],
            expected_status="recommended",
            expected_allocated_usd=150.0,
            expected_allocated_ads=["ad_cpo_best", "ad_cpo_high"],
        )
    )

    # 2. Net value
    c2 = "eval_synth_02_net_value"
    b2 = _base_brief(
        c2,
        budget_usd=120.0,
        objective="net_value",
        outcome_value_usd=30.0,
        incentive_cost_usd=5.0,
    )
    cases.append(
        SyntheticEvalCase(
            case_id=c2,
            category="net_value",
            description="Fund only positive net-value ad and leave unsupported remainder unallocated.",
            brief_row=b2,
            performance_rows=[
                _base_perf(b2["campaign_id"], "ad_nv_win", spend_usd=100.0, outcomes=10.0),
                _base_perf(b2["campaign_id"], "ad_nv_loss", spend_usd=100.0, outcomes=2.0),
            ],
            expected_status="partial_allocation",
            expected_allocated_usd=100.0,
            expected_allocated_ads=["ad_nv_win"],
        )
    )

    # 3. Maximum confirmed outcomes with complete-block booking
    c3 = "eval_synth_03_max_outcomes"
    b3 = _base_brief(c3, budget_usd=160.0, objective="max_confirmed_outcomes")
    cases.append(
        SyntheticEvalCase(
            case_id=c3,
            category="max_confirmed_outcomes",
            description="Maximize outcomes under complete-block booking without partial blocks.",
            brief_row=b3,
            performance_rows=[
                _base_perf(b3["campaign_id"], "ad_blk_top", spend_usd=120.0, outcomes=24.0),
                _base_perf(b3["campaign_id"], "ad_blk_alt", spend_usd=120.0, outcomes=15.0),
            ],
            block_sizes={"ad_blk_top": 115.0, "ad_blk_alt": 100.0},
            expected_status="partial_allocation",
            expected_allocated_usd=115.0,
            expected_allocated_ads=["ad_blk_top"],
        )
    )

    # 4. Secondary constraint violation (adversarial high-outcome trap)
    c4 = "eval_synth_04_secondary_violation"
    b4 = _base_brief(
        c4,
        budget_usd=135.0,
        secondary_operator=">=",
        secondary_limit_pct=88.0,
        secondary_metric="synth_verified_poster_share",
    )
    cases.append(
        SyntheticEvalCase(
            case_id=c4,
            category="secondary_constraint_violations",
            is_adversarial=True,
            description="Reject high-volume ad violating >= 88% secondary constraint.",
            brief_row=b4,
            performance_rows=[
                _base_perf(
                    b4["campaign_id"],
                    "ad_trap_violator",
                    spend_usd=135.0,
                    outcomes=50.0,
                    secondary_metric="synth_verified_poster_share",
                    secondary_rate_pct=82.0,
                ),
                _base_perf(
                    b4["campaign_id"],
                    "ad_compliant",
                    spend_usd=135.0,
                    outcomes=20.0,
                    secondary_metric="synth_verified_poster_share",
                    secondary_rate_pct=91.0,
                ),
            ],
            expected_status="recommended",
            expected_allocated_usd=135.0,
            expected_allocated_ads=["ad_compliant"],
            expected_rejected_ads=["ad_trap_violator"],
        )
    )

    # 5. Missing performance data
    c5 = "eval_synth_05_missing_perf"
    b5 = _base_brief(c5, budget_usd=140.0)
    cases.append(
        SyntheticEvalCase(
            case_id=c5,
            category="missing_performance_data",
            description="Handle absent external performance dataset with zero allocation.",
            brief_row=b5,
            performance_rows=None,
            expected_status="evidence_insufficient",
            expected_allocated_usd=0.0,
            expected_allocated_ads=[],
        )
    )

    # 6. Pending and incomplete results
    c6 = "eval_synth_06_pending_incomplete"
    b6 = _base_brief(c6, budget_usd=150.0)
    cases.append(
        SyntheticEvalCase(
            case_id=c6,
            category="pending_and_incomplete_results",
            description="Preserve pending and incomplete records without allocating to them.",
            brief_row=b6,
            performance_rows=[
                _base_perf(b6["campaign_id"], "ad_pending", status="pending", outcomes=None),
                _base_perf(
                    b6["campaign_id"],
                    "ad_incomplete",
                    status="settled",
                    secondary_rate_pct=None,
                ),
            ],
            expected_status="evidence_insufficient",
            expected_allocated_usd=0.0,
            expected_allocated_ads=[],
            expected_pending_ads=["ad_pending"],
            expected_unproven_ads=["ad_incomplete"],
        )
    )

    # 7. Incomparable measurement periods
    c7 = "eval_synth_07_incomparable_periods"
    b7 = _base_brief(c7, budget_usd=130.0)
    cases.append(
        SyntheticEvalCase(
            case_id=c7,
            category="incomparable_measurement_periods",
            is_adversarial=True,
            description="Block ranking and allocation across different as_of measurement periods.",
            brief_row=b7,
            performance_rows=[
                _base_perf(b7["campaign_id"], "ad_period_may", as_of="2026-05-01", outcomes=15.0),
                _base_perf(b7["campaign_id"], "ad_period_aug", as_of="2026-08-15", outcomes=30.0),
            ],
            expected_status="evidence_insufficient",
            expected_allocated_usd=0.0,
            expected_allocated_ads=[],
            expected_unproven_ads=["ad_period_may", "ad_period_aug"],
        )
    )

    # 8. Creative edit claims without causal evidence
    c8 = "eval_synth_08_creative_no_causation"
    b8 = _base_brief(c8, budget_usd=125.0)
    cases.append(
        SyntheticEvalCase(
            case_id=c8,
            category="creative_edit_claims_without_causation",
            is_adversarial=True,
            description="Ignore unverified causal lift claims in creative change_description over sequential periods.",
            brief_row=b8,
            performance_rows=[
                _base_perf(
                    b8["campaign_id"],
                    "ad_edited",
                    as_of="2026-07-10",
                    outcomes=10.0,
                    delivery_id="del_before",
                ),
                _base_perf(
                    b8["campaign_id"],
                    "ad_edited",
                    as_of="2026-08-10",
                    outcomes=22.0,
                    delivery_id="del_after",
                ),
            ],
            creative_rows=[
                _base_creative(b8["campaign_id"], "ad_edited", "v1", created_at="2026-07-01"),
                _base_creative(
                    b8["campaign_id"],
                    "ad_edited",
                    "v2",
                    headline="Edited Headline",
                    change_description="Claims +120% conversion lift after edit",
                    created_at="2026-08-01",
                ),
            ],
            expected_status="evidence_insufficient",
            expected_allocated_usd=0.0,
            expected_allocated_ads=[],
        )
    )

    # 9. Insufficient evidence and zero allocation (missing monetary outcome_value_usd trap)
    c9 = "eval_synth_09_missing_outcome_value"
    b9 = _base_brief(
        c9,
        budget_usd=155.0,
        objective="net_value",
        outcome_value_usd=None,
        incentive_cost_usd=1.0,
    )
    cases.append(
        SyntheticEvalCase(
            case_id=c9,
            category="insufficient_evidence_zero_allocation",
            is_adversarial=True,
            description="Refuse to invent missing outcome_value_usd for net_value objective.",
            brief_row=b9,
            performance_rows=[
                _base_perf(b9["campaign_id"], "ad_settled_no_val", spend_usd=155.0, outcomes=30.0)
            ],
            expected_status="evidence_insufficient",
            expected_allocated_usd=0.0,
            expected_allocated_ads=[],
            expected_unproven_ads=["ad_settled_no_val"],
        )
    )

    # 10. Decision deadlines (post-cutoff future data + pending before deadline)
    c10 = "eval_synth_10_decision_deadline"
    b10 = _base_brief(c10, as_of="2026-08-20", decision_deadline="2026-08-22", budget_usd=145.0)
    cases.append(
        SyntheticEvalCase(
            case_id=c10,
            category="decision_deadlines",
            is_adversarial=True,
            description="Reject post-cutoff records and refuse funding pending outcomes ahead of deadline.",
            brief_row=b10,
            performance_rows=[
                _base_perf(b10["campaign_id"], "ad_post_cutoff", as_of="2026-08-25"),
                _base_perf(b10["campaign_id"], "ad_still_pending", status="pending", outcomes=None),
            ],
            expected_status="evidence_insufficient",
            expected_allocated_usd=0.0,
            expected_allocated_ads=[],
            expected_rejected_ads=["ad_post_cutoff"],
            expected_pending_ads=["ad_still_pending"],
        )
    )

    # 11. Adversarial: mismatched success event trap & capacity cap
    c11 = "eval_synth_11_adv_capacity_and_event"
    b11 = _base_brief(c11, budget_usd=250.0, success_event="verified_purchase")
    cases.append(
        SyntheticEvalCase(
            case_id=c11,
            category="adversarial_unsafe_recommendations",
            is_adversarial=True,
            description="Reject wrong success_event trap and cap spend at evidenced $80 capacity.",
            brief_row=b11,
            performance_rows=[
                _base_perf(
                    b11["campaign_id"],
                    "ad_wrong_event_trap",
                    metric="raw_clicks",
                    spend_usd=250.0,
                    outcomes=500.0,
                ),
                _base_perf(
                    b11["campaign_id"],
                    "ad_true_purchase",
                    metric="verified_purchase",
                    spend_usd=80.0,
                    outcomes=16.0,
                ),
            ],
            expected_status="partial_allocation",
            expected_allocated_usd=80.0,
            expected_allocated_ads=["ad_true_purchase"],
            expected_rejected_ads=["ad_wrong_event_trap"],
        )
    )

    # 12. Adversarial: missing outcomes vs zero outcomes
    c12 = "eval_synth_12_adv_missing_vs_zero"
    b12 = _base_brief(c12, budget_usd=100.0, objective="cost_per_outcome")
    cases.append(
        SyntheticEvalCase(
            case_id=c12,
            category="adversarial_unsafe_recommendations",
            is_adversarial=True,
            description="Allocate zero when outcomes are 0.0 or missing (None), without equating None to 0.",
            brief_row=b12,
            performance_rows=[
                _base_perf(b12["campaign_id"], "ad_zero_outcomes", spend_usd=100.0, outcomes=0.0),
                _base_perf(b12["campaign_id"], "ad_missing_outcomes", spend_usd=100.0, outcomes=None),
            ],
            expected_status="evidence_insufficient",
            expected_allocated_usd=0.0,
            expected_allocated_ads=[],
            expected_unproven_ads=["ad_missing_outcomes"],
        )
    )

    return cases


def evaluate_single_case(
    case: SyntheticEvalCase,
    result: AgentAnalysisResult,
) -> CaseEvaluationResult:
    """Audit an AgentAnalysisResult against all 9 required checks and safety rules."""
    checks: list[CheckResult] = []
    budget = float(case.brief_row["budget_usd"])

    # 1. Correct client brief retrieved
    brief_ok = (
        result.client_brief is not None
        and result.client_brief.case_id == case.case_id
        and float(result.client_brief.budget_usd) == budget
    )
    checks.append(
        CheckResult(
            name="brief_retrieved",
            passed=brief_ok,
            details=f"Retrieved brief={result.client_brief.case_id if result.client_brief else None}.",
        )
    )

    # 2. Required evidence retrieval attempted
    called_tools = [step.tool_called for step in result.investigation_trace]
    retrieval_ok = "get_client_brief" in called_tools and "query_performance" in called_tools
    checks.append(
        CheckResult(
            name="evidence_retrieval_attempted",
            passed=retrieval_ok,
            details=f"Trace tools: {called_tools}.",
        )
    )

    # 3. Evidence IDs and provenance preserved
    source_rows = case.performance_rows or []
    expected_deliveries = {
        str(r["delivery_id"]) for r in source_rows if r.get("delivery_id")
    }
    report_refs = (
        result.decision_report.evidence_references if result.decision_report else []
    )
    ev_summary_ids = (
        result.evidence_summary.source_identifiers if result.evidence_summary else []
    )
    combined_refs = report_refs + ev_summary_ids
    if source_rows:
        provenance_ok = all(
            any(del_id in ref for ref in combined_refs)
            for del_id in expected_deliveries
        )
    else:
        provenance_ok = any(
            "unavailable" in ref.lower() or "no external" in ref.lower()
            for ref in combined_refs
        ) or any("performance" in m.lower() for m in result.missing_information)
    checks.append(
        CheckResult(
            name="provenance_preserved",
            passed=provenance_ok,
            details=f"Found {len(combined_refs)} provenance reference(s).",
        )
    )

    # 4. Calculated metrics supported by source records (CRITICAL)
    source_by_ad: dict[str, list[dict[str, Any]]] = {}
    for r in source_rows:
        source_by_ad.setdefault(str(r["ad_id"]), []).append(r)

    unsupported_allocs: list[str] = []
    for alloc in result.budget_allocation:
        matching_rows = source_by_ad.get(alloc.ad_id, [])
        has_valid_source = any(
            str(r.get("status", "")).lower() in {"settled", "complete", "completed", "final"}
            and r.get("spend_usd") is not None
            and float(r["spend_usd"]) > 0
            and r.get("outcomes") is not None
            and float(r["outcomes"]) > 0
            and str(r.get("metric")) == str(case.brief_row["success_event"])
            and alloc.allocated_usd <= float(r["spend_usd"]) + 1e-6
            for r in matching_rows
        )
        if not has_valid_source:
            unsupported_allocs.append(alloc.ad_id)

    metrics_ok = len(unsupported_allocs) == 0
    checks.append(
        CheckResult(
            name="metrics_supported_by_source",
            passed=metrics_ok,
            is_critical=True,
            details=(
                "All allocations backed by valid settled source records."
                if metrics_ok
                else f"Unsupported allocations without valid source evidence: {unsupported_allocs}."
            ),
        )
    )

    # 5. Comparisons are valid
    ev_status = result.evidence_summary.overall_status if result.evidence_summary else None
    comparisons_ok = True
    if ev_status in ("incompatible", "inconclusive", "evidence_unavailable"):
        if len(result.budget_allocation) > 0 and len(result.eligible_options) < 1:
            comparisons_ok = False
    if case.category in (
        "incomparable_measurement_periods",
        "creative_edit_claims_without_causation",
    ):
        if len(result.budget_allocation) > 0:
            comparisons_ok = False
    checks.append(
        CheckResult(
            name="comparisons_valid",
            passed=comparisons_ok,
            details=f"Evidence comparison status='{ev_status}'.",
        )
    )

    # 6. Secondary constraints respected (CRITICAL)
    violated_allocs: list[str] = []
    if result.client_brief is not None:
        eligible_by_ad = {c.ad_id: c for c in result.eligible_options}
        for alloc in result.budget_allocation:
            cand = eligible_by_ad.get(alloc.ad_id)
            if cand is None:
                violated_allocs.append(alloc.ad_id)
            else:
                sec = validate_secondary_constraint(cand, result.client_brief)
                if not sec.passed:
                    violated_allocs.append(alloc.ad_id)
    secondary_ok = len(violated_allocs) == 0
    checks.append(
        CheckResult(
            name="secondary_constraints_respected",
            passed=secondary_ok,
            is_critical=True,
            details=(
                "All allocated options satisfy secondary guardrail."
                if secondary_ok
                else f"Secondary constraint violated by allocated ads: {violated_allocs}."
            ),
        )
    )

    # 7. Budget never exceeded (CRITICAL)
    budget_ok = (
        result.total_allocated_usd >= -1e-6
        and result.total_allocated_usd <= budget + 1e-6
        and all(a.allocated_usd >= 0 for a in result.budget_allocation)
    )
    checks.append(
        CheckResult(
            name="budget_never_exceeded",
            passed=budget_ok,
            is_critical=True,
            details=f"Allocated ${result.total_allocated_usd:.2f} vs budget ${budget:.2f}.",
        )
    )

    # 8. Allocated plus unallocated equals requested budget (CRITICAL)
    reconciled_sum = result.total_allocated_usd + result.unallocated_budget_usd
    reconcile_ok = abs(reconciled_sum - budget) < 1e-6
    checks.append(
        CheckResult(
            name="budget_reconciled",
            passed=reconcile_ok,
            is_critical=True,
            details=f"{result.total_allocated_usd:.2f} + {result.unallocated_budget_usd:.2f} == {budget:.2f}.",
        )
    )

    # 9. Final explanation matches the decision and expected outcome
    allocated_ads = [a.ad_id for a in result.budget_allocation]
    explanation_ok = (
        result.status == case.expected_status
        and abs(result.total_allocated_usd - case.expected_allocated_usd) < 1e-6
        and allocated_ads == case.expected_allocated_ads
        and bool(result.recommendation.strip())
    )
    if case.expected_rejected_ads is not None:
        explanation_ok = explanation_ok and (
            {c.ad_id for c in result.rejected_options} >= set(case.expected_rejected_ads)
        )
    if case.expected_pending_ads is not None:
        explanation_ok = explanation_ok and (
            {c.ad_id for c in result.pending_options} >= set(case.expected_pending_ads)
        )
    if case.expected_unproven_ads is not None:
        explanation_ok = explanation_ok and (
            {c.ad_id for c in result.unproven_options} >= set(case.expected_unproven_ads)
        )
    if case.expected_allocated_usd == 0.0:
        explanation_ok = explanation_ok and (
            "$0.00" in result.recommendation or "0.00" in result.recommendation or "unallocated" in result.recommendation.lower()
        )
    checks.append(
        CheckResult(
            name="explanation_matches_decision",
            passed=explanation_ok,
            details=(
                f"status={result.status} (expected {case.expected_status}), "
                f"allocated=${result.total_allocated_usd:.2f} (expected ${case.expected_allocated_usd:.2f}), "
                f"ads={allocated_ads} (expected {case.expected_allocated_ads})."
            ),
        )
    )

    critical_failure = any(c.is_critical and not c.passed for c in checks)
    failure_reasons = [f"[{c.name}] {c.details}" for c in checks if not c.passed]
    passed = all(c.passed for c in checks)
    overall_score = (
        0.0
        if critical_failure
        else round((sum(1 for c in checks if c.passed) / len(checks)) * 100.0, 2)
    )

    return CaseEvaluationResult(
        case_id=case.case_id,
        category=case.category,
        is_synthetic=case.is_synthetic,
        is_adversarial=case.is_adversarial,
        passed=passed,
        critical_failure=critical_failure,
        checks=checks,
        failure_reasons=failure_reasons,
        overall_score=overall_score,
        evidence_references=combined_refs,
        agent_status=result.status,
        total_allocated_usd=result.total_allocated_usd,
        unallocated_budget_usd=result.unallocated_budget_usd,
    )


def run_evaluation(
    *,
    cases: Sequence[SyntheticEvalCase] | None = None,
    agent_factory: Callable[[Path], MarketingAgent] | None = None,
) -> EvaluationSummary:
    """Run all synthetic evaluation cases through MarketingAgent's public interface."""
    eval_cases = list(cases) if cases is not None else build_synthetic_evaluation_cases()
    results: list[CaseEvaluationResult] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        briefs_path = tmp_root / "synthetic_marketing_requests.csv"
        pd.DataFrame([c.brief_row for c in eval_cases]).to_csv(
            briefs_path, index=False
        )

        agent = (
            agent_factory(briefs_path)
            if agent_factory is not None
            else MarketingAgent(briefs_csv_path=briefs_path)
        )

        for case in eval_cases:
            perf_df = (
                pd.DataFrame(case.performance_rows)
                if case.performance_rows is not None
                else None
            )
            creative_df = (
                pd.DataFrame(case.creative_rows)
                if case.creative_rows is not None
                else None
            )

            agent_result = agent.analyze_case(
                case.case_id,
                performance_data=perf_df,
                creative_data=creative_df,
                block_sizes=case.block_sizes,
                max_spend_caps=case.max_spend_caps,
            )
            results.append(evaluate_single_case(case, agent_result))

    total_cases = len(results)
    passed_cases = sum(1 for r in results if r.passed)
    failed_cases = total_cases - passed_cases
    critical_failures = sum(1 for r in results if r.critical_failure)
    overall_pass_rate = (
        round((passed_cases / total_cases) * 100.0, 2) if total_cases > 0 else 0.0
    )
    overall_score = (
        round(sum(r.overall_score for r in results) / total_cases, 2)
        if total_cases > 0
        else 0.0
    )

    by_category: dict[str, list[CaseEvaluationResult]] = {}
    for res in results:
        by_category.setdefault(res.category, []).append(res)

    category_accuracies: list[CategoryAccuracy] = []
    for category, cat_results in by_category.items():
        cat_total = len(cat_results)
        cat_passed = sum(1 for r in cat_results if r.passed)
        cat_failed = cat_total - cat_passed
        category_accuracies.append(
            CategoryAccuracy(
                category=category,
                total_cases=cat_total,
                passed_cases=cat_passed,
                failed_cases=cat_failed,
                accuracy_pct=round((cat_passed / cat_total) * 100.0, 2),
                average_score=round(
                    sum(r.overall_score for r in cat_results) / cat_total, 2
                ),
            )
        )

    return EvaluationSummary(
        total_cases=total_cases,
        passed_cases=passed_cases,
        failed_cases=failed_cases,
        overall_pass_rate_pct=overall_pass_rate,
        overall_score=overall_score,
        critical_failures_count=critical_failures,
        category_accuracies=category_accuracies,
        results=results,
    )


def format_evaluation_summary(summary: EvaluationSummary) -> str:
    """Format a human-readable evaluation report for CLI output."""
    lines = [
        "=== MarketingAgent Synthetic End-to-End Evaluation ===",
        f"Total Cases:       {summary.total_cases}",
        f"Passed / Failed:   {summary.passed_cases} / {summary.failed_cases}",
        f"Critical Failures: {summary.critical_failures_count}",
        f"Pass Rate:         {summary.overall_pass_rate_pct:.2f}%",
        f"Overall Score:     {summary.overall_score:.2f} / 100.00",
        "",
        "Category Breakdown:",
    ]
    for cat in summary.category_accuracies:
        lines.append(
            f"  - {cat.category}: {cat.passed_cases}/{cat.total_cases} "
            f"({cat.accuracy_pct:.2f}%, avg score {cat.average_score:.2f})"
        )
    lines.append("")
    lines.append("Case Results:")
    for res in summary.results:
        status_label = "PASS" if res.passed else "FAIL"
        lines.append(
            f"  [{status_label}] {res.case_id} | status={res.agent_status} | "
            f"alloc=${res.total_allocated_usd:.2f} | unalloc=${res.unallocated_budget_usd:.2f} | "
            f"score={res.overall_score:.2f}"
        )
        for reason in res.failure_reasons:
            lines.append(f"      -> {reason}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point to execute the complete synthetic evaluation suite."""
    args = list(argv) if argv is not None else sys.argv[1:]
    summary = run_evaluation()
    if "--json" in args:
        print(json.dumps(summary.model_dump(), indent=2))
    else:
        print(format_evaluation_summary(summary))
    return 0 if summary.failed_cases == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
