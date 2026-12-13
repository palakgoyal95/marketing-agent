"""Deterministic marketing budget decision engine.

Reuses ClientBrief and PerformanceRecord/EvidenceUnavailable models to evaluate
candidates, enforce secondary constraints, rank eligible options, allocate
budget safely without inventing capacity or performance data, and build a
structured DecisionReport.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal

from pydantic import BaseModel, Field

from agent.brief_tool import ClientBrief
from agent.performance_tool import (
    EvidenceUnavailable as PerfEvidenceUnavailable,
    PerformanceQueryResult,
    PerformanceRecord,
)

SUPPORTED_OBJECTIVES: frozenset[str] = frozenset(
    {"cost_per_outcome", "net_value", "max_confirmed_outcomes"}
)

PENDING_STATUSES: frozenset[str] = frozenset(
    {"pending", "in_progress", "provisional", "unsettled"}
)

_SECONDARY_OPERATORS: dict[str, Callable[[float, float], bool]] = {
    "<=": lambda obs, limit: obs <= limit,
    ">=": lambda obs, limit: obs >= limit,
    "<": lambda obs, limit: obs < limit,
    ">": lambda obs, limit: obs > limit,
    "==": lambda obs, limit: obs == limit,
    "!=": lambda obs, limit: obs != limit,
}

CandidateStatus = Literal["eligible", "ineligible", "unproven", "pending"]


class SecondaryConstraintResult(BaseModel):
    """Outcome of validating a candidate against the brief's secondary constraint."""

    status: Literal["passed", "violated", "unproven", "ineligible"]
    passed: bool
    metric: str
    operator: str
    limit_pct: float
    observed_pct: float | None = None
    reason: str | None = None


class CandidateEvaluation(BaseModel):
    """Structured evaluation of a single candidate record against a ClientBrief."""

    ad_id: str
    campaign_id: str
    market: str
    metric: str
    status: CandidateStatus
    source_status: str
    spend_usd: float | None = None
    outcomes: float | None = None
    secondary_metric: str | None = None
    secondary_rate_pct: float | None = None
    as_of: str | None = None
    delivery_id: str | None = None
    cost_per_outcome: float | None = None
    net_value_usd: float | None = None
    net_value_per_dollar: float | None = None
    outcomes_per_dollar: float | None = None
    secondary_constraint: SecondaryConstraintResult | None = None
    reasons: list[str] = Field(default_factory=list)
    evidence_reference: str


class CandidateEvaluationResult(BaseModel):
    """Grouped candidate evaluation results across all eligibility buckets."""

    evidence_available: bool
    evidence_unavailable_reason: str | None = None
    comparable_measurement_periods: bool = True
    observed_as_of_periods: list[str] = Field(default_factory=list)
    candidates: list[CandidateEvaluation] = Field(default_factory=list)
    eligible: list[CandidateEvaluation] = Field(default_factory=list)
    ineligible: list[CandidateEvaluation] = Field(default_factory=list)
    unproven: list[CandidateEvaluation] = Field(default_factory=list)
    pending: list[CandidateEvaluation] = Field(default_factory=list)
    assumptions_and_missing_info: list[str] = Field(default_factory=list)


class RankingResult(BaseModel):
    """Ranked eligible candidates alongside context from evaluation."""

    objective: str
    ranked_candidates: list[CandidateEvaluation] = Field(default_factory=list)
    all_candidates: list[CandidateEvaluation] = Field(default_factory=list)
    evidence_available: bool = True
    evidence_unavailable_reason: str | None = None
    assumptions_and_missing_info: list[str] = Field(default_factory=list)


class BudgetAllocation(BaseModel):
    """Recommended media spend allocation for a single eligible candidate."""

    ad_id: str
    market: str
    allocated_usd: float
    supported_capacity_usd: float
    allocation_rationale: str
    evidence_reference: str


class BudgetPlan(BaseModel):
    """Deterministic budget allocation plan respecting budget and evidence limits."""

    budget_usd: float
    total_allocated_usd: float
    unallocated_budget_usd: float
    allocations: list[BudgetAllocation] = Field(default_factory=list)
    ranked_candidates: list[CandidateEvaluation] = Field(default_factory=list)
    all_candidates: list[CandidateEvaluation] = Field(default_factory=list)
    evidence_available: bool = True
    evidence_unavailable_reason: str | None = None
    assumptions_and_missing_info: list[str] = Field(default_factory=list)


class DecisionReport(BaseModel):
    """Final structured marketing decision report."""

    case_id: str
    campaign_id: str
    client_objective: str
    budget_usd: float
    decision_status: Literal[
        "recommended",
        "partial_allocation",
        "no_eligible_candidates",
        "evidence_insufficient",
    ]
    eligible_candidates: list[CandidateEvaluation] = Field(default_factory=list)
    rejected_candidates: list[CandidateEvaluation] = Field(default_factory=list)
    unproven_candidates: list[CandidateEvaluation] = Field(default_factory=list)
    pending_candidates: list[CandidateEvaluation] = Field(default_factory=list)
    recommended_allocations: list[BudgetAllocation] = Field(default_factory=list)
    total_allocated_usd: float
    unallocated_budget_usd: float
    evidence_references: list[str] = Field(default_factory=list)
    assumptions_and_missing_info: list[str] = Field(default_factory=list)
    what_evidence_could_change_decision: list[str] = Field(default_factory=list)


def _format_evidence_reference(record: PerformanceRecord) -> str:
    """Build a concise provenance identifier for a performance record."""
    parts = [
        f"campaign={record.campaign_id}",
        f"ad={record.ad_id}",
        f"market={record.market}",
        f"metric={record.metric}",
        f"status={record.status}",
    ]
    if record.delivery_id:
        parts.append(f"delivery={record.delivery_id}")
    if record.as_of:
        parts.append(f"as_of={record.as_of}")
    return ", ".join(parts)


def validate_secondary_constraint(
    candidate: PerformanceRecord | CandidateEvaluation,
    brief: ClientBrief,
) -> SecondaryConstraintResult:
    """Check whether a candidate satisfies the brief's secondary guardrail metric."""
    operator = brief.secondary_operator.strip()
    limit_pct = float(brief.secondary_limit_pct)
    expected_metric = brief.secondary_metric.strip()

    if operator not in _SECONDARY_OPERATORS:
        return SecondaryConstraintResult(
            status="unproven",
            passed=False,
            metric=expected_metric,
            operator=operator,
            limit_pct=limit_pct,
            observed_pct=candidate.secondary_rate_pct,
            reason=f"Unsupported secondary comparison operator '{operator}'.",
        )

    if candidate.secondary_metric is not None:
        observed_metric = candidate.secondary_metric.strip()
        if observed_metric != expected_metric:
            return SecondaryConstraintResult(
                status="ineligible",
                passed=False,
                metric=expected_metric,
                operator=operator,
                limit_pct=limit_pct,
                observed_pct=candidate.secondary_rate_pct,
                reason=(
                    f"Secondary metric '{observed_metric}' does not match "
                    f"required metric '{expected_metric}'."
                ),
            )
    else:
        return SecondaryConstraintResult(
            status="unproven",
            passed=False,
            metric=expected_metric,
            operator=operator,
            limit_pct=limit_pct,
            observed_pct=candidate.secondary_rate_pct,
            reason=f"Missing secondary_metric; cannot verify '{expected_metric}'.",
        )

    if candidate.secondary_rate_pct is None:
        return SecondaryConstraintResult(
            status="unproven",
            passed=False,
            metric=expected_metric,
            operator=operator,
            limit_pct=limit_pct,
            observed_pct=None,
            reason=f"Missing observed rate for secondary metric '{expected_metric}'.",
        )

    observed_pct = float(candidate.secondary_rate_pct)
    passed = _SECONDARY_OPERATORS[operator](observed_pct, limit_pct)
    if passed:
        return SecondaryConstraintResult(
            status="passed",
            passed=True,
            metric=expected_metric,
            operator=operator,
            limit_pct=limit_pct,
            observed_pct=observed_pct,
        )

    return SecondaryConstraintResult(
        status="violated",
        passed=False,
        metric=expected_metric,
        operator=operator,
        limit_pct=limit_pct,
        observed_pct=observed_pct,
        reason=(
            f"Secondary constraint violated: {expected_metric} is "
            f"{observed_pct}% (required {operator} {limit_pct}%)."
        ),
    )


def _extract_records(
    performance_records: (
        Sequence[PerformanceRecord]
        | PerformanceQueryResult
        | PerfEvidenceUnavailable
        | None
    ),
) -> tuple[list[PerformanceRecord], bool, str | None]:
    """Normalize input performance records and detect unavailable evidence."""
    if performance_records is None:
        return [], False, "No performance evidence dataset was provided."

    if isinstance(performance_records, PerfEvidenceUnavailable):
        return [], False, performance_records.reason

    if isinstance(performance_records, PerformanceQueryResult):
        return list(performance_records.records), True, None

    return list(performance_records), True, None


def _compute_objective_metrics(
    record: PerformanceRecord,
    brief: ClientBrief,
) -> tuple[float | None, float | None, float | None, float | None, list[str]]:
    """Compute objective-specific metrics without inventing missing values."""
    spend = record.spend_usd
    outcomes = record.outcomes
    missing_reasons: list[str] = []

    cpo: float | None = None
    outcomes_per_dollar: float | None = None
    net_val: float | None = None
    net_val_per_dollar: float | None = None

    if spend is not None and spend > 0 and outcomes is not None:
        outcomes_per_dollar = outcomes / spend
        if outcomes > 0:
            cpo = spend / outcomes

    if brief.objective == "net_value":
        if brief.outcome_value_usd is None:
            missing_reasons.append(
                "Missing outcome_value_usd in brief; cannot compute net_value without inventing monetary values."
            )
        elif spend is not None and outcomes is not None:
            incentive = (
                float(brief.incentive_cost_usd)
                if brief.incentive_cost_usd is not None
                else 0.0
            )
            net_val = (outcomes * float(brief.outcome_value_usd)) - (
                outcomes * incentive
            ) - spend
            if spend > 0:
                net_val_per_dollar = net_val / spend

    return cpo, net_val, net_val_per_dollar, outcomes_per_dollar, missing_reasons


def _evaluate_single_record(
    record: PerformanceRecord,
    brief: ClientBrief,
) -> CandidateEvaluation:
    """Classify one PerformanceRecord as eligible, ineligible, unproven, or pending."""
    ref = _format_evidence_reference(record)
    constraint = validate_secondary_constraint(record, brief)
    cpo, net_val, net_val_per_dollar, outcomes_per_dollar, obj_reasons = (
        _compute_objective_metrics(record, brief)
    )

    ineligible_reasons: list[str] = []
    pending_reasons: list[str] = []
    unproven_reasons: list[str] = list(obj_reasons)

    if brief.objective not in SUPPORTED_OBJECTIVES:
        unproven_reasons.append(f"Unsupported brief objective '{brief.objective}'.")

    if record.campaign_id != brief.campaign_id:
        ineligible_reasons.append(
            f"Campaign mismatch: record '{record.campaign_id}' != brief '{brief.campaign_id}'."
        )

    normalized_status = record.status.strip().lower()

    if record.metric != brief.success_event:
        if normalized_status == "delivery_only":
            unproven_reasons.append(
                f"Delivery-only record ('{record.metric}') lacks settled outcomes for '{brief.success_event}'."
            )
        else:
            ineligible_reasons.append(
                f"Success event mismatch: record '{record.metric}' != brief '{brief.success_event}'."
            )

    if record.as_of is not None and record.as_of > brief.as_of:
        ineligible_reasons.append(
            f"Measurement date '{record.as_of}' is after brief as_of cutoff '{brief.as_of}'."
        )

    if constraint.status in ("violated", "ineligible") and constraint.reason:
        ineligible_reasons.append(constraint.reason)
    elif constraint.status == "unproven" and constraint.reason:
        unproven_reasons.append(constraint.reason)

    if normalized_status in PENDING_STATUSES:
        pending_reasons.append(
            f"Performance evidence status is '{record.status}' (not settled)."
        )
    elif not record.is_settled:
        unproven_reasons.append(
            f"Performance evidence status is '{record.status}' (not settled)."
        )

    if record.spend_usd is None:
        unproven_reasons.append("Missing spend_usd in performance evidence.")
    elif record.spend_usd <= 0:
        unproven_reasons.append(
            f"Non-positive spend_usd ({record.spend_usd}) cannot support efficiency comparison."
        )

    if record.outcomes is None:
        unproven_reasons.append("Missing outcomes in performance evidence.")

    if ineligible_reasons:
        status: CandidateStatus = "ineligible"
        reasons = ineligible_reasons + pending_reasons + unproven_reasons
    elif pending_reasons:
        status = "pending"
        reasons = pending_reasons + unproven_reasons
    elif unproven_reasons:
        status = "unproven"
        reasons = unproven_reasons
    else:
        status = "eligible"
        reasons = ["Meets campaign, success event, settled status, and secondary constraints."]

    return CandidateEvaluation(
        ad_id=record.ad_id,
        campaign_id=record.campaign_id,
        market=record.market,
        metric=record.metric,
        status=status,
        source_status=record.status,
        spend_usd=record.spend_usd,
        outcomes=record.outcomes,
        secondary_metric=record.secondary_metric,
        secondary_rate_pct=record.secondary_rate_pct,
        as_of=record.as_of,
        delivery_id=record.delivery_id,
        cost_per_outcome=cpo,
        net_value_usd=net_val,
        net_value_per_dollar=net_val_per_dollar,
        outcomes_per_dollar=outcomes_per_dollar,
        secondary_constraint=constraint,
        reasons=reasons,
        evidence_reference=ref,
    )


def _apply_period_comparability(
    candidates: list[CandidateEvaluation],
) -> tuple[list[CandidateEvaluation], bool, list[str]]:
    """Ensure eligible candidates are not compared across differing as_of periods."""
    eligible_periods = sorted(
        {c.as_of for c in candidates if c.status == "eligible" and c.as_of is not None}
    )
    if len(eligible_periods) <= 1:
        return candidates, True, eligible_periods

    updated: list[CandidateEvaluation] = []
    period_msg = (
        "Incomparable measurement periods across candidates: "
        f"{', '.join(eligible_periods)}."
    )
    for cand in candidates:
        if cand.status == "eligible":
            updated.append(
                cand.model_copy(
                    update={
                        "status": "unproven",
                        "reasons": [*cand.reasons, period_msg],
                    }
                )
            )
        else:
            updated.append(cand)
    return updated, False, eligible_periods


def evaluate_candidates(
    brief: ClientBrief,
    performance_records: (
        Sequence[PerformanceRecord]
        | PerformanceQueryResult
        | PerfEvidenceUnavailable
        | None
    ),
) -> CandidateEvaluationResult:
    """Evaluate all performance records against the ClientBrief rules."""
    records, evidence_available, unavailable_reason = _extract_records(
        performance_records
    )

    assumptions: list[str] = []
    if brief.objective == "net_value" and brief.incentive_cost_usd is None:
        assumptions.append(
            "incentive_cost_usd is not specified in the client brief; treated as $0.00 applicable incentive cost."
        )
    if not evidence_available:
        assumptions.append(
            unavailable_reason or "No external performance evidence dataset available."
        )
        return CandidateEvaluationResult(
            evidence_available=False,
            evidence_unavailable_reason=unavailable_reason,
            assumptions_and_missing_info=assumptions,
        )

    if not records:
        assumptions.append(
            f"No performance records matched campaign '{brief.campaign_id}'."
        )

    evaluated = [_evaluate_single_record(rec, brief) for rec in records]
    evaluated, comparable_periods, observed_periods = _apply_period_comparability(
        evaluated
    )
    if not comparable_periods:
        assumptions.append(
            f"Measurement periods differ across candidates ({', '.join(observed_periods)}); ranking blocked."
        )

    return CandidateEvaluationResult(
        evidence_available=True,
        comparable_measurement_periods=comparable_periods,
        observed_as_of_periods=observed_periods,
        candidates=evaluated,
        eligible=[c for c in evaluated if c.status == "eligible"],
        ineligible=[c for c in evaluated if c.status == "ineligible"],
        unproven=[c for c in evaluated if c.status == "unproven"],
        pending=[c for c in evaluated if c.status == "pending"],
        assumptions_and_missing_info=assumptions,
    )


def _rank_key(
    candidate: CandidateEvaluation,
    objective: str,
) -> tuple[float, float, str, str]:
    """Deterministic sort key maximizing objective performance with stable tiebreakers."""
    if objective == "cost_per_outcome":
        cpo = candidate.cost_per_outcome
        # Candidates with 0 outcomes have cpo=None and sort after positive-outcome options.
        return (
            0.0 if cpo is not None else 1.0,
            cpo if cpo is not None else float("inf"),
            candidate.ad_id,
            candidate.market,
        )
    if objective == "net_value":
        nv_per_dollar = (
            candidate.net_value_per_dollar
            if candidate.net_value_per_dollar is not None
            else float("-inf")
        )
        nv_total = (
            candidate.net_value_usd
            if candidate.net_value_usd is not None
            else float("-inf")
        )
        return (
            -nv_per_dollar,
            -nv_total,
            candidate.ad_id,
            candidate.market,
        )
    # max_confirmed_outcomes
    outcomes = candidate.outcomes if candidate.outcomes is not None else float("-inf")
    opd = (
        candidate.outcomes_per_dollar
        if candidate.outcomes_per_dollar is not None
        else float("-inf")
    )
    return (-outcomes, -opd, candidate.ad_id, candidate.market)


def rank_candidates(
    brief: ClientBrief,
    candidates: Sequence[CandidateEvaluation] | CandidateEvaluationResult,
) -> RankingResult:
    """Rank only eligible candidates according to the brief's objective."""
    if isinstance(candidates, CandidateEvaluationResult):
        all_candidates = list(candidates.candidates)
        eligible = list(candidates.eligible)
        evidence_available = candidates.evidence_available
        unavailable_reason = candidates.evidence_unavailable_reason
        assumptions = list(candidates.assumptions_and_missing_info)
    else:
        all_candidates = list(candidates)
        eligible = [c for c in all_candidates if c.status == "eligible"]
        evidence_available = len(all_candidates) > 0
        unavailable_reason = None if evidence_available else "No candidate evaluations provided."
        assumptions = []

    if brief.objective not in SUPPORTED_OBJECTIVES:
        return RankingResult(
            objective=brief.objective,
            ranked_candidates=[],
            all_candidates=all_candidates,
            evidence_available=evidence_available,
            evidence_unavailable_reason=unavailable_reason,
            assumptions_and_missing_info=assumptions,
        )

    ranked = sorted(eligible, key=lambda c: _rank_key(c, brief.objective))
    return RankingResult(
        objective=brief.objective,
        ranked_candidates=ranked,
        all_candidates=all_candidates,
        evidence_available=evidence_available,
        evidence_unavailable_reason=unavailable_reason,
        assumptions_and_missing_info=assumptions,
    )


def _determine_supported_allocation(
    candidate: CandidateEvaluation,
    brief: ClientBrief,
    remaining_budget: float,
    block_sizes: dict[str, float] | None,
    max_spend_caps: dict[str, float] | None,
) -> tuple[float, float, str | None]:
    """Compute safe allocation for one eligible candidate without inventing capacity."""
    if candidate.spend_usd is None or candidate.spend_usd <= 0:
        return 0.0, 0.0, None

    if brief.objective == "cost_per_outcome" and (
        candidate.outcomes is None or candidate.outcomes <= 0
    ):
        return 0.0, 0.0, "Zero historical outcomes; no allocation assigned."

    if brief.objective == "net_value" and (
        candidate.net_value_usd is None or candidate.net_value_usd <= 0
    ):
        return 0.0, 0.0, "Non-positive net value; excluded from budget allocation."

    if brief.objective == "max_confirmed_outcomes" and (
        candidate.outcomes is None or candidate.outcomes <= 0
    ):
        return 0.0, 0.0, "Zero historical outcomes; no allocation assigned."

    capacity = float(candidate.spend_usd)
    if max_spend_caps and candidate.ad_id in max_spend_caps:
        capacity = min(capacity, max(0.0, float(max_spend_caps[candidate.ad_id])))

    if block_sizes and candidate.ad_id in block_sizes:
        block_cost = float(block_sizes[candidate.ad_id])
        if block_cost <= 0 or remaining_budget < block_cost or capacity < block_cost:
            return (
                0.0,
                capacity,
                f"Cannot book complete block of ${block_cost:.2f} within remaining budget/capacity.",
            )
        rationale = (
            f"Allocated one complete block (${block_cost:.2f}) ranked under "
            f"'{brief.objective}'."
        )
        return round(block_cost, 2), capacity, rationale

    allocated = round(min(remaining_budget, capacity), 2)
    if allocated <= 0:
        return 0.0, capacity, None

    rationale = (
        f"Allocated ${allocated:.2f} (capped by evidenced spend capacity "
        f"${capacity:.2f}) ranked under '{brief.objective}'."
    )
    return allocated, capacity, rationale


def generate_budget_plan(
    brief: ClientBrief,
    eligible_candidates: (
        Sequence[CandidateEvaluation]
        | RankingResult
        | CandidateEvaluationResult
    ),
    *,
    block_sizes: dict[str, float] | None = None,
    max_spend_caps: dict[str, float] | None = None,
) -> BudgetPlan:
    """Allocate client budget across ranked eligible candidates safely."""
    budget = max(0.0, float(brief.budget_usd))

    if isinstance(eligible_candidates, RankingResult):
        ranked = [c for c in eligible_candidates.ranked_candidates if c.status == "eligible"]
        all_candidates = list(eligible_candidates.all_candidates)
        evidence_available = eligible_candidates.evidence_available
        unavailable_reason = eligible_candidates.evidence_unavailable_reason
        assumptions = list(eligible_candidates.assumptions_and_missing_info)
    elif isinstance(eligible_candidates, CandidateEvaluationResult):
        ranking = rank_candidates(brief, eligible_candidates)
        ranked = ranking.ranked_candidates
        all_candidates = ranking.all_candidates
        evidence_available = ranking.evidence_available
        unavailable_reason = ranking.evidence_unavailable_reason
        assumptions = list(ranking.assumptions_and_missing_info)
    else:
        raw_list = list(eligible_candidates)
        eligible_only = [c for c in raw_list if c.status == "eligible"]
        ranking = rank_candidates(brief, eligible_only)
        ranked = ranking.ranked_candidates
        all_candidates = raw_list
        evidence_available = len(raw_list) > 0
        unavailable_reason = None
        assumptions = []

    remaining = budget
    allocations: list[BudgetAllocation] = []

    for cand in ranked:
        if remaining <= 0:
            break
        allocated, capacity, note = _determine_supported_allocation(
            cand,
            brief,
            remaining,
            block_sizes,
            max_spend_caps,
        )
        if allocated > 0 and note is not None:
            allocations.append(
                BudgetAllocation(
                    ad_id=cand.ad_id,
                    market=cand.market,
                    allocated_usd=allocated,
                    supported_capacity_usd=capacity,
                    allocation_rationale=note,
                    evidence_reference=cand.evidence_reference,
                )
            )
            remaining = round(remaining - allocated, 2)
        elif note is not None:
            assumptions.append(f"{cand.ad_id} ({cand.market}): {note}")

    total_allocated = round(sum(a.allocated_usd for a in allocations), 2)
    unallocated = round(budget - total_allocated, 2)

    if unallocated > 0:
        assumptions.append(
            f"${unallocated:.2f} left unallocated due to insufficient evidenced capacity, block constraints, or lack of eligible candidates."
        )

    return BudgetPlan(
        budget_usd=budget,
        total_allocated_usd=total_allocated,
        unallocated_budget_usd=unallocated,
        allocations=allocations,
        ranked_candidates=ranked,
        all_candidates=all_candidates,
        evidence_available=evidence_available,
        evidence_unavailable_reason=unavailable_reason,
        assumptions_and_missing_info=assumptions,
    )


def _what_could_change_decision(
    brief: ClientBrief,
    plan: BudgetPlan,
    rejected: list[CandidateEvaluation],
    unproven: list[CandidateEvaluation],
    pending: list[CandidateEvaluation],
) -> list[str]:
    """Identify concrete evidence gaps that could alter the recommendation."""
    prompts: list[str] = []
    if not plan.evidence_available:
        prompts.append(
            "Provide settled external performance evidence matching campaign "
            f"'{brief.campaign_id}' and success event '{brief.success_event}'."
        )
    if pending:
        prompts.append(
            f"Settled final outcomes for {len(pending)} pending candidate(s) "
            f"({', '.join(c.ad_id for c in pending)})."
        )
    if unproven:
        prompts.append(
            f"Complete missing performance, guardrail, or monetary fields for "
            f"{len(unproven)} unproven candidate(s)."
        )
    if plan.unallocated_budget_usd > 0 and plan.allocations:
        prompts.append(
            "Verified higher spend capacity or additional eligible ads/markets "
            f"to support the remaining ${plan.unallocated_budget_usd:.2f}."
        )
    if not plan.allocations and rejected and not pending and not unproven:
        prompts.append(
            "New compliant creative/delivery evidence satisfying "
            f"{brief.secondary_metric} {brief.secondary_operator} {brief.secondary_limit_pct}%."
        )
    if not prompts:
        prompts.append(
            "New post-cutoff delivery data or updated secondary metric audits."
        )
    return prompts


def generate_decision_report(
    brief: ClientBrief,
    decision: (
        BudgetPlan
        | RankingResult
        | CandidateEvaluationResult
        | Sequence[CandidateEvaluation]
    ),
) -> DecisionReport:
    """Compile the final structured DecisionReport from a BudgetPlan or evaluations."""
    if isinstance(decision, BudgetPlan):
        plan = decision
    else:
        plan = generate_budget_plan(brief, decision)

    all_candidates = plan.all_candidates
    eligible = [c for c in all_candidates if c.status == "eligible"]
    rejected = [c for c in all_candidates if c.status == "ineligible"]
    unproven = [c for c in all_candidates if c.status == "unproven"]
    pending = [c for c in all_candidates if c.status == "pending"]

    if not plan.evidence_available:
        decision_status: Literal[
            "recommended",
            "partial_allocation",
            "no_eligible_candidates",
            "evidence_insufficient",
        ] = "evidence_insufficient"
    elif not plan.allocations:
        if pending or unproven:
            decision_status = "evidence_insufficient"
        else:
            decision_status = "no_eligible_candidates"
    elif plan.unallocated_budget_usd > 0:
        decision_status = "partial_allocation"
    else:
        decision_status = "recommended"

    evidence_refs = [c.evidence_reference for c in all_candidates]
    if not evidence_refs:
        evidence_refs = [
            plan.evidence_unavailable_reason
            or "No external performance evidence available."
        ]

    next_evidence = _what_could_change_decision(
        brief, plan, rejected, unproven, pending
    )

    return DecisionReport(
        case_id=brief.case_id,
        campaign_id=brief.campaign_id,
        client_objective=brief.objective,
        budget_usd=plan.budget_usd,
        decision_status=decision_status,
        eligible_candidates=eligible,
        rejected_candidates=rejected,
        unproven_candidates=unproven,
        pending_candidates=pending,
        recommended_allocations=plan.allocations,
        total_allocated_usd=plan.total_allocated_usd,
        unallocated_budget_usd=plan.unallocated_budget_usd,
        evidence_references=evidence_refs,
        assumptions_and_missing_info=plan.assumptions_and_missing_info,
        what_evidence_could_change_decision=next_evidence,
    )


def run_decision_pipeline(
    brief: ClientBrief,
    performance_records: (
        Sequence[PerformanceRecord]
        | PerformanceQueryResult
        | PerfEvidenceUnavailable
        | None
    ) = None,
    *,
    block_sizes: dict[str, float] | None = None,
    max_spend_caps: dict[str, float] | None = None,
) -> DecisionReport:
    """Execute end-to-end deterministic evaluation, ranking, budgeting, and reporting."""
    evaluation = evaluate_candidates(brief, performance_records)
    ranking = rank_candidates(brief, evaluation)
    plan = generate_budget_plan(
        brief,
        ranking,
        block_sizes=block_sizes,
        max_spend_caps=max_spend_caps,
    )
    return generate_decision_report(brief, plan)
