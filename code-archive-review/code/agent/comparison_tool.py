"""Comparison, evidence provenance, and next-experiment recommendation tool.

Reuses performance_tool, creative_tool, and decision_engine while strictly
separating observed facts, calculated metrics, and recommendations.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field

from agent.brief_tool import ClientBrief
from agent.creative_tool import (
    CreativeComparisonResult,
    CreativeFieldDiff,
    CreativeHistoryResult,
    CreativeInspectionResult,
    CreativeRecord,
    EvidenceUnavailable as CreativeEvidenceUnavailable,
)
from agent.decision_engine import (
    CandidateEvaluation,
    DecisionReport,
    evaluate_candidates,
    rank_candidates,
)
from agent.performance_tool import (
    EvidenceUnavailable as PerfEvidenceUnavailable,
    PerformanceQueryResult,
    PerformanceRecord,
)

ComparisonStatus = Literal[
    "comparable",
    "inconclusive",
    "incompatible",
    "evidence_unavailable",
]


class ObservedPerformanceFact(BaseModel):
    """Raw observed fields and provenance from a single performance record."""

    campaign_id: str
    ad_id: str
    market: str
    metric: str
    status: str
    spend_usd: float | None = None
    outcomes: float | None = None
    secondary_metric: str | None = None
    secondary_rate_pct: float | None = None
    delivery_id: str | None = None
    as_of: str | None = None
    scope_id: str | None = None
    impressions: int | None = None
    clicks: int | None = None
    interactions: int | None = None
    video_starts: int | float | None = None
    source_identifier: str


class CalculatedPerformanceMetric(BaseModel):
    """Derived quantitative metrics computed solely from complete settled facts."""

    entity_id: str
    market: str | None = None
    metric: str
    cost_per_outcome: float | None = None
    outcomes_per_dollar: float | None = None
    net_value_usd: float | None = None
    net_value_per_dollar: float | None = None
    secondary_constraint_passed: bool | None = None


class MarketObservedSummary(BaseModel):
    """Observed facts and derived metrics for a single market."""

    market: str
    record_count: int
    settled_count: int
    incomplete_or_pending_count: int
    ad_ids: list[str] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=list)
    as_of_periods: list[str] = Field(default_factory=list)
    statuses: list[str] = Field(default_factory=list)
    total_spend_usd: float | None = None
    total_outcomes: float | None = None
    cost_per_outcome: float | None = None
    outcomes_per_dollar: float | None = None
    source_identifiers: list[str] = Field(default_factory=list)


class NextTestRecommendation(BaseModel):
    """Structured measurable experiment proposal when evidence is inconclusive."""

    reason_for_test: str
    experiment_design: str
    campaign_id: str
    objective: str
    primary_metric: str
    guardrail_metric: str
    measurement_requirements: list[str] = Field(default_factory=list)
    success_criteria: list[str] = Field(default_factory=list)
    budget_note: str


class AdComparisonResult(BaseModel):
    """Structured ad-level comparison separating facts, calculations, and advice."""

    comparison_type: Literal["ads"] = "ads"
    status: ComparisonStatus
    comparable: bool
    case_id: str
    campaign_id: str
    objective: str
    observed_facts: list[ObservedPerformanceFact] = Field(default_factory=list)
    calculated_metrics: list[CalculatedPerformanceMetric] = Field(default_factory=list)
    ranked_ad_ids: list[str] = Field(default_factory=list)
    source_identifiers: list[str] = Field(default_factory=list)
    incomplete_or_pending_notes: list[str] = Field(default_factory=list)
    incompatibility_reasons: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    next_test: NextTestRecommendation | None = None


class MarketComparisonResult(BaseModel):
    """Structured market-level comparison separating facts, calculations, and advice."""

    comparison_type: Literal["markets"] = "markets"
    status: ComparisonStatus
    comparable: bool
    market_summaries: list[MarketObservedSummary] = Field(default_factory=list)
    observed_facts: list[ObservedPerformanceFact] = Field(default_factory=list)
    calculated_metrics: list[CalculatedPerformanceMetric] = Field(default_factory=list)
    ranked_markets: list[str] = Field(default_factory=list)
    source_identifiers: list[str] = Field(default_factory=list)
    incomplete_or_pending_notes: list[str] = Field(default_factory=list)
    incompatibility_reasons: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)


class CreativePerformanceComparisonResult(BaseModel):
    """Links creative version changes with performance facts without claiming causation."""

    comparison_type: Literal["creative_performance"] = "creative_performance"
    status: ComparisonStatus
    comparable: bool
    causation_proven: bool = False
    causal_caveat: str = (
        "Observed creative differences and simple before-and-after performance "
        "snapshots do not establish causal lift without a concurrent randomized test."
    )
    creative_versions_compared: list[str] = Field(default_factory=list)
    observed_creative_changes: list[str] = Field(default_factory=list)
    field_diffs: dict[str, CreativeFieldDiff] = Field(default_factory=dict)
    observed_facts: list[ObservedPerformanceFact] = Field(default_factory=list)
    calculated_metrics: list[CalculatedPerformanceMetric] = Field(default_factory=list)
    source_identifiers: list[str] = Field(default_factory=list)
    incomplete_or_pending_notes: list[str] = Field(default_factory=list)
    incompatibility_reasons: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)


class EvidenceReport(BaseModel):
    """Consolidated evidence report across one or more comparisons."""

    case_id: str
    campaign_id: str
    client_objective: str
    budget_usd: float
    overall_status: ComparisonStatus
    source_identifiers: list[str] = Field(default_factory=list)
    observed_facts: list[ObservedPerformanceFact] = Field(default_factory=list)
    calculated_metrics: list[CalculatedPerformanceMetric] = Field(default_factory=list)
    incomplete_or_pending_evidence: list[str] = Field(default_factory=list)
    incompatibility_reasons: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    next_test_suggestion: NextTestRecommendation | None = None


def _source_id(record: PerformanceRecord) -> str:
    """Create a readable provenance identifier for a PerformanceRecord."""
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


def _to_observed_fact(record: PerformanceRecord) -> ObservedPerformanceFact:
    """Extract raw observed fields from a PerformanceRecord."""
    return ObservedPerformanceFact(
        campaign_id=record.campaign_id,
        ad_id=record.ad_id,
        market=record.market,
        metric=record.metric,
        status=record.status,
        spend_usd=record.spend_usd,
        outcomes=record.outcomes,
        secondary_metric=record.secondary_metric,
        secondary_rate_pct=record.secondary_rate_pct,
        delivery_id=record.delivery_id,
        as_of=record.as_of,
        scope_id=record.scope_id,
        impressions=record.impressions,
        clicks=record.clicks,
        interactions=record.interactions,
        video_starts=record.video_starts,
        source_identifier=_source_id(record),
    )


def _extract_performance_input(
    performance_records: (
        Sequence[PerformanceRecord]
        | PerformanceQueryResult
        | PerfEvidenceUnavailable
        | None
    ),
) -> tuple[list[PerformanceRecord], bool, str | None]:
    """Normalize performance inputs and detect unavailable datasets."""
    if performance_records is None:
        return [], False, "No external performance dataset was provided."
    if isinstance(performance_records, PerfEvidenceUnavailable):
        return [], False, performance_records.reason
    if isinstance(performance_records, PerformanceQueryResult):
        return list(performance_records.records), True, None
    return list(performance_records), True, None


def _deduplicate(items: Sequence[str]) -> list[str]:
    """Preserve order while removing duplicate strings."""
    return list(dict.fromkeys(items))


def suggest_next_test(
    brief: ClientBrief,
    unavailable_or_inconclusive_evidence: Any = None,
) -> NextTestRecommendation:
    """Propose a concrete, measurable experiment without inventing benchmarks."""
    reasons: list[str] = []

    if unavailable_or_inconclusive_evidence is None:
        reasons.append("No external evidence was available to support a comparison.")
    elif isinstance(
        unavailable_or_inconclusive_evidence,
        (PerfEvidenceUnavailable, CreativeEvidenceUnavailable),
    ):
        reasons.append(unavailable_or_inconclusive_evidence.reason)
    elif isinstance(unavailable_or_inconclusive_evidence, DecisionReport):
        reasons.extend(unavailable_or_inconclusive_evidence.assumptions_and_missing_info)
        if not reasons:
            reasons.append(
                f"Decision status is '{unavailable_or_inconclusive_evidence.decision_status}'."
            )
    elif isinstance(
        unavailable_or_inconclusive_evidence,
        (AdComparisonResult, MarketComparisonResult, CreativePerformanceComparisonResult),
    ):
        reasons.extend(unavailable_or_inconclusive_evidence.incompatibility_reasons)
        reasons.extend(unavailable_or_inconclusive_evidence.incomplete_or_pending_notes)
        if not reasons:
            reasons.append(
                f"Comparison status is '{unavailable_or_inconclusive_evidence.status}'."
            )
    elif isinstance(unavailable_or_inconclusive_evidence, str):
        if unavailable_or_inconclusive_evidence.strip():
            reasons.append(unavailable_or_inconclusive_evidence.strip())
    elif isinstance(unavailable_or_inconclusive_evidence, Sequence):
        for item in unavailable_or_inconclusive_evidence:
            if isinstance(item, str) and item.strip():
                reasons.append(item.strip())

    reason_text = (
        " ".join(_deduplicate(reasons))
        if reasons
        else "Available evidence is insufficient or incomparable for a rollout decision."
    )

    return NextTestRecommendation(
        reason_for_test=reason_text,
        experiment_design=(
            "Concurrent randomized two-arm A/B test isolating a single creative "
            "or placement variable within the same market and audience."
        ),
        campaign_id=brief.campaign_id,
        objective=brief.objective,
        primary_metric=brief.success_event,
        guardrail_metric=(
            f"{brief.secondary_metric} {brief.secondary_operator} "
            f"{brief.secondary_limit_pct}%"
        ),
        measurement_requirements=[
            f"Run both arms concurrently over an identical measurement window prior to deadline {brief.decision_deadline}.",
            f"Measure settled '{brief.success_event}' outcomes and spend_usd consistently across arms.",
            f"Audit '{brief.secondary_metric}' on both arms after settlement.",
            "Do not use before-and-after comparisons or external peer benchmarks as causal proof.",
        ],
        success_criteria=[
            f"All test arms reach settled status with complete spend_usd, outcomes, and {brief.secondary_metric}.",
            f"Winner improves '{brief.objective}' on '{brief.success_event}' while keeping '{brief.secondary_metric} {brief.secondary_operator} {brief.secondary_limit_pct}%'.",
        ],
        budget_note=(
            f"Reserve rollout funds within the ${float(brief.budget_usd):.2f} client "
            "budget until comparative test results settle."
        ),
    )


def compare_ads(
    brief: ClientBrief,
    performance_records: (
        Sequence[PerformanceRecord]
        | PerformanceQueryResult
        | PerfEvidenceUnavailable
        | None
    ),
) -> AdComparisonResult:
    """Compare ads against a ClientBrief using compatible events and periods only."""
    records, evidence_available, unavailable_reason = _extract_performance_input(
        performance_records
    )
    if not evidence_available:
        next_test = suggest_next_test(brief, unavailable_reason)
        return AdComparisonResult(
            status="evidence_unavailable",
            comparable=False,
            case_id=brief.case_id,
            campaign_id=brief.campaign_id,
            objective=brief.objective,
            incomplete_or_pending_notes=[
                unavailable_reason or "No performance dataset available."
            ],
            recommendations=[
                "Do not rank ads or allocate budget until settled performance evidence is available."
            ],
            next_test=next_test,
        )

    observed_facts = [_to_observed_fact(r) for r in records]
    source_ids = _deduplicate([f.source_identifier for f in observed_facts])

    if not records:
        reason = f"No performance records matched campaign '{brief.campaign_id}'."
        next_test = suggest_next_test(brief, reason)
        return AdComparisonResult(
            status="inconclusive",
            comparable=False,
            case_id=brief.case_id,
            campaign_id=brief.campaign_id,
            objective=brief.objective,
            incomplete_or_pending_notes=[reason],
            recommendations=[
                "Leave budget unallocated and run a measurable test to collect settled delivery data."
            ],
            next_test=next_test,
        )

    evaluation = evaluate_candidates(brief, records)
    ranked = rank_candidates(brief, evaluation)

    calculated_metrics = [
        CalculatedPerformanceMetric(
            entity_id=c.ad_id,
            market=c.market,
            metric=c.metric,
            cost_per_outcome=c.cost_per_outcome,
            outcomes_per_dollar=c.outcomes_per_dollar,
            net_value_usd=c.net_value_usd,
            net_value_per_dollar=c.net_value_per_dollar,
            secondary_constraint_passed=(
                c.secondary_constraint.passed if c.secondary_constraint else None
            ),
        )
        for c in evaluation.candidates
    ]

    incomplete_notes: list[str] = []
    incompat_reasons: list[str] = []

    for c in evaluation.pending:
        incomplete_notes.append(f"{c.ad_id} ({c.market}): {'; '.join(c.reasons)}")
    for c in evaluation.unproven:
        if any("Incomparable measurement periods" in r for r in c.reasons):
            incompat_reasons.extend(
                [r for r in c.reasons if "Incomparable measurement periods" in r]
            )
        else:
            incomplete_notes.append(f"{c.ad_id} ({c.market}): {'; '.join(c.reasons)}")
    for c in evaluation.ineligible:
        if any("mismatch" in r.lower() or "after brief as_of" in r.lower() for r in c.reasons):
            incompat_reasons.append(f"{c.ad_id} ({c.market}): {'; '.join(c.reasons)}")

    incompat_reasons = _deduplicate(incompat_reasons)
    incomplete_notes = _deduplicate(incomplete_notes)

    eligible = ranked.ranked_candidates
    eligible_markets = sorted({c.market for c in eligible})

    if not evaluation.comparable_measurement_periods:
        status: ComparisonStatus = "incompatible"
        comparable = False
        ranked_ad_ids: list[str] = []
        recommendations = [
            "Cannot compare ads across differing measurement periods; align reporting windows before ranking."
        ]
    elif len(eligible) >= 2 and len(eligible_markets) <= 1:
        status = "comparable"
        comparable = True
        ranked_ad_ids = [c.ad_id for c in eligible]
        recommendations = [
            f"Prioritize '{ranked_ad_ids[0]}' under '{brief.objective}' based on settled, compatible evidence."
        ]
        if incomplete_notes:
            recommendations.append(
                "Exclude pending or incomplete candidates from ranking until their results settle."
            )
    elif len(eligible) >= 2 and len(eligible_markets) > 1:
        status = "incompatible"
        comparable = False
        ranked_ad_ids = []
        incompat_reasons.append(
            f"Eligible ads span multiple markets ({', '.join(eligible_markets)}); direct cross-ad comparison is confounded by market differences."
        )
        recommendations = [
            "Compare ads within the same market or run a concurrent in-market A/B test."
        ]
    elif incompat_reasons and not eligible:
        status = "incompatible"
        comparable = False
        ranked_ad_ids = []
        recommendations = [
            "No compatible ads match the brief's success event and measurement cutoff."
        ]
    else:
        status = "inconclusive"
        comparable = False
        ranked_ad_ids = []
        recommendations = [
            "Fewer than two comparable eligible ads are available; avoid extrapolating a comparative winner."
        ]

    next_test = (
        None
        if comparable
        else suggest_next_test(brief, incompat_reasons + incomplete_notes)
    )

    return AdComparisonResult(
        status=status,
        comparable=comparable,
        case_id=brief.case_id,
        campaign_id=brief.campaign_id,
        objective=brief.objective,
        observed_facts=observed_facts,
        calculated_metrics=calculated_metrics,
        ranked_ad_ids=ranked_ad_ids,
        source_identifiers=source_ids,
        incomplete_or_pending_notes=incomplete_notes,
        incompatibility_reasons=incompat_reasons,
        recommendations=recommendations,
        next_test=next_test,
    )


def compare_markets(
    performance_records: (
        Sequence[PerformanceRecord]
        | PerformanceQueryResult
        | PerfEvidenceUnavailable
        | None
    ),
) -> MarketComparisonResult:
    """Compare performance across markets only when metrics, status, and periods align."""
    records, evidence_available, unavailable_reason = _extract_performance_input(
        performance_records
    )
    if not evidence_available:
        return MarketComparisonResult(
            status="evidence_unavailable",
            comparable=False,
            incomplete_or_pending_notes=[
                unavailable_reason or "No performance dataset available."
            ],
            recommendations=[
                "Cannot compare markets because no external performance dataset is available."
            ],
        )

    observed_facts = [_to_observed_fact(r) for r in records]
    source_ids = _deduplicate([f.source_identifier for f in observed_facts])

    if not records:
        return MarketComparisonResult(
            status="inconclusive",
            comparable=False,
            incomplete_or_pending_notes=["No performance records provided for market comparison."],
            recommendations=["Provide settled delivery records for at least two markets."],
        )

    grouped: dict[str, list[PerformanceRecord]] = {}
    for rec in records:
        grouped.setdefault(rec.market, []).append(rec)

    summaries: list[MarketObservedSummary] = []
    calculated_metrics: list[CalculatedPerformanceMetric] = []
    incomplete_notes: list[str] = []
    incompat_reasons: list[str] = []

    all_metrics = sorted({r.metric for r in records})
    all_periods = sorted({r.as_of for r in records if r.as_of is not None})

    if len(all_metrics) > 1:
        incompat_reasons.append(
            f"Markets contain incompatible metrics: {', '.join(all_metrics)}."
        )
    if len(all_periods) > 1:
        incompat_reasons.append(
            f"Markets span differing measurement periods: {', '.join(all_periods)}."
        )

    for market, m_records in sorted(grouped.items()):
        settled_recs = [r for r in m_records if r.is_complete]
        incomplete_recs = [r for r in m_records if not r.is_complete]
        if incomplete_recs:
            incomplete_notes.append(
                f"Market '{market}' has {len(incomplete_recs)} pending or incomplete record(s)."
            )

        spends = [r.spend_usd for r in m_records if r.spend_usd is not None]
        outcomes = [r.outcomes for r in m_records if r.outcomes is not None]
        total_spend = float(sum(spends)) if spends else None
        total_outcomes = float(sum(outcomes)) if outcomes else None

        m_metrics = sorted({r.metric for r in m_records})
        m_periods = sorted({r.as_of for r in m_records if r.as_of is not None})
        m_source_ids = _deduplicate([_source_id(r) for r in m_records])

        cpo: float | None = None
        opd: float | None = None
        if (
            not incomplete_recs
            and len(m_metrics) == 1
            and len(m_periods) <= 1
            and total_spend is not None
            and total_spend > 0
            and total_outcomes is not None
        ):
            opd = total_outcomes / total_spend
            if total_outcomes > 0:
                cpo = total_spend / total_outcomes

        summaries.append(
            MarketObservedSummary(
                market=market,
                record_count=len(m_records),
                settled_count=len(settled_recs),
                incomplete_or_pending_count=len(incomplete_recs),
                ad_ids=sorted({r.ad_id for r in m_records}),
                metrics=m_metrics,
                as_of_periods=m_periods,
                statuses=sorted({r.status for r in m_records}),
                total_spend_usd=total_spend,
                total_outcomes=total_outcomes,
                cost_per_outcome=cpo,
                outcomes_per_dollar=opd,
                source_identifiers=m_source_ids,
            )
        )
        calculated_metrics.append(
            CalculatedPerformanceMetric(
                entity_id=market,
                market=market,
                metric=", ".join(m_metrics),
                cost_per_outcome=cpo,
                outcomes_per_dollar=opd,
            )
        )

    has_incomplete = any(s.incomplete_or_pending_count > 0 for s in summaries)
    has_missing_cpo = any(s.outcomes_per_dollar is None for s in summaries)

    if incompat_reasons:
        status: ComparisonStatus = "incompatible"
        comparable = False
        ranked_markets: list[str] = []
        recommendations = [
            "Do not rank markets across incompatible metrics or measurement periods."
        ]
    elif has_incomplete or has_missing_cpo or len(summaries) < 2:
        status = "inconclusive"
        comparable = False
        ranked_markets = []
        recommendations = [
            "Wait for pending/incomplete market data to settle and ensure at least two comparable markets."
        ]
    else:
        status = "comparable"
        comparable = True
        ranked = sorted(
            summaries,
            key=lambda s: (-(s.outcomes_per_dollar or 0.0), s.market),
        )
        ranked_markets = [s.market for s in ranked]
        recommendations = [
            f"Observed highest delivery efficiency in '{ranked_markets[0]}'; cross-market differences reflect observational delivery only."
        ]

    return MarketComparisonResult(
        status=status,
        comparable=comparable,
        market_summaries=summaries,
        observed_facts=observed_facts,
        calculated_metrics=calculated_metrics,
        ranked_markets=ranked_markets,
        source_identifiers=source_ids,
        incomplete_or_pending_notes=_deduplicate(incomplete_notes),
        incompatibility_reasons=_deduplicate(incompat_reasons),
        recommendations=recommendations,
    )


def _extract_creative_versions(
    creative_versions: (
        CreativeComparisonResult
        | CreativeHistoryResult
        | CreativeInspectionResult
        | Sequence[CreativeRecord]
        | CreativeEvidenceUnavailable
        | None
    ),
) -> tuple[
    list[CreativeRecord],
    list[str],
    dict[str, CreativeFieldDiff],
    bool,
    str | None,
]:
    """Normalize creative inputs and detect unavailable creative datasets."""
    if creative_versions is None:
        return [], [], {}, False, "No creative metadata dataset was provided."
    if isinstance(creative_versions, CreativeEvidenceUnavailable):
        return [], [], {}, False, creative_versions.reason
    if isinstance(creative_versions, CreativeComparisonResult):
        recs = [
            r
            for r in (creative_versions.record_a, creative_versions.record_b)
            if r is not None
        ]
        return (
            recs,
            list(creative_versions.observed_changes),
            dict(creative_versions.field_diffs),
            True,
            None,
        )
    if isinstance(creative_versions, CreativeHistoryResult):
        return list(creative_versions.versions), [], {}, True, None
    if isinstance(creative_versions, CreativeInspectionResult):
        return list(creative_versions.records), [], {}, True, None
    return list(creative_versions), [], {}, True, None


def compare_creative_performance(
    creative_versions: (
        CreativeComparisonResult
        | CreativeHistoryResult
        | CreativeInspectionResult
        | Sequence[CreativeRecord]
        | CreativeEvidenceUnavailable
        | None
    ),
    performance_records: (
        Sequence[PerformanceRecord]
        | PerformanceQueryResult
        | PerfEvidenceUnavailable
        | None
    ),
) -> CreativePerformanceComparisonResult:
    """Pair creative version metadata with performance records without asserting causation."""
    c_records, observed_changes, field_diffs, c_avail, c_reason = (
        _extract_creative_versions(creative_versions)
    )
    p_records, p_avail, p_reason = _extract_performance_input(performance_records)

    if not c_avail or not p_avail:
        reasons = [r for r in (c_reason, p_reason) if r]
        return CreativePerformanceComparisonResult(
            status="evidence_unavailable",
            comparable=False,
            causation_proven=False,
            creative_versions_compared=[r.creative_version_id for r in c_records],
            observed_creative_changes=observed_changes,
            field_diffs=field_diffs,
            incomplete_or_pending_notes=reasons,
            recommendations=[
                "Do not attribute performance changes to creative edits when creative or performance evidence is unavailable."
            ],
        )

    ad_ids = {c.ad_id for c in c_records}
    matched_perf = [r for r in p_records if not ad_ids or r.ad_id in ad_ids]
    observed_facts = [_to_observed_fact(r) for r in matched_perf]

    creative_sources = [
        f"creative_ad={c.ad_id}, version={c.creative_version_id}"
        for c in c_records
    ]
    perf_sources = [f.source_identifier for f in observed_facts]
    source_ids = _deduplicate(creative_sources + perf_sources)

    incomplete_notes: list[str] = []
    incompat_reasons: list[str] = []

    for c in c_records:
        if not c.is_metadata_complete:
            incomplete_notes.append(
                f"Creative {c.ad_id} ({c.creative_version_id}) missing metadata: {', '.join(c.missing_fields)}."
            )

    if not c_records:
        incomplete_notes.append("No creative version records available.")
    if not matched_perf:
        incomplete_notes.append(
            "No matching performance records found for the supplied creative versions."
        )

    metrics = sorted({r.metric for r in matched_perf})
    periods = sorted({r.as_of for r in matched_perf if r.as_of is not None})
    if len(metrics) > 1:
        incompat_reasons.append(
            f"Matched performance records use incompatible metrics: {', '.join(metrics)}."
        )

    calculated_metrics: list[CalculatedPerformanceMetric] = []
    for rec in matched_perf:
        if not rec.is_complete:
            incomplete_notes.append(
                f"Performance record for {rec.ad_id} ({rec.market}) has status '{rec.status}' or missing spend/outcomes."
            )
            calculated_metrics.append(
                CalculatedPerformanceMetric(
                    entity_id=rec.ad_id,
                    market=rec.market,
                    metric=rec.metric,
                )
            )
            continue

        opd = (
            rec.outcomes / rec.spend_usd
            if rec.spend_usd and rec.spend_usd > 0 and rec.outcomes is not None
            else None
        )
        cpo = (
            rec.spend_usd / rec.outcomes
            if rec.spend_usd and rec.outcomes and rec.outcomes > 0
            else None
        )
        calculated_metrics.append(
            CalculatedPerformanceMetric(
                entity_id=rec.ad_id,
                market=rec.market,
                metric=rec.metric,
                cost_per_outcome=cpo,
                outcomes_per_dollar=opd,
            )
        )

    has_incomplete = bool(incomplete_notes)
    if incompat_reasons:
        status: ComparisonStatus = "incompatible"
        comparable = False
    elif has_incomplete or len(c_records) < 2 or not matched_perf:
        status = "inconclusive"
        comparable = False
    else:
        status = "comparable"
        comparable = True

    recommendations = [
        "Treat observed creative differences alongside performance metrics as observational only.",
    ]
    if len(periods) > 1:
        recommendations.append(
            f"Performance spans sequential periods ({', '.join(periods)}); never claim causation from before-and-after differences—validate with a concurrent randomized A/B test."
        )
    elif not comparable:
        recommendations.append(
            "Collect complete, settled concurrent delivery records before evaluating creative edit impact."
        )
    else:
        recommendations.append(
            "Run a controlled concurrent A/B test to verify whether the observed creative edit caused any performance difference."
        )

    return CreativePerformanceComparisonResult(
        status=status,
        comparable=comparable,
        causation_proven=False,
        creative_versions_compared=[c.creative_version_id for c in c_records],
        observed_creative_changes=observed_changes,
        field_diffs=field_diffs,
        observed_facts=observed_facts,
        calculated_metrics=calculated_metrics,
        source_identifiers=source_ids,
        incomplete_or_pending_notes=_deduplicate(incomplete_notes),
        incompatibility_reasons=_deduplicate(incompat_reasons),
        recommendations=recommendations,
    )


def build_evidence_report(
    brief: ClientBrief,
    comparisons: (
        Sequence[
            AdComparisonResult
            | MarketComparisonResult
            | CreativePerformanceComparisonResult
        ]
        | AdComparisonResult
        | MarketComparisonResult
        | CreativePerformanceComparisonResult
        | None
    ),
) -> EvidenceReport:
    """Aggregate one or more comparisons into a consolidated EvidenceReport."""
    if comparisons is None:
        comp_list: list[
            AdComparisonResult
            | MarketComparisonResult
            | CreativePerformanceComparisonResult
        ] = []
    elif isinstance(
        comparisons,
        (
            AdComparisonResult,
            MarketComparisonResult,
            CreativePerformanceComparisonResult,
        ),
    ):
        comp_list = [comparisons]
    else:
        comp_list = list(comparisons)

    if not comp_list:
        next_test = suggest_next_test(brief, None)
        return EvidenceReport(
            case_id=brief.case_id,
            campaign_id=brief.campaign_id,
            client_objective=brief.objective,
            budget_usd=float(brief.budget_usd),
            overall_status="evidence_unavailable",
            incomplete_or_pending_evidence=["No comparisons or evidence datasets provided."],
            recommendations=["Gather settled performance evidence before recommending spend."],
            next_test_suggestion=next_test,
        )

    observed_facts: list[ObservedPerformanceFact] = []
    calculated_metrics: list[CalculatedPerformanceMetric] = []
    source_ids: list[str] = []
    incomplete_notes: list[str] = []
    incompat_reasons: list[str] = []
    recommendations: list[str] = []
    statuses: list[ComparisonStatus] = []

    for comp in comp_list:
        statuses.append(comp.status)
        observed_facts.extend(comp.observed_facts)
        calculated_metrics.extend(comp.calculated_metrics)
        source_ids.extend(comp.source_identifiers)
        incomplete_notes.extend(comp.incomplete_or_pending_notes)
        incompat_reasons.extend(comp.incompatibility_reasons)
        recommendations.extend(comp.recommendations)

    if all(s == "evidence_unavailable" for s in statuses):
        overall_status: ComparisonStatus = "evidence_unavailable"
    elif "incompatible" in statuses:
        overall_status = "incompatible"
    elif "inconclusive" in statuses or "evidence_unavailable" in statuses:
        overall_status = "inconclusive"
    else:
        overall_status = "comparable"

    next_test = (
        None
        if overall_status == "comparable"
        else suggest_next_test(brief, incompat_reasons + incomplete_notes)
    )

    return EvidenceReport(
        case_id=brief.case_id,
        campaign_id=brief.campaign_id,
        client_objective=brief.objective,
        budget_usd=float(brief.budget_usd),
        overall_status=overall_status,
        source_identifiers=_deduplicate(source_ids),
        observed_facts=observed_facts,
        calculated_metrics=calculated_metrics,
        incomplete_or_pending_evidence=_deduplicate(incomplete_notes),
        incompatibility_reasons=_deduplicate(incompat_reasons),
        recommendations=_deduplicate(recommendations),
        next_test_suggestion=next_test,
    )
