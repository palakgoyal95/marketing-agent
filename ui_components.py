"""Reusable SaaS presentation helpers and interactive ECharts builders for app.py.

Pure presentation utilities only — zero marketing decision or allocation logic.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from agent.agent import AgentAnalysisResult
from agent.brief_tool import ClientBrief
from agent.comparison_tool import EvidenceReport
from agent.data_loader import ValidationResult
from agent.decision_engine import CandidateEvaluation
from agent.evidence_store import EvidenceDatabaseStatus
from evaluator.sample_benchmark import SampleBenchmarkSummary

SECTION_OPTIONS: list[str] = [
    ":material/space_dashboard: All sections",
    ":material/analytics: Overview",
    ":material/account_balance_wallet: Decision workspace",
    ":material/verified_user: Evidence intelligence",
    ":material/leaderboard: Benchmark analytics",
]


def status_badge(status: str, *, label: str | None = None) -> None:
    """Render a color-disciplined status badge with Material Symbol icon."""
    color_map: dict[str, tuple[str, str]] = {
        "recommended": ("green", ":material/check_circle:"),
        "partial_allocation": ("blue", ":material/pie_chart:"),
        "evidence_insufficient": ("orange", ":material/warning:"),
        "no_eligible_candidates": ("red", ":material/block:"),
        "case_not_found": ("red", ":material/search_off:"),
        "halted_tool_limit": ("red", ":material/stop_circle:"),
        "available": ("green", ":material/check_circle:"),
        "unavailable": ("orange", ":material/info:"),
        "invalid": ("red", ":material/error:"),
        "comparable": ("green", ":material/check_circle:"),
        "inconclusive": ("orange", ":material/help:"),
        "incompatible": ("red", ":material/compare_arrows:"),
        "evidence_unavailable": ("red", ":material/warning:"),
    }
    color, icon = color_map.get(status, ("gray", ":material/info:"))
    text = label or status.replace("_", " ").capitalize()
    st.badge(text, icon=icon, color=color)


def execution_mode_badge(result: AgentAnalysisResult) -> None:
    """Clearly differentiate LLM mode, deterministic fallback, and direct deterministic mode."""
    if result.fallback_used:
        st.badge("Deterministic fallback", icon=":material/sync_problem:", color="orange")
    elif result.mode == "llm":
        st.badge("LLM mode (Gemini)", icon=":material/auto_awesome:", color="blue")
    else:
        st.badge("Deterministic mode", icon=":material/rule:", color="gray")


def execution_mode_description(result: AgentAnalysisResult) -> str:
    """Human-readable subtitle describing how an analysis was orchestrated."""
    if result.fallback_used:
        return "Execution: Deterministic fallback (LLM unavailable or failed; deterministic engine computed results)"
    if result.mode == "llm":
        return "Execution: LLM mode (Gemini orchestrated tools; deterministic engine enforced budget & constraints)"
    return "Execution: Deterministic mode (direct rule-based pipeline without external LLM calls)"


def evidence_insufficient_explanation(result: AgentAnalysisResult) -> str:
    """Explain why zero budget was allocated without inventing numbers."""
    details: list[str] = [result.recommendation]
    counts: list[str] = []
    if result.pending_options:
        counts.append(f"{len(result.pending_options)} pending")
    if result.unproven_options:
        counts.append(f"{len(result.unproven_options)} unproven/incomplete")
    if result.rejected_options:
        counts.append(f"{len(result.rejected_options)} rejected")
    if counts:
        details.append(
            f"Candidate breakdown: {', '.join(counts)}, {len(result.eligible_options)} eligible."
        )
    if result.evidence_summary is not None:
        ev = result.evidence_summary
        if ev.overall_status == "inconclusive":
            details.append(
                "Ad comparison is inconclusive because fewer than two comparable, settled, eligible options exist; "
                "pending or missing metrics are never treated as zero."
            )
        elif ev.overall_status == "incompatible":
            details.append(
                "Ad comparison is incompatible across candidate metrics, markets, or measurement periods, "
                "so cross-ad ranking is unsafe."
            )
        elif ev.overall_status == "evidence_unavailable":
            details.append(
                "No external performance dataset was available to substantiate spend."
            )
    return " ".join(details)


def comparison_explanation(overall_status: str) -> str:
    """Plain-English explanation of EvidenceReport comparison state."""
    explanations = {
        "comparable": (
            "Settled, compatible records support direct ad comparison within the same market, "
            "event, and measurement period."
        ),
        "inconclusive": (
            "Comparison is inconclusive: fewer than two comparable, settled, eligible ads are available "
            "(for example due to pending delivery rows or missing guardrail/outcome fields). "
            "Pending and incomplete records are preserved and never treated as zero."
        ),
        "incompatible": (
            "Comparison is incompatible: candidate records differ in success event, measurement period, "
            "or market, so cross-ad ranking is unsafe without a controlled concurrent test."
        ),
        "evidence_unavailable": (
            "Performance evidence is unavailable: no external performance CSV or SQLite delivery data "
            "was available to compare candidates."
        ),
    }
    return explanations.get(overall_status, f"Comparison status: {overall_status}.")


def derive_evidence_confidence(
    *,
    analysis_result: AgentAnalysisResult | None,
    evidence_db_status: EvidenceDatabaseStatus,
    sqlite_status: dict[str, Any],
) -> tuple[str, str]:
    """Compute honest evidence confidence label & context strictly from observed sources."""
    if analysis_result is not None:
        if analysis_result.status in ("recommended", "partial_allocation") and analysis_result.eligible_options:
            return (
                "High (Settled)",
                f"{len(analysis_result.eligible_options)} eligible settled option(s)",
            )
        if analysis_result.status == "no_eligible_candidates":
            return (
                "Audited ($0 spend)",
                f"{len(analysis_result.rejected_options)} guardrail/scope rejection(s)",
            )
        if analysis_result.evidence_summary and analysis_result.evidence_summary.observed_facts:
            return (
                "Delivery-only",
                f"{len(analysis_result.evidence_summary.observed_facts)} telemetry row(s), 0 outcomes",
            )
        return ("Unavailable", "No settled performance evidence")

    if evidence_db_status.available:
        return ("Verified DB", evidence_db_status.detail)
    if sqlite_status.get("ads_available") and sqlite_status.get("delivery_available"):
        return ("Delivery-only", "Telemetry loaded; outcome/guardrail DB absent")
    return ("Briefs only", "Run case analysis to inspect evidence")


def render_top_header(
    *,
    validation: ValidationResult,
    key_present: bool,
    resolved_model: str | None,
    model_error: str | None,
    sqlite_info: dict[str, Any],
    evidence_db_status: EvidenceDatabaseStatus,
) -> None:
    """Render sleek SaaS top navigation & system health status bar."""
    with st.container(border=True):
        left, right = st.columns([2, 1.6], vertical_alignment="center")
        with left:
            st.title("Marketing decision intelligence", anchor=False)
            st.caption(
                "Evidence-grounded budget allocation · deterministic constraint engine · optional Gemini orchestration"
            )
        with right:
            with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center"):
                if validation.is_valid:
                    st.badge("Datasets valid", icon=":material/check_circle:", color="green")
                else:
                    st.badge("Schema issues", icon=":material/error:", color="red")

                if not key_present:
                    st.badge("Gemini: off (deterministic)", icon=":material/rule:", color="gray")
                elif model_error is not None:
                    st.badge("Gemini: invalid model", icon=":material/warning:", color="orange")
                else:
                    st.badge(
                        f"Gemini: {resolved_model}",
                        icon=":material/bolt:",
                        color="blue",
                    )

                if evidence_db_status.available:
                    st.badge("evidence.sqlite ready", icon=":material/verified:", color="green")
                elif sqlite_info.get("delivery_available"):
                    st.badge("SQLite: delivery-only", icon=":material/database:", color="orange")
                else:
                    st.badge("No external DB", icon=":material/database_off:", color="gray")


def render_executive_kpis(
    *,
    validation: ValidationResult,
    filtered_briefs: list[ClientBrief],
    active_brief: ClientBrief | None,
    analysis_result: AgentAnalysisResult | None,
    analyzed_history: dict[str, str],
    evidence_confidence: tuple[str, str],
) -> None:
    """Render the 5 executive KPI cards plus core dataset schema metrics."""
    portfolio_budget = sum(float(b.budget_usd) for b in filtered_briefs)
    if analysis_result is not None:
        active_budget = float(
            analysis_result.client_brief.budget_usd
            if analysis_result.client_brief
            else (analysis_result.total_allocated_usd + analysis_result.unallocated_budget_usd)
        )
        allocated = float(analysis_result.total_allocated_usd)
        unallocated = float(analysis_result.unallocated_budget_usd)
        alloc_delta = (
            f"{(allocated / active_budget * 100.0):.1f}% of {analysis_result.case_id}"
            if active_budget > 0
            else "0.0% ($0 budget)"
        )
        unalloc_delta = f"Protected · {analysis_result.status.replace('_', ' ')}"
    elif active_brief is not None:
        active_budget = float(active_brief.budget_usd)
        allocated = 0.0
        unallocated = active_budget
        alloc_delta = f"Awaiting analysis ({active_brief.case_id})"
        unalloc_delta = "100% held until analyzed"
    else:
        active_budget = portfolio_budget
        allocated = 0.0
        unallocated = portfolio_budget
        alloc_delta = "No active case selected"
        unalloc_delta = "Portfolio pending"

    conf_label, conf_detail = evidence_confidence
    analyzed_camp_count = len(validation.campaign_counts)

    with st.grid(5, min_column_width=170, gap="small"):
        st.metric(
            "Total Budget",
            f"${active_budget:,.2f}",
            f"Filtered pool: ${portfolio_budget:,.0f}",
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Allocated Budget",
            f"${allocated:,.2f}",
            alloc_delta,
            delta_color="normal" if allocated > 0 else "off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Unallocated Budget",
            f"${unallocated:,.2f}",
            unalloc_delta,
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Campaigns Analyzed",
            f"{analyzed_camp_count:,}",
            f"{len(analyzed_history)} session case(s) · {validation.row_count:,} reqs",
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Evidence Confidence",
            conf_label,
            conf_detail,
            delta_color="off",
            border=True,
            height="stretch",
        )

    with st.grid(4, min_column_width=170, gap="small"):
        st.metric(
            "Total decision requests",
            f"{validation.row_count:,}",
            border=True,
            height="stretch",
        )
        st.metric(
            "Total campaigns",
            f"{len(validation.campaign_counts):,}",
            border=True,
            height="stretch",
        )
        st.metric(
            "Client objectives",
            f"{len(validation.objective_counts):,}",
            border=True,
            height="stretch",
        )
        st.metric(
            "Schema validation",
            "Passed" if validation.is_valid else "Failed",
            border=True,
            height="stretch",
        )


def render_budget_allocation_visual(
    *,
    active_brief: ClientBrief | None,
    analysis_result: AgentAnalysisResult | None,
) -> None:
    """Render allocated vs unallocated donut & per-ad allocation charts via ECharts."""
    if analysis_result is not None:
        title_case = analysis_result.case_id
        allocated = float(analysis_result.total_allocated_usd)
        unallocated = float(analysis_result.unallocated_budget_usd)
        ad_allocs = analysis_result.budget_allocation
    elif active_brief is not None:
        title_case = active_brief.case_id
        allocated = 0.0
        unallocated = float(active_brief.budget_usd)
        ad_allocs = []
    else:
        st.info("Select a valid client request to inspect budget allocation readiness.")
        return

    split_df = pd.DataFrame(
        [
            {"bucket": "Allocated", "amount_usd": round(allocated, 2)},
            {"bucket": "Unallocated", "amount_usd": round(unallocated, 2)},
        ]
    )

    col_donut, col_ads = st.columns([1, 1.35], gap="small")
    with col_donut:
        with st.container(border=True, height="stretch"):
            st.markdown(f"**Allocated vs. unallocated ({title_case})**")
            st.caption(
                f"Allocated ${allocated:,.2f} · Unallocated ${unallocated:,.2f} "
                f"(Total ${allocated + unallocated:,.2f})"
            )
            st.echarts_chart(
                {
                    "tooltip": {
                        "trigger": "item",
                        "valueFormatter": "dollar",
                    },
                    "legend": {"bottom": 0, "left": "center"},
                    "dataset": {"source": split_df},
                    "color": ["#10B981", "#CBD5E1"],
                    "series": [
                        {
                            "name": "Budget split",
                            "type": "pie",
                            "radius": ["52%", "76%"],
                            "center": ["50%", "44%"],
                            "itemStyle": {
                                "borderRadius": 6,
                                "borderColor": "#FFFFFF",
                                "borderWidth": 2,
                            },
                            "label": {"show": True, "formatter": "{b}: {d}%"},
                            "encode": {"itemName": "bucket", "value": "amount_usd"},
                        }
                    ],
                },
                alt=f"Budget split donut for {title_case}: ${allocated:,.2f} allocated vs ${unallocated:,.2f} unallocated",
                height=265,
            )

    with col_ads:
        with st.container(border=True, height="stretch"):
            st.markdown("**Per-ad recommended allocation**")
            if ad_allocs:
                alloc_df = pd.DataFrame(
                    [
                        {
                            "ad_label": f"{a.ad_id} ({a.market})",
                            "allocated_usd": a.allocated_usd,
                            "supported_capacity_usd": a.supported_capacity_usd,
                        }
                        for a in ad_allocs
                    ]
                )
                st.caption("Bounded strictly by verified evidence and secondary guardrails.")
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
                        "grid": {"left": 115, "right": 24, "top": 18, "bottom": 28},
                        "dataset": {"source": alloc_df},
                        "xAxis": {"type": "value", "name": "USD"},
                        "yAxis": {"type": "category"},
                        "series": [
                            {
                                "type": "bar",
                                "name": "Allocated USD",
                                "encode": {"x": "allocated_usd", "y": "ad_label"},
                                "color": "#4F46E5",
                                "barMaxWidth": 26,
                            }
                        ],
                    },
                    alt=f"Recommended allocation per ad variant for {title_case}",
                    height=265,
                )
            else:
                st.caption(
                    "No spend recommended until settled outcomes and secondary guardrails satisfy eligibility rules."
                )
                st.info(
                    f"100% of ${allocated + unallocated:,.2f} remains safely unallocated for {title_case}.",
                    icon=":material/shield:",
                )


def briefs_to_dataframe(
    briefs: list[ClientBrief],
    analyzed_history: dict[str, str],
) -> pd.DataFrame:
    """Convert filtered ClientBrief records to a clean display DataFrame."""
    if not briefs:
        return pd.DataFrame()
    return pd.DataFrame(
        [
            {
                "case_id": b.case_id,
                "campaign_id": b.campaign_id,
                "objective": b.objective,
                "budget_usd": float(b.budget_usd),
                "guardrail": f"{b.secondary_metric} {b.secondary_operator} {b.secondary_limit_pct}%",
                "as_of": b.as_of,
                "deadline": b.decision_deadline,
                "outcome_value_usd": b.outcome_value_usd,
                "session_status": analyzed_history.get(b.case_id, "Not analyzed"),
            }
            for b in briefs
        ]
    )


def candidates_to_dataframe(candidates: list[CandidateEvaluation]) -> pd.DataFrame:
    """Format candidate evaluations for tabular inspection."""
    if not candidates:
        return pd.DataFrame()
    return pd.DataFrame(
        [
            {
                "ad_id": c.ad_id,
                "market": c.market,
                "status": c.status,
                "source_status": c.source_status,
                "spend_usd": c.spend_usd,
                "outcomes": c.outcomes,
                "cost_per_outcome": c.cost_per_outcome,
                "net_value_usd": c.net_value_usd,
                "secondary_rate_pct": c.secondary_rate_pct,
                "as_of": c.as_of,
                "reasons": "; ".join(c.reasons),
            }
            for c in candidates
        ]
    )


def render_benchmark_charts(benchmark_summary: SampleBenchmarkSummary) -> None:
    """Render interactive ECharts visualizations for the 37-case benchmark results."""
    col_metrics, col_causes = st.columns([1.35, 1], gap="small")

    with col_metrics:
        with st.container(border=True, height="stretch"):
            st.markdown("**Per-metric benchmark accuracy (%)**")
            metric_df = pd.DataFrame(
                [
                    {"metric": name.replace("_", " "), "accuracy_pct": pct}
                    for name, pct in reversed(
                        list(benchmark_summary.per_metric_accuracy_pct.items())
                    )
                ]
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": metric_df},
                    "grid": {"left": 190, "right": 24, "top": 12, "bottom": 28},
                    "xAxis": {"type": "value", "max": 100, "name": "%"},
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "encode": {"x": "accuracy_pct", "y": "metric"},
                            "color": "#4F46E5",
                            "barMaxWidth": 18,
                        }
                    ],
                },
                alt="Accuracy percentage across all 12 sample benchmark metrics",
                height=340,
            )

    with col_causes:
        with st.container(border=True, height="stretch"):
            st.markdown("**Mismatch root-cause counts (of 37 cases)**")
            if benchmark_summary.mismatch_category_counts:
                cause_df = pd.DataFrame(
                    [
                        {"cause": cat.replace("_", " "), "cases": cnt}
                        for cat, cnt in benchmark_summary.mismatch_category_counts.items()
                    ]
                )
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "dataset": {"source": cause_df},
                        "grid": {"left": 185, "right": 24, "top": 12, "bottom": 28},
                        "xAxis": {"type": "value", "name": "Cases"},
                        "yAxis": {"type": "category"},
                        "series": [
                            {
                                "type": "bar",
                                "encode": {"x": "cases", "y": "cause"},
                                "color": "#7C3AED",
                                "barMaxWidth": 22,
                            }
                        ],
                    },
                    alt="Count of sample benchmark cases affected by each mismatch cause",
                    height=340,
                )
            else:
                st.success("Zero benchmark mismatches recorded.")
