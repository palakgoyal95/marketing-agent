"""Streamlit SaaS marketing decision intelligence dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from agent.agent import AgentAnalysisResult, MarketingAgent
from agent.brief_tool import (
    ClientBrief,
    get_client_brief,
    get_request_dataset_status,
    search_cases,
)
from agent.creative_tool import (
    EvidenceUnavailable as CreativeEvidenceUnavailable,
    load_creative_data,
)
from agent.data_loader import ValidationResult, load_marketing_requests
from agent.evidence_store import get_evidence_database_status
from agent.llm_provider import resolve_gemini_api_key, resolve_gemini_model_info
from agent.performance_tool import (
    EvidenceUnavailable as PerfEvidenceUnavailable,
    load_performance_data,
)
from agent.sqlite_store import get_sqlite_database_status
from evaluator.evaluation_runner import EvaluationSummary, run_evaluation
from evaluator.sample_benchmark import (
    SampleBenchmarkSummary,
    get_sample_benchmark_status,
    run_sample_benchmark,
)
from ui_components import (
    SECTION_OPTIONS,
    briefs_to_dataframe,
    candidates_to_dataframe,
    comparison_explanation,
    derive_evidence_confidence,
    evidence_insufficient_explanation,
    execution_mode_badge,
    execution_mode_description,
    render_benchmark_charts,
    render_budget_allocation_visual,
    render_executive_kpis,
    render_top_header,
    status_badge,
)

ASSETS_DIR: Path = Path(__file__).resolve().parent / "assets"

st.set_page_config(
    page_title="AllocIQ · Marketing decision intelligence",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded",
)

if (ASSETS_DIR / "logo.svg").is_file() and (ASSETS_DIR / "logo_icon.svg").is_file():
    st.logo(
        str(ASSETS_DIR / "logo.svg"),
        size="large",
        icon_image=str(ASSETS_DIR / "logo_icon.svg"),
    )

# Initialize session state cleanly in one place
st.session_state.setdefault("analysis_result", None)
st.session_state.setdefault("analyzed_case_id", None)
st.session_state.setdefault("analyzed_history", {})
st.session_state.setdefault("evaluation_summary", None)
st.session_state.setdefault("sample_benchmark_summary", None)


@st.cache_data(show_spinner=False)
def _load_requests_summary() -> tuple[ValidationResult, list[dict[str, Any]]]:
    loaded = load_marketing_requests(strict=True)
    return loaded.validation, loaded.df.to_dict(orient="records")


@st.cache_data(show_spinner=False)
def _get_dataset_statuses(
    performance_csv_path: str | None,
    creative_csv_path: str | None,
) -> dict[str, Any]:
    perf_res = load_performance_data(performance_csv_path or None)
    creative_res = load_creative_data(creative_csv_path or None)
    sqlite_status = get_sqlite_database_status()
    evidence_status = get_evidence_database_status()
    benchmark_status = get_sample_benchmark_status()
    requests_comparison = get_request_dataset_status()

    if isinstance(perf_res, PerfEvidenceUnavailable):
        perf_info = {"status": "unavailable", "detail": perf_res.reason}
    else:
        perf_info = {
            "status": "available" if perf_res.validation.is_valid else "invalid",
            "detail": f"{perf_res.validation.row_count} rows loaded from {perf_res.file_path}",
        }

    if isinstance(creative_res, CreativeEvidenceUnavailable):
        creative_info = {"status": "unavailable", "detail": creative_res.reason}
    else:
        creative_info = {
            "status": "available" if creative_res.validation.is_valid else "invalid",
            "detail": f"{creative_res.validation.row_count} rows loaded from {creative_res.file_path}",
        }

    return {
        "performance": perf_info,
        "creative": creative_info,
        "sqlite": sqlite_status.model_dump(),
        "evidence_db": evidence_status.model_dump(),
        "benchmark": benchmark_status.model_dump(),
        "requests_comparison": requests_comparison.model_dump(),
    }


def _render_overview_section(
    validation: ValidationResult,
    filtered_briefs: list[ClientBrief],
    active_brief: ClientBrief | None,
    analysis_result: AgentAnalysisResult | None,
    analyzed_history: dict[str, str],
    evidence_confidence: tuple[str, str],
) -> None:
    st.header("Executive overview", icon=":material/analytics:", anchor=False)
    render_executive_kpis(
        validation=validation,
        filtered_briefs=filtered_briefs,
        active_brief=active_brief,
        analysis_result=analysis_result,
        analyzed_history=analyzed_history,
        evidence_confidence=evidence_confidence,
    )

    render_budget_allocation_visual(
        active_brief=active_brief,
        analysis_result=analysis_result,
    )

    chart_col1, chart_col2 = st.columns(2, gap="small")
    with chart_col1:
        with st.container(border=True, height="stretch"):
            st.markdown("**Objective distribution**")
            st.caption("Decision requests grouped by client optimization target")
            obj_df = pd.DataFrame(
                [
                    {"objective": obj, "requests": count}
                    for obj, count in validation.objective_counts.items()
                ]
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "grid": {"left": 48, "right": 20, "top": 18, "bottom": 32},
                    "dataset": {"source": obj_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "name": "Requests"},
                    "series": [
                        {
                            "type": "bar",
                            "encode": {"x": "objective", "y": "requests"},
                            "color": "#4F46E5",
                            "barMaxWidth": 42,
                        }
                    ],
                },
                alt="Request count by objective: cost_per_outcome leads across the dataset",
                height=265,
            )

    with chart_col2:
        with st.container(border=True, height="stretch"):
            st.markdown("**Top 10 campaigns by request volume**")
            st.caption("Most active campaigns in the validated client request pool")
            top_campaigns = sorted(
                validation.campaign_counts.items(),
                key=lambda item: (-item[1], item[0]),
            )[:10]
            camp_df = pd.DataFrame(
                [
                    {"campaign_id": camp, "requests": count}
                    for camp, count in reversed(top_campaigns)
                ]
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": camp_df},
                    "grid": {"left": 100, "right": 24, "top": 16, "bottom": 28},
                    "xAxis": {"type": "value", "name": "Requests"},
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "encode": {"x": "requests", "y": "campaign_id"},
                            "color": "#7C3AED",
                            "barMaxWidth": 18,
                        }
                    ],
                },
                alt="Top 10 campaigns by number of decision requests",
                height=265,
            )

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown("**Campaign & client request explorer**")
            st.caption(f"Showing {len(filtered_briefs):,} matching request(s)")
        brief_df = briefs_to_dataframe(filtered_briefs, analyzed_history)
        if brief_df.empty:
            st.info(
                "No client requests match your current sidebar search or filter criteria.",
                icon=":material/filter_list_off:",
            )
        else:
            st.dataframe(
                brief_df,
                width="stretch",
                hide_index=True,
                height=280,
                column_config={
                    "case_id": st.column_config.TextColumn("Case ID", width="small"),
                    "campaign_id": st.column_config.TextColumn("Campaign", width="small"),
                    "objective": st.column_config.TextColumn("Objective", width="medium"),
                    "budget_usd": st.column_config.NumberColumn(
                        "Budget", format="dollar", width="small"
                    ),
                    "guardrail": st.column_config.TextColumn("Secondary guardrail", width="medium"),
                    "outcome_value_usd": st.column_config.NumberColumn(
                        "Outcome value", format="dollar", width="small"
                    ),
                    "session_status": st.column_config.TextColumn("Session status", width="small"),
                },
                alt="Filtered client decision requests with budget, objective, guardrail, and deadline",
            )


def _render_brief_card(brief: ClientBrief | None) -> bool:
    if brief is None:
        st.warning(
            "Select or enter a valid case_id in the sidebar to inspect its client brief.",
            title="No matching client request",
            icon=":material/search_off:",
        )
        return False

    with st.container(border=True):
        header_left, header_right = st.columns([3, 1], vertical_alignment="center")
        with header_left:
            st.subheader(f"{brief.case_id} · {brief.campaign_id}", anchor=False)
            st.caption(
                f"Evidence cutoff {brief.as_of} · Decision deadline {brief.decision_deadline}"
            )
        with header_right:
            analyze_clicked = st.button(
                "Analyze case",
                type="primary",
                icon=":material/play_arrow:",
                width="stretch",
                key="analyze_case_inline",
            )

        with st.grid(4, min_column_width=170, gap="small"):
            st.metric("Budget", f"${float(brief.budget_usd):,.2f}", border=True, height="stretch")
            st.metric("Objective", brief.objective, border=True, height="stretch")
            st.metric("Success event", brief.success_event, border=True, height="stretch")
            st.metric(
                "Secondary constraint",
                f"{brief.secondary_metric} {brief.secondary_operator} {brief.secondary_limit_pct}%",
                border=True,
                height="stretch",
            )

        opt_col1, opt_col2 = st.columns(2)
        with opt_col1:
            val_text = (
                f"${brief.outcome_value_usd:,.2f}"
                if brief.outcome_value_usd is not None
                else "Not provided (missing)"
            )
            st.caption(f"**Outcome value USD:** {val_text}")
        with opt_col2:
            inc_text = (
                f"${brief.incentive_cost_usd:,.2f}"
                if brief.incentive_cost_usd is not None
                else "Not provided (missing)"
            )
            st.caption(f"**Incentive cost USD:** {inc_text}")

        st.markdown("**Client request brief**")
        st.write(brief.question)

        with st.expander("Raw CSV brief record", icon=":material/code:"):
            st.json(brief.model_dump())

    return analyze_clicked


def _render_evidence_details(result: AgentAnalysisResult) -> None:
    if result.evidence_summary is not None:
        ev = result.evidence_summary
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown("**Comparison & evidence status:**")
            status_badge(ev.overall_status)

        comparison_msg = comparison_explanation(ev.overall_status)
        if ev.overall_status == "comparable":
            st.success(comparison_msg, title="Comparison status: comparable")
        elif ev.overall_status == "inconclusive":
            st.warning(comparison_msg, title="Comparison status: inconclusive")
        else:
            st.error(
                comparison_msg,
                title=f"Comparison status: {ev.overall_status.replace('_', ' ')}",
            )

        if ev.incomplete_or_pending_evidence:
            st.markdown("**Incomplete or pending evidence**")
            for note in ev.incomplete_or_pending_evidence:
                st.markdown(f"- {note}")

        if ev.incompatibility_reasons:
            st.markdown("**Incompatibility reasons**")
            for reason in ev.incompatibility_reasons:
                st.markdown(f"- {reason}")

        if ev.recommendations:
            st.markdown("**Comparison recommendations**")
            for rec in ev.recommendations:
                st.markdown(f"- {rec}")

        if ev.next_test_suggestion is not None:
            nt = ev.next_test_suggestion
            with st.container(border=True):
                st.markdown("**Recommended next measurable experiment**")
                st.write(f"**Reason:** {nt.reason_for_test}")
                st.write(f"**Design:** {nt.experiment_design}")
                st.caption(
                    f"Primary metric: {nt.primary_metric} · Guardrail: {nt.guardrail_metric} · {nt.budget_note}"
                )

        if ev.source_identifiers:
            with st.expander(
                f"Source identifiers ({len(ev.source_identifiers)})",
                icon=":material/link:",
            ):
                for sid in ev.source_identifiers:
                    st.markdown(f"- `{sid}`")

        if ev.observed_facts:
            st.markdown("**Observed performance facts**")
            st.dataframe(
                pd.DataFrame([f.model_dump() for f in ev.observed_facts]),
                width="stretch",
                hide_index=True,
                height=260,
                alt="Observed performance facts with source identifiers and pending statuses",
            )
        if ev.calculated_metrics:
            st.markdown("**Calculated metrics**")
            st.dataframe(
                pd.DataFrame([m.model_dump() for m in ev.calculated_metrics]),
                width="stretch",
                hide_index=True,
                alt="Calculated candidate performance metrics from settled evidence",
            )
    else:
        st.caption("No evidence summary available for this run.")

    creative_rows = [
        rec.model_dump()
        for c_res in result.creative_inspections
        if hasattr(c_res, "records")
        for rec in c_res.records
    ]
    creative_notes = [
        c_res.reason if hasattr(c_res, "reason") else c_res.message
        for c_res in result.creative_inspections
        if (hasattr(c_res, "reason") and c_res.reason)
        or (getattr(c_res, "status", None) == "not_found" and getattr(c_res, "message", None))
    ]
    if creative_notes:
        st.markdown("**Creative evidence notices**")
        for note in dict.fromkeys(creative_notes):
            st.markdown(f"- {note}")
    if creative_rows:
        st.markdown("**Inspected ad metadata**")
        creative_df = pd.DataFrame(creative_rows)
        preferred_cols = [
            col
            for col in (
                "ad_id",
                "campaign_id",
                "ad_source",
                "brand",
                "creative_type",
                "cta",
                "primary_text",
                "media_path",
            )
            if col in creative_df.columns
        ]
        st.dataframe(
            creative_df[preferred_cols] if preferred_cols else creative_df,
            width="stretch",
            hide_index=True,
            alt="Inspected creative metadata rows",
        )


def _render_decision_workspace(
    brief: ClientBrief | None,
    result: AgentAnalysisResult | None,
) -> bool:
    st.header("Decision workspace", icon=":material/account_balance_wallet:", anchor=False)
    analyze_clicked = _render_brief_card(brief)

    if result is None:
        with st.container(border=True):
            st.markdown("**Ready for analysis**")
            st.caption(
                "Click **Analyze case** above or in the sidebar to retrieve evidence, audit guardrails, "
                "inspect creative metadata, and compute deterministic budget allocations."
            )
        return analyze_clicked

    with st.container(border=True):
        top_left, top_right = st.columns([2, 1.1], vertical_alignment="center")
        with top_left:
            st.subheader(f"Decision report · {result.case_id}", anchor=False)
            st.caption(
                f"{execution_mode_description(result)} · "
                f"Tool calls: {result.tool_calls_used}/{result.max_tool_calls}"
            )
        with top_right:
            with st.container(horizontal=True, horizontal_alignment="right"):
                execution_mode_badge(result)
                status_badge(result.status)

        if result.fallback_used:
            st.warning(
                result.fallback_reason
                or "LLM orchestration did not complete; the deterministic engine executed the analysis.",
                title="Deterministic fallback active",
                icon=":material/sync_problem:",
            )

        with st.grid(4, min_column_width=170, gap="small"):
            st.metric(
                "Recommended allocation",
                f"${result.total_allocated_usd:,.2f}",
                border=True,
                height="stretch",
            )
            st.metric(
                "Unallocated budget",
                f"${result.unallocated_budget_usd:,.2f}",
                border=True,
                height="stretch",
            )
            st.metric(
                "Eligible options",
                str(len(result.eligible_options)),
                border=True,
                height="stretch",
            )
            st.metric(
                "Rejected / unproven / pending",
                f"{len(result.rejected_options)} / {len(result.unproven_options)} / {len(result.pending_options)}",
                border=True,
                height="stretch",
            )

        if result.status == "recommended":
            st.success(result.recommendation, title="Decision: budget recommended")
        elif result.status == "partial_allocation":
            st.info(result.recommendation, title="Decision: partial allocation")
        elif result.status == "evidence_insufficient":
            st.warning(
                evidence_insufficient_explanation(result),
                title="Decision: evidence insufficient ($0.00 allocated)",
            )
        else:
            st.error(result.recommendation, title="Decision: no allocation recommended")

    if result.budget_allocation:
        with st.container(border=True):
            st.markdown("**Recommended allocation schedule**")
            alloc_df = pd.DataFrame([a.model_dump() for a in result.budget_allocation])
            st.dataframe(
                alloc_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "allocated_usd": st.column_config.NumberColumn("Allocated", format="dollar"),
                    "supported_capacity_usd": st.column_config.NumberColumn(
                        "Supported capacity", format="dollar"
                    ),
                },
                alt="Recommended deterministic budget allocation table by ad ID",
            )

    tab_candidates, tab_trace, tab_evidence, tab_gaps = st.tabs(
        [
            "Candidates breakdown",
            "Tool invocation trace",
            "Evidence & comparison",
            "Reasoning & next steps",
        ]
    )

    with tab_candidates:
        for label, group in (
            ("Eligible candidates", result.eligible_options),
            ("Rejected candidates", result.rejected_options),
            ("Unproven candidates", result.unproven_options),
            ("Pending candidates", result.pending_options),
        ):
            st.markdown(f"**{label} ({len(group)})**")
            df_group = candidates_to_dataframe(group)
            if not df_group.empty:
                st.dataframe(
                    df_group,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "spend_usd": st.column_config.NumberColumn("Spend", format="dollar"),
                        "cost_per_outcome": st.column_config.NumberColumn("CPO", format="dollar"),
                        "net_value_usd": st.column_config.NumberColumn("Net value", format="dollar"),
                    },
                    alt=f"{label} breakdown table",
                )
            else:
                st.caption("None.")

    with tab_trace:
        if result.investigation_trace:
            trace_rows = [
                {
                    "step": step.step_number,
                    "tool": step.tool_called,
                    "status": step.result_status,
                    "arguments": json.dumps(step.input_arguments),
                    "evidence_retrieved": json.dumps(step.evidence_retrieved),
                    "next_action_reason": step.reason_for_next_action,
                }
                for step in result.investigation_trace
            ]
            st.dataframe(
                pd.DataFrame(trace_rows),
                width="stretch",
                hide_index=True,
                alt="Ordered tool invocation trace for this investigation",
            )
        else:
            st.caption("No tool calls recorded.")

    with tab_evidence:
        _render_evidence_details(result)

    with tab_gaps:
        if result.evidence_summary is not None and result.evidence_summary.overall_status in (
            "inconclusive",
            "incompatible",
            "evidence_unavailable",
        ):
            st.info(
                comparison_explanation(result.evidence_summary.overall_status),
                title="Why comparison is inconclusive or incomplete",
            )
        col_missing, col_next = st.columns(2)
        with col_missing:
            st.markdown("**Missing evidence & assumptions**")
            if result.missing_information:
                for item in result.missing_information:
                    st.markdown(f"- {item}")
            else:
                st.caption("No missing evidence reported.")
        with col_next:
            st.markdown("**Recommended next steps**")
            if result.next_steps:
                for item in result.next_steps:
                    st.markdown(f"- {item}")
            else:
                st.caption("No additional steps required.")

        if result.evidence_backed_findings or result.hypotheses_and_open_questions:
            col_facts, col_hyp = st.columns(2)
            with col_facts:
                st.markdown("**Evidence-backed findings**")
                for item in result.evidence_backed_findings:
                    st.markdown(f"- {item}")
            with col_hyp:
                st.markdown("**Hypotheses & open questions**")
                for item in result.hypotheses_and_open_questions:
                    st.markdown(f"- {item}")

    return analyze_clicked


def _render_evidence_intelligence_section(
    validation: ValidationResult,
    dataset_statuses: dict[str, Any],
    result: AgentAnalysisResult | None,
) -> None:
    st.header("Evidence intelligence & provenance", icon=":material/verified_user:", anchor=False)
    sqlite_info: dict[str, Any] = dataset_statuses["sqlite"]
    evidence_db_info: dict[str, Any] = dataset_statuses["evidence_db"]
    benchmark_info: dict[str, Any] = dataset_statuses["benchmark"]
    req_cmp_info: dict[str, Any] = dataset_statuses["requests_comparison"]

    cards = [
        (
            "Client requests CSV",
            "available" if validation.is_valid else "invalid",
            f"{validation.row_count:,} rows · {validation.column_count} cols · {req_cmp_info['detail']}",
        ),
        (
            "Ads database (`ads.sqlite`)",
            "available" if sqlite_info["ads_available"] else "unavailable",
            sqlite_info["ads_detail"],
        ),
        (
            "Delivery DB (`delivery_report.sqlite`)",
            "available" if sqlite_info["delivery_available"] else "unavailable",
            sqlite_info["delivery_detail"],
        ),
        (
            "Canonical `evidence.sqlite`",
            "available" if evidence_db_info["available"] else "unavailable",
            evidence_db_info["detail"],
        ),
        (
            "Optional performance CSV",
            dataset_statuses["performance"]["status"],
            dataset_statuses["performance"]["detail"],
        ),
        (
            "Isolated benchmark (`sample_output.csv`)",
            "available" if benchmark_info["available"] else "unavailable",
            benchmark_info["detail"],
        ),
    ]

    with st.grid(3, min_column_width=240, gap="small"):
        for title, badge_state, caption in cards:
            with st.container(border=True, height="stretch"):
                st.markdown(f"**{title}**")
                status_badge(badge_state)
                st.caption(caption)

    if result is not None and result.evidence_summary is not None:
        ev = result.evidence_summary
        with st.container(border=True):
            st.markdown(f"**Active case provenance summary · {result.case_id}**")
            st.caption(
                f"Comparison status: `{ev.overall_status}` · "
                f"{len(ev.source_identifiers)} source ref(s) · "
                f"{len(ev.observed_facts)} observed fact(s) · "
                f"{len(ev.incomplete_or_pending_evidence)} gap note(s)"
            )
            if ev.incomplete_or_pending_evidence:
                st.warning(
                    ev.incomplete_or_pending_evidence[0],
                    title="Primary evidence gap",
                    icon=":material/info:",
                )


def _render_benchmark_analytics_section(
    *,
    use_sqlite: bool,
) -> None:
    st.header("Evaluation & benchmark analytics", icon=":material/leaderboard:", anchor=False)

    with st.container(horizontal=True, vertical_alignment="center"):
        run_eval_inline = st.button(
            "Run synthetic evaluation suite",
            icon=":material/fact_check:",
            key="run_eval_inline",
        )
        run_bench_inline = st.button(
            "Run sample benchmark (37 cases)",
            icon=":material/verified:",
            key="run_sample_bench_btn",
        )

    if run_eval_inline:
        with st.spinner("Running 12-case synthetic evaluation suite..."):
            st.session_state["evaluation_summary"] = run_evaluation()

    if run_bench_inline:
        with st.spinner("Running 37-case isolated sample benchmark..."):
            st.session_state["sample_benchmark_summary"] = run_sample_benchmark(
                use_sqlite=use_sqlite
            )

    eval_summary: EvaluationSummary | None = st.session_state.get("evaluation_summary")
    benchmark_summary: SampleBenchmarkSummary | None = st.session_state.get(
        "sample_benchmark_summary"
    )

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("Synthetic evaluation framework", anchor=False)
            st.badge(
                "SYNTHETIC FIXTURES ONLY — NOT REAL CLIENT EVIDENCE",
                icon=":material/science:",
                color="blue",
            )
        if eval_summary is None:
            st.caption(
                "Click **Run synthetic evaluation suite** above or in the sidebar to run the 12-case "
                "adversarial and regression suite against MarketingAgent."
            )
        else:
            with st.grid(5, min_column_width=160, gap="small"):
                st.metric("Total synthetic cases", str(eval_summary.total_cases), border=True, height="stretch")
                st.metric("Passed cases", str(eval_summary.passed_cases), border=True, height="stretch")
                st.metric("Failed cases", str(eval_summary.failed_cases), border=True, height="stretch")
                st.metric("Critical failures", str(eval_summary.critical_failures_count), border=True, height="stretch")
                st.metric("Overall score", f"{eval_summary.overall_score:.2f}%", border=True, height="stretch")

            cat_df = pd.DataFrame([c.model_dump() for c in eval_summary.category_accuracies])
            res_df = pd.DataFrame(
                [
                    {
                        "case_id": r.case_id,
                        "category": r.category,
                        "synthetic": r.is_synthetic,
                        "adversarial": r.is_adversarial,
                        "passed": r.passed,
                        "critical_failure": r.critical_failure,
                        "overall_score": r.overall_score,
                        "agent_status": r.agent_status,
                        "allocated_usd": r.total_allocated_usd,
                        "unallocated_usd": r.unallocated_budget_usd,
                        "failure_reasons": "; ".join(r.failure_reasons),
                    }
                    for r in eval_summary.results
                ]
            )

            eval_col1, eval_col2 = st.columns([1, 1.7], gap="small")
            with eval_col1:
                st.markdown("**Category accuracy (%)**")
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "dataset": {"source": cat_df[["category", "accuracy_pct"]]},
                        "grid": {"left": 175, "right": 20, "top": 12, "bottom": 28},
                        "xAxis": {"type": "value", "max": 100},
                        "yAxis": {"type": "category"},
                        "series": [
                            {
                                "type": "bar",
                                "encode": {"x": "accuracy_pct", "y": "category"},
                                "color": "#10B981",
                                "barMaxWidth": 18,
                            }
                        ],
                    },
                    alt="Accuracy percentage across synthetic evaluation categories",
                    height=330,
                )
            with eval_col2:
                st.markdown("**Synthetic case results**")
                st.dataframe(
                    res_df,
                    width="stretch",
                    hide_index=True,
                    height=330,
                    alt="Synthetic evaluation case-by-case pass/fail results",
                )

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("Sample benchmark (37 cases)", anchor=False)
            st.badge(
                "ISOLATED EVALUATION BENCHMARK — EXPECTED ANSWERS NEVER USED AS AGENT EVIDENCE",
                icon=":material/shield:",
                color="blue",
            )
        if benchmark_summary is None:
            st.caption(
                "Click **Run sample benchmark (37 cases)** above to compare live agent outputs against "
                "`sample_output.csv` without exposing expected answers."
            )
        else:
            with st.grid(4, min_column_width=160, gap="small"):
                st.metric("Benchmark cases", str(benchmark_summary.total_cases), border=True, height="stretch")
                st.metric("Budget safe", str(benchmark_summary.budget_safe_cases), border=True, height="stretch")
                st.metric("Budget reconciled", str(benchmark_summary.budget_reconciled_cases), border=True, height="stretch")
                st.metric("Objective correct", str(benchmark_summary.objective_correct_cases), border=True, height="stretch")
                st.metric("Constraint compliant", str(benchmark_summary.secondary_constraint_compliant_cases), border=True, height="stretch")
                st.metric(
                    "Allocation plan match",
                    f"{benchmark_summary.allocation_plan_exact_match_cases}/{benchmark_summary.total_cases}",
                    border=True,
                    height="stretch",
                )
                st.metric(
                    "Strict exact match",
                    f"{benchmark_summary.strict_exact_match_cases}/{benchmark_summary.total_cases}",
                    border=True,
                    height="stretch",
                )

            render_benchmark_charts(benchmark_summary)

            if benchmark_summary.mismatch_category_counts:
                st.warning(
                    "Mismatches by root cause: "
                    + ", ".join(
                        f"{cat}={cnt}"
                        for cat, cnt in benchmark_summary.mismatch_category_counts.items()
                    ),
                    title="Benchmark mismatch categorization",
                )

            if benchmark_summary.per_metric_accuracy_pct:
                metric_rows = [
                    {
                        "metric": metric_name,
                        "accuracy_pct": pct_val,
                        "definition": benchmark_summary.metric_definitions.get(metric_name, ""),
                    }
                    for metric_name, pct_val in benchmark_summary.per_metric_accuracy_pct.items()
                ]
                with st.expander("Metric definitions & percentages", icon=":material/menu_book:"):
                    st.dataframe(
                        pd.DataFrame(metric_rows),
                        width="stretch",
                        hide_index=True,
                        alt="Per-metric benchmark accuracy percentages and metric definitions",
                    )

            bench_df = pd.DataFrame(
                [
                    {
                        "case_id": r.case_id,
                        "campaign_id": r.campaign_id,
                        "objective": r.objective,
                        "agent_status": r.agent_status,
                        "agent_allocated_usd": r.agent_allocated_usd,
                        "expected_allocated_usd": r.expected_allocated_usd,
                        "agent_unallocated_usd": r.agent_unallocated_usd,
                        "expected_unallocated_usd": r.expected_unallocated_usd,
                        "objective_correct": r.objective_correct,
                        "budget_safe": r.budget_safe,
                        "secondary_compliant": r.secondary_constraints_respected,
                        "classification_match": r.classification_exact_match,
                        "allocation_plan_match": r.allocation_plan_exact_match,
                        "case_exact_match": r.case_exact_match,
                        "mismatch_categories": ", ".join(r.mismatch_categories),
                    }
                    for r in benchmark_summary.results
                ]
            )
            st.dataframe(
                bench_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "agent_allocated_usd": st.column_config.NumberColumn("Agent alloc", format="dollar"),
                    "expected_allocated_usd": st.column_config.NumberColumn("Expected alloc", format="dollar"),
                    "agent_unallocated_usd": st.column_config.NumberColumn("Agent unalloc", format="dollar"),
                    "expected_unallocated_usd": st.column_config.NumberColumn("Expected unalloc", format="dollar"),
                },
                alt="Isolated 37-case sample benchmark evaluation results",
            )


# --- App entry flow ---
try:
    validation_summary, _ = _load_requests_summary()
except Exception as exc:  # pragma: no cover - defensive UI error state
    st.error(f"Failed to load marketing_requests.csv: {exc}", title="Data load error")
    st.stop()

with st.sidebar:
    st.markdown("**Workspace navigation**")
    active_section = st.radio(
        "Workspace section",
        options=SECTION_OPTIONS,
        index=0,
        key="active_section",
        label_visibility="collapsed",
    )

    st.markdown("**Case explorer**")
    case_search = st.text_input(
        "Search case ID",
        placeholder="e.g. case_36",
        key="case_search_input",
    ).strip()

    campaign_options = ["All"] + sorted(validation_summary.campaign_counts.keys())
    selected_campaign = st.selectbox(
        "Filter by campaign",
        options=campaign_options,
        key="campaign_filter",
    )

    objective_options = ["All"] + sorted(validation_summary.objective_counts.keys())
    selected_objective = st.selectbox(
        "Filter by objective",
        options=objective_options,
        key="objective_filter",
    )

    filtered_briefs = search_cases(
        campaign_id=None if selected_campaign == "All" else selected_campaign,
        objective=None if selected_objective == "All" else selected_objective,
    )
    if case_search:
        filtered_briefs = [
            b for b in filtered_briefs if case_search.lower() in b.case_id.lower()
        ]

    matching_ids = [b.case_id for b in filtered_briefs]
    selected_case_id = st.selectbox(
        "Select case ID",
        options=matching_ids,
        disabled=not matching_ids,
        key="selected_case_id",
    )

    analyze_sidebar = st.button(
        "Analyze selected case",
        type="primary",
        icon=":material/play_arrow:",
        width="stretch",
        disabled=selected_case_id is None,
        key="analyze_case_sidebar",
    )

    key_present = resolve_gemini_api_key() is not None
    resolved_model, model_source, model_error = resolve_gemini_model_info()
    sqlite_check = get_sqlite_database_status()
    evidence_db_check = get_evidence_database_status()

    with st.expander("Orchestration & data sources", icon=":material/tune:"):
        use_sqlite_toggle = st.toggle(
            "Use SQLite ad & delivery databases",
            value=sqlite_check.ads_available and sqlite_check.delivery_available,
            key="use_sqlite_toggle",
        )
        mode_choice = st.segmented_control(
            "Orchestration mode",
            options=["Deterministic", "Auto (env LLM)"],
            default="Deterministic",
            key="orchestration_mode",
        )
        if mode_choice == "Auto (env LLM)":
            if not key_present:
                st.warning(
                    "No GEMINI_API_KEY / GOOGLE_API_KEY found in environment or Streamlit Secrets; "
                    "deterministic fallback will be used.",
                    title="API key not detected",
                )
            elif model_error is not None:
                st.warning(
                    f"{model_error} Deterministic fallback will be used.",
                    title="Invalid Gemini model config",
                )
            else:
                st.caption(
                    f"Gemini API key detected ({model_source} model: `{resolved_model}`). "
                    "Automatic deterministic fallback stays active on 429 rate limits or API errors."
                )
        perf_csv_input = st.text_input(
            "Performance CSV path (optional)",
            value="",
            placeholder="Leave empty if unavailable",
            key="perf_csv_path",
        ).strip()
        creative_csv_input = st.text_input(
            "Creative metadata CSV path (optional)",
            value="",
            placeholder="Leave empty if unavailable",
            key="creative_csv_path",
        ).strip()

    run_eval_sidebar = st.button(
        "Run synthetic evaluation",
        icon=":material/fact_check:",
        width="stretch",
        key="run_eval_sidebar",
    )
    st.caption("AllocIQ · Read-only SQLite & deterministic safety")

dataset_statuses = _get_dataset_statuses(
    perf_csv_input or None,
    creative_csv_input or None,
)
current_brief = get_client_brief(selected_case_id) if selected_case_id else None

if analyze_sidebar and selected_case_id:
    selected_mode = "auto" if mode_choice == "Auto (env LLM)" else "deterministic"
    with st.spinner(f"Analyzing {selected_case_id}..."):
        agent = MarketingAgent(
            mode=selected_mode,
            use_sqlite=use_sqlite_toggle,
            performance_csv_path=perf_csv_input or None,
            creative_csv_path=creative_csv_input or None,
        )
        res = agent.analyze_case(selected_case_id)
        st.session_state["analysis_result"] = res
        st.session_state["analyzed_case_id"] = selected_case_id
        history = dict(st.session_state["analyzed_history"])
        history[selected_case_id] = res.status.replace("_", " ")
        st.session_state["analyzed_history"] = history

if run_eval_sidebar:
    with st.spinner("Running 12-case synthetic evaluation suite..."):
        st.session_state["evaluation_summary"] = run_evaluation()

# Render Top Navigation
render_top_header(
    validation=validation_summary,
    key_present=key_present,
    resolved_model=resolved_model,
    model_error=model_error,
    sqlite_info=dataset_statuses["sqlite"],
    evidence_db_status=evidence_db_check,
)

show_all = active_section == SECTION_OPTIONS[0]
analysis_result: AgentAnalysisResult | None = st.session_state.get("analysis_result")
analyzed_history: dict[str, str] = st.session_state.get("analyzed_history", {})

if show_all or active_section == SECTION_OPTIONS[1]:
    confidence = derive_evidence_confidence(
        analysis_result=analysis_result,
        evidence_db_status=evidence_db_check,
        sqlite_status=dataset_statuses["sqlite"],
    )
    _render_overview_section(
        validation=validation_summary,
        filtered_briefs=filtered_briefs,
        active_brief=current_brief,
        analysis_result=analysis_result,
        analyzed_history=analyzed_history,
        evidence_confidence=confidence,
    )

analyze_inline = False
if show_all or active_section == SECTION_OPTIONS[2]:
    analyze_inline = _render_decision_workspace(current_brief, analysis_result)

if analyze_inline and selected_case_id:
    selected_mode = "auto" if mode_choice == "Auto (env LLM)" else "deterministic"
    with st.spinner(f"Analyzing {selected_case_id}..."):
        agent = MarketingAgent(
            mode=selected_mode,
            use_sqlite=use_sqlite_toggle,
            performance_csv_path=perf_csv_input or None,
            creative_csv_path=creative_csv_input or None,
        )
        res = agent.analyze_case(selected_case_id)
        st.session_state["analysis_result"] = res
        st.session_state["analyzed_case_id"] = selected_case_id
        history = dict(st.session_state["analyzed_history"])
        history[selected_case_id] = res.status.replace("_", " ")
        st.session_state["analyzed_history"] = history
        st.rerun()

if show_all or active_section == SECTION_OPTIONS[3]:
    _render_evidence_intelligence_section(
        validation=validation_summary,
        dataset_statuses=dataset_statuses,
        result=analysis_result,
    )

if show_all or active_section == SECTION_OPTIONS[4]:
    _render_benchmark_analytics_section(use_sqlite=use_sqlite_toggle)
