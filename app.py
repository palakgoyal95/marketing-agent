"""Streamlit marketing decision intelligence dashboard."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import streamlit as st

from agent.agent import AgentAnalysisResult, MarketingAgent
from agent.brief_tool import ClientBrief, get_client_brief, search_cases
from agent.creative_tool import (
    EvidenceUnavailable as CreativeEvidenceUnavailable,
    load_creative_data,
)
from agent.data_loader import ValidationResult, load_marketing_requests
from agent.decision_engine import CandidateEvaluation
from agent.performance_tool import (
    EvidenceUnavailable as PerfEvidenceUnavailable,
    load_performance_data,
)
from evaluator.evaluation_runner import EvaluationSummary, run_evaluation

st.set_page_config(
    page_title="Marketing decision intelligence",
    page_icon=":material/analytics:",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def _load_requests_summary() -> tuple[ValidationResult, list[dict[str, Any]]]:
    loaded = load_marketing_requests(strict=True)
    return loaded.validation, loaded.df.to_dict(orient="records")


@st.cache_data(show_spinner=False)
def _get_dataset_statuses(
    performance_csv_path: str | None,
    creative_csv_path: str | None,
) -> dict[str, dict[str, str]]:
    perf_res = load_performance_data(performance_csv_path or None)
    creative_res = load_creative_data(creative_csv_path or None)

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

    return {"performance": perf_info, "creative": creative_info}


def _status_badge(status: str) -> None:
    color_map = {
        "recommended": ("green", ":material/check_circle:"),
        "partial_allocation": ("blue", ":material/pie_chart:"),
        "evidence_insufficient": ("orange", ":material/warning:"),
        "no_eligible_candidates": ("red", ":material/block:"),
        "case_not_found": ("red", ":material/search_off:"),
        "halted_tool_limit": ("red", ":material/stop_circle:"),
        "available": ("green", ":material/check_circle:"),
        "unavailable": ("orange", ":material/info:"),
        "invalid": ("red", ":material/error:"),
    }
    color, icon = color_map.get(status, ("gray", ":material/info:"))
    st.badge(status.replace("_", " ").capitalize(), icon=icon, color=color)


def _candidates_to_df(candidates: list[CandidateEvaluation]) -> pd.DataFrame:
    if not candidates:
        return pd.DataFrame()
    rows = []
    for c in candidates:
        rows.append(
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
        )
    return pd.DataFrame(rows)


def _render_overview(
    validation: ValidationResult,
    dataset_statuses: dict[str, dict[str, str]],
) -> None:
    st.header("Overview", anchor=False)
    with st.container(horizontal=True):
        st.metric(
            "Total decision requests",
            f"{validation.row_count:,}",
            border=True,
        )
        st.metric(
            "Total campaigns",
            f"{len(validation.campaign_counts):,}",
            border=True,
        )
        st.metric(
            "Client objectives",
            f"{len(validation.objective_counts):,}",
            border=True,
        )
        st.metric(
            "Schema validation",
            "Passed" if validation.is_valid else "Failed",
            border=True,
        )

    with st.container(border=True):
        st.subheader("Dataset availability", anchor=False)
        col_req, col_perf, col_cre = st.columns(3)
        with col_req:
            st.markdown("**Client requests CSV**")
            _status_badge("available" if validation.is_valid else "invalid")
            st.caption(
                f"{validation.row_count} rows · {validation.column_count} columns · "
                f"{validation.duplicate_case_id_count} duplicate IDs"
            )
        with col_perf:
            st.markdown("**Performance evidence CSV**")
            _status_badge(dataset_statuses["performance"]["status"])
            st.caption(dataset_statuses["performance"]["detail"])
        with col_cre:
            st.markdown("**Creative metadata CSV**")
            _status_badge(dataset_statuses["creative"]["status"])
            st.caption(dataset_statuses["creative"]["detail"])

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        with st.container(border=True):
            st.subheader("Objective distribution", anchor=False)
            obj_df = pd.DataFrame(
                [
                    {"objective": obj, "requests": count}
                    for obj, count in validation.objective_counts.items()
                ]
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": obj_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "name": "Requests"},
                    "series": [
                        {
                            "type": "bar",
                            "encode": {"x": "objective", "y": "requests"},
                            "color": "#1E3A8A",
                        }
                    ],
                },
                alt="Request count by objective: cost per outcome leads with 418 requests",
                height=280,
            )

    with chart_col2:
        with st.container(border=True):
            st.subheader("Top 10 campaigns by request count", anchor=False)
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
                    "grid": {"left": 100, "right": 24, "top": 16, "bottom": 32},
                    "xAxis": {"type": "value", "name": "Requests"},
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "encode": {"x": "requests", "y": "campaign_id"},
                            "color": "#1D4ED8",
                        }
                    ],
                },
                alt="Top 10 campaigns by number of decision requests",
                height=280,
            )


def _render_brief_explorer(
    brief: ClientBrief | None,
) -> bool:
    st.header("Client request explorer", anchor=False)
    if brief is None:
        st.warning(
            "Select or enter a valid case_id in the sidebar to inspect its client brief.",
            title="No matching client request",
        )
        return False

    with st.container(border=True):
        header_left, header_right = st.columns([3, 1], vertical_alignment="center")
        with header_left:
            st.subheader(f"{brief.case_id} · {brief.campaign_id}", anchor=False)
            st.caption(
                f"As of {brief.as_of} · Decision deadline {brief.decision_deadline}"
            )
        with header_right:
            analyze_clicked = st.button(
                "Analyze case",
                type="primary",
                icon=":material/play_arrow:",
                width="stretch",
                key="analyze_case_inline",
            )

        with st.container(horizontal=True):
            st.metric("Budget", f"${float(brief.budget_usd):,.2f}", border=True)
            st.metric("Objective", brief.objective, border=True)
            st.metric("Success event", brief.success_event, border=True)
            st.metric(
                "Secondary constraint",
                f"{brief.secondary_metric} {brief.secondary_operator} {brief.secondary_limit_pct}%",
                border=True,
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

        with st.expander("Raw CSV record fields"):
            st.json(brief.model_dump())

    return analyze_clicked


def _render_analysis_and_decision(result: AgentAnalysisResult) -> None:
    st.header("Investigation & decision report", anchor=False)

    with st.container(border=True):
        top_left, top_right = st.columns([3, 1], vertical_alignment="center")
        with top_left:
            st.subheader(f"Analysis for {result.case_id}", anchor=False)
            st.caption(
                f"Mode: {result.mode} · Tool calls: {result.tool_calls_used}/{result.max_tool_calls}"
            )
        with top_right:
            _status_badge(result.status)

        with st.container(horizontal=True):
            st.metric(
                "Recommended allocation",
                f"${result.total_allocated_usd:,.2f}",
                border=True,
            )
            st.metric(
                "Unallocated budget",
                f"${result.unallocated_budget_usd:,.2f}",
                border=True,
            )
            st.metric(
                "Eligible options",
                str(len(result.eligible_options)),
                border=True,
            )
            st.metric(
                "Rejected / unproven / pending",
                f"{len(result.rejected_options)} / {len(result.unproven_options)} / {len(result.pending_options)}",
                border=True,
            )

        if result.status == "recommended":
            st.success(result.recommendation, title="Recommendation")
        elif result.status == "partial_allocation":
            st.info(result.recommendation, title="Partial allocation recommendation")
        elif result.status == "evidence_insufficient":
            st.warning(result.recommendation, title="Insufficient evidence")
        else:
            st.error(result.recommendation, title="No allocation recommended")

    if result.budget_allocation:
        with st.container(border=True):
            st.subheader("Recommended budget allocation", anchor=False)
            alloc_df = pd.DataFrame([a.model_dump() for a in result.budget_allocation])
            col_chart, col_tbl = st.columns([1, 2])
            with col_chart:
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
                        "dataset": {"source": alloc_df[["ad_id", "allocated_usd"]]},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "name": "USD"},
                        "series": [
                            {
                                "type": "bar",
                                "encode": {"x": "ad_id", "y": "allocated_usd"},
                                "color": "#1D4ED8",
                            }
                        ],
                    },
                    alt="Recommended budget allocation by ad ID",
                    height=240,
                )
            with col_tbl:
                st.dataframe(
                    alloc_df,
                    width="stretch",
                    hide_index=True,
                )

    tab_trace, tab_evidence, tab_candidates, tab_gaps = st.tabs(
        [
            "Tool invocation trace",
            "Evidence summary",
            "Candidates breakdown",
            "Missing evidence & next steps",
        ]
    )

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
            st.dataframe(pd.DataFrame(trace_rows), width="stretch", hide_index=True)
        else:
            st.caption("No tool calls recorded.")

    with tab_evidence:
        if result.evidence_summary is not None:
            ev = result.evidence_summary
            st.caption(f"Overall evidence status: **{ev.overall_status}**")
            if ev.source_identifiers:
                st.markdown("**Source identifiers**")
                for sid in ev.source_identifiers:
                    st.markdown(f"- `{sid}`")
            if ev.observed_facts:
                st.markdown("**Observed performance facts**")
                st.dataframe(
                    pd.DataFrame([f.model_dump() for f in ev.observed_facts]),
                    width="stretch",
                    hide_index=True,
                )
            if ev.calculated_metrics:
                st.markdown("**Calculated metrics**")
                st.dataframe(
                    pd.DataFrame([m.model_dump() for m in ev.calculated_metrics]),
                    width="stretch",
                    hide_index=True,
                )
        else:
            st.caption("No evidence summary available.")

    with tab_candidates:
        for label, group in (
            ("Eligible candidates", result.eligible_options),
            ("Rejected candidates", result.rejected_options),
            ("Unproven candidates", result.unproven_options),
            ("Pending candidates", result.pending_options),
        ):
            st.markdown(f"**{label} ({len(group)})**")
            df_group = _candidates_to_df(group)
            if not df_group.empty:
                st.dataframe(df_group, width="stretch", hide_index=True)
            else:
                st.caption("None.")

    with tab_gaps:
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


def _render_evaluation_section(summary: EvaluationSummary | None) -> None:
    st.header("Synthetic evaluation framework", anchor=False)
    st.badge(
        "SYNTHETIC FIXTURES ONLY — NOT REAL CLIENT EVIDENCE",
        icon=":material/science:",
        color="blue",
    )

    if summary is None:
        st.caption(
            "Click 'Run synthetic evaluation' in the sidebar or below to execute the "
            "end-to-end synthetic evaluation suite against MarketingAgent."
        )
        return

    with st.container(horizontal=True):
        st.metric("Total synthetic cases", str(summary.total_cases), border=True)
        st.metric("Passed cases", str(summary.passed_cases), border=True)
        st.metric("Failed cases", str(summary.failed_cases), border=True)
        st.metric("Critical failures", str(summary.critical_failures_count), border=True)
        st.metric("Overall score", f"{summary.overall_score:.2f}%", border=True)

    cat_df = pd.DataFrame([c.model_dump() for c in summary.category_accuracies])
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
            for r in summary.results
        ]
    )

    eval_col1, eval_col2 = st.columns([1, 2])
    with eval_col1:
        with st.container(border=True):
            st.subheader("Category accuracy (%)", anchor=False)
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": cat_df[["category", "accuracy_pct"]]},
                    "grid": {"left": 180, "right": 20, "top": 12, "bottom": 28},
                    "xAxis": {"type": "value", "max": 100},
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "encode": {"x": "accuracy_pct", "y": "category"},
                            "color": "#1E3A8A",
                        }
                    ],
                },
                alt="Accuracy percentage across synthetic evaluation categories",
                height=340,
            )
    with eval_col2:
        with st.container(border=True):
            st.subheader("Synthetic case results", anchor=False)
            st.dataframe(res_df, width="stretch", hide_index=True)


# --- App entry flow ---
st.title("Marketing decision intelligence dashboard")
st.caption(
    "Deterministic evidence retrieval, constraint auditing, and safe budget allocation "
    "without requiring an external LLM API key."
)

try:
    validation_summary, _ = _load_requests_summary()
except Exception as exc:  # pragma: no cover - defensive UI error state
    st.error(f"Failed to load marketing_requests.csv: {exc}", title="Data load error")
    st.stop()

with st.sidebar:
    st.subheader("Request explorer", anchor=False)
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

    with st.expander("Optional external evidence paths"):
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

dataset_statuses = _get_dataset_statuses(
    perf_csv_input or None,
    creative_csv_input or None,
)

_render_overview(validation_summary, dataset_statuses)

current_brief = get_client_brief(selected_case_id) if selected_case_id else None
analyze_inline = _render_brief_explorer(current_brief)

if (analyze_sidebar or analyze_inline) and selected_case_id:
    with st.spinner(f"Analyzing {selected_case_id} in deterministic mode..."):
        agent = MarketingAgent(
            mode="deterministic",
            performance_csv_path=perf_csv_input or None,
            creative_csv_path=creative_csv_input or None,
        )
        st.session_state["analysis_result"] = agent.analyze_case(selected_case_id)
        st.session_state["analyzed_case_id"] = selected_case_id

analysis_result: AgentAnalysisResult | None = st.session_state.get("analysis_result")
if analysis_result is not None:
    _render_analysis_and_decision(analysis_result)

run_eval_inline = st.button(
    "Run synthetic evaluation suite",
    icon=":material/fact_check:",
    key="run_eval_inline",
)
if run_eval_sidebar or run_eval_inline:
    with st.spinner("Running 12-case synthetic evaluation suite..."):
        st.session_state["evaluation_summary"] = run_evaluation()

_render_evaluation_section(st.session_state.get("evaluation_summary"))
