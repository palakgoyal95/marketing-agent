"""Central Marketing AI Agent with tool-calling orchestration and trace logging."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field

from agent.brief_tool import ClientBrief, get_client_brief
from agent.comparison_tool import (
    AdComparisonResult,
    EvidenceReport,
    build_evidence_report,
    compare_ads,
)
from agent.creative_tool import (
    CreativeInspectionResult,
    EvidenceUnavailable as CreativeEvidenceUnavailable,
    inspect_creative,
)
from agent.decision_engine import (
    BudgetAllocation,
    BudgetPlan,
    CandidateEvaluation,
    DecisionReport,
    evaluate_candidates,
    generate_budget_plan,
    generate_decision_report,
    rank_candidates,
)
from agent.llm_provider import (
    GeminiLLMProvider,
    LLMAPIError,
    LLMConfigurationError,
    LLMError,
    LLMInterpretation,
    LLMModelError,
    LLMProvider,
    LLMRateLimitError,
    LLMResponseValidationError,
    LLMStepDecision,
    LLMToolRequest,
    ToolDefinition,
    create_optional_llm_provider,
    load_project_env,
    redact_secrets,
    resolve_optional_llm_provider,
    validate_llm_step_decision,
)
from agent.performance_tool import (
    EvidenceUnavailable as PerfEvidenceUnavailable,
    PerformanceQueryResult,
    query_performance,
)

logger = logging.getLogger(__name__)

AgentStatus = Literal[
    "recommended",
    "partial_allocation",
    "no_eligible_candidates",
    "evidence_insufficient",
    "case_not_found",
    "halted_tool_limit",
]


class BriefUnderstanding(BaseModel):
    """Parsed decision parameters extracted from a ClientBrief."""

    case_id: str
    campaign_id: str
    objective: str
    budget_usd: float
    as_of: str
    decision_deadline: str
    success_event: str
    secondary_constraint: str
    outcome_value_usd: float | None = None
    incentive_cost_usd: float | None = None


class TraceStep(BaseModel):
    """Single step in the agent's tool-calling investigation trace."""

    step_number: int
    tool_called: str
    input_arguments: dict[str, Any] = Field(default_factory=dict)
    result_status: str
    evidence_retrieved: dict[str, Any] = Field(default_factory=dict)
    reason_for_next_action: str


class AgentAnalysisResult(BaseModel):
    """Structured final output returned by MarketingAgent.analyze_case."""

    case_id: str
    status: AgentStatus
    mode: Literal["deterministic", "llm"]
    client_brief: ClientBrief | None = None
    brief_understanding: BriefUnderstanding | None = None
    investigation_trace: list[TraceStep] = Field(default_factory=list)
    tool_calls_used: int = 0
    max_tool_calls: int
    max_tool_calls_reached: bool = False
    evidence_summary: EvidenceReport | None = None
    creative_inspections: list[
        CreativeInspectionResult | CreativeEvidenceUnavailable
    ] = Field(default_factory=list)
    eligible_options: list[CandidateEvaluation] = Field(default_factory=list)
    rejected_options: list[CandidateEvaluation] = Field(default_factory=list)
    unproven_options: list[CandidateEvaluation] = Field(default_factory=list)
    pending_options: list[CandidateEvaluation] = Field(default_factory=list)
    budget_allocation: list[BudgetAllocation] = Field(default_factory=list)
    total_allocated_usd: float = 0.0
    unallocated_budget_usd: float = 0.0
    recommendation: str
    evidence_backed_findings: list[str] = Field(default_factory=list)
    hypotheses_and_open_questions: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)
    fallback_used: bool = False
    fallback_reason: str | None = None
    decision_report: DecisionReport | None = None


class _ToolCallLimitReached(Exception):
    """Internal control-flow signal when max_tool_calls is exhausted."""


def _serialize_arg(value: Any) -> Any:
    """Create a lightweight JSON-friendly summary of tool input arguments."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.DataFrame):
        return f"<DataFrame rows={len(value)} cols={len(value.columns)}>"
    if isinstance(value, BaseModel):
        return f"<{type(value).__name__}>"
    if isinstance(value, list):
        return f"<list len={len(value)}>"
    return value


def _summarize_tool_result(
    tool_name: str,
    result: Any,
) -> tuple[str, dict[str, Any]]:
    """Extract a concise status and non-fabricated evidence summary for tracing."""
    if result is None:
        return "not_found", {"found": False}

    if isinstance(result, (PerfEvidenceUnavailable, CreativeEvidenceUnavailable)):
        return "evidence_unavailable", {
            "status": result.status,
            "reason": result.reason,
        }

    if isinstance(result, ClientBrief):
        return "ok", {
            "case_id": result.case_id,
            "campaign_id": result.campaign_id,
            "objective": result.objective,
            "budget_usd": float(result.budget_usd),
        }

    if isinstance(result, PerformanceQueryResult):
        return "ok", {
            "total_matched": result.total_matched,
            "settled_count": result.summary.settled_count,
            "incomplete_or_pending_count": result.summary.incomplete_or_pending_count,
            "ad_ids": result.summary.unique_ads,
        }

    if isinstance(result, CreativeInspectionResult):
        return result.status, {
            "ad_id": result.ad_id,
            "versions_found": len(result.records),
        }

    if isinstance(result, AdComparisonResult):
        return result.status, {
            "comparable": result.comparable,
            "ranked_ad_ids": result.ranked_ad_ids,
            "source_count": len(result.source_identifiers),
        }

    if isinstance(result, EvidenceReport):
        return result.overall_status, {
            "source_count": len(result.source_identifiers),
            "incomplete_count": len(result.incomplete_or_pending_evidence),
            "incompatibility_count": len(result.incompatibility_reasons),
        }

    if isinstance(result, BudgetPlan):
        return "ok", {
            "budget_usd": result.budget_usd,
            "total_allocated_usd": result.total_allocated_usd,
            "unallocated_budget_usd": result.unallocated_budget_usd,
            "allocations_count": len(result.allocations),
        }

    return "ok", {"tool": tool_name, "type": type(result).__name__}


def _understand_brief(brief: ClientBrief) -> BriefUnderstanding:
    """Extract structured objective, budget, deadline, and constraint metadata."""
    return BriefUnderstanding(
        case_id=brief.case_id,
        campaign_id=brief.campaign_id,
        objective=brief.objective,
        budget_usd=float(brief.budget_usd),
        as_of=brief.as_of,
        decision_deadline=brief.decision_deadline,
        success_event=brief.success_event,
        secondary_constraint=(
            f"{brief.secondary_metric} {brief.secondary_operator} "
            f"{brief.secondary_limit_pct}%"
        ),
        outcome_value_usd=brief.outcome_value_usd,
        incentive_cost_usd=brief.incentive_cost_usd,
    )


def _deduplicate(items: Sequence[str]) -> list[str]:
    """Preserve order while removing duplicate entries."""
    return list(dict.fromkeys(item for item in items if item))


class MarketingAgent:
    """Central orchestrator coordinating brief, evidence, comparison, and decision tools."""

    def __init__(
        self,
        *,
        max_tool_calls: int = 15,
        mode: Literal["deterministic", "llm", "auto"] = "deterministic",
        llm_provider: LLMProvider | None = None,
        fallback_to_deterministic: bool = True,
        briefs_csv_path: str | Path | None = None,
        performance_csv_path: str | Path | None = None,
        creative_csv_path: str | Path | None = None,
        use_sqlite: bool = False,
        ads_db_path: str | Path | None = None,
        delivery_db_path: str | Path | None = None,
    ) -> None:
        if max_tool_calls < 1:
            raise ValueError("max_tool_calls must be >= 1.")

        self.fallback_to_deterministic = fallback_to_deterministic
        self.initial_fallback_reason: str | None = None
        resolved_mode: Literal["deterministic", "llm"]

        if mode == "auto":
            if llm_provider is not None:
                resolved_mode = "llm"
            else:
                auto_provider, init_fallback = resolve_optional_llm_provider()
                if auto_provider is not None:
                    llm_provider = auto_provider
                    resolved_mode = "llm"
                else:
                    resolved_mode = "deterministic"
                    self.initial_fallback_reason = init_fallback or (
                        "No LLM API key configured in environment; running in deterministic mode."
                    )
        elif mode == "llm":
            if llm_provider is None:
                raise ValueError("mode='llm' requires a configured llm_provider.")
            resolved_mode = "llm"
        else:
            resolved_mode = "deterministic"

        self.max_tool_calls = max_tool_calls
        self.mode: Literal["deterministic", "llm"] = resolved_mode
        self.llm_provider = llm_provider
        self.briefs_csv_path = briefs_csv_path
        self.performance_csv_path = performance_csv_path
        self.creative_csv_path = creative_csv_path
        self.use_sqlite = use_sqlite
        self.ads_db_path = ads_db_path
        self.delivery_db_path = delivery_db_path

        self._tools: dict[str, Callable[..., Any]] = {
            "get_client_brief": get_client_brief,
            "query_performance": query_performance,
            "inspect_creative": inspect_creative,
            "compare_ads": compare_ads,
            "build_evidence_report": build_evidence_report,
            "generate_budget_plan": generate_budget_plan,
        }
        self._tool_definitions: list[ToolDefinition] = [
            ToolDefinition(
                name="get_client_brief",
                description="Retrieve a validated client brief by case_id.",
            ),
            ToolDefinition(
                name="query_performance",
                description="Query external performance evidence filtered by campaign, ad, market, and metric.",
            ),
            ToolDefinition(
                name="inspect_creative",
                description="Inspect creative metadata and version history for an ad_id.",
            ),
            ToolDefinition(
                name="compare_ads",
                description="Compare ads using compatible metrics, events, and measurement periods.",
            ),
            ToolDefinition(
                name="build_evidence_report",
                description="Consolidate observed facts, calculated metrics, provenance, and gaps.",
            ),
            ToolDefinition(
                name="generate_budget_plan",
                description="Compute deterministic budget allocations honoring constraints and evidence caps.",
            ),
        ]

    @classmethod
    def from_env(
        cls,
        *,
        max_tool_calls: int = 15,
        env_path: str | Path | None = None,
        briefs_csv_path: str | Path | None = None,
        performance_csv_path: str | Path | None = None,
        creative_csv_path: str | Path | None = None,
        use_sqlite: bool = False,
        ads_db_path: str | Path | None = None,
        delivery_db_path: str | Path | None = None,
    ) -> MarketingAgent:
        """Create an agent using Gemini if configured in .env/env, else deterministic mode."""
        if env_path is not None:
            load_project_env(env_path, override=True)
        return cls(
            max_tool_calls=max_tool_calls,
            mode="auto",
            briefs_csv_path=briefs_csv_path,
            performance_csv_path=performance_csv_path,
            creative_csv_path=creative_csv_path,
            use_sqlite=use_sqlite,
            ads_db_path=ads_db_path,
            delivery_db_path=delivery_db_path,
        )

    @property
    def registered_tools(self) -> dict[str, Callable[..., Any]]:
        """Return a shallow mapping of registered tool names to callables."""
        return dict(self._tools)

    def list_tools(self) -> list[ToolDefinition]:
        """Return metadata for all registered tools."""
        return list(self._tool_definitions)

    def _invoke_tool(
        self,
        tool_name: str,
        trace: list[TraceStep],
        reason_for_next_action: str,
        **kwargs: Any,
    ) -> Any:
        """Execute a registered tool while enforcing max_tool_calls and logging trace."""
        if tool_name not in self._tools:
            raise ValueError(f"Unregistered tool '{tool_name}'.")
        if len(trace) >= self.max_tool_calls:
            raise _ToolCallLimitReached(
                f"Maximum tool-call limit ({self.max_tool_calls}) reached."
            )

        result = self._tools[tool_name](**kwargs)
        result_status, evidence_summary = _summarize_tool_result(tool_name, result)
        serialized_args = {k: _serialize_arg(v) for k, v in kwargs.items() if v is not None}

        trace.append(
            TraceStep(
                step_number=len(trace) + 1,
                tool_called=tool_name,
                input_arguments=serialized_args,
                result_status=result_status,
                evidence_retrieved=evidence_summary,
                reason_for_next_action=reason_for_next_action,
            )
        )
        return result

    def _run_deterministic_investigation(
        self,
        case_id: str,
        *,
        briefs_path: str | Path | None,
        perf_path: str | Path | None,
        perf_data: pd.DataFrame | None,
        creative_path: str | Path | None,
        creative_data: pd.DataFrame | None,
        use_sqlite: bool,
        ads_db_path: str | Path | None,
        delivery_db_path: str | Path | None,
        block_sizes: dict[str, float] | None,
        max_spend_caps: dict[str, float] | None,
    ) -> AgentAnalysisResult:
        """Execute the deterministic investigation pipeline with trace and safety bounds."""
        trace: list[TraceStep] = []
        brief: ClientBrief | None = None
        understanding: BriefUnderstanding | None = None
        perf_result: PerformanceQueryResult | PerfEvidenceUnavailable | None = None
        creative_results: list[
            CreativeInspectionResult | CreativeEvidenceUnavailable
        ] = []
        ad_comparison: AdComparisonResult | None = None
        evidence_report: EvidenceReport | None = None
        budget_plan: BudgetPlan | None = None
        decision_report: DecisionReport | None = None
        max_limit_reached = False

        try:
            brief = self._invoke_tool(
                "get_client_brief",
                trace,
                "Parse brief constraints and query campaign performance evidence.",
                case_id=case_id,
                file_path=briefs_path,
            )
            if brief is None:
                return AgentAnalysisResult(
                    case_id=case_id,
                    status="case_not_found",
                    mode=self.mode,
                    investigation_trace=trace,
                    tool_calls_used=len(trace),
                    max_tool_calls=self.max_tool_calls,
                    recommendation=(
                        f"Case '{case_id}' was not found or is invalid; no budget allocation made."
                    ),
                    missing_information=[
                        f"No client brief matching case_id '{case_id}'."
                    ],
                    next_steps=[
                        "Verify case_id against get_all_case_ids() and re-run analysis."
                    ],
                    fallback_used=self.initial_fallback_reason is not None,
                    fallback_reason=self.initial_fallback_reason,
                )

            understanding = _understand_brief(brief)

            perf_result = self._invoke_tool(
                "query_performance",
                trace,
                "Inspect available creative metadata for campaign ads.",
                campaign_id=brief.campaign_id,
                file_path=perf_path,
                data=perf_data,
                use_sqlite=use_sqlite,
                delivery_db_path=delivery_db_path,
                ads_db_path=ads_db_path,
            )

            ad_ids_to_inspect = (
                perf_result.summary.unique_ads
                if isinstance(perf_result, PerformanceQueryResult)
                and perf_result.summary.unique_ads
                else [brief.campaign_id]
            )
            # Reserve 3 tool calls for compare_ads, build_evidence_report, and generate_budget_plan.
            creative_budget = max(1, self.max_tool_calls - len(trace) - 3)
            for ad_id in ad_ids_to_inspect[:creative_budget]:
                creative_res = self._invoke_tool(
                    "inspect_creative",
                    trace,
                    "Compare ad options using compatible performance evidence.",
                    ad_id=ad_id,
                    file_path=creative_path,
                    data=creative_data,
                    use_sqlite=use_sqlite,
                    ads_db_path=ads_db_path,
                    campaign_id=brief.campaign_id if use_sqlite else None,
                )
                creative_results.append(creative_res)
                if isinstance(creative_res, CreativeEvidenceUnavailable):
                    break

            ad_comparison = self._invoke_tool(
                "compare_ads",
                trace,
                "Build consolidated evidence provenance and gap report.",
                brief=brief,
                performance_records=perf_result,
            )

            evidence_report = self._invoke_tool(
                "build_evidence_report",
                trace,
                "Run deterministic decision engine to compute safe budget plan.",
                brief=brief,
                comparisons=[ad_comparison],
            )

            evaluation = evaluate_candidates(brief, perf_result)
            ranked = rank_candidates(brief, evaluation)
            budget_plan = self._invoke_tool(
                "generate_budget_plan",
                trace,
                "Compile final structured decision report.",
                brief=brief,
                eligible_candidates=ranked,
                block_sizes=block_sizes,
                max_spend_caps=max_spend_caps,
            )
            decision_report = generate_decision_report(brief, budget_plan)

        except _ToolCallLimitReached:
            max_limit_reached = True

        return self._assemble_result(
            case_id=case_id,
            brief=brief,
            understanding=understanding,
            trace=trace,
            max_limit_reached=max_limit_reached,
            creative_results=creative_results,
            evidence_report=evidence_report,
            decision_report=decision_report,
        )

    def _run_llm_investigation(
        self,
        case_id: str,
        *,
        briefs_path: str | Path | None,
        perf_path: str | Path | None,
        perf_data: pd.DataFrame | None,
        creative_path: str | Path | None,
        creative_data: pd.DataFrame | None,
        use_sqlite: bool,
        ads_db_path: str | Path | None,
        delivery_db_path: str | Path | None,
        block_sizes: dict[str, float] | None,
        max_spend_caps: dict[str, float] | None,
    ) -> AgentAnalysisResult:
        """Execute LLM-guided tool selection bounded by max_tool_calls and deterministic engine."""
        assert self.llm_provider is not None

        trace: list[TraceStep] = []
        brief: ClientBrief | None = None
        understanding: BriefUnderstanding | None = None
        perf_result: PerformanceQueryResult | PerfEvidenceUnavailable | None = None
        creative_results: list[
            CreativeInspectionResult | CreativeEvidenceUnavailable
        ] = []
        ad_comparison: AdComparisonResult | None = None
        evidence_report: EvidenceReport | None = None
        llm_interpretation: LLMInterpretation | None = None
        max_limit_reached = False

        try:
            while len(trace) < self.max_tool_calls:
                context: dict[str, Any] = {
                    "has_brief": brief is not None,
                    "campaign_id": brief.campaign_id if brief else None,
                    "question": brief.question if brief else None,
                    "objective": brief.objective if brief else None,
                    "budget_usd": float(brief.budget_usd) if brief else None,
                    "decision_deadline": brief.decision_deadline if brief else None,
                    "secondary_constraint": (
                        understanding.secondary_constraint if understanding else None
                    ),
                    "has_performance": perf_result is not None,
                    "performance_matched_count": (
                        perf_result.total_matched
                        if isinstance(perf_result, PerformanceQueryResult)
                        else 0
                    ),
                    "performance_ad_ids": (
                        perf_result.summary.unique_ads
                        if isinstance(perf_result, PerformanceQueryResult)
                        else []
                    ),
                    "creative_inspected_count": len(creative_results),
                    "has_ad_comparison": ad_comparison is not None,
                    "has_evidence_report": evidence_report is not None,
                }
                step = self.llm_provider.decide_next_step(
                    case_id=case_id,
                    available_tools=self.list_tools(),
                    trace=trace,
                    context=context,
                )
                step = validate_llm_step_decision(step, self.list_tools())
                if step.interpretation is not None:
                    llm_interpretation = step.interpretation
                if step.action == "finalize" or step.tool_request is None:
                    break

                req = step.tool_request
                kwargs = dict(req.arguments)
                if req.tool_name == "get_client_brief":
                    kwargs.setdefault("case_id", case_id)
                    kwargs["file_path"] = briefs_path
                elif req.tool_name == "query_performance" and brief is not None:
                    kwargs.setdefault("campaign_id", brief.campaign_id)
                    if perf_data is not None:
                        kwargs["data"] = perf_data
                    elif perf_path is not None:
                        kwargs["file_path"] = perf_path
                    elif use_sqlite:
                        kwargs["use_sqlite"] = True
                        kwargs["delivery_db_path"] = delivery_db_path
                        kwargs["ads_db_path"] = ads_db_path
                elif req.tool_name == "inspect_creative":
                    if creative_data is not None:
                        kwargs["data"] = creative_data
                    elif creative_path is not None:
                        kwargs["file_path"] = creative_path
                    elif use_sqlite:
                        kwargs["use_sqlite"] = True
                        kwargs["ads_db_path"] = ads_db_path
                        if brief is not None:
                            kwargs["campaign_id"] = brief.campaign_id
                elif req.tool_name == "compare_ads" and brief is not None:
                    kwargs["brief"] = brief
                    kwargs["performance_records"] = perf_result
                elif req.tool_name == "build_evidence_report" and brief is not None:
                    kwargs["brief"] = brief
                    kwargs["comparisons"] = [ad_comparison] if ad_comparison else []
                elif req.tool_name == "generate_budget_plan" and brief is not None:
                    evaluation = evaluate_candidates(brief, perf_result)
                    kwargs["brief"] = brief
                    kwargs["eligible_candidates"] = rank_candidates(brief, evaluation)

                try:
                    out = self._invoke_tool(
                        req.tool_name,
                        trace,
                        req.reason or "LLM-requested investigation step.",
                        **kwargs,
                    )
                except _ToolCallLimitReached:
                    max_limit_reached = True
                    break

                if req.tool_name == "get_client_brief":
                    brief = out
                    if brief is not None:
                        understanding = _understand_brief(brief)
                    else:
                        break
                elif req.tool_name == "query_performance":
                    if (
                        isinstance(perf_result, PerformanceQueryResult)
                        and isinstance(out, PerformanceQueryResult)
                    ):
                        if out.total_matched >= perf_result.total_matched and out.total_matched > 0:
                            perf_result = out
                    else:
                        perf_result = out
                elif req.tool_name == "inspect_creative":
                    creative_results.append(out)
                elif req.tool_name == "compare_ads":
                    ad_comparison = out
                elif req.tool_name == "build_evidence_report":
                    evidence_report = out
            else:
                max_limit_reached = True
        except Exception as exc:
            if not self.fallback_to_deterministic:
                raise
            safe_exc = redact_secrets(str(exc))
            if isinstance(exc, LLMRateLimitError):
                logger.warning(
                    "Gemini 429 rate-limit during case '%s'; falling back to deterministic mode: %s",
                    case_id,
                    safe_exc,
                )
                reason = f"Gemini 429 rate limit exceeded; fell back to deterministic mode ({safe_exc})."
            elif isinstance(exc, LLMModelError):
                logger.warning(
                    "Invalid or unavailable Gemini model during case '%s'; falling back to deterministic mode: %s",
                    case_id,
                    safe_exc,
                )
                reason = f"Invalid or unavailable Gemini model; fell back to deterministic mode ({safe_exc})."
            else:
                logger.warning(
                    "LLM provider error during case '%s'; falling back to deterministic mode: %s",
                    case_id,
                    safe_exc,
                )
                reason = f"LLM provider error; fell back to deterministic mode ({safe_exc})."

            fallback_result = self._run_deterministic_investigation(
                case_id,
                briefs_path=briefs_path,
                perf_path=perf_path,
                perf_data=perf_data,
                creative_path=creative_path,
                creative_data=creative_data,
                use_sqlite=use_sqlite,
                ads_db_path=ads_db_path,
                delivery_db_path=delivery_db_path,
                block_sizes=block_sizes,
                max_spend_caps=max_spend_caps,
            )
            return fallback_result.model_copy(
                update={
                    "mode": "deterministic",
                    "fallback_used": True,
                    "fallback_reason": reason,
                    "missing_information": _deduplicate(
                        [*fallback_result.missing_information, reason]
                    ),
                    "hypotheses_and_open_questions": _deduplicate(
                        [*fallback_result.hypotheses_and_open_questions, reason]
                    ),
                }
            )

        if brief is None:
            return AgentAnalysisResult(
                case_id=case_id,
                status="case_not_found",
                mode=self.mode,
                investigation_trace=trace,
                tool_calls_used=len(trace),
                max_tool_calls=self.max_tool_calls,
                max_tool_calls_reached=max_limit_reached,
                recommendation=(
                    f"Case '{case_id}' was not retrieved; no budget allocation made."
                ),
                missing_information=[f"Client brief for case_id '{case_id}'."],
                next_steps=["Retrieve a valid client brief before running evaluation."],
            )

        decision_report: DecisionReport | None = None
        if not max_limit_reached:
            if evidence_report is None and perf_result is not None:
                if ad_comparison is None:
                    ad_comparison = compare_ads(brief, perf_result)
                evidence_report = build_evidence_report(brief, [ad_comparison])
            evaluation = evaluate_candidates(brief, perf_result)
            ranked = rank_candidates(brief, evaluation)
            plan = generate_budget_plan(
                brief,
                ranked,
                block_sizes=block_sizes,
                max_spend_caps=max_spend_caps,
            )
            decision_report = generate_decision_report(brief, plan)

        return self._assemble_result(
            case_id=case_id,
            brief=brief,
            understanding=understanding,
            trace=trace,
            max_limit_reached=max_limit_reached,
            creative_results=creative_results,
            evidence_report=evidence_report,
            decision_report=decision_report,
            llm_interpretation=llm_interpretation,
        )

    def _assemble_result(
        self,
        *,
        case_id: str,
        brief: ClientBrief | None,
        understanding: BriefUnderstanding | None,
        trace: list[TraceStep],
        max_limit_reached: bool,
        creative_results: list[
            CreativeInspectionResult | CreativeEvidenceUnavailable
        ],
        evidence_report: EvidenceReport | None,
        decision_report: DecisionReport | None,
        llm_interpretation: LLMInterpretation | None = None,
    ) -> AgentAnalysisResult:
        """Assemble the structured AgentAnalysisResult without inventing data."""
        budget_usd = float(brief.budget_usd) if brief is not None else 0.0

        missing_info: list[str] = []
        next_steps: list[str] = []
        evidence_findings: list[str] = []
        hypotheses: list[str] = []

        if self.initial_fallback_reason:
            hypotheses.append(self.initial_fallback_reason)

        for c_res in creative_results:
            if isinstance(c_res, CreativeEvidenceUnavailable):
                missing_info.append(c_res.reason)
            elif isinstance(c_res, CreativeInspectionResult) and c_res.status == "not_found":
                if c_res.message:
                    missing_info.append(c_res.message)

        if evidence_report is not None:
            missing_info.extend(evidence_report.incomplete_or_pending_evidence)
            missing_info.extend(evidence_report.incompatibility_reasons)
            next_steps.extend(evidence_report.recommendations)
            for fact in evidence_report.observed_facts:
                evidence_findings.append(
                    f"[{fact.source_identifier}] spend={fact.spend_usd}, outcomes={fact.outcomes}, secondary_rate_pct={fact.secondary_rate_pct}"
                )
            if evidence_report.next_test_suggestion is not None:
                next_steps.extend(
                    evidence_report.next_test_suggestion.measurement_requirements
                )

        if max_limit_reached:
            missing_info.append(
                f"Investigation halted after reaching max_tool_calls={self.max_tool_calls}."
            )
            next_steps.append(
                "Increase max_tool_calls or narrow candidate scope before retrying."
            )
            return AgentAnalysisResult(
                case_id=case_id,
                status="halted_tool_limit",
                mode=self.mode,
                client_brief=brief,
                brief_understanding=understanding,
                investigation_trace=trace,
                tool_calls_used=len(trace),
                max_tool_calls=self.max_tool_calls,
                max_tool_calls_reached=True,
                evidence_summary=evidence_report,
                creative_inspections=creative_results,
                budget_allocation=[],
                total_allocated_usd=0.0,
                unallocated_budget_usd=budget_usd,
                recommendation=(
                    f"Halted at maximum tool-call limit ({self.max_tool_calls}); "
                    f"${budget_usd:.2f} left unallocated."
                ),
                evidence_backed_findings=_deduplicate(evidence_findings),
                hypotheses_and_open_questions=_deduplicate(hypotheses),
                missing_information=_deduplicate(missing_info),
                next_steps=_deduplicate(next_steps),
                fallback_used=self.initial_fallback_reason is not None,
                fallback_reason=self.initial_fallback_reason,
                decision_report=decision_report,
            )

        assert decision_report is not None
        missing_info.extend(decision_report.assumptions_and_missing_info)
        next_steps.extend(decision_report.what_evidence_could_change_decision)
        hypotheses.extend(decision_report.what_evidence_could_change_decision)
        for alloc in decision_report.recommended_allocations:
            evidence_findings.append(
                f"Allocated ${alloc.allocated_usd:.2f} to {alloc.ad_id} ({alloc.market}) [{alloc.evidence_reference}]."
            )
        if llm_interpretation is not None:
            hypotheses.extend(llm_interpretation.hypotheses_and_open_questions)

        if decision_report.decision_status == "recommended":
            recommendation = (
                f"Allocate ${decision_report.total_allocated_usd:.2f} across "
                f"{len(decision_report.recommended_allocations)} eligible option(s) "
                f"for '{decision_report.client_objective}'."
            )
        elif decision_report.decision_status == "partial_allocation":
            recommendation = (
                f"Allocate ${decision_report.total_allocated_usd:.2f} to supported "
                f"eligible option(s) and leave ${decision_report.unallocated_budget_usd:.2f} unallocated."
            )
        elif decision_report.decision_status == "no_eligible_candidates":
            recommendation = (
                f"Recommend $0.00 allocation; all candidates failed eligibility or "
                f"guardrail checks. ${decision_report.unallocated_budget_usd:.2f} remains unallocated."
            )
        else:
            recommendation = (
                f"Insufficient settled evidence to recommend spend; allocate $0.00 "
                f"and leave ${decision_report.unallocated_budget_usd:.2f} unallocated."
            )

        return AgentAnalysisResult(
            case_id=case_id,
            status=decision_report.decision_status,
            mode=self.mode,
            client_brief=brief,
            brief_understanding=understanding,
            investigation_trace=trace,
            tool_calls_used=len(trace),
            max_tool_calls=self.max_tool_calls,
            max_tool_calls_reached=False,
            evidence_summary=evidence_report,
            creative_inspections=creative_results,
            eligible_options=decision_report.eligible_candidates,
            rejected_options=decision_report.rejected_candidates,
            unproven_options=decision_report.unproven_candidates,
            pending_options=decision_report.pending_candidates,
            budget_allocation=decision_report.recommended_allocations,
            total_allocated_usd=decision_report.total_allocated_usd,
            unallocated_budget_usd=decision_report.unallocated_budget_usd,
            recommendation=recommendation,
            evidence_backed_findings=_deduplicate(evidence_findings),
            hypotheses_and_open_questions=_deduplicate(hypotheses),
            missing_information=_deduplicate(missing_info),
            next_steps=_deduplicate(next_steps),
            fallback_used=self.initial_fallback_reason is not None,
            fallback_reason=self.initial_fallback_reason,
            decision_report=decision_report,
        )

    def analyze_case(
        self,
        case_id: str,
        *,
        briefs_csv_path: str | Path | None = None,
        performance_csv_path: str | Path | None = None,
        performance_data: pd.DataFrame | None = None,
        creative_csv_path: str | Path | None = None,
        creative_data: pd.DataFrame | None = None,
        use_sqlite: bool | None = None,
        ads_db_path: str | Path | None = None,
        delivery_db_path: str | Path | None = None,
        block_sizes: dict[str, float] | None = None,
        max_spend_caps: dict[str, float] | None = None,
    ) -> AgentAnalysisResult:
        """Analyze a marketing request end-to-end using registered tools."""
        resolved_briefs = briefs_csv_path if briefs_csv_path is not None else self.briefs_csv_path
        resolved_perf = (
            performance_csv_path
            if performance_csv_path is not None
            else self.performance_csv_path
        )
        resolved_creative = (
            creative_csv_path
            if creative_csv_path is not None
            else self.creative_csv_path
        )
        resolved_use_sqlite = use_sqlite if use_sqlite is not None else self.use_sqlite
        resolved_ads_db = ads_db_path if ads_db_path is not None else self.ads_db_path
        resolved_delivery_db = (
            delivery_db_path if delivery_db_path is not None else self.delivery_db_path
        )

        if self.mode == "llm":
            return self._run_llm_investigation(
                case_id,
                briefs_path=resolved_briefs,
                perf_path=resolved_perf,
                perf_data=performance_data,
                creative_path=resolved_creative,
                creative_data=creative_data,
                use_sqlite=resolved_use_sqlite,
                ads_db_path=resolved_ads_db,
                delivery_db_path=resolved_delivery_db,
                block_sizes=block_sizes,
                max_spend_caps=max_spend_caps,
            )

        return self._run_deterministic_investigation(
            case_id,
            briefs_path=resolved_briefs,
            perf_path=resolved_perf,
            perf_data=performance_data,
            creative_path=resolved_creative,
            creative_data=creative_data,
            use_sqlite=resolved_use_sqlite,
            ads_db_path=resolved_ads_db,
            delivery_db_path=resolved_delivery_db,
            block_sizes=block_sizes,
            max_spend_caps=max_spend_caps,
        )
