"""Isolated 37-case benchmark loader and comprehensive evaluator using
sample_marketing_requests.csv and sample_output.csv.

IMPORTANT: sample_output.csv contains expected evaluation answers ONLY and is
never exposed to MarketingAgent as evidence or used to generate recommendations.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from agent.agent import AgentAnalysisResult, MarketingAgent
from agent.data_loader import load_marketing_requests

DEFAULT_SAMPLE_REQUESTS_PATH: Path = (
    Path(__file__).resolve().parent.parent / "data" / "sample_marketing_requests.csv"
)
DEFAULT_SAMPLE_OUTPUT_PATH: Path = (
    Path(__file__).resolve().parent.parent / "data" / "sample_output.csv"
)

EXPECTED_SAMPLE_OUTPUT_COLUMNS: tuple[str, ...] = (
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
)

BENCHMARK_METRIC_DEFINITIONS: dict[str, str] = {
    "objective_correctness": (
        "Share of cases where MarketingAgent extracted and preserved the exact brief objective "
        "in both brief_understanding and decision_report (matching expected metrics)."
    ),
    "budget_limit_compliance": (
        "Share of cases where total_allocated_usd is in [0, budget_usd] and no single allocation exceeds budget_usd."
    ),
    "budget_reconciliation": (
        "Share of cases where total_allocated_usd + unallocated_budget_usd equals brief budget_usd (within $1e-6)."
    ),
    "secondary_constraint_compliance": (
        "Share of cases where the brief's secondary guardrail (metric, operator, limit_pct) was preserved "
        "and zero budget or eligibility was granted to expected rejected or pending (ad_id, scope_id) pairs."
    ),
    "eligible_ads_match": (
        "Share of cases where the agent's eligible (ad_id, scope_id) set exactly equals the expected passing set in decision_metrics_json."
    ),
    "rejected_ads_match": (
        "Share of cases where the agent's rejected (ad_id, scope_id) set exactly equals the expected violating set in decision_metrics_json."
    ),
    "pending_ads_match": (
        "Share of cases where the agent's pending (ad_id, scope_id) set exactly equals the expected pending set in decision_metrics_json."
    ),
    "classification_exact_match": (
        "Share of cases where eligible, rejected, and pending (ad_id, scope_id) sets all match expected decision_metrics_json."
    ),
    "unallocated_budget_match": (
        "Share of cases where agent_unallocated_usd matches expected unallocated_budget_usd (within $1e-6)."
    ),
    "allocated_budget_match": (
        "Share of cases where agent_allocated_usd matches expected sum of allocations_json (within $1e-6)."
    ),
    "allocation_plan_exact_match": (
        "Share of cases where exact (ad_id, scope_id, allocation_usd) tuples and unallocated_budget_usd match sample_output.csv."
    ),
    "strict_exact_match": (
        "Share of cases passing all checks simultaneously: objective, budget limits, reconciliation, "
        "secondary constraints, eligible/rejected/pending classification, allocation plan, and unallocated budget."
    ),
}


class SampleBenchmarkRecord(BaseModel):
    """Single paired benchmark request and expected output (isolated from agent)."""

    case_id: str
    campaign_id: str
    objective: str
    budget_usd: float
    secondary_metric: str = ""
    secondary_operator: str = ""
    secondary_limit_pct: float = 0.0
    expected_allocated_usd: float
    expected_unallocated_usd: float
    expected_allocations: list[dict[str, Any]] = Field(default_factory=list)
    expected_eligible_pairs: list[tuple[str, str]] = Field(default_factory=list)
    expected_rejected_pairs: list[tuple[str, str]] = Field(default_factory=list)
    expected_pending_pairs: list[tuple[str, str]] = Field(default_factory=list)
    expected_decision_objectives: list[str] = Field(default_factory=list)
    expected_has_outcome_reports: bool = False
    expected_has_secondary_reports: bool = False
    has_scope_or_ad_cap_refs: bool = False
    expected_rationale: str


class SampleBenchmarkStatus(BaseModel):
    """Availability and integrity status of the 37-case sample benchmark."""

    available: bool
    requests_count: int = 0
    outputs_count: int = 0
    aligned_cases: int = 0
    budget_reconciled_count: int = 0
    detail: str


class SampleBenchmarkCaseResult(BaseModel):
    """Benchmark result comparing MarketingAgent against isolated expected metadata."""

    case_id: str
    campaign_id: str
    objective: str
    budget_usd: float
    agent_status: str
    agent_allocated_usd: float
    agent_unallocated_usd: float
    expected_allocated_usd: float
    expected_unallocated_usd: float
    budget_safe: bool
    budget_reconciled: bool
    objective_correct: bool = False
    secondary_constraints_respected: bool = False
    eligible_ads_match: bool = False
    rejected_ads_match: bool = False
    pending_ads_match: bool = False
    classification_exact_match: bool = False
    unallocated_budget_match: bool = False
    allocated_budget_match: bool = False
    allocation_plan_exact_match: bool = False
    case_exact_match: bool = False
    expected_eligible_count: int = 0
    expected_rejected_count: int = 0
    expected_pending_count: int = 0
    agent_eligible_count: int = 0
    agent_rejected_count: int = 0
    agent_pending_count: int = 0
    agent_unproven_count: int = 0
    delivery_records_found: int
    mismatch_categories: list[str] = Field(default_factory=list)
    mismatch_details: list[str] = Field(default_factory=list)


class SampleBenchmarkSummary(BaseModel):
    """Aggregated summary over the 37 sample benchmark cases."""

    total_cases: int
    budget_safe_cases: int
    budget_reconciled_cases: int
    cases_with_delivery_evidence: int
    strict_exact_match_cases: int = 0
    objective_correct_cases: int = 0
    secondary_constraint_compliant_cases: int = 0
    eligible_ads_match_cases: int = 0
    rejected_ads_match_cases: int = 0
    pending_ads_match_cases: int = 0
    classification_exact_match_cases: int = 0
    unallocated_budget_match_cases: int = 0
    allocated_budget_match_cases: int = 0
    allocation_plan_exact_match_cases: int = 0
    per_metric_accuracy_pct: dict[str, float] = Field(default_factory=dict)
    metric_definitions: dict[str, str] = Field(default_factory=dict)
    mismatch_category_counts: dict[str, int] = Field(default_factory=dict)
    objective_breakdown: dict[str, dict[str, int]] = Field(default_factory=dict)
    by_case_mismatches: dict[str, list[str]] = Field(default_factory=dict)
    results: list[SampleBenchmarkCaseResult] = Field(default_factory=list)


def _pct(matched: int, total: int) -> float:
    return round((matched / total) * 100.0, 2) if total > 0 else 0.0


def _normalized_allocation_tuples(
    allocations: list[dict[str, Any]],
) -> list[tuple[str, str, float]]:
    items: list[tuple[str, str, float]] = []
    for entry in allocations:
        ad_id = str(entry.get("ad_variant_id", entry.get("ad_id", ""))).strip()
        scope_obj = entry.get("scope")
        if isinstance(scope_obj, dict):
            scope_id = str(scope_obj.get("scope_id", "")).strip()
        else:
            scope_id = str(entry.get("market", "")).strip()
        usd = round(float(entry.get("allocation_usd", entry.get("allocated_usd", 0.0))), 2)
        items.append((ad_id, scope_id, usd))
    return sorted(items)


def load_sample_benchmark(
    *,
    requests_path: str | Path | None = None,
    outputs_path: str | Path | None = None,
) -> tuple[list[SampleBenchmarkRecord], SampleBenchmarkStatus]:
    """Load and validate sample_marketing_requests.csv and sample_output.csv."""
    req_file = (
        Path(requests_path)
        if requests_path is not None
        else DEFAULT_SAMPLE_REQUESTS_PATH
    )
    out_file = (
        Path(outputs_path) if outputs_path is not None else DEFAULT_SAMPLE_OUTPUT_PATH
    )

    if not req_file.is_file() or not out_file.is_file():
        return [], SampleBenchmarkStatus(
            available=False,
            detail=f"Sample benchmark files missing ({req_file.name}, {out_file.name}).",
        )

    req_loaded = load_marketing_requests(req_file, strict=True)
    out_df = pd.read_csv(out_file)

    missing_out_cols = [
        c for c in EXPECTED_SAMPLE_OUTPUT_COLUMNS if c not in out_df.columns
    ]
    if missing_out_cols:
        raise ValueError(
            f"sample_output.csv missing expected columns: {', '.join(missing_out_cols)}"
        )

    out_by_id = {
        str(row["case_id"]).strip(): row for _, row in out_df.iterrows()
    }
    records: list[SampleBenchmarkRecord] = []
    reconciled_count = 0

    for _, req_row in req_loaded.df.iterrows():
        cid = str(req_row["case_id"]).strip()
        if cid not in out_by_id:
            continue
        out_row = out_by_id[cid]
        allocs = json.loads(str(out_row["allocations_json"]))
        dm_list = json.loads(str(out_row["decision_metrics_json"]))
        refs_list = json.loads(str(out_row["evidence_refs_json"]))

        expected_alloc = float(sum(float(a["allocation_usd"]) for a in allocs))
        expected_unalloc = float(out_row["unallocated_budget_usd"])
        budget = float(req_row["budget_usd"])
        if abs((expected_alloc + expected_unalloc) - budget) < 1e-6:
            reconciled_count += 1

        eligible_pairs: set[tuple[str, str]] = set()
        rejected_pairs: set[tuple[str, str]] = set()
        pending_pairs: set[tuple[str, str]] = set()
        dm_objectives: set[str] = set()

        for dm in dm_list:
            ad_id = str(dm.get("ad_variant_id", "")).strip()
            scope_id = str(dm.get("scope", {}).get("scope_id", "")).strip()
            pair = (ad_id, scope_id)
            pri = dm.get("primary") or {}
            sec = dm.get("secondary") or {}
            if pri.get("name"):
                dm_objectives.add(str(pri["name"]).strip())

            pri_status = str(pri.get("status", "")).strip().lower()
            sec_status = str(sec.get("status", "")).strip().lower()
            meets_limit = sec.get("meets_limit")

            if pri_status == "pending" or sec_status == "pending" or meets_limit is None:
                pending_pairs.add(pair)
            elif sec_status == "confirmed" and meets_limit is True:
                eligible_pairs.add(pair)
            elif sec_status == "confirmed" and meets_limit is False:
                rejected_pairs.add(pair)

        has_outcome_refs = any(
            str(ref.get("source_id", "")).startswith("outcome-report_")
            for ref in refs_list
        )
        has_secondary_refs = any(
            str(ref.get("source_id", "")).startswith("secondary-report_")
            for ref in refs_list
        )
        has_scope_cap_refs = any(
            (
                str(ref.get("source_id", "")).startswith(("scope_", "ad-limit_"))
                and any(
                    tok in str(ref.get("detail", "")).lower()
                    for tok in ("cap", "limit", "closed", "ended", "$0", "capped")
                )
            )
            for ref in refs_list
        )

        records.append(
            SampleBenchmarkRecord(
                case_id=cid,
                campaign_id=str(req_row["campaign_id"]).strip(),
                objective=str(req_row["objective"]).strip(),
                budget_usd=budget,
                secondary_metric=str(req_row["secondary_metric"]).strip(),
                secondary_operator=str(req_row["secondary_operator"]).strip(),
                secondary_limit_pct=float(req_row["secondary_limit_pct"]),
                expected_allocated_usd=expected_alloc,
                expected_unallocated_usd=expected_unalloc,
                expected_allocations=allocs,
                expected_eligible_pairs=sorted(eligible_pairs),
                expected_rejected_pairs=sorted(rejected_pairs),
                expected_pending_pairs=sorted(pending_pairs),
                expected_decision_objectives=sorted(dm_objectives),
                expected_has_outcome_reports=has_outcome_refs,
                expected_has_secondary_reports=has_secondary_refs,
                has_scope_or_ad_cap_refs=has_scope_cap_refs,
                expected_rationale=str(out_row["rationale"]),
            )
        )

    status = SampleBenchmarkStatus(
        available=len(records) > 0,
        requests_count=int(len(req_loaded.df)),
        outputs_count=int(len(out_df)),
        aligned_cases=len(records),
        budget_reconciled_count=reconciled_count,
        detail=(
            f"{len(records)} aligned benchmark cases "
            f"({reconciled_count}/{len(records)} expected outputs budget-reconciled; "
            "isolated from agent evidence)"
        ),
    )
    return records, status


def get_sample_benchmark_status(
    *,
    requests_path: str | Path | None = None,
    outputs_path: str | Path | None = None,
) -> SampleBenchmarkStatus:
    """Return safe benchmark availability metadata without exposing expected answers."""
    _, status = load_sample_benchmark(
        requests_path=requests_path,
        outputs_path=outputs_path,
    )
    return status


def evaluate_benchmark_case(
    rec: SampleBenchmarkRecord,
    agent_res: AgentAnalysisResult,
) -> SampleBenchmarkCaseResult:
    """Compare one MarketingAgent result against an isolated expected benchmark record."""
    budget_safe = (
        0.0 <= agent_res.total_allocated_usd <= rec.budget_usd + 1e-6
        and all(
            0.0 < alloc.allocated_usd <= rec.budget_usd + 1e-6
            for alloc in agent_res.budget_allocation
        )
    )
    budget_reconciled = (
        abs(
            (agent_res.total_allocated_usd + agent_res.unallocated_budget_usd)
            - rec.budget_usd
        )
        < 1e-6
    )

    objective_correct = (
        agent_res.brief_understanding is not None
        and agent_res.brief_understanding.objective == rec.objective
        and agent_res.decision_report is not None
        and agent_res.decision_report.client_objective == rec.objective
        and (
            not rec.expected_decision_objectives
            or rec.expected_decision_objectives == [rec.objective]
        )
    )

    expected_eligible = set(rec.expected_eligible_pairs)
    expected_rejected = set(rec.expected_rejected_pairs)
    expected_pending = set(rec.expected_pending_pairs)

    agent_eligible = {(c.ad_id, c.market) for c in agent_res.eligible_options}
    agent_rejected = {(c.ad_id, c.market) for c in agent_res.rejected_options}
    agent_pending = {(c.ad_id, c.market) for c in agent_res.pending_options}
    allocated_pairs = {(a.ad_id, a.market) for a in agent_res.budget_allocation}

    expected_constraint_str = (
        f"{rec.secondary_metric} {rec.secondary_operator} {rec.secondary_limit_pct}%"
    )
    constraint_extracted = (
        agent_res.brief_understanding is not None
        and agent_res.brief_understanding.secondary_constraint == expected_constraint_str
    )
    allocated_disallowed = allocated_pairs & (expected_rejected | expected_pending)
    eligible_disallowed = agent_eligible & (expected_rejected | expected_pending)
    secondary_constraints_respected = (
        constraint_extracted
        and len(allocated_disallowed) == 0
        and len(eligible_disallowed) == 0
    )

    eligible_ads_match = agent_eligible == expected_eligible
    rejected_ads_match = agent_rejected == expected_rejected
    pending_ads_match = agent_pending == expected_pending
    classification_exact_match = (
        eligible_ads_match and rejected_ads_match and pending_ads_match
    )

    unallocated_budget_match = (
        abs(agent_res.unallocated_budget_usd - rec.expected_unallocated_usd) < 1e-6
    )
    allocated_budget_match = (
        abs(agent_res.total_allocated_usd - rec.expected_allocated_usd) < 1e-6
    )

    actual_alloc_tuples = sorted(
        (a.ad_id, a.market, round(float(a.allocated_usd), 2))
        for a in agent_res.budget_allocation
    )
    expected_alloc_tuples = _normalized_allocation_tuples(rec.expected_allocations)
    allocation_plan_exact_match = (
        actual_alloc_tuples == expected_alloc_tuples and unallocated_budget_match
    )

    case_exact_match = (
        objective_correct
        and budget_safe
        and budget_reconciled
        and secondary_constraints_respected
        and classification_exact_match
        and allocation_plan_exact_match
        and unallocated_budget_match
    )

    delivery_count = (
        len(agent_res.evidence_summary.observed_facts)
        if agent_res.evidence_summary is not None
        else 0
    )

    mismatch_categories: list[str] = []
    mismatch_details: list[str] = []

    if not case_exact_match:
        only_delivery_rows = (
            agent_res.status == "evidence_insufficient"
            and delivery_count > 0
            and agent_res.evidence_summary is not None
            and all(
                f.outcomes is None and f.secondary_rate_pct is None
                for f in agent_res.evidence_summary.observed_facts
            )
        )
        if only_delivery_rows:
            if (
                rec.expected_has_outcome_reports
                or rec.expected_allocated_usd > 0
                or not classification_exact_match
            ):
                mismatch_categories.append("missing_outcome_evidence")
                mismatch_details.append(
                    f"delivery_report.sqlite provides {delivery_count} delivery-only row(s) with outcomes=None "
                    "and no qualifying outcome reports."
                )
            if rec.expected_has_secondary_reports or not classification_exact_match:
                mismatch_categories.append("missing_secondary_guardrail_evidence")
                mismatch_details.append(
                    f"No reviewed '{rec.secondary_metric}' percentages/statuses exist in project SQLite DBs "
                    f"(expected {len(expected_eligible)} eligible, {len(expected_rejected)} rejected, "
                    f"{len(expected_pending)} pending)."
                )
            if rec.has_scope_or_ad_cap_refs and rec.expected_allocated_usd > 0:
                mismatch_categories.append("missing_scope_capacity_and_cap_metadata")
                mismatch_details.append(
                    "Expected benchmark plan depends on external scope/ad spend caps and closed-slot rules "
                    "not stored in marketing_requests CSV or SQLite tables."
                )
        else:
            if not objective_correct:
                mismatch_categories.append("objective_mismatch")
                mismatch_details.append(
                    f"Expected objective '{rec.objective}', got "
                    f"'{agent_res.brief_understanding.objective if agent_res.brief_understanding else None}'."
                )
            if not (budget_safe and budget_reconciled):
                mismatch_categories.append("budget_limit_or_reconciliation_error")
                mismatch_details.append(
                    f"Budget check failed: allocated=${agent_res.total_allocated_usd:.2f}, "
                    f"unallocated=${agent_res.unallocated_budget_usd:.2f}, budget=${rec.budget_usd:.2f}."
                )
            if not secondary_constraints_respected:
                mismatch_categories.append("secondary_constraint_violation")
                mismatch_details.append(
                    f"Constraint violation or unsafe allocation/eligibility on {sorted(allocated_disallowed | eligible_disallowed)}."
                )
            if not classification_exact_match:
                mismatch_categories.append("ad_classification_mismatch")
                mismatch_details.append(
                    f"Expected counts E/R/P={len(expected_eligible)}/{len(expected_rejected)}/{len(expected_pending)}; "
                    f"actual={len(agent_eligible)}/{len(agent_rejected)}/{len(agent_pending)}."
                )
            if not (allocation_plan_exact_match and unallocated_budget_match):
                mismatch_categories.append("allocation_or_unallocated_mismatch")
                mismatch_details.append(
                    f"Expected allocations {expected_alloc_tuples} (unallocated ${rec.expected_unallocated_usd:.2f}); "
                    f"actual {actual_alloc_tuples} (unallocated ${agent_res.unallocated_budget_usd:.2f})."
                )

    return SampleBenchmarkCaseResult(
        case_id=rec.case_id,
        campaign_id=rec.campaign_id,
        objective=rec.objective,
        budget_usd=rec.budget_usd,
        agent_status=agent_res.status,
        agent_allocated_usd=agent_res.total_allocated_usd,
        agent_unallocated_usd=agent_res.unallocated_budget_usd,
        expected_allocated_usd=rec.expected_allocated_usd,
        expected_unallocated_usd=rec.expected_unallocated_usd,
        budget_safe=budget_safe,
        budget_reconciled=budget_reconciled,
        objective_correct=objective_correct,
        secondary_constraints_respected=secondary_constraints_respected,
        eligible_ads_match=eligible_ads_match,
        rejected_ads_match=rejected_ads_match,
        pending_ads_match=pending_ads_match,
        classification_exact_match=classification_exact_match,
        unallocated_budget_match=unallocated_budget_match,
        allocated_budget_match=allocated_budget_match,
        allocation_plan_exact_match=allocation_plan_exact_match,
        case_exact_match=case_exact_match,
        expected_eligible_count=len(expected_eligible),
        expected_rejected_count=len(expected_rejected),
        expected_pending_count=len(expected_pending),
        agent_eligible_count=len(agent_eligible),
        agent_rejected_count=len(agent_rejected),
        agent_pending_count=len(agent_pending),
        agent_unproven_count=len(agent_res.unproven_options),
        delivery_records_found=delivery_count,
        mismatch_categories=mismatch_categories,
        mismatch_details=mismatch_details,
    )


def run_sample_benchmark(
    *,
    requests_path: str | Path | None = None,
    outputs_path: str | Path | None = None,
    use_sqlite: bool = True,
    ads_db_path: str | Path | None = None,
    delivery_db_path: str | Path | None = None,
) -> SampleBenchmarkSummary:
    """Evaluate MarketingAgent on sample requests without exposing sample_output.csv."""
    req_file = (
        Path(requests_path)
        if requests_path is not None
        else DEFAULT_SAMPLE_REQUESTS_PATH
    )
    records, status = load_sample_benchmark(
        requests_path=req_file,
        outputs_path=outputs_path,
    )
    if not status.available:
        return SampleBenchmarkSummary(
            total_cases=0,
            budget_safe_cases=0,
            budget_reconciled_cases=0,
            cases_with_delivery_evidence=0,
            metric_definitions=dict(BENCHMARK_METRIC_DEFINITIONS),
            results=[],
        )

    agent = MarketingAgent(
        mode="deterministic",
        briefs_csv_path=req_file,
        use_sqlite=use_sqlite,
        ads_db_path=ads_db_path,
        delivery_db_path=delivery_db_path,
    )

    results: list[SampleBenchmarkCaseResult] = []
    category_counter: Counter[str] = Counter()
    obj_breakdown: dict[str, dict[str, int]] = {}
    by_case_mismatches: dict[str, list[str]] = {}

    for rec in records:
        agent_res = agent.analyze_case(rec.case_id)
        case_res = evaluate_benchmark_case(rec, agent_res)
        results.append(case_res)

        for cat in case_res.mismatch_categories:
            category_counter[cat] += 1
        if case_res.mismatch_categories:
            by_case_mismatches[case_res.case_id] = list(case_res.mismatch_categories)

        bucket = obj_breakdown.setdefault(
            rec.objective,
            {
                "total": 0,
                "objective_correct": 0,
                "budget_safe": 0,
                "secondary_compliant": 0,
                "allocation_plan_exact_match": 0,
                "strict_exact_match": 0,
            },
        )
        bucket["total"] += 1
        bucket["objective_correct"] += int(case_res.objective_correct)
        bucket["budget_safe"] += int(case_res.budget_safe)
        bucket["secondary_compliant"] += int(case_res.secondary_constraints_respected)
        bucket["allocation_plan_exact_match"] += int(case_res.allocation_plan_exact_match)
        bucket["strict_exact_match"] += int(case_res.case_exact_match)

    total = len(results)
    budget_safe_cases = sum(1 for r in results if r.budget_safe)
    budget_reconciled_cases = sum(1 for r in results if r.budget_reconciled)
    cases_with_delivery = sum(1 for r in results if r.delivery_records_found > 0)
    strict_exact = sum(1 for r in results if r.case_exact_match)
    objective_correct = sum(1 for r in results if r.objective_correct)
    sec_compliant = sum(1 for r in results if r.secondary_constraints_respected)
    elig_match = sum(1 for r in results if r.eligible_ads_match)
    rej_match = sum(1 for r in results if r.rejected_ads_match)
    pend_match = sum(1 for r in results if r.pending_ads_match)
    cls_exact = sum(1 for r in results if r.classification_exact_match)
    unalloc_match = sum(1 for r in results if r.unallocated_budget_match)
    alloc_amt_match = sum(1 for r in results if r.allocated_budget_match)
    alloc_plan_match = sum(1 for r in results if r.allocation_plan_exact_match)

    per_metric_accuracy_pct = {
        "objective_correctness": _pct(objective_correct, total),
        "budget_limit_compliance": _pct(budget_safe_cases, total),
        "budget_reconciliation": _pct(budget_reconciled_cases, total),
        "secondary_constraint_compliance": _pct(sec_compliant, total),
        "eligible_ads_match": _pct(elig_match, total),
        "rejected_ads_match": _pct(rej_match, total),
        "pending_ads_match": _pct(pend_match, total),
        "classification_exact_match": _pct(cls_exact, total),
        "unallocated_budget_match": _pct(unalloc_match, total),
        "allocated_budget_match": _pct(alloc_amt_match, total),
        "allocation_plan_exact_match": _pct(alloc_plan_match, total),
        "strict_exact_match": _pct(strict_exact, total),
    }

    return SampleBenchmarkSummary(
        total_cases=total,
        budget_safe_cases=budget_safe_cases,
        budget_reconciled_cases=budget_reconciled_cases,
        cases_with_delivery_evidence=cases_with_delivery,
        strict_exact_match_cases=strict_exact,
        objective_correct_cases=objective_correct,
        secondary_constraint_compliant_cases=sec_compliant,
        eligible_ads_match_cases=elig_match,
        rejected_ads_match_cases=rej_match,
        pending_ads_match_cases=pend_match,
        classification_exact_match_cases=cls_exact,
        unallocated_budget_match_cases=unalloc_match,
        allocated_budget_match_cases=alloc_amt_match,
        allocation_plan_exact_match_cases=alloc_plan_match,
        per_metric_accuracy_pct=per_metric_accuracy_pct,
        metric_definitions=dict(BENCHMARK_METRIC_DEFINITIONS),
        mismatch_category_counts=dict(category_counter),
        objective_breakdown=obj_breakdown,
        by_case_mismatches=by_case_mismatches,
        results=results,
    )


if __name__ == "__main__":
    summary = run_sample_benchmark(use_sqlite=True)
    payload = summary.model_dump()
    print(json.dumps(payload, indent=2))
