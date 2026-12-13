"""Evidence-first campaign planner for the December Orchestrate challenge.

All SQLite files are opened read-only. Missing and pending report values remain
missing; only reports visible and settled by each request's as_of date qualify.
"""
from __future__ import annotations

import csv
import json
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any

from agent.brief_tool import ClientBrief
from agent.decision_engine import evaluate_candidates, rank_candidates
from agent.performance_tool import PerformanceRecord

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "dataset"
OUTPUT_HEADER = [
    "case_id", "allocations_json", "unallocated_budget_usd",
    "decision_metrics_json", "creative_recommendations_json",
    "comparisons_json", "evidence_refs_json", "rationale",
]
JSON_COLUMNS = OUTPUT_HEADER[1:7]
DB_TABLES = {
    "ads.sqlite": "ads", "delivery_report.sqlite": "delivery_report",
    "case_scopes.sqlite": "case_scopes", "outcome_reports.sqlite": "outcome_reports",
    "secondary_reports.sqlite": "secondary_reports", "ad_limits.sqlite": "ad_limits",
    "ab_tests.sqlite": "ab_tests", "video_segment_metrics.sqlite": "video_segment_metrics",
}


def _load_table(file_name: str, table: str) -> list[dict[str, Any]]:
    path = DATA / file_name
    if not path.is_file():
        raise FileNotFoundError(path)
    uri = f"file:{path.resolve().as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        return [dict(r) for r in conn.execute(f'SELECT * FROM "{table}"')]


def _date_leq(value: Any, cutoff: str) -> bool:
    return value is not None and str(value)[:10] <= cutoff[:10]


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "eligible"}
    return bool(value)


def _normalize_request(request: dict[str, str]) -> dict[str, Any]:
    cleaned: dict[str, Any] = dict(request)
    for name in ("outcome_value_usd", "incentive_cost_usd"):
        value = cleaned.get(name)
        cleaned[name] = None if value is None or str(value).strip() == "" else float(value)
    for name in ("budget_usd", "secondary_limit_pct"):
        cleaned[name] = float(cleaned[name])
    return cleaned


class OrchestrateAgent:
    def __init__(self) -> None:
        self.ads = {r["ad_id"]: r for r in _load_table("ads.sqlite", "ads")}
        self.scopes = _load_table("case_scopes.sqlite", "case_scopes")
        self.deliveries = _load_table("delivery_report.sqlite", "delivery_report")
        self.outcomes = _load_table("outcome_reports.sqlite", "outcome_reports")
        self.secondary = _load_table("secondary_reports.sqlite", "secondary_reports")
        self.limits = _load_table("ad_limits.sqlite", "ad_limits")
        self.tests = _load_table("ab_tests.sqlite", "ab_tests")
        self.video = _load_table("video_segment_metrics.sqlite", "video_segment_metrics")
        self.scopes_by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.deliveries_by_scope: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.outcomes_by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.secondary_by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.limits_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        self.tests_by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.video_by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in self.scopes:
            self.scopes_by_case[r["case_id"]].append(r)
        for r in self.deliveries:
            self.deliveries_by_scope[r["scope_id"]].append(r)
        for r in self.outcomes:
            self.outcomes_by_delivery[r["delivery_id"]].append(r)
        for r in self.secondary:
            self.secondary_by_delivery[r["delivery_id"]].append(r)
        for r in self.limits:
            self.limits_by_pair[(r["scope_id"], r["ad_id"])].append(r)
        for r in self.tests:
            self.tests_by_delivery[r["delivery_id"]].append(r)
        for r in self.video:
            self.video_by_delivery[r["delivery_id"]].append(r)

    def _latest_report(self, rows: list[dict[str, Any]], cutoff: str, settle_field: str = "settles_on") -> dict[str, Any] | None:
        visible = [r for r in rows if _date_leq(r.get("reported_on"), cutoff)]
        if not visible:
            return None
        visible.sort(key=lambda r: (str(r.get("reported_on") or ""), str(r.get(settle_field) or "")))
        return visible[-1]

    def _primary(self, delivery_ids: list[str], event: str, cutoff: str) -> tuple[float | None, list[dict[str, Any]], str]:
        total = 0.0
        refs: list[dict[str, Any]] = []
        for delivery_id in delivery_ids:
            matching = [r for r in self.outcomes_by_delivery[delivery_id]
                        if r.get("event") == event and r.get("stage") == "outcome"]
            latest = self._latest_report(matching, cutoff)
            if latest is None:
                return None, refs, "missing"
            if not _date_leq(latest.get("settles_on"), cutoff):
                refs.append(latest)
                return None, refs, "pending"
            if latest.get("count") is None:
                refs.append(latest)
                return None, refs, "incomplete"
            total += float(latest["count"])
            refs.append(latest)
        return total, refs, "settled" if delivery_ids else "missing"

    def _guardrail(self, delivery_ids: list[str], metric: str, cutoff: str) -> tuple[float | None, list[dict[str, Any]], str]:
        numer = 0.0
        denom = 0.0
        windows: set[int] = set()
        refs: list[dict[str, Any]] = []
        for delivery_id in delivery_ids:
            matching = [r for r in self.secondary_by_delivery[delivery_id] if r.get("metric") == metric]
            latest = self._latest_report(matching, cutoff)
            if latest is None:
                return None, refs, "missing"
            if not _date_leq(latest.get("settles_on"), cutoff):
                refs.append(latest)
                return None, refs, "pending"
            if latest.get("numerator") is None or latest.get("denominator") in (None, 0):
                return None, refs, "incomplete"
            numer += float(latest["numerator"])
            denom += float(latest["denominator"])
            windows.add(int(latest["window_days"]))
            refs.append(latest)
        if len(windows) > 1:
            return None, refs, "incomparable_windows"
        if denom <= 0:
            return None, refs, "incomplete"
        return 100.0 * numer / denom, refs, "settled"

    def _active_limit(self, scope_id: str, ad_id: str, cutoff: str) -> dict[str, Any] | None:
        eligible = [r for r in self.limits_by_pair[(scope_id, ad_id)]
                    if _date_leq(r.get("reported_on"), cutoff)
                    and _date_leq(r.get("effective_on"), cutoff)]
        if not eligible:
            return None
        eligible.sort(key=lambda r: (str(r.get("effective_on") or ""), str(r.get("reported_on") or "")))
        return eligible[-1]

    def _case_data(self, request: dict[str, str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        case_id, campaign_id, cutoff = request["case_id"], request["campaign_id"], request["as_of"][:10]
        case_scopes = self.scopes_by_case[case_id]
        scope_map = {s["scope_id"]: s for s in case_scopes}
        groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for scope_id, scope in scope_map.items():
            for d in self.deliveries_by_scope[scope_id]:
                ad = self.ads.get(d["ad_id"])
                if not _date_leq(d.get("delivery_date"), cutoff) or ad is None:
                    continue
                if ad.get("ad_source") == "campaign" and ad.get("campaign_id") == campaign_id:
                    groups[(d["ad_id"], scope_id)].append(d)

        candidates: list[dict[str, Any]] = []
        trace_rows: list[dict[str, Any]] = []
        request = _normalize_request(request)
        brief = ClientBrief(**request)
        for (ad_id, scope_id), ds in sorted(groups.items()):
            scope = scope_map[scope_id]
            delivery_ids = [d["delivery_id"] for d in ds]
            spend_values = [d.get("spend_usd") for d in ds]
            spend = sum(float(x) for x in spend_values if x is not None) if all(x is not None for x in spend_values) else None
            outcomes, outcome_refs, primary_status = self._primary(delivery_ids, request["success_event"], cutoff)
            guardrail, secondary_refs, guardrail_status = self._guardrail(delivery_ids, request["secondary_metric"], cutoff)
            record_status = "settled" if primary_status == "settled" and guardrail_status == "settled" else ("pending" if "pending" in (primary_status, guardrail_status) else "incomplete")
            records = [r for r in outcome_refs]
            definitions = {r.get("measurement_definition") for r in records}
            if len(definitions) > 1:
                record_status = "incomplete"
            market = str(scope_id)  # Scope ID is retained here as a stable candidate key.
            perf = PerformanceRecord(
                campaign_id=campaign_id, ad_id=ad_id, market=market,
                metric=request["success_event"], status=record_status,
                spend_usd=spend, outcomes=outcomes,
                secondary_metric=request["secondary_metric"], secondary_rate_pct=guardrail,
                delivery_id=delivery_ids[0] if delivery_ids else None, as_of=cutoff,
                notes="; ".join(sorted(str(v) for v in definitions if v)),
                scope_id=scope_id, ad_source="campaign", brand=self.ads[ad_id].get("brand"),
            )
            judged = evaluate_candidates(brief, [perf]).candidates[0]
            extra_reasons: list[str] = []
            if not _truthy(scope.get("eligible")):
                judged = judged.model_copy(update={"status": "ineligible"})
                extra_reasons.append("Scope is explicitly marked ineligible.")
            if scope.get("max_spend_usd") is None:
                judged = judged.model_copy(update={"status": "unproven"})
                extra_reasons.append("Scope spending cap is missing; safe dollar capacity cannot be established.")
            limit = self._active_limit(scope_id, ad_id, cutoff)
            if limit is not None and limit.get("max_spend_usd") is None:
                judged = judged.model_copy(update={"status": "unproven"})
                extra_reasons.append("Latest active ad limit has no dollar cap.")
            if extra_reasons:
                judged = judged.model_copy(update={"reasons": [*judged.reasons, *extra_reasons]})
            cap_parts = [float(scope["max_spend_usd"])] if scope.get("max_spend_usd") is not None else []
            if limit is not None and limit.get("max_spend_usd") is not None:
                cap_parts.append(float(limit["max_spend_usd"]))
            cap_usd = min(cap_parts) if cap_parts else 0.0
            capacity_note = None
            if limit is not None and limit.get("remaining_capacity") is not None:
                rem = max(0.0, float(limit["remaining_capacity"]))
                if outcomes is None or outcomes <= 0 or spend is None:
                    cap_usd = 0.0
                    capacity_note = "Fulfillment capacity is present but cannot be converted without settled positive outcomes and spend."
                else:
                    # Convert remaining fulfillment units using only this candidate's observed spend per settled outcome.
                    cap_usd = min(cap_usd, rem * spend / outcomes)
                    capacity_note = "Fulfillment cap translated using observed spend per settled outcome."
            candidate = {
                "evaluation": judged, "scope": scope, "scope_id": scope_id,
                "delivery_ids": delivery_ids, "deliveries": ds, "spend": spend,
                "outcomes": outcomes, "outcome_refs": outcome_refs,
                "secondary_refs": secondary_refs, "guardrail": guardrail,
                "primary_status": primary_status, "guardrail_status": guardrail_status,
                "limit": limit, "cap_usd": max(0.0, cap_usd),
                "capacity_note": capacity_note,
            }
            candidates.append(candidate)
            trace_rows.append({
                "candidate": f"{ad_id}/{scope_id}", "ad_id": ad_id, "scope_id": scope_id,
                "status": judged.status,
                "reasons": judged.reasons, "delivery_ids": delivery_ids,
                "outcome_report_ids": [r["report_id"] for r in outcome_refs],
                "secondary_report_ids": [r["report_id"] for r in secondary_refs],
                "primary_status": primary_status, "secondary_status": guardrail_status,
                "scope_eligible": _truthy(scope.get("eligible")),
                "scope_cap_usd": scope.get("max_spend_usd"),
                "supported_cap_usd": max(0.0, cap_usd),
                "secondary_check": judged.secondary_constraint.status if judged.secondary_constraint else "unproven",
                "ad_limit_id": limit.get("limit_id") if limit else None,
                "ad_cap_usd": limit.get("max_spend_usd") if limit else None,
                "ad_limit_reason": limit.get("reason") if limit else None,
                "capacity_note": capacity_note,
            })
        return candidates, trace_rows

    def _comparison_outputs(self, request: dict[str, str], candidate_ids: set[str]) -> list[dict[str, Any]]:
        cutoff, event = request["as_of"][:10], request["success_event"]
        tests: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        for d in self.deliveries:
            if d["delivery_id"] not in candidate_ids or not _date_leq(d.get("delivery_date"), cutoff):
                continue
            for t in self.tests_by_delivery[d["delivery_id"]]:
                if _date_leq(t.get("reported_on"), cutoff):
                    tests[t["comparison_id"]][t["arm_id"]].append({"test": t, "delivery": d})
        result = []
        for comparison_id, arms in sorted(tests.items()):
            arm_results = []
            refs = []
            complete = len(arms) >= 2
            for arm_id, items in sorted(arms.items()):
                ds = [x["delivery"] for x in items]
                outcomes, ores, status = self._primary([d["delivery_id"] for d in ds], event, cutoff)
                spend = sum(float(d["spend_usd"]) for d in ds if d.get("spend_usd") is not None) if all(d.get("spend_usd") is not None for d in ds) else None
                complete = complete and status == "settled" and spend is not None
                testspec = items[0]["test"]
                arm_results.append({"arm_id": arm_id, "outcome_count": outcomes,
                                    "spend_usd": spend,
                                    "cost_per_outcome_usd": round(spend / outcomes, 4) if spend is not None and outcomes and outcomes > 0 else None,
                                    "delivery_ids": [d["delivery_id"] for d in ds],
                                    "assignment_method": testspec.get("assignment_method")})
                refs.extend([r["report_id"] for r in ores])
            if not complete:
                continue
            design_rows = [x["test"] for items in arms.values() for x in items]
            changed = sorted({str(x.get("changed_element")) for x in design_rows if x.get("changed_element")})
            held = sorted({str(x.get("held_fixed")) for x in design_rows if x.get("held_fixed")})
            result.append({"comparison_id": comparison_id, "status": "completed_primary_outcome_evidence",
                           "arms": arm_results, "changed_elements": changed, "held_fixed": held,
                           "interpretation": "Descriptive arm comparison only; causal attribution is limited to the supplied assignment design and recorded held-fixed elements.",
                           "evidence_refs": sorted(set(refs))})
        return result

    def _creative_outputs(self, request: dict[str, str], candidate_ids: set[str]) -> list[dict[str, Any]]:
        cutoff = request["as_of"][:10]
        out = []
        seen: set[tuple[str, str]] = set()
        for d in self.deliveries:
            delivery_id = d["delivery_id"]
            if delivery_id not in candidate_ids or not _date_leq(d.get("delivery_date"), cutoff):
                continue
            ad = self.ads.get(d["ad_id"], {})
            for row in self.video_by_delivery[delivery_id]:
                if not _date_leq(row.get("reported_on"), cutoff):
                    continue
                key = (d["ad_id"], row["segment_report_id"])
                if key in seen:
                    continue
                seen.add(key)
                out.append({"ad_id": d["ad_id"], "recommendation": "Use the observed segment metrics to decide which timestamp window to inspect; the referenced media asset is unavailable here, so no visual or audio claim is made.",
                            "creative_metadata": {"ad_copy": ad.get("ad_copy"), "cta": ad.get("cta")},
                            "segment_start_ms": row.get("segment_start_ms"), "segment_end_ms": row.get("segment_end_ms"),
                            "playbacks_at_start": row.get("playbacks_at_start"), "playbacks_at_end": row.get("playbacks_at_end"),
                            "cta_clicks": row.get("cta_clicks"), "evidence_refs": [row["segment_report_id"], delivery_id, d["ad_id"]]})
        return out[:20]

    def run_case(self, request: dict[str, str]) -> tuple[dict[str, Any], dict[str, Any]]:
        candidates, candidate_trace = self._case_data(request)
        request = _normalize_request(request)
        brief = ClientBrief(**request)
        ranking = rank_candidates(brief, [c["evaluation"] for c in candidates])
        by_key = {(c["evaluation"].ad_id, c["scope_id"]): c for c in candidates}
        budget = float(request["budget_usd"])
        remaining = budget
        allocations = []
        allocated_keys: set[tuple[str, str]] = set()
        for judged in ranking.ranked_candidates:
            scope_id = judged.market
            item = by_key[(judged.ad_id, scope_id)]
            if judged.status != "eligible" or item["cap_usd"] <= 0 or remaining <= 0:
                continue
            amount = round(min(remaining, item["cap_usd"]), 2)
            if amount <= 0:
                continue
            allocations.append({"ad_id": judged.ad_id, "scope_id": scope_id, "allocation_usd": amount,
                                "market": {k: item["scope"].get(k) for k in ("country", "region", "audience", "platform", "channel", "device", "os", "language", "age_band")},
                                "basis": {"historical_spend_usd": item["spend"], "settled_outcomes": item["outcomes"],
                                          "cost_per_outcome_usd": judged.cost_per_outcome,
                                          "secondary_metric": request["secondary_metric"], "secondary_rate_pct": item["guardrail"],
                                          "scope_cap_usd": item["scope"].get("max_spend_usd"),
                                          "ad_limit_id": item["limit"].get("limit_id") if item["limit"] else None,
                                          "ad_cap_usd": item["limit"].get("max_spend_usd") if item["limit"] else None,
                                          "supported_cap_usd": item["cap_usd"],
                                          "capacity_note": item["capacity_note"]},
                                "evidence_refs": [*sorted({r["report_id"] for r in item["outcome_refs"]}),
                                                  *sorted({r["report_id"] for r in item["secondary_refs"]}),
                                                  *item["delivery_ids"], scope_id, judged.ad_id]})
            remaining = round(remaining - amount, 2)
            allocated_keys.add((judged.ad_id, scope_id))
        unallocated = round(max(0.0, budget - sum(a["allocation_usd"] for a in allocations)), 2)
        status = "allocated" if allocations else "evidence_insufficient"
        complete_evidence = [c for c in candidates if c["evaluation"].status == "eligible"]
        decision_metrics = [{"ad_id": c["evaluation"].ad_id, "scope_id": c["scope_id"],
                             "status": c["evaluation"].status,
                             "primary_metric": request["success_event"], "settled_outcomes": c["outcomes"],
                             "historical_spend_usd": c["spend"], "cost_per_outcome_usd": c["evaluation"].cost_per_outcome,
                             "net_value_usd": c["evaluation"].net_value_usd,
                             "secondary_metric": request["secondary_metric"], "secondary_rate_pct": c["guardrail"],
                             "secondary_operator": request["secondary_operator"], "secondary_limit_pct": float(request["secondary_limit_pct"]),
                             "secondary_check": c["evaluation"].secondary_constraint.status if c["evaluation"].secondary_constraint else "unproven",
                             "reasons": c["evaluation"].reasons,
                             "evidence_refs": [*sorted({r["report_id"] for r in c["outcome_refs"]}),
                                               *sorted({r["report_id"] for r in c["secondary_refs"]}), *c["delivery_ids"]]}
                            for c in candidates]
        selected_delivery_ids = {d["delivery_id"] for c in candidates for d in c["deliveries"]}
        comparisons = self._comparison_outputs(request, selected_delivery_ids)
        creatives = self._creative_outputs(request, selected_delivery_ids)
        refs = sorted({ref for a in allocations for ref in a["evidence_refs"]})
        for c in candidates:
            refs.extend(r["report_id"] for r in c["outcome_refs"])
            refs.extend(r["report_id"] for r in c["secondary_refs"])
            refs.extend(c["delivery_ids"])
            refs.extend((c["scope_id"], c["evaluation"].ad_id))
            if c["limit"] is not None:
                refs.append(c["limit"]["limit_id"])
        for comp in comparisons:
            refs.extend(comp["evidence_refs"])
        for creative in creatives:
            refs.extend(creative["evidence_refs"])
        refs = sorted(set(refs))
        if not candidates or not complete_evidence:
            reason = "No candidate has complete, settled primary and secondary evidence that passes the request's scope and guardrail checks by as_of; budget remains unallocated."
        elif not allocations:
            reason = "Eligible historical evidence exists, but no supported positive spending capacity is available under the active scope/ad limits."
        else:
            reason = f"Allocated ${sum(a['allocation_usd'] for a in allocations):.2f} using settled {request['success_event']} evidence and a passing {request['secondary_metric']} guardrail; the rest remains unallocated."
        if not (ROOT / "dataset" / "campaign_briefs").exists():
            reason += " Campaign brief files were not supplied; request fields and scope records were used."
        if not (ROOT / "dataset" / "media").exists():
            reason += " Referenced media assets were unavailable; visual/audio claims were not made."
        row = {"case_id": request["case_id"], "allocations_json": _json(allocations),
               "unallocated_budget_usd": f"{unallocated:.2f}",
               "decision_metrics_json": _json(decision_metrics),
               "creative_recommendations_json": _json(creatives),
               "comparisons_json": _json(comparisons), "evidence_refs_json": _json([{"source_id": r, "supports": "retrieved record or creative evidence used for this decision"} for r in refs]),
               "rationale": reason}
        trace = {"case_id": request["case_id"], "as_of": request["as_of"], "tools": [
            {"tool": "load_request_and_scopes", "request": request["case_id"], "scope_count": len(self.scopes_by_case[request["case_id"]])},
            {"tool": "retrieve_deliveries_ads_reports", "candidate_count": len(candidates), "delivery_count": len(selected_delivery_ids)},
            {"tool": "evaluate_candidates", "ranked_count": len(ranking.ranked_candidates), "eligible_count": len(complete_evidence)},
            {"tool": "inspect_test_and_video_evidence", "comparison_count": len(comparisons), "segment_count": len(creatives)},
            {"tool": "write_plan", "allocation_count": len(allocations), "unallocated_budget_usd": unallocated}],
            "candidates": candidate_trace, "decision": {"status": status, "allocations": allocations, "unallocated_budget_usd": unallocated, "rationale": reason}}
        allocation_total = round(sum(a["allocation_usd"] for a in allocations), 2)
        source_ids = {r["source_id"] for r in json.loads(row["evidence_refs_json"])}
        known_ids = ({s["scope_id"] for s in self.scopes} | set(self.ads)
                     | {d["delivery_id"] for d in self.deliveries}
                     | {r["report_id"] for r in self.outcomes}
                     | {r["report_id"] for r in self.secondary}
                     | {r["limit_id"] for r in self.limits}
                     | {r["comparison_id"] for r in self.tests}
                     | {r["segment_report_id"] for r in self.video})
        cited_ids_resolve = source_ids <= known_ids
        publication_dates_resolve = all(
            _date_leq(report.get("reported_on"), request["as_of"][:10])
            for c in candidate_trace
            for ids, index in ((c["outcome_report_ids"], {r["report_id"]: r for r in self.outcomes}),
                               (c["secondary_report_ids"], {r["report_id"]: r for r in self.secondary}))
            for rid in ids if (report := index.get(rid)) is not None
        )
        candidate_index = {(c["ad_id"], c["scope_id"]): c for c in candidate_trace}
        allocations_supported = all(
            (c := candidate_index.get((a["ad_id"], a["scope_id"]))) is not None
            and c["status"] == "eligible" and c["scope_eligible"]
            and c["primary_status"] == "settled" and c["secondary_status"] == "settled"
            and c["secondary_check"] == "passed"
            and a["allocation_usd"] <= c["supported_cap_usd"] + 0.001
            for a in allocations
        )
        budget_reconciled = abs(budget - allocation_total - unallocated) < 0.011 and allocation_total <= budget + 0.001
        checks = {"budget_reconciled": budget_reconciled,
                  "cited_source_ids_resolve": cited_ids_resolve,
                  "report_publication_dates_within_as_of": publication_dates_resolve,
                  "allocations_have_settled_passing_evidence_and_caps": allocations_supported}
        eval_case = {"case_id": request["case_id"], "status": status,
                     "candidate_count": len(candidates), "eligible_candidate_count": len(complete_evidence),
                     "allocation_count": len(allocations), "allocated_usd": round(budget-unallocated, 2),
                     "unallocated_usd": unallocated, "comparisons_used": len(comparisons),
                     "video_segments_used": len(creatives), "evidence_refs": len(refs),
                     "checks": checks,
                     "verdict": "PASS" if all(checks.values()) else "FAIL",
                     "reason": reason}
        return row, {"trace": trace, "evaluation": eval_case}


def run_full(request_path: Path = DATA / "marketing_requests.csv", output_path: Path = ROOT / "output.csv") -> dict[str, Any]:
    with request_path.open(encoding="utf-8-sig", newline="") as f:
        requests = list(csv.DictReader(f))
    agent = OrchestrateAgent()
    output_rows, evaluations, traces = [], [], []
    for request in requests:
        row, detail = agent.run_case(request)
        output_rows.append(row)
        evaluations.append(detail["evaluation"])
        traces.append(detail["trace"])
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_HEADER, lineterminator="\n")
        writer.writeheader()
        writer.writerows(output_rows)
    trace_dir = ROOT / "code" / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    with (trace_dir / "scored_cases.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for item in traces:
            f.write(_json(item) + "\n")
    eval_dir = ROOT / "code" / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    verdicts = [x["verdict"] for x in evaluations]
    (eval_dir / "evaluation.md").write_text(
        "# Full scored-run evaluation\n\n"
        "This is a deterministic contract/evidence audit of the run that generated the root `output.csv`; it is not a ground-truth accuracy score. Each per-case verdict checks budget reconciliation, resolution of cited source IDs, report publication dates against `as_of`, and (for any allocation) settled primary evidence, a passing secondary guardrail, eligible scope, and active spending caps. Detailed retrieval and decision steps are in `../traces/scored_cases.jsonl`. No `sample_output.csv` values were loaded by the agent.\n\n"
        f"- Requests processed: {len(requests)}\n- Output rows: {len(output_rows)}\n"
        f"- PASS: {verdicts.count('PASS')}\n- FAIL: {verdicts.count('FAIL')}\n"
        f"- Cases with allocations: {sum(x['allocation_count'] > 0 for x in evaluations)}\n"
        f"- Evidence-insufficient cases: {sum(x['status'] == 'evidence_insufficient' for x in evaluations)}\n"
        f"- Total allocated: ${sum(x['allocated_usd'] for x in evaluations):.2f}\n"
        "\n## Per-case verdicts\n\n| case_id | verdict | candidates | eligible | allocations | allocated USD | unallocated USD | comparisons | video segments | evidence refs | reason |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|\n"
        + "\n".join(f"| {x['case_id']} | {x['verdict']} | {x['candidate_count']} | {x['eligible_candidate_count']} | {x['allocation_count']} | {x['allocated_usd']:.2f} | {x['unallocated_usd']:.2f} | {x['comparisons_used']} | {x['video_segments_used']} | {x['evidence_refs']} | {x['reason'].replace('|','/')} |" for x in evaluations)
        + "\n", encoding="utf-8")
    usage = (
        "# Full-run model usage and cost\n\n"
        f"- Requests in output run: {len(requests)}\n"
        "- Providers/models used: none (deterministic local pipeline)\n"
        "- Model calls: 0\n- Input tokens: 0\n- Output tokens: 0\n- Total tokens: 0\n"
        f"- Average tokens per request: 0\n- Estimated cost: $0.00\n- Estimated cost per request: $0.00\n\n"
        "The existing optional Gemini integration is packaged but was not invoked by this run. Zero usage/cost reflects no provider calls; it is not an estimate of a hypothetical LLM run. Full per-case tool traces are in `../traces/scored_cases.jsonl`.\n"
    )
    (eval_dir / "usage_report.md").write_text(usage, encoding="utf-8")
    return {"requests": len(requests), "rows": len(output_rows),
            "allocated_cases": sum(x["allocation_count"] > 0 for x in evaluations),
            "evidence_insufficient": sum(x["status"] == "evidence_insufficient" for x in evaluations),
            "allocated_usd": round(sum(x["allocated_usd"] for x in evaluations), 2),
            "unallocated_usd": round(sum(x["unallocated_usd"] for x in evaluations), 2),
            "evaluation_pass": verdicts.count("PASS"), "evaluation_fail": verdicts.count("FAIL"),
            "comparison_count": sum(x["comparisons_used"] for x in evaluations),
            "video_segment_count": sum(x["video_segments_used"] for x in evaluations)}
