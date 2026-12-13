# December 2026 Orchestrate campaign planner

This solution reads `dataset/marketing_requests.csv` and the eight supplied SQLite files using `mode=ro` plus `PRAGMA query_only=ON`. It never reads `sample_output.csv` during planning. The optional Gemini provider and the existing deterministic decision engine are included in `agent/`; this scored run uses the deterministic engine and makes no model calls.

## Setup and run

From the challenge repository root, with the official input pack in `dataset/`:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r code\requirements.txt
.\.venv\Scripts\python.exe code\main.py
```

The command writes the actual run to root `output.csv`, scored per-request tool traces to `code/traces/scored_cases.jsonl`, and full-run deterministic audit/usage reports to `code/evaluation/evaluation.md` and `code/evaluation/usage_report.md`. Optional `--requests` and `--output` arguments select alternate paths.

## Evidence and decisions

The runner joins request → case scope → delivery → ad, then follows each delivery ID into outcome, secondary, A/B, and video reports. It filters deliveries and report publication/settlement dates by each request's `as_of`; the latest visible but unsettled report stays pending. Null counts, rates, spend, denominators, and capacity values remain null and do not qualify as zero. A candidate is fundable only when its qualifying event and secondary metric are settled, its secondary operator passes, the campaign ad matches, the scope is eligible, and a dollar cap is available. Spend is capped by request budget, scope cap, and any active ad cap. A non-null fulfillment capacity is translated using that candidate's observed spend per settled outcome and recorded as a capacity note.

Completed A/B comparisons are included only when primary outcomes are settled for each arm by the cutoff. Arm results are descriptive and cite their records; they do not claim causal effects beyond the supplied assignment design/held-fixed fields. Available video segment reports are summarized as observed metrics. Because this workspace lacks the referenced media files, the runner makes no claims about what appears or sounds in them.

The evaluator audits the actual full run for budget reconciliation and records per-case evidence retrieval, candidate statuses, citations, and decision rationale. Its PASS/FAIL is a contract/invariant check, not a ground-truth accuracy score. The supplied brief and media directories are absent from this workspace, so requests and scope records are used where available and this limitation is stated in each rationale. The official `dataset/output.csv` blank header is preserved; the generated output is a separate root file.

## Reproducibility and limits

The decision path is deterministic and uses no randomness, network calls, or LLM calls. For the reported run: 500 requests, 0 model calls, 0 tokens, and $0 model cost. Those are observed usage values, not estimates for a hypothetical LLM run. Results cannot be fully reproduced from `code.zip` alone: provide the official kickoff dataset next to `code/` when running. The copy of `agent/` retains the existing optional Gemini implementation for future use, but it is not used in the scored run.
