# Marketing Budget Allocation Agent (`AllocIQ`) — Complete Project Guide

Welcome! This document explains **what this project does, how every piece connects, why it behaves the way it does on real data right now, and how to run and test everything**.

---

## 1. The Core Idea (Plain English)

Imagine a marketing team sends a request like:

> *"We have `$125` left for `campaign_02`. Maximize net value (`net_value`), keep `late_gift_fulfillment_rate <= 6%`, and decide before `2026-12-13`. Which ads should get the money?"*

Most AI tools would hallucinate numbers, treat ad clicks as real sales, or guess a budget split. **This project refuses to guess.**

Its golden rule is:
- **No settled proof + guardrail pass = `$0` spent.**
- Every dollar allocated must be backed by verified data, within budget, compliant with secondary guardrails (like uninstall rate, cancellation rate, or return rate), and reconciled cleanly (`Allocated + Unallocated == Total Budget`).

---

## 2. How the System Works End-to-End

```mermaid
flowchart TD
    UI["Streamlit SaaS Dashboard (app.py + ui_components.py)"] --> Agent["MarketingAgent (agent/agent.py)"]
    Agent -->|"Mode 1: Deterministic"| Tools
    Agent -->|"Mode 2: Auto / LLM (Gemini orchestrates tool order)"| LLM["GeminiLLMProvider (agent/llm_provider.py)"]
    LLM -->|"Only approved tools, max_tool_calls=15"| Tools
    LLM -.->|"On missing key / bad model / 429 rate limit"| Fallback["Safe Deterministic Fallback"]
    Fallback --> Tools

    subgraph Tools["Evidence & Inspection Tools (Read-Only)"]
        Brief["brief_tool.py + data_loader.py\n(marketing_requests.csv)"]
        Perf["performance_tool.py + sqlite_store.py\n(delivery_report.sqlite + ads.sqlite)"]
        Creative["creative_tool.py\n(ads.sqlite or creative CSV)"]
        Compare["comparison_tool.py\n(Facts vs. Calculated vs. Gaps)"]
    end

    Tools --> Engine["Deterministic Decision Engine (agent/decision_engine.py)\nSOURCE OF TRUTH FOR MATH & RULES"]
    Engine --> Result["AgentAnalysisResult\n(Allocations, Trace, Findings, Gaps, Next Steps)"]
    Result --> UI
```

### What Happens Step by Step When You Click **"Analyze case"**

1. **Read the Client Brief (`get_client_brief`)**
   - Loads `data/marketing_requests.csv` (`500` client requests across `30` campaigns) via `agent/data_loader.py` and extracts:
     - `budget_usd` (how much money can be allocated)
     - `objective`: `cost_per_outcome`, `net_value`, or `max_confirmed_outcomes`
     - `success_event` (e.g., `first_fulfilled_attributed_app_order`)
     - `secondary_metric`, `secondary_operator` (`<=`, `>=`, etc.), and `secondary_limit_pct` (the safety guardrail)
     - `as_of` cutoff date and `decision_deadline`

2. **Fetch Performance Evidence (`query_performance`)**
   - Reads `data/delivery_report.sqlite` (`2,155` delivery rows) joined with `data/ads.sqlite` (`221` ads) strictly in **read-only mode** (`?mode=ro`, `PRAGMA query_only = ON`), or loads an optional performance CSV if provided.
   - Preserves `None` / missing values (`video_starts` is missing in `1,252` rows) — **never converts missing data to zero** and **never treats impressions or clicks as confirmed outcomes**.

3. **Inspect Creative Metadata (`inspect_creative`)**
   - Reads ad copy, CTA, creative type, brand, and media paths from `ads.sqlite` (or an optional creative CSV).
   - Reserves tool-call budget (`compare_ads`, `build_evidence_report`, `generate_budget_plan` keep 3 slots out of `max_tool_calls=15`) so campaigns with many ads (such as `campaign_19`) never hit a premature tool halt.

4. **Compare Ads & Build Evidence Provenance (`compare_ads`, `build_evidence_report`)**
   - Strictly separates:
     - **Observed facts** (raw rows with provenance IDs)
     - **Calculated metrics** (only when status is settled and data is complete)
     - **Recommendations / next experiments** (never claims cause-and-effect from simple before-and-after snapshots).
   - Marks evidence as `comparable`, `inconclusive`, `incompatible`, or `evidence_unavailable`.

5. **Run the Deterministic Decision Engine (`agent/decision_engine.py`)**
   - **Gemini is NOT allowed to calculate budgets or override constraints.**
   - `evaluate_candidates()` classifies every record into one of 4 buckets:
     - `eligible` — settled status, `as_of` on or before brief cutoff, matches `success_event`, passes secondary guardrail, positive spend/outcomes.
     - `ineligible` (rejected) — violates secondary guardrail, wrong campaign/event, or post-cutoff date (`> brief.as_of`).
     - `pending` — status is `pending`, `in_progress`, `provisional`, or `unsettled`.
     - `unproven` — missing outcomes, missing guardrail rates, `delivery_only` telemetry, missing `outcome_value_usd` for `net_value`, or differing `as_of` measurement periods.
   - `rank_candidates()` sorts only `eligible` candidates by the client's objective.
   - `generate_budget_plan()` assigns spend strictly up to supported capacity and budget, leaving unsupported funds unallocated.

---

## 3. Why Real Project Data Currently Allocates `$0.00` (`evidence_insufficient`)

When you run cases from `data/marketing_requests.csv` with SQLite enabled, you will notice:
- `status`: `evidence_insufficient`
- `Allocated Budget`: `$0.00`
- `Unallocated Budget`: 100% of the case's budget

**This is intentional and correct behavior, not a bug.** Here is why:
- `data/delivery_report.sqlite` contains **delivery telemetry only**: `impressions`, `clicks`, `interactions`, `video_starts`, and `spend_usd`.
- It does **not** contain:
  1. Confirmed **outcome reports** (`outcome-report_*`: how many orders/downloads/demos actually converted for `success_event`).
  2. Reviewed **secondary guardrail reports** (`secondary-report_*`: uninstall/return/rejection rates).
  3. **Scope capacity / closed-slot limits** (`scope_*`).
  4. **Ad-level spend caps** (`ad-limit_*`).
- Because clicks are not business outcomes, `performance_tool.py` labels SQLite delivery rows as `status="delivery_only"` with `outcomes=None`. The decision engine classifies them as `unproven`, allocates `$0.00`, and explains what settled evidence is needed next.

*(Note: `data/sample_output.csv` contains 37 expected benchmark answers, which are kept strictly isolated for evaluation in `evaluator/sample_benchmark.py` and are **never** fed to `MarketingAgent` as operational evidence.)*

---

## 4. Two Execution Modes: Deterministic vs. Gemini LLM

You can choose the mode in the Streamlit sidebar (**Orchestration & data sources → Orchestration mode**) or in Python:

| Mode | How it works | When it is used |
|---|---|---|
| **Deterministic** | Runs tools in a fixed, offline sequence (`get_client_brief` → `query_performance` → `inspect_creative` → `compare_ads` → `build_evidence_report` → `generate_budget_plan`). Zero API cost. | Default in UI (`MarketingAgent(mode="deterministic")`) |
| **LLM mode (`Auto (env LLM)`)** | Uses `GeminiLLMProvider` (default model `gemini-3.5-flash-lite`, configurable via `GEMINI_MODEL` in `.env` or Streamlit Secrets) to choose approved tools and write `hypotheses_and_open_questions`. Decision math stays 100% deterministic. | When `GEMINI_API_KEY` / `GOOGLE_API_KEY` is configured and mode is `"auto"` or `"llm"` |
| **Deterministic fallback** | If the API key is missing, model config is invalid, model returns `404`, or Gemini hits `429 RESOURCE_EXHAUSTED` rate limits (15 RPM on free tier), the agent logs a redacted warning and automatically completes via the deterministic pipeline. | Automatic safety net (`fallback_used=True`, shown with an amber warning banner in UI) |

Secrets are read from `.env` (loaded via `python-dotenv`, ignored by Git in `.gitignore`), environment variables, or Streamlit Secrets (`st.secrets`), and are automatically redacted (`redact_secrets`) from logs, errors, and UI alerts.

---

## 5. Folder & File Map

### `agent/` — Core Business Logic & Data Access
| File | Responsibility |
|---|---|
| `agent/data_loader.py` | Loads and validates all 13 columns of `marketing_requests.csv` (`ValidationResult`, numeric/non-negative `budget_usd`, duplicate `case_id` detection, `None` preservation). |
| `agent/brief_tool.py` | `get_client_brief()`, `get_all_case_ids()`, `search_cases()`, returning `ClientBrief` Pydantic models. |
| `agent/sqlite_store.py` | Strict read-only SQLite access for `data/ads.sqlite` (`221` ads: `207` `campaign`, `14` `peer`) and `data/delivery_report.sqlite` (`2,155` rows, `0` orphan joins). |
| `agent/evidence_store.py` | **Phase 1 read-only contract & validator** for future `evidence.sqlite` (`scopes`, `outcome_reports`, `secondary_reports`, `ad_limits`), enforcing PKs, composite FKs, half-open `[effective_from, effective_until)` windows, explicit `0` vs `NULL`, and `EvidenceUnavailable` when missing. |
| `agent/performance_tool.py` | Queries external performance CSVs or joined SQLite delivery rows (`query_performance`, `query_delivery_performance`). |
| `agent/creative_tool.py` | Inspects ad creative text, media path status, and version differences (`inspect_creative`, `compare_creative_versions`, `get_creative_history`). |
| `agent/comparison_tool.py` | `compare_ads`, `compare_markets`, `compare_creative_performance`, `build_evidence_report`, `suggest_next_test` (blocks causal overreach). |
| `agent/decision_engine.py` | **Source of truth** for eligibility, secondary constraint operators (`<=`, `>=`, `<`, `>`, `==`, `!=`), ranking, budget allocation, and reconciliation (`DecisionReport`). |
| `agent/llm_provider.py` | Provider-independent `LLMProvider` protocol + `GeminiLLMProvider` (`google-genai`), allowlisted tool-argument validation, 429/404 handling, `.env` + `st.secrets` support, and secret redaction. |
| `agent/agent.py` | Central `MarketingAgent` orchestrator with `analyze_case()`, tool registration, investigation trace, `max_tool_calls` loop limit, and automatic deterministic fallback. |

### `app.py`, `ui_components.py`, `assets/`, `.streamlit/` — SaaS Dashboard UI
| File | Responsibility |
|---|---|
| `.streamlit/config.toml` | Light SaaS workspace theme (`#F8FAFC`/`#FFFFFF`, `#4F46E5` indigo, `#7C3AED` violet, `#10B981` emerald, Inter + JetBrains Mono) and deep navy `[theme.sidebar]` (`#0B1120`). |
| `assets/logo.svg`, `assets/logo_icon.svg` | `AllocIQ · Decision Agent` brand mark rendered via `st.logo`. |
| `ui_components.py` | Reusable UI helpers: top header bar, 5 executive KPI cards, ECharts allocation split & benchmark charts, formatted dataframes, status/execution-mode badges, and confidence indicators. |
| `app.py` | Main Streamlit application connecting the sidebar navigation, case explorer, Executive Overview, Decision Workspace, Evidence Intelligence, and Benchmark Analytics sections without duplicating agent logic. |

### `data/` — Official Datasets (Read-Only)
- `data/marketing_requests.csv`: `500` client decision requests (`30` campaigns; `418` `cost_per_outcome`, `52` `net_value`, `30` `max_confirmed_outcomes`).
- `data/sample_marketing_requests.csv`: `37` sample benchmark requests.
- `data/sample_output.csv`: `37` expected benchmark outputs *(evaluation-only; never read by `MarketingAgent`)*.
- `data/ads.sqlite`: `221` ad metadata rows.
- `data/delivery_report.sqlite`: `2,155` delivery telemetry rows.

### `evaluator/` — Testing & Benchmarks
| File | Purpose |
|---|---|
| `evaluator/evaluation_runner.py` | Runs `12` end-to-end **synthetic** cases (including adversarial edge cases) checking brief retrieval, provenance, constraints, and budget reconciliation. |
| `evaluator/sample_benchmark.py` | Evaluates `MarketingAgent` on the `37` real benchmark cases against `sample_output.csv`, computing `12` metrics and categorizing dataset-gap mismatches (`missing_outcome_evidence: 37`, `missing_secondary_guardrail_evidence: 37`, `missing_scope_capacity_and_cap_metadata: 35`). |
| `evaluator/manual_gemini_check.py` *(also root `manual_gemini_check.py`)* | Manual single-request connectivity test for live Gemini API (excluded from `pytest`). |
| `evaluator/test_*.py` | `12` pytest modules (`114` tests total) covering every loader, tool, decision rule, SQLite constraint, `evidence_store`, LLM error fallback, end-to-end evaluation, and Streamlit `AppTest` UI checks. |

---

## 6. How to Run Everything (PowerShell)

Run all commands from `P:\marketing-agent`:

```powershell
# 1. Launch the SaaS Streamlit dashboard (opens http://localhost:8501)
.\venv\Scripts\streamlit.exe run app.py

# 2. Run all 114 offline unit + UI tests
.\venv\Scripts\python.exe -m pytest -v

# 3. Run the 12-case synthetic end-to-end evaluation suite
.\venv\Scripts\python.exe -m evaluator.evaluation_runner

# 4. Run the 37-case isolated sample benchmark report
.\venv\Scripts\python.exe -m evaluator.sample_benchmark

# 5. Test live Gemini connectivity with 1 real API request
.\venv\Scripts\python.exe -m evaluator.manual_gemini_check
```

---

## 7. Quick Checklist for Inspecting or Extending the Project

1. **Want to see an allocation happen right now without modifying real data?**
   - In the Streamlit sidebar (**Benchmark analytics**), click **Run synthetic evaluation suite** (`12/12` synthetic cases pass with `100.00%` score).
   - Or supply a custom test performance CSV path under **Orchestration & data sources → Performance CSV path (optional)**.
2. **Want Gemini orchestration active in the UI?**
   - Ensure `.env` (or `.streamlit/secrets.toml` on Streamlit Cloud) sets `GEMINI_API_KEY` and `GEMINI_MODEL=gemini-3.5-flash-lite`.
   - Switch **Orchestration mode** in the sidebar to **Auto (env LLM)** and click **Analyze case**.
3. **Whenever you edit backend files (`agent/*.py`, `evaluator/*.py`):**
   - Restart `streamlit run app.py` (`Ctrl+C`, then run again) so Streamlit clears cached Python submodules in `sys.modules` and picks up all new symbols cleanly.
