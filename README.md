# Marketing Budget Allocation Agent

Evidence-grounded marketing decision agent with deterministic constraint auditing, read-only SQLite ad/delivery integration, tool-calling orchestration, an optional Gemini provider, an end-to-end synthetic & benchmark evaluation framework, and a Streamlit dashboard.

## Data File Requirements

Place the official datasets inside `data/`:

- `data/marketing_requests.csv`: 500 client decision requests (13 required columns).
- `data/ads.sqlite`: Read-only SQLite database (`ads` table, 221 ad metadata records joined via `ad_id` and `campaign_id`).
- `data/delivery_report.sqlite`: Read-only SQLite database (`delivery_report` table, 2,155 delivery rows joined via `ad_id` and `scope_id`).
- `data/sample_marketing_requests.csv`: 37 sample decision requests (isolated benchmark input).
- `data/sample_output.csv`: 37 expected benchmark outputs (isolated evaluation reference only; never exposed to the agent).

All SQLite connections open strictly in read-only mode (`?mode=ro` with `PRAGMA query_only = ON`) so original databases are never modified. Missing values (`video_starts`, `ad_copy`, `cta`, `media_path`, `outcome_value_usd`, `incentive_cost_usd`) are preserved as `None`/`NaN` and never converted to zero.

## Architecture

- `agent/data_loader.py`: Loads and validates `marketing_requests.csv`.
- `agent/brief_tool.py`: Retrieves and filters structured `ClientBrief` records.
- `agent/sqlite_store.py`: Strict read-only SQLite access layer for `ads.sqlite` and `delivery_report.sqlite` with schema, duplicate, and join integrity validation.
- `agent/creative_tool.py`: Inspects creative metadata from optional CSVs or `ads.sqlite`.
- `agent/performance_tool.py`: Queries performance CSVs or joined delivery records from `delivery_report.sqlite` + `ads.sqlite`.
- `agent/comparison_tool.py`: Compares compatible ads, markets, and creative-performance records without causal overreach.
- `agent/decision_engine.py`: Deterministic source of truth for eligibility, secondary constraint enforcement, objective optimization, and budget reconciliation.
- `agent/llm_provider.py`: Provider-independent `LLMProvider` protocol and optional `GeminiLLMProvider` (`google-genai`).
- `agent/agent.py`: Central `MarketingAgent` orchestrator supporting deterministic, `auto`, and `llm` modes with `max_tool_calls` bounds and deterministic fallback.
- `evaluator/evaluation_runner.py` & `evaluator/sample_benchmark.py`: 12-case synthetic suite and 37-case isolated sample benchmark.
- `app.py`: Streamlit marketing decision intelligence dashboard.

## Setup & Running Locally

```powershell
# Install dependencies into virtual environment
.\venv\Scripts\pip.exe install -r requirements.txt

# Run complete pytest suite
.\venv\Scripts\python.exe -m pytest -v

# Run synthetic end-to-end evaluation runner
.\venv\Scripts\python.exe -m evaluator.evaluation_runner

# Launch Streamlit dashboard (no API key required)
.\venv\Scripts\streamlit.exe run app.py
```

## Optional Gemini LLM Configuration

The agent runs in **deterministic mode** by default without requiring any API key. To enable optional Gemini-guided tool selection (`mode="auto"` or `MarketingAgent.from_env()`), configure `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) in environment variables:

```powershell
$env:GEMINI_API_KEY="your-api-key"
```

Optionally override the model via `GEMINI_MODEL` in environment variables or Streamlit Secrets (defaults to `gemini-3.5-flash-lite`)


testingggggggggggggggggggggg
