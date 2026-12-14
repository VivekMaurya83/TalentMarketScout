# Talent Market Scout Agent

An evidence-backed talent market intelligence agent built with **LangGraph**, **LangChain**, **Google Gemini**, the **Adzuna Jobs API**, **FastAPI**, and **React + Vite**. It converts natural-language hiring requests into structured, auditable market briefs and interactive dashboard reports grounded in live job postings.

---

## A. Project Introduction

Recruiting teams and hiring managers regularly need quick answers to practical market questions: which employers are hiring for a role in a specific city, what compensation bands are being disclosed, and which technical skills are actually required. Researching job boards manually across multiple title variants, filtering noisy results, normalizing salaries, and separating employer-disclosed pay from modeled estimates is slow and error-prone.

**Talent Market Scout Agent** automates that workflow by combining bounded LLM reasoning with deterministic Python analytics:

- An intake and human-in-the-loop (HITL) clarification loop resolves ambiguous requests (such as `"Engineer, Texas"`) before spending search or model budget.
- Model-driven tool calling searches real job postings through the Adzuna Jobs API within application-enforced geographical, pagination, and HTTP attempt limits.
- Deterministic Python pipelines normalize, deduplicate, classify, and aggregate demand, compensation, and employer metrics, while batched LLM extraction captures skills explicitly present in posting descriptions.
- Every insight, salary recommendation, and directional hiring outlook explicitly states supporting posting counts, confidence levels, and limitations—never claiming that advertised job boards measure total labour-market demand or candidate supply.

---

## B. Key Capabilities

- **Natural-Language Intake & Structured Extraction**: Extracts role, location, country code, currency, optional seniority/work mode, and ambiguity level into validated Pydantic schemas (`HiringRequirements`, `IntakeResult`).
- **Native Human-in-the-Loop Clarification**: Uses LangGraph `interrupt()`, `InMemorySaver`, and `Command(resume=...)` to pause on material ambiguity (up to `MAX_CLARIFICATION_ROUNDS=2`) and resume the exact same checkpointed thread.
- **Model-Driven Job Search & Bounded Broadening**: Binds `@tool("search_job_postings")` to Gemini, keeps geography/constraints locked in Python, paginates results up to configured caps, and runs at most two broadening stages (`SEARCH_MAX_BROADENING_ATTEMPTS=2`) if confirmed matches fall below `SEARCH_MIN_POSTINGS`.
- **Deduplication & Four-Tier Evidence Classification**: Reconciles raw, invalid, duplicate, omitted, and unique postings into **Confirmed match**, **Unverified constraint match** (separately reported as broader market context), **Explicit constraint conflict**, and **Irrelevant** tiers.
- **Deterministic Demand, Employer, & Compensation Analysis**: Computes rolling UTC 7/14/30/60-day recency buckets, conservative employer normalization, and linear-interpolated compensation percentiles (`P25`, `Median`, `P75`) strictly from non-predicted employer-disclosed salaries (`salary_is_predicted=False`).
- **Batched Skill Extraction & Normalization**: Processes relevant descriptions sequentially within character and LLM call budgets (`ANALYSIS_BATCH_SIZE`, `ANALYSIS_MAX_BATCH_INPUT_CHARS`), merges conservative aliases using unique `posting_id` sets, and preserves distinct technologies (`Java` vs `JavaScript`, `C#` vs `C++`, `SQL` vs `MySQL`, `React` vs `React Native`, `AWS` vs `Azure`).
- **Confidence Scoring & Validated Exports**: Scores evidence `High`/`Medium`/`Low` from configurable support and coverage thresholds, generates structured `MarketBrief` JSON and Markdown reports with deterministic fallbacks, and serves them alongside run-level Gemini usage telemetry (`llm_usage`).
- **Interactive React Dashboard & Offline Samples**: Provides live `graph.stream(..., stream_mode="updates")` progress events, inline clarification/resume, Recharts visualizations, downloadable JSON/Markdown exports, and offline viewing/downloading for saved sample reports.

---

## C. System Architecture

External providers (**Google Gemini** and **Adzuna**) never access application state or databases directly. Every external interaction passes through Python-controlled credential, schema, and budget wrappers inside the FastAPI single-worker backend:

![System Architecture](assets/diagrams/system-architecture.png)

Vector & editable sources: [system-architecture.svg](assets/diagrams/system-architecture.svg) | [system-architecture.mmd](assets/diagrams/system-architecture.mmd)

**Separation of responsibilities**:
- **LLM reasoning**: Requirement/ambiguity extraction (`intake_request`), role-title planning (`plan_search`), tool argument selection (`fetch_postings`), per-batch skill extraction from text (`analyse_postings`), and narrative synthesis (`generate_market_brief`).
- **Deterministic Python computation**: Conditional routing, coordinate/location/constraint relevance filtering, duplicate/raw/omitted reconciliation, UTC recency windows, employer alias normalization, percentile compensation math, confidence scoring, evidence ID cross-validation, and secret redaction.

---

## D. LangGraph Workflow

The compiled production graph in [`build_scout_graph()`](backend/app/agent/graph.py) uses a single sequential `ScoutState` (`TypedDict`) with deterministic conditional edges in [`routing.py`](backend/app/agent/routing.py):

![LangGraph Workflow](assets/diagrams/langgraph-workflow.png)

Vector & editable sources: [langgraph-workflow.svg](assets/diagrams/langgraph-workflow.svg) | [langgraph-workflow.mmd](assets/diagrams/langgraph-workflow.mmd)

*(Note: Optional future extensions such as a second search-plan approval pause, `Send`-based parallel batching, or `Store` preference memory are not part of the implemented graph.)*

---

## E. Human-in-the-Loop Implementation

When a request lacks essential information or is materially ambiguous (including standalone generic role nouns such as `"Engineer"` or `"Analyst"` in `GENERIC_STANDALONE_ROLES`), `route_after_intake()` directs execution to `clarify_request`:

1. `clarify_request()` constructs a serializable payload (capped at 3 questions) and calls LangGraph's native `interrupt(interrupt_payload)`.
2. Because `build_scout_graph()` compiles with `InMemorySaver`, the full `ScoutState` checkpoint is stored under the run's isolated `thread_id` (`scout-<uuid>`).
3. `RunManager` detects the live interrupt via `graph.get_state(config).interrupts` and sets the run status to `awaiting_clarification`.
4. When the user answers via `POST /api/runs/{thread_id}/resume`, `RunManager` invokes the same compiled graph with `Command(resume=answers)` on the same `thread_id`.
5. LangGraph replays `clarify_request()` from its entry point (no counters or mutations happen before `interrupt()`), receives the user's answer, appends a `ClarificationRecord` to `clarification_history`, increments `clarification_rounds`, and returns to `intake_request()` while preserving `original_request` and prior requirements.

Actual implementation excerpt from [`backend/app/agent/nodes/clarification.py`](backend/app/agent/nodes/clarification.py):

```python
    interrupt_payload = {
        "type": "clarification",
        "questions": questions,
        "clarification_round": next_round,
        "maximum_clarification_rounds": max_rounds,
    }

    # Never wrap interrupt() in a broad try/except: LangGraph uses GraphInterrupt internally.
    raw_response = interrupt(interrupt_payload)

    normalized_answers = _normalize_user_answers(raw_response, questions)
    ...
    existing_history.append(record.model_dump(mode="json"))
    return {
        "clarification_history": existing_history,
        "clarification_rounds": next_round,
        "needs_clarification": False,
        "questions": [],
        "status": "running",
    }
```

**Example (`samples/engineer_texas`)**: Submitting `"Engineer, Texas"` triggered round 1 clarification asking for the engineering specialty and target Texas city/statewide scope; resuming with `"Software Engineer, Austin, Texas."` updated requirements to `Software Engineer` in `Austin, Texas` (`us`, `USD`) while keeping `original_request: "Engineer, Texas"` intact. See the [Human-in-the-Loop Sequence Diagram](assets/diagrams/hitl-sequence.png) ([SVG](assets/diagrams/hitl-sequence.svg) | [Mermaid source](assets/diagrams/hitl-sequence.mmd)).

---

## F. Agentic Tool Calling

Rather than letting an LLM generate raw HTTP URLs or modify search limits, [`build_search_job_postings_tool()`](backend/app/tools/job_search.py) closes over the validated `SearchPlan`, `Settings`, and mutable per-node HTTP budget buffer:

- **Model-controlled arguments (`JobSearchToolArgs`)**: `title_query`, optional `max_days_old` (clamped in Python to `plan.search_window_days`), and `sort_by` (defaulting to `"relevance"`).
- **Application-locked constraints**: `country_code`, `location`, `title_only=True`, `results_per_page <= 50`, `max_pages <= 5`, and `SEARCH_MAX_HTTP_ATTEMPTS` are strictly enforced in Python—credentials are never exposed to the model.
- **Conversation & provenance**: `fetch_postings()` binds the tool via `GeminiClientManager.invoke_with_tools()`, executes validated tool calls against Adzuna with pagination, returns compact JSON summaries in `ToolMessage` (avoiding flooding LLM context with full job descriptions), and logs every entry in `tool_call_history` with `origin: "model_tool_call"`.
- **Deterministic fallback**: If the LLM fails, hits quota/run budget, or produces no executable tool call after one corrective nudge (`searches_run_this_stage == 0`), Python runs one bounded exact-role/variant fallback query (`origin: "deterministic_fallback"`), explicitly recorded in `tool_call_history` and warnings.

Actual tool definition excerpt from [`backend/app/tools/job_search.py`](backend/app/tools/job_search.py):

```python
    @tool("search_job_postings", args_schema=JobSearchToolArgs)
    def search_job_postings(
        title_query: str,
        max_days_old: Optional[int] = None,
        sort_by: Optional[Literal["relevance", "date", "salary"]] = "relevance",
    ) -> str:
        """Search real job postings on Adzuna for the approved target market."""
        budget_left = int(runtime.get("http_budget_remaining", 0))
        if budget_left <= 0:
            ...
        effective_days = min(max_days_old, plan.search_window_days) if max_days_old is not None else plan.search_window_days
        validated_query = SearchQuery(
            keyword=title_query,
            title_only=True,
            location=plan.location,
            country_code=plan.country_code,
            max_days_old=effective_days,
            page=1,
            results_per_page=min(50, settings.search_results_per_page),
            sort_by=sort_by or "relevance",
        )
```

---

## G. Market Analysis Methodology

### Demand & Reconciliation ([`posting_processor.py`](backend/app/services/posting_processor.py), [`demand_analyzer.py`](backend/app/services/demand_analyzer.py))
- Tracks exact accounting: `raw_retrieved` = `duplicates` + `invalid` + `unique_retained` (with `omitted_by_cap` tracked separately if `SEARCH_MAX_UNIQUE_POSTINGS` is hit); `unique_retained` partitions cleanly into `confirmed`, `unverified_constraints`, `explicit_conflicts`, and `irrelevant`.
- Computes rolling UTC 24-hour cutoffs (`7`, `14`, `30`, and `60` days when broadened) from observation time. When `max_days_old=60` or Adzuna calendar boundaries cause valid-dated postings to fall outside the strict rolling 30x24h UTC cutoff, that discrepancy is preserved monotonically and documented in `evidence_limitations`.
- Normalizes employer names conservatively (NFKC, HTML unescape, whitespace/punctuation trimming, `casefold()`, and explicitly verified aliases such as `CDK` -> `CDK Global`, `J&J Family of Companies` -> `Johnson & Johnson`) while leaving unverified corporate subsidiaries distinct (e.g., `ASML` vs `ASML Holding`).
- Represents **observed active job advertisements only**—never total market demand or candidate supply.

### Four-Tier Relevance Classification ([`posting_processor.py`](backend/app/services/posting_processor.py))
1. **Confirmed match**: Core role, geography (including city aliases like `Bangalore`/`Bengaluru`), and all explicitly requested seniority and work-mode constraints are supported by posting evidence.
2. **Unverified constraint match**: Core role and location match, but one or more requested constraints (such as `senior` or `hybrid`) are undisclosed. Kept strictly separate in `broader_market_context` rather than silently relaxing user constraints or merging into primary metrics.
3. **Explicit constraint conflict**: Posting explicitly contradicts a requested seniority or work-mode constraint (excluded).
4. **Irrelevant**: Core role or location does not match (excluded).

### Compensation Analysis ([`salary_analyzer.py`](backend/app/services/salary_analyzer.py))
- **Employer-disclosed only**: Requires `salary_is_predicted is False`. Postings with `salary_is_predicted=True` or `None` are excluded and counted separately.
- **Currency & period alignment**: Filters to a single reporting currency matching `country_code` (or modal currency), preserves Adzuna annual conventions, converts explicit full-time hourly wages (`2080 hours/year`), and excludes ambiguous hourly/daily or invalid ranges (`min > max`).
- **Percentiles**: Uses range midpoints `(salary_min + salary_max) / 2` (or single reported bound) and linear interpolation (`R-7`) for `median`, `p25`, `p75`, `min_salary`, and `max_salary`. Marks compensation `unavailable` when zero usable disclosed salaries exist.

### Skill Extraction & Normalization ([`analysis.py`](backend/app/agent/nodes/analysis.py), [`skill_analyzer.py`](backend/app/services/skill_analyzer.py))
- Packs eligible descriptions into sequential character- and count-bounded batches (`ANALYSIS_BATCH_SIZE=30`, `ANALYSIS_MAX_BATCH_INPUT_CHARS=60000`, `ANALYSIS_MAX_DESCRIPTION_CHARS=3000`) within `ANALYSIS_MAX_LLM_CALLS=20`.
- Prompts Gemini to extract skills grounded strictly in description text without inferring from titles.
- Aggregates skills via NFKC/case-insensitive normalization and conservative alias mapping over **unions of unique `posting_id`s** (preventing double counting), dividing frequency by `successfully_analysed_postings`.
- Preserves partial analysis results when a batch fails or hits LLM budget, and documents that Adzuna search descriptions are often truncated snippets (100% posting processing coverage does not imply exhaustive skill extraction).

### Confidence Scoring & Hiring Outlook ([`confidence.py`](backend/app/services/confidence.py))
- Default thresholds: **High** (`support >= 50`, `coverage >= 0.70`, no quality issues), **Medium** (`support >= 20`, `coverage >= 0.30`), else **Low**.
- Confidence applies strictly to **observed sample evidence**, never to total labour-market size or hiring probability.
- **Hiring Outlook** (`Favourable` | `Competitive` | `Hard to fill`, always marked `is_provisional=True`) is **never `High`** because job boards do not measure candidate supply, applicant volume, or time-to-fill, and is capped at **`Low`** whenever sample size `< 20` (`confidence_medium_min_support`), minimum posting threshold is unmet, or LLM skill extraction is unavailable.

---

## H. Reliability and Failure Handling

- **Ambiguity & Unsupported Markets**: Generic roles (`GENERIC_STANDALONE_ROLES`) and missing locations trigger clarification up to `MAX_CLARIFICATION_ROUNDS=2`; unresolved essential ambiguity or unsupported Adzuna countries exit cleanly with `needs_input` rather than fabricating queries.
- **Adzuna Resilience (`adzuna.py`)**: Enforces HTTPX request timeouts (`20s`), respects `Retry-After` headers (capped at `10s`) for HTTP `429`/`5xx`, aborts immediately on `401`/`403` auth errors, stops pagination early when total counts or caps are reached, and enforces `SEARCH_MAX_HTTP_ATTEMPTS=30`.
- **Gemini Credential, Retry, & Failover Manager (`llm_manager.py`)**:
  - Parses comma-separated `GOOGLE_API_KEYS` (with `GOOGLE_API_KEY` fallback and SecretStr protection), caches one client per credential and model, and tracks scoped cooldowns across `(credential, project_quota_scope, model)`—without assuming different API keys hold separate quotas.
  - Uses bounded retries (`LLM_MAX_RETRIES=2`), exponential backoff (`2s`–`15s`) + provider `retry in Xs` hints, explicit backup key/fallback-model routing (`LLM_ENABLE_FAILOVER=true`), `LLM_RUN_MAX_CALLS=30` run-level budgets, and safe error redaction (`sanitize_secret_text`).
- **Malformed LLM Output**: Allows at most 1 schema retry on intake, falls back to exact-role `SearchPlan` on planning failure, skips failed batches while retaining completed ones during analysis, and falls back deterministically (`build_deterministic_fallback_narrative`) during report generation.
- **In-Memory Concurrency & Retention (`run_manager.py`)**: Enforces `MAX_CONCURRENT_RUNS=1` (`ThreadPoolExecutor`), thread-safe run state locking, duplicate-resume rejection (`409 Conflict`), and `MAX_RETAINED_RUNS=20` eviction (evicting only terminal runs and purging `InMemorySaver` checkpoint data).

---

## I. Technology Stack

Verified against [`backend/requirements.txt`](backend/requirements.txt) and [`frontend/package.json`](frontend/package.json):

| Layer | Technologies | Responsibility |
| :--- | :--- | :--- |
| **Agent Orchestration** | Python 3.11, `langgraph==1.3.3` | Compiled `StateGraph`, `TypedDict` state, `interrupt()` / `Command(resume=...)`, `InMemorySaver`, `stream_mode="updates"` |
| **LLM Integration** | `langchain==1.6.0`, `langchain-google-genai==4.6.0`, Google Gemini | Structured outputs (`with_structured_output`), model-bound `@tool` calling (`bind_tools`), batched skill extraction & synthesis |
| **Data & Validation** | `pydantic==2.14.4`, `pydantic-settings==2.16.4`, `python-dotenv==1.2.4` | Domain schemas (`HiringRequirements`, `SearchPlan`, `NormalizedJobPosting`, `MarketBrief`), `SecretStr` settings validation |
| **Jobs Provider & HTTP** | Adzuna Jobs API, `httpx==0.29.0` | Country-scoped job search, `title_only` queries, pagination, transient retry handling |
| **Backend API** | `fastapi==0.168.0`, `uvicorn==0.56.0` | Single-worker ASGI app, lifespan graph setup, CORS, run/sample REST endpoints |
| **Frontend UI** | `react==18.3.1`, `vite==7.3.8` (`@vitejs/plugin-react`), `tailwindcss==3.4.17`, `recharts==2.15.0`, `lucide-react==0.469.0` | Intake workspace, live HITL clarification panel, workflow trace, interactive charts, JSON/Markdown downloads |
| **Testing** | `pytest==9.2.0` | Automated unit, mocked LangGraph, failover, and FastAPI `TestClient` suites |

---

## J. Repository Structure

```text
TalentMarketScout/
├── assets/
│   └── diagrams/
│       ├── system-architecture.png      # High-DPI PNG system architecture diagram
│       ├── system-architecture.svg      # Vector system architecture diagram
│       ├── system-architecture.mmd      # Editable Mermaid source
│       ├── langgraph-workflow.png       # High-DPI PNG StateGraph workflow diagram
│       ├── langgraph-workflow.svg       # Vector StateGraph workflow diagram
│       ├── langgraph-workflow.mmd       # Editable Mermaid source
│       ├── hitl-sequence.png            # High-DPI PNG HITL interrupt/resume sequence
│       ├── hitl-sequence.svg            # Vector HITL interrupt/resume sequence
│       └── hitl-sequence.mmd            # Editable Mermaid source
├── backend/
│   ├── app/
│   │   ├── main.py                      # FastAPI app, lifespan compilation, CORS & error handling
│   │   ├── config.py                    # Pydantic Settings, multi-key parsing, search/analysis budgets
│   │   ├── api/
│   │   │   └── routes.py                # /api/health, /api/runs/*, /api/samples/* endpoints
│   │   ├── agent/
│   │   │   ├── state.py                 # ScoutState (TypedDict) & initialization helpers
│   │   │   ├── routing.py               # Deterministic conditional routing functions
│   │   │   ├── graph.py                 # build_intake_graph, build_retrieval_graph, build_scout_graph
│   │   │   └── nodes/                   # intake, clarification, planning, retrieval, processing, broadening, analysis, aggregation, reporting, validation
│   │   ├── prompts/                     # intake, search, analysis, reporting prompt builders
│   │   ├── schemas/                     # hiring, search, posting, analysis, report, api schemas
│   │   ├── services/                    # run_manager, llm, llm_manager, adzuna, posting_processor, demand_analyzer, salary_analyzer, skill_analyzer, confidence, report_exporter
│   │   └── tools/
│   │       └── job_search.py            # @tool("search_job_postings") factory
│   ├── scripts/                         # verify_apis.py, verify_gemini_keys.py, test_graph.py, test_intake.py, test_retrieval.py, test_market_scout.py
│   ├── tests/                           # 13 pytest test modules (85 automated tests)
│   ├── .env.example
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── api/client.js                # REST & attachment download client
│   │   ├── hooks/useScoutRun.js         # Run polling, AbortController, sessionStorage recovery
│   │   ├── utils/formatters.js          # Currency & badge helpers
│   │   ├── components/                  # LayoutShell, IntakeWorkspace, ClarificationPanel, WorkflowProgress, MarketReportDashboard, MethodologyView
│   │   ├── App.jsx
│   │   └── main.jsx
│   ├── .env.example
│   ├── package.json
│   ├── tailwind.config.js
│   └── vite.config.js
├── samples/
│   ├── data_analyst_bangalore/          # Sample A (clear request): report.json & report.md
│   ├── data_analyst_bangalore_partial/  # Preserved quota-limited partial run example
│   └── engineer_texas/                  # Sample B (HITL clarified request): report.json & report.md
├── TECHNICAL_WRITEUP.md                 # Mandatory one-page technical write-up
├── .gitignore
└── README.md
```

---

## K. Local Setup Instructions

### Prerequisites
- Python **3.11** (verified on `3.11.8`)
- Node.js & npm (for React + Vite frontend)
- A Google Gemini API key (`GOOGLE_API_KEY` or `GOOGLE_API_KEYS`) and Adzuna API credentials (`ADZUNA_APP_ID`, `ADZUNA_APP_KEY`)

### 1. Clone the repository
```bash
git clone https://github.com/VivekMaurya83/TalentMarketScout.git
cd TalentMarketScout
```

### 2. Create & activate Python virtual environment + install dependencies

**Windows PowerShell**:
```powershell
python -m venv backend\venv
.\backend\venv\Scripts\Activate.ps1
.\backend\venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

**macOS / Linux**:
```bash
python3 -m venv backend/venv
source backend/venv/bin/activate
python -m pip install -r backend/requirements.txt
```

### 3. Configure environment variables
Copy the templates without committing `.env` files:
- Backend: copy [`backend/.env.example`](backend/.env.example) to `backend/.env` and set `GOOGLE_API_KEYS` (or `GOOGLE_API_KEY`), `GEMINI_MODEL`, optional `GEMINI_FALLBACK_MODEL`, `ADZUNA_APP_ID`, and `ADZUNA_APP_KEY`.
- Frontend: copy [`frontend/.env.example`](frontend/.env.example) to `frontend/.env` (`VITE_API_BASE_URL=http://localhost:8000`).

### 4. Install frontend dependencies
```bash
cd frontend
npm install
cd ..
```

### 5. Run the application locally

**Terminal 1 — FastAPI Backend** (run from `backend/`):
```powershell
Set-Location backend
.\venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000 --workers 1
```
> **Why `--workers 1` is required**: Active run metadata (`RunManager`) and LangGraph conversation checkpoints (`InMemorySaver`) are stored in process memory. Multiple Uvicorn workers would split HTTP status/resume requests across processes that cannot see each other's checkpoints.

**Terminal 2 — React + Vite Frontend** (run from `frontend/`):
```powershell
Set-Location frontend
npm run dev
```

- **Dashboard URL**: `http://localhost:5173`
- **Swagger / OpenAPI Docs**: `http://127.0.0.1:8000/docs`
- **Health Check Endpoint**: `GET http://127.0.0.1:8000/api/health`

### 6. Run automated verification & production build
```powershell
# Backend test suite (mocked, zero live API calls)
.\backend\venv\Scripts\python.exe -m pytest backend\tests -v

# Frontend production bundle check
Set-Location frontend
npm run build
```

---

## L. Environment Configuration

All settings are validated at startup in [`backend/app/config.py`](backend/app/config.py) from `backend/.env` (resolved relative to `backend/`, independent of working directory). See [`backend/.env.example`](backend/.env.example).

| Group | Variable | Required | Default | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Provider Credentials** | `GOOGLE_API_KEYS` / `GOOGLE_API_KEY` | Yes (either) | — | Comma-separated or single `SecretStr` key. Multiple keys under one Google Cloud project still share project quotas. |
| **Provider Credentials** | `GOOGLE_KEY_PROJECT_GROUPS` | No | `None` | Optional quota-scope map (e.g., `primary:proj_a,backup_1:proj_a`) for quota cooldown sharing. |
| **Provider Credentials** | `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`, `ADZUNA_BASE_URL` | Yes (`ID`/`KEY`) | `https://api.adzuna.com/v1/api/jobs` | Stored as `SecretStr` and redacted from logs/errors. |
| **Model Config** | `GEMINI_MODEL`, `GEMINI_FALLBACK_MODEL` | Recommended | Auto-discovered / `None` | Tested configuration: `gemini-3.5-flash-lite` primary + `gemini-3.1-flash-lite` fallback (account availability varies). |
| **Reliability & Budgets** | `LLM_ENABLE_FAILOVER`, `LLM_MAX_RETRIES`, `LLM_RETRY_BASE_DELAY`, `LLM_RETRY_MAX_DELAY`, `LLM_REQUEST_TIMEOUT_SECONDS`, `LLM_TRANSIENT_COOLDOWN_SECONDS`, `LLM_DAILY_QUOTA_COOLDOWN_SECONDS`, `LLM_RUN_MAX_CALLS` | No | `true`, `2`, `2.0`, `15.0`, `30.0`, `30.0`, `3600.0`, `30` | Controls retries, cooldowns, credential failover, and per-run Gemini call ceiling. |
| **Search Config** | `MAX_CLARIFICATION_ROUNDS`, `SEARCH_INITIAL_DAYS`, `SEARCH_MAX_DAYS`, `SEARCH_TARGET_POSTINGS`, `SEARCH_MIN_POSTINGS`, `SEARCH_MAX_UNIQUE_POSTINGS`, `SEARCH_RESULTS_PER_PAGE`, `SEARCH_MAX_TITLE_VARIANTS`, `SEARCH_MAX_BROADENING_ATTEMPTS`, `SEARCH_MAX_HTTP_ATTEMPTS`, `SEARCH_MAX_TOOL_ROUNDS`, `ADZUNA_TIMEOUT_SECONDS`, `ADZUNA_MAX_RETRIES` | No | `2`, `30`, `60`, `250`, `50`, `400`, `50`, `4`, `2`, `30`, `3`, `20.0`, `2` | Validated relationship: `SEARCH_MIN_POSTINGS <= SEARCH_TARGET_POSTINGS <= SEARCH_MAX_UNIQUE_POSTINGS`; `SEARCH_RESULTS_PER_PAGE <= 50`. |
| **Analysis & Confidence** | `ANALYSIS_BATCH_SIZE`, `ANALYSIS_MAX_LLM_CALLS`, `ANALYSIS_MAX_DESCRIPTION_CHARS`, `ANALYSIS_MAX_BATCH_INPUT_CHARS`, `CONFIDENCE_HIGH_MIN_SUPPORT`, `CONFIDENCE_MEDIUM_MIN_SUPPORT`, `CONFIDENCE_HIGH_MIN_COVERAGE`, `CONFIDENCE_MEDIUM_MIN_COVERAGE` | No | `30`, `20`, `3000`, `60000`, `50`, `20`, `0.70`, `0.30` | Governs sequential batch sizing and evidence confidence cutoffs. |
| **Application Config** | `APP_ENV`, `APP_VERSION`, `FRONTEND_ORIGINS`, `MAX_CONCURRENT_RUNS`, `MAX_RETAINED_RUNS`, `MAX_REQUEST_CHARS`, `MAX_CLARIFICATION_CHARS` | No | `development`, `0.5.0`, `http://localhost:5173,http://127.0.0.1:5173`, `1`, `20`, `2000`, `2000` | Enforces explicit CORS origins, concurrency, and input length limits. |
| **Frontend Config** | `VITE_API_BASE_URL` (`frontend/.env`) | No | `http://localhost:8000` | Base URL for browser requests to FastAPI. |

---

## M. API Reference

All routes are defined in [`backend/app/api/routes.py`](backend/app/api/routes.py):

| Method & Path | Query / Body | Behavior & Status Codes |
| :--- | :--- | :--- |
| `GET /api/health` | — | Returns service health, `version`, and `environment` (`200`). |
| `POST /api/runs` | Body: `{"request": "..."}` | Starts background `build_scout_graph()` execution; returns `thread_id` and status (`202`, `422` validation, `429` capacity). |
| `GET /api/runs/{thread_id}` | — | Returns current status, workflow stage, streamed `events`, clarification payload (if interrupted), summaries, `llm_usage`, and `report_ready` (`200`, `404`). |
| `POST /api/runs/{thread_id}/resume` | Body: `{"answers": "..."}` | Resumes a genuinely interrupted thread via `Command(resume=...)` (`202`, `404`, `409` duplicate/invalid state, `422`, `429`). |
| `GET /api/runs/{thread_id}/report` | — | Returns validated `MarketBrief` JSON (`200`, `404`, `409` if not ready). |
| `GET /api/runs/{thread_id}/export` | `?format=json\|markdown` | Downloads report attachment without calling Gemini (`200`, `400`, `404`, `409`). |
| `GET /api/samples` | — | Lists pre-saved sample summaries (`200`). |
| `GET /api/samples/{sample_id}` | — | Returns validated saved sample `MarketBrief` (`200`, `400`, `404`). |
| `GET /api/samples/{sample_id}/export` | `?format=json\|markdown` | Serves pre-saved sample `report.json` or `report.md` directly with traversal validation and secret redaction (`200`, `400`, `404`). |

Example start + resume workflow:
```bash
curl -X POST http://127.0.0.1:8000/api/runs \
  -H "Content-Type: application/json" \
  -d '{"request": "Engineer, Texas"}'

curl -X POST http://127.0.0.1:8000/api/runs/scout-xxxxxxxxxxxx/resume \
  -H "Content-Type: application/json" \
  -d '{"answers": "Software Engineer, Austin, Texas."}'
```

---

## N. Sample Reports

Two mandatory live-verified sample runs (executed using the conservative demo preset `SEARCH_MIN_POSTINGS=15`, `SEARCH_TARGET_POSTINGS=30`, `SEARCH_RESULTS_PER_PAGE=30`, `ANALYSIS_BATCH_SIZE=30`) are included in `samples/`, alongside a preserved partial-analysis example (`samples/data_analyst_bangalore_partial/`):

| Field | Sample A: Clear Request | Sample B: Ambiguous HITL Request |
| :--- | :--- | :--- |
| **Original Request** | `Data Analyst, Bangalore` | `Engineer, Texas` |
| **Clarified Requirements** | `Data Analyst` — `Bangalore` (`in`, `INR`) | `Software Engineer` — `Austin, Texas` (`us`, `USD`) |
| **Clarification Rounds** | `0` | `1` (`"Software Engineer, Austin, Texas."`) |
| **Report ID & Status** | `brief-ee733b3217` (`report_ready`) | `brief-7605b7dee7` (`report_ready`) |
| **Raw / Unique / Confirmed** | `30` / `30` / `30` | `90` / `90` / `24` (`66` irrelevant) |
| **Analysed Postings** | `30 / 30` (`100.0%`) | `24 / 24` (`100.0%`) |
| **Distinct Employers** | `25` (`Medium` demand confidence) | `16` (`Medium` demand confidence) |
| **Usable Disclosed Salaries** | `3 / 30` (`10.0%`) | `12 / 24` (`50.0%`, `12` predicted excluded) |
| **Median Annual Salary** | `INR 1,450,000` (`Low` confidence) | `USD 147,345.75` (`Low` confidence) |
| **Top Observed Skills** | `Business Intelligence` (`4`), `Data Analytics` (`3`), `SQL` (`3`) | `Software Architecture` (`5`), `Debugging` (`4`), `Testing` (`4`) |
| **Hiring Outlook** | `Competitive` (Provisional, `Low`) | `Competitive` (Provisional, `Medium`) |
| **Sample Artifacts** | [report.json](samples/data_analyst_bangalore/report.json) / [report.md](samples/data_analyst_bangalore/report.md) | [report.json](samples/engineer_texas/report.json) / [report.md](samples/engineer_texas/report.md) |

*(Note: Saved samples represent point-in-time Adzuna observations captured on `2026-12-13` and will differ from subsequent live queries.)*

---

## O. Testing and Verification

Verification combines mocked unit/integration automation with live API and browser checks:

- **Automated Backend Suite (`pytest backend/tests -v`)**: **85 automated tests passing** using mocked LLMs and mocked Adzuna payloads (zero external API usage). Covers schemas, conditional routing, generic-role detection, native `interrupt()` / `Command(resume=...)` isolation across threads, tool calling & `ToolMessage` flow, pagination/retries, four-tier relevance filtering, compensation math, skill/employer normalization, Gemini scoped quota/failover/run-budget accounting, and FastAPI endpoints including sample export path-traversal rejection.
- **Live End-to-End Executions**: Both `Data Analyst, Bangalore` and `Engineer, Texas` -> `Software Engineer, Austin, Texas.` ran live against Google Gemini and Adzuna, verifying model-generated `search_job_postings` calls, same-thread HITL pause/resume, and validated JSON/Markdown outputs.
- **Manual Browser Verification**: Verified saved-sample loading and JSON/Markdown attachment downloads, live HITL clarification workflow, constrained hybrid query (`Looking for a senior data analyst in Bangalore, hybrid.` confirming `0` confirmed vs separately reported broader unverified matches), and run-level Gemini usage display.
- **Frontend Production Build (`npm run build`)**: Verified clean Vite production compilation (`2002` modules).

*(These checks validate prototype functionality under assessment conditions and do not represent load testing or production certification.)*

---

## P. Design Decisions and Trade-Offs

- **LangGraph `StateGraph` over ad-hoc scripts**: Makes multi-stage intake, loops, conditional branching, and native human interrupts explicit and inspectable.
- **Single workflow graph over multi-agent delegation**: One sequential `ScoutState` avoids inter-agent handoff overhead, simplifies debugging, and keeps token and HTTP budgets deterministic.
- **Typed `ScoutState` + Pydantic structured output**: Prevents malformed LLM outputs from propagating downstream and keeps checkpoint snapshots inspectable.
- **Deterministic numerical calculations**: Demand, recency, percentiles, coverage, and confidence never rely on LLM arithmetic, eliminating numeric hallucinations.
- **Native `interrupt()` + `InMemorySaver` over UI state emulation**: Preserves true graph pause/resume semantics on a single thread ID while keeping setup database-free for an assessment prototype.
- **Bounded retrieval, sequential batches, & zero DB/auth**: Enforcing explicit ceilings (`SEARCH_MAX_HTTP_ATTEMPTS`, `LLM_RUN_MAX_CALLS`, `ANALYSIS_BATCH_SIZE`) and sequential LLM batching prevents runaway quota exhaustion and keeps single-worker local execution predictable.

---

## Q. Known Limitations and Future Improvements

### Current Limitations
- **In-memory persistence**: `InMemorySaver` checkpoints and `RunManager` records clear on server restart and require single-worker Uvicorn execution (`--workers 1`).
- **No user authentication or multi-tenancy**: Designed strictly for local single-developer or assessment review.
- **Adzuna snippet truncation & partial salary disclosure**: Search result descriptions are often abbreviated summaries, and many postings omit or predict salary data, limiting skill completeness and salary sample size.
- **Directional hiring outlook**: Job postings alone cannot measure candidate supply, applicant quality, or time-to-fill.
- **Sequential batch processing & provider quotas**: Large posting volumes execute sequentially to respect Gemini rate limits; shared Google Cloud project quotas affect backup keys under the same project.

### Future Improvements
- Persistent checkpointer (`SqliteSaver` / `PostgresSaver`) and database-backed run history to enable multi-worker scaling.
- Optional parallel batch analysis using LangGraph `Send` API where provider rate limits permit.
- Optional second `interrupt()` gate for user approval of generated `SearchPlan` queries before Adzuna execution.
- Long-term hiring-team preference persistence via LangGraph `Store`.
- Additional job data connectors (e.g., Greenhouse/Lever/Indeed authorized feeds) and production auth/deployment.

---

## Additional Documentation

- [One-Page Technical Write-Up](TECHNICAL_WRITEUP.md)
- [System Architecture Diagram](assets/diagrams/system-architecture.png) ([SVG](assets/diagrams/system-architecture.svg) | [Mermaid source](assets/diagrams/system-architecture.mmd))
- [LangGraph Workflow Diagram](assets/diagrams/langgraph-workflow.png) ([SVG](assets/diagrams/langgraph-workflow.svg) | [Mermaid source](assets/diagrams/langgraph-workflow.mmd))
- [Human-in-the-Loop Sequence Diagram](assets/diagrams/hitl-sequence.png) ([SVG](assets/diagrams/hitl-sequence.svg) | [Mermaid source](assets/diagrams/hitl-sequence.mmd))
