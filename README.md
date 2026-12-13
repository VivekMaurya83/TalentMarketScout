# Talent Market Scout Agent

An evidence-backed talent market intelligence agent built with **LangGraph**, **LangChain**, **Google Gemini**, the **Adzuna Jobs API**, **FastAPI**, and **React + Vite**. It converts natural-language hiring requests into interactive visual intelligence dashboards and downloadable JSON/Markdown reports backed by real job postings.

> **Status: Phase 5 (FastAPI Integration & React Dashboard)**  
> Builds on Phases 1–4 (LangGraph HITL workflow, model-driven Adzuna retrieval, multi-key Gemini failover, batch LLM skill extraction, deterministic analytics, and evidence validation) with a single-worker FastAPI service, native `graph.stream()` progress tracking, interactive clarification/resume, React + Vite dark-navy dashboard, Recharts visualizations, JSON/Markdown exports, and saved sample report viewing.

---

## Technology Stack

- **Backend**: Python 3.11 (`backend/venv`), FastAPI, Uvicorn (single worker), Pydantic v2 + Pydantic Settings
- **Agent Orchestration**: LangGraph (`langgraph==1.3.3` with `StateGraph`, `interrupt()`, `Command(resume=...)`, `InMemorySaver`, `stream_mode="updates"`)
- **LLM Integration**: LangChain (`langchain==1.6.0`, `langchain-google-genai==4.6.0`) + Google Gemini (active non-deprecated Flash/efficient models such as `gemini-3.5-flash-lite`, `gemini-3.6-flash`, `gemini-4-hydrogen`, `gemini-3.8-flash` with verified fallback)
- **Jobs Data Provider**: Adzuna REST API via `httpx`
- **Frontend**: React 18 (JavaScript + JSX), Vite, Tailwind CSS v3, Recharts, Lucide React
- **Testing**: `pytest` (mocked backend unit, LangGraph HITL, & FastAPI `TestClient` suites)

---

## Project Structure

```text
TalentMarketScout/
├── backend/
│   ├── app/
│   │   ├── main.py                        # FastAPI app, lifespan graph initialization, CORS & error handlers
│   │   ├── config.py                      # Settings, multi-key parsing, search/analysis/API budgets
│   │   ├── api/
│   │   │   ├── __init__.py
│   │   │   └── routes.py                  # /api/health, /api/runs, /resume, /report, /export, /samples
│   │   ├── agent/
│   │   │   ├── state.py                   # ScoutState (TypedDict) & state helpers
│   │   │   ├── routing.py                 # Deterministic intake, retrieval, & analysis routing
│   │   │   ├── graph.py                   # build_intake_graph, build_retrieval_graph, build_scout_graph
│   │   │   └── nodes/                     # intake, clarification, planning, retrieval, processing, broadening, analysis, aggregation, reporting, validation
│   │   ├── prompts/                       # intake, search, analysis, reporting prompts
│   │   ├── schemas/
│   │   │   ├── api.py                     # FastAPI request/response & SSE/progress schemas
│   │   │   ├── hiring.py                  # HiringRequirements, IntakeResult, ClarificationRecord
│   │   │   ├── search.py                  # SearchPlan, SearchQuery, SearchExecutionRecord
│   │   │   ├── posting.py                 # NormalizedJobPosting
│   │   │   ├── analysis.py                # PostingAnalysis, DemandMetrics, CompensationMetrics, SkillMetrics, MarketMetrics
│   │   │   └── report.py                  # MarketBrief, MarketInsight, HiringRecommendations, HiringOutlook, RunNotes
│   │   ├── services/
│   │   │   ├── run_manager.py             # Thread-safe in-memory run registry + ThreadPoolExecutor + graph.stream()
│   │   │   ├── llm.py & llm_manager.py    # Cached Gemini discovery, multi-key client cache & failover
│   │   │   ├── adzuna.py                  # HTTPX Adzuna client (title_only, pagination, retries)
│   │   │   ├── posting_processor.py       # Normalization, deduplication, deterministic relevance filter
│   │   │   ├── demand_analyzer.py         # UTC recency & employer demand analytics
│   │   │   ├── salary_analyzer.py         # Disclosed salary filtering & linear-percentile analytics
│   │   │   ├── skill_analyzer.py          # Conservative alias normalization & skill aggregation
│   │   │   ├── confidence.py              # Configurable evidence-based High/Medium/Low tags
│   │   │   └── report_exporter.py         # JSON & Markdown report renderers + export_report node
│   │   └── tools/
│   │       └── job_search.py              # @tool search_job_postings factory
│   ├── scripts/                           # CLI scripts (test_graph, verify_apis, test_intake, test_retrieval, test_market_scout)
│   ├── tests/                             # Deterministic pytest unit, graph, & FastAPI integration suites
│   ├── .env.example
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── api/client.js                  # Centralized HTTP client & file download helper
│   │   ├── hooks/useScoutRun.js           # Polling, AbortController, stale-response guard & sessionStorage recovery
│   │   ├── utils/formatters.js            # en-IN / en-US currency formatting & status helpers
│   │   ├── components/                    # LayoutShell, IntakeWorkspace, ClarificationPanel, WorkflowProgress, MarketReportDashboard, MethodologyView
│   │   ├── App.jsx
│   │   └── main.jsx
│   ├── .env.example
│   ├── package.json
│   ├── tailwind.config.js
│   └── vite.config.js
├── samples/
│   ├── data_analyst_bangalore/            # Primary Bangalore sample
│   ├── data_analyst_bangalore_partial/    # Genuine quota-limited Bangalore run (0/63 skills analysed)
│   └── engineer_texas/                    # Live clarified Austin run
├── .gitignore
└── README.md
```

---

## Setup & Environment Configuration

### 1. Backend Environment (`backend/.env`)

Copy [backend/.env.example](file:///d:/Random/Plans/Joveo/TalentMarketScout/backend/.env.example) to `backend/.env` and populate your provider keys:

- `GOOGLE_API_KEYS=key1,key2` (or single `GOOGLE_API_KEY=...`)
- `GEMINI_MODEL=gemini-3.8-flash` (plus optional verified `GEMINI_FALLBACK_MODEL`)
- `ADZUNA_APP_ID=...` and `ADZUNA_APP_KEY=...`
- **FastAPI settings**:
  - `APP_ENV=development`
  - `FRONTEND_ORIGINS=http://localhost:5173,http://127.0.0.1:5173`
  - `MAX_CONCURRENT_RUNS=1`
  - `MAX_RETAINED_RUNS=20`
  - `MAX_REQUEST_CHARS=2000`
  - `MAX_CLARIFICATION_CHARS=2000`
- **Optional low-quota Demo Configuration** (documented in `backend/.env.example`, disabled by default):
  ```dotenv
  SEARCH_MIN_POSTINGS=15
  SEARCH_TARGET_POSTINGS=30
  SEARCH_RESULTS_PER_PAGE=30
  ANALYSIS_BATCH_SIZE=30
  ```

### 2. Frontend Environment (`frontend/.env`)

Copy [frontend/.env.example](file:///d:/Random/Plans/Joveo/TalentMarketScout/frontend/.env.example) to `frontend/.env` if needed (defaults to `http://localhost:8000`):

```dotenv
VITE_API_BASE_URL=http://localhost:8000
```

> **Credential Boundary**: Gemini and Adzuna keys stay strictly in `backend/.env`. Never place provider credentials in `VITE_*` variables.

---

## Running the Application (Windows PowerShell)

### Start FastAPI Backend (Single Worker Required)

Run from `backend/`:

```powershell
cd backend
..\backend\venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

> **Why single worker (`--workers 1`)?**  
> Both the LangGraph `InMemorySaver` checkpointer and the `RunManager` execution registry live inside process memory. Multiple Uvicorn workers would create isolated memory spaces where `POST /api/runs/{thread_id}/resume` or polling requests could hit a worker that does not hold the thread's checkpoint or run record.

- **Swagger / OpenAPI Docs**: `http://127.0.0.1:8000/docs`
- **Health Endpoint**: `http://127.0.0.1:8000/api/health`

### Start React + Vite Frontend

Run from `frontend/`:

```powershell
cd frontend
npm install
npm run dev
```

Open the Vite development server URL (`http://localhost:5173`). To build production assets: `npm run build`.

---

## API Endpoints & Human-in-the-Loop Flow

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/api/health` | `GET` | Service status, name, version, and environment |
| `/api/runs` | `POST` | Validates request, starts background LangGraph run, returns `202` + `thread_id` |
| `/api/runs/{thread_id}` | `GET` | Returns status, current stage, real timestamped node events, progress counts, clarification payload, warnings, and report readiness |
| `/api/runs/{thread_id}/resume` | `POST` | Resumes a genuinely paused thread via `Command(resume=answers)` (`202` scheduled, `409` if not awaiting clarification) |
| `/api/runs/{thread_id}/report` | `GET` | Returns the validated `MarketBrief` JSON (`409` if unavailable) |
| `/api/runs/{thread_id}/export?format=json\|markdown` | `GET` | Downloads report (`application/json` or `text/markdown`) directly from the validated `MarketBrief` |
| `/api/samples` & `/api/samples/{sample_id}` | `GET` | Lists and serves genuine pre-saved sample JSON reports without consuming live API quota |

### Checkpointer vs Run Registry (`InMemorySaver` vs `RunManager`)
- **LangGraph `InMemorySaver`** stores typed graph state snapshots and native `interrupt()` pause points keyed by `thread_id` (`{"configurable": {"thread_id": thread_id}}`), enabling `Command(resume=...)` to continue from the paused clarification node.
- **`RunManager`** (`backend/app/services/run_manager.py`) tracks application-level orchestration metadata (`queued`, `running`, `awaiting_clarification`, `completed`, etc.), real `graph.stream(..., stream_mode="updates")` node events, concurrency guards (`MAX_CONCURRENT_RUNS`), duplicate-resume locks, and bounded retention (`MAX_RETAINED_RUNS`) while protecting active or paused runs from eviction.

---

## Analytics & Confidence Policy

- **Observed Sample vs Labour Market**: Confidence tags (`High`, `Medium`, `Low`) reflect evidence coverage inside the *observed Adzuna sample* (using `CONFIDENCE_HIGH_MIN_SUPPORT=50`, `CONFIDENCE_MEDIUM_MIN_SUPPORT=20`, `CONFIDENCE_HIGH_MIN_COVERAGE=0.70`, `CONFIDENCE_MEDIUM_MIN_COVERAGE=0.30`), not total offline hiring volume.
- **Hiring Outlook Cap**: Always directional (`Favourable`, `Competitive`, `Hard to fill`) and provisional because candidate supply and time-to-fill are absent. Whenever major analytical components are unavailable (e.g., skill extraction unavailable due to quota exhaustion), outlook confidence is capped at `Low`.
- **Compensation Integrity**: Percentiles (`min`, `P25`, `median`, `P75`, `max`) exclude predicted salaries (`salary_is_predicted=True`), unknown flags, missing bounds, and incompatible currencies. Unavailable metrics render explicitly as unavailable rather than `0`.

---

## Gemini Reliability, Quota Scoping & Diagnostics

- **Comma-Separated & Legacy Keys**: Configure multiple credentials via `GOOGLE_API_KEYS=key1,key2,key3` (automatically trimmed, deduplicated, empty entries ignored). If `GOOGLE_API_KEYS` contains no usable values (including empty, whitespace-only, or comma-only strings), the loader falls back to `GOOGLE_API_KEY`. Note that **multiple API keys belonging to the same Google Cloud project share project quotas** and do not guarantee additional quota; use optional `GOOGLE_KEY_PROJECT_GROUPS` (`primary:proj_a,backup_1:proj_a`) when keys share a project.
- **Scoped Availability & Cooldowns**: `GeminiClientManager` tracks availability per `(credential_label, model)` and propagates daily quota exhaustion only within the same `quota_scope`, with thread-safe locking (`RLock`), bounded transient retries (`LLM_MAX_RETRIES`, exponential backoff with jitter capped at `LLM_RETRY_MAX_DELAY`), SDK single-attempt enforcement (`max_retries=1`), and cooldown expiry (`LLM_TRANSIENT_COOLDOWN_SECONDS`, `LLM_DAILY_QUOTA_COOLDOWN_SECONDS`).
- **Complete Candidate Generation & `is_quota_exhausted()`**: Failover candidates span all valid credentials across `GEMINI_MODEL` and `GEMINI_FALLBACK_MODEL`, preferring recently succeeded pairs while excluding invalid credentials and deprecated models (`gemini-4-argon`, `gemini-2.5-flash`, etc.). `is_quota_exhausted()` returns `True` only when **all** eligible credential-model combinations are unavailable/exhausted.
- **Run-Level Budget Accounting**: `LLM_RUN_MAX_CALLS` caps total provider inference attempts across the entire LangGraph run (`ScoutState["llm_usage"]`), preserving retrieved Adzuna postings and deterministic market statistics cleanly during graceful degradation.
- **Diagnostic Script**:
  ```powershell
  # Test each configured key independently (no failover, zero keys printed)
  .\backend\venv\Scripts\python.exe .\backend\scripts\verify_gemini_keys.py --mode keys

  # Staged model capability check (Availability, Inference, Extraction, Tool Calling)
  .\backend\venv\Scripts\python.exe .\backend\scripts\verify_gemini_keys.py --mode models --key-index 2
  ```

---

## Running Automated Tests

From the project root (`TalentMarketScout`):

```powershell
.\backend\venv\Scripts\python.exe -m pytest backend\tests -v
```

Frontend production build check from `frontend/`:

```powershell
npm run build
```

---

## Current Limitations

- **Local assessment prototype (no authentication or database)**: Publicly exposing these unauthenticated endpoints would allow callers to consume Gemini/Adzuna quota or access reports by `thread_id`.
- **In-memory persistence**: Restarting FastAPI clears both `InMemorySaver` checkpoints and `RunManager` sessions; refreshed browsers detect expired threads (`404`) and show a clear session-expired banner.
- **Adzuna & Gemini constraints**: Adzuna search items lack explicit `salary_period` labels (annualized via documented country conventions), many listings omit employer-disclosed salaries, and free-tier Gemini daily quota can interrupt batch skill extraction (gracefully yielding `report_ready_with_limitations`).
