# Talent Market Scout Agent

An evidence-backed talent market research assistant built with **LangGraph**, **LangChain**, **FastAPI**, and **Google Gemini**, using real job postings from the **Adzuna API**.

> **Status: Phase 3 (Search Planning, Tool Calling & Real Job Retrieval)**  
> Phases 1–3 are complete and verified: project foundation, structured intake with native human-in-the-loop clarification, LLM search planning, model-driven LangChain `@tool` execution, Adzuna pagination/retries, posting normalization, deduplication, deterministic relevance filtering, and two-stage conditional search broadening. Compensation statistics, LLM skill extraction, final market intelligence reports, FastAPI endpoints, and the React frontend are deferred to Phase 4+.

---

## Technology Stack

- **Language**: Python 3.11 (`backend/venv`)
- **Agent Orchestration**: LangGraph (`langgraph==1.3.3` with `StateGraph`, `interrupt()`, `Command(resume=...)`, `InMemorySaver`, conditional edges)
- **LLM Integration**: LangChain (`langchain==1.6.0`, `langchain-google-genai==4.6.0`)
- **LLM Provider**: Google Gemini (`gemini-3.8-flash`, process-cached client)
- **Jobs Data Provider**: Adzuna REST API via `httpx`
- **Configuration & Validation**: Pydantic v2 + Pydantic Settings + `python-dotenv`
- **Testing**: `pytest` (44 deterministic automated tests)
- **Planned Stack** *(Phase 4+)*: FastAPI + Uvicorn, React + Vite

---

## Project Structure

```text
TalentMarketScout/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── config.py                      # Settings & search/HTTP resource budgets
│   │   ├── agent/
│   │   │   ├── __init__.py
│   │   │   ├── state.py                   # ScoutState (TypedDict) & state helpers
│   │   │   ├── routing.py                 # Deterministic intake & retrieval routing
│   │   │   ├── graph.py                   # build_intake_graph & build_scout_graph
│   │   │   └── nodes/
│   │   │       ├── __init__.py
│   │   │       ├── intake.py              # intake_request (structured output + retry)
│   │   │       ├── clarification.py       # clarify_request (LangGraph interrupt)
│   │   │       ├── planning.py            # plan_search (LLM + exact-role fallback)
│   │   │       ├── retrieval.py           # fetch_postings (bind_tools + ToolMessage loop)
│   │   │       ├── processing.py          # process_postings (normalize/dedup/filter)
│   │   │       └── broadening.py          # broaden_search (2-stage bounded expansion)
│   │   ├── prompts/
│   │   │   ├── __init__.py
│   │   │   ├── intake.py                  # Intake extraction & ambiguity prompt
│   │   │   └── search.py                  # Search planning prompt
│   │   ├── schemas/
│   │   │   ├── __init__.py
│   │   │   ├── hiring.py                  # HiringRequirements, IntakeResult, ClarificationRecord
│   │   │   ├── search.py                  # SearchPlan, SearchQuery, SearchExecutionRecord
│   │   │   └── posting.py                 # NormalizedJobPosting
│   │   ├── services/
│   │   │   ├── __init__.py
│   │   │   ├── llm.py                     # Cached Gemini client factory
│   │   │   ├── adzuna.py                  # HTTPX Adzuna client (pagination + retries)
│   │   │   └── posting_processor.py       # Normalization, deduplication, relevance filter
│   │   └── tools/
│   │       ├── __init__.py
│   │       └── job_search.py              # @tool search_job_postings factory
│   ├── scripts/
│   │   ├── __init__.py
│   │   ├── test_graph.py                  # Phase 1 standalone LangGraph smoke test
│   │   ├── test_intake.py                 # Phase 2 interactive HITL intake CLI
│   │   ├── test_retrieval.py              # Phase 3 full scout & retrieval CLI
│   │   └── verify_apis.py                 # Phase 1 Gemini & Adzuna verification script
│   ├── tests/
│   │   ├── __init__.py
│   │   ├── test_schemas_and_routing.py    # Schema & deterministic routing tests
│   │   ├── test_intake_graph.py           # Intake & HITL graph tests
│   │   ├── test_search_planning_and_client.py
│   │   ├── test_posting_processing.py
│   │   └── test_scout_graph_and_tools.py
│   ├── venv/
│   ├── .env                               # Local secrets (gitignored)
│   ├── .env.example                       # Configuration template
│   └── requirements.txt
├── .gitignore
└── README.md
```

---

## Phase 3 Architecture

```text
START
  -> intake_request
  -> [route_after_intake]
       |--(needs clarification)--> clarify_request (interrupt / Command resume) --> intake_request
       |--(clear / limit / failed)--> finalize_intake
            |--(needs_input / failed)--> END
            |--(requirements_ready)--> plan_search
                 -> fetch_postings (LLM bind_tools + ToolMessage loop)
                 -> process_postings (normalize + deduplicate + filter)
                 -> [route_after_processing]
                      |--(relevant_count < min & budget/attempts remain)--> broaden_search --> fetch_postings
                      |--(enough postings / budget or attempts exhausted)--> finalize_retrieval --> END
```

### Key Phase 3 Mechanisms

1. **Search Planning (`plan_search`)**: Uses Gemini `with_structured_output(SearchPlanLLMOutput)` (1 bounded retry + deterministic exact-role fallback) to propose closely related job-title variants (capped by `SEARCH_MAX_TITLE_VARIANTS=4`). Location, Adzuna-supported country code, seniority, work mode, date window, and posting thresholds are applied deterministically in Python.
2. **Actual Model-Driven Tool Calling (`fetch_postings` + `@tool search_job_postings`)**:
   - Binds `search_job_postings` via `llm.bind_tools([search_tool])`.
   - Gemini emits structured `tool_calls` choosing which approved title queries to execute; Python validates tool names/arguments, prevents duplicate identical calls, enforces `SEARCH_MAX_HTTP_ATTEMPTS`, executes Adzuna pagination, stores full raw postings in `ScoutState`, and feeds **only compact JSON summaries** back in `ToolMessage(tool_call_id=...)` (never sending hundreds of full descriptions to the LLM).
   - Includes 1 bounded corrective turn if no tool call is returned and an explicitly tagged deterministic fallback if the model still produces no executable call.
3. **Adzuna Pagination & Retry Policy (`adzuna.py`)**:
   - Supports `what`, `where`, `max_days_old`, `sort_by`, `results_per_page` (verified Adzuna max `50`), and page numbers starting at `1`.
   - Retries up to `ADZUNA_MAX_RETRIES` (`2`) only on transient errors: HTTP `429` (respecting numeric `Retry-After` capped at 10s), HTTP `5xx`, timeouts, and `httpx.RequestError`. Never retries `400`/`401`/`403`/`404` and never exposes `app_id` or `app_key`.
   - Every HTTP attempt counts against `SEARCH_MAX_HTTP_ATTEMPTS`.
4. **Normalization (`posting_processor.py`)**:
   - Extracts nested `company.display_name`, `location.display_name`, `category.label`, normalizes ISO-8601 timestamps and numeric salaries safely, and parses `salary_is_predicted` without misusing `bool("0")` (`"0"` -> `False`, `"1"` -> `True`, missing/unknown -> `None`).
   - Infers `currency` and `salary_period` only from explicit Adzuna country conventions when salary fields exist.
5. **Deduplication**:
   - Primary key `(source, posting_id)`; conservative fallback fingerprint only when `posting_id` is missing. Distinct IDs with identical title/company/location are never merged. Re-processing from `raw_postings` prevents duplicate double-counting across broadening rounds.
6. **Deterministic Relevance Filtering**:
   - Classifies unique postings as `relevant`, `uncertain`, or `irrelevant` using canonical role/title variants, negative occupation guards (e.g., rejecting `Data Entry Operator` for `Data Analyst`), geographical matching (with aliases like `Bangalore`/`Bengaluru`), and explicit `seniority`/`work_mode` constraints (missing work-mode evidence -> `uncertain`, not `relevant`).
   - Conditional broadening routes on **unique relevant postings**, not raw API totals.
7. **Two-Stage Conditional Search Broadening (`broaden_search`)**:
   - Max 2 stages: Stage 1 expands compatible title variants; Stage 2 expands `max_days_old` up to `SEARCH_MAX_DAYS` (`60`). Geography, seniority, and work mode are **never** silently relaxed.

---

## Configurable Resource Limits (`backend/.env.example`)

| Variable | Default | Purpose |
| --- | --- | --- |
| `MAX_CLARIFICATION_ROUNDS` | `2` | Max HITL clarification rounds |
| `SEARCH_INITIAL_DAYS` | `30` | Initial posting age window (`max_days_old`) |
| `SEARCH_MAX_DAYS` | `60` | Expanded age window in broadening stage 2 |
| `SEARCH_MIN_POSTINGS` | `50` | Minimum unique relevant postings target |
| `SEARCH_TARGET_POSTINGS` | `250` | Desired unique relevant postings target |
| `SEARCH_MAX_UNIQUE_POSTINGS` | `400` | Upper cap on stored results per query |
| `SEARCH_RESULTS_PER_PAGE` | `50` | Adzuna page size (provider max 50) |
| `SEARCH_MAX_TITLE_VARIANTS` | `4` | Max unique title variants in `SearchPlan` |
| `SEARCH_MAX_BROADENING_ATTEMPTS` | `2` | Max broadening stages |
| `SEARCH_MAX_HTTP_ATTEMPTS` | `30` | Total Adzuna HTTP budget per run |
| `SEARCH_MAX_TOOL_ROUNDS` | `3` | Max model tool-calling rounds per retrieval stage |
| `ADZUNA_TIMEOUT_SECONDS` | `20` | HTTPX timeout per request |
| `ADZUNA_MAX_RETRIES` | `2` | Retries per page for 429/5xx/network errors |

---

## Running Tests & Verification Commands

Run from the project root (`TalentMarketScout`):

### Automated Tests (`pytest`, mocked LLM & HTTP, 0 live API calls)

```powershell
.\backend\venv\Scripts\python.exe -m pytest backend\tests -v
```

### Phase 3 Interactive Retrieval CLI (Live Gemini + Adzuna)

```powershell
# Default project budgets
.\backend\venv\Scripts\python.exe .\backend\scripts\test_retrieval.py --request "Data Analyst, Bangalore"

# Small budget smoke run
.\backend\venv\Scripts\python.exe .\backend\scripts\test_retrieval.py --request "Engineer, Texas" --min-postings 10 --target-postings 20 --results-per-page 20 --max-http-attempts 8 --max-broadening-attempts 1
```

### Phase 1 & Phase 2 Scripts

```powershell
.\backend\venv\Scripts\python.exe .\backend\scripts\test_graph.py
.\backend\venv\Scripts\python.exe .\backend\scripts\verify_apis.py
.\backend\venv\Scripts\python.exe .\backend\scripts\test_intake.py
```

---

## Phase 3 Verification Snapshot

- **Automated tests**: `44 passed in 3.10s` (`pytest backend\tests -v`, mocked Gemini & `httpx.MockTransport`).
- **Live small-budget Case A (`Data Analyst, Bangalore`)**: `postings_ready` — `api_total=201`, 1 page / 1 HTTP attempt, `20` raw -> `20` unique -> `20` relevant, `0` broadening attempts.
- **Live small-budget Case B (`Engineer, Texas` -> resumed with `Software Engineer, Austin`)**: Interrupted at `clarify_request` (`pending_interrupts=1`), resumed via `Command(resume="Software Engineer, Austin")` with same `thread_id`, executed initial search (`api_total=1029`, 20 raw) + broadening stage 1 (`api_total=234`, 20 raw) -> `40` raw, `38` unique (`2` duplicates), `8` relevant, `30` irrelevant, `2` HTTP attempts, status `postings_ready_with_limitations`.
- **Live default-budget Case A (`Data Analyst, Bangalore`, `min=50, target=250, per_page=50`)**: Fetched `201` raw postings across `5` pages (`5` HTTP attempts) -> `201` unique, `63` relevant, `134` irrelevant, `4` uncertain, `minimum_reached=True`, status `postings_ready` (tool-calling turn 2 hit a Gemini `429 RESOURCE_EXHAUSTED` rate limit, which was handled gracefully without losing retrieved data).

---

## Current Limitations (Phase 3)

- **Observed hiring activity, not total labour market**: Adzuna postings reflect advertised online job listings on Adzuna, not the entire labour market or measured candidate supply.
- **Incomplete or estimated provider fields**: Descriptions, companies, locations, and salaries may be missing, truncated, or provider-predicted (`salary_is_predicted=True`).
- **Strict constraint preservation**: Geography (`location`, `country_code`) and explicit `seniority`/`work_mode` constraints are never silently broadened.
- **In-memory checkpoints only**: `InMemorySaver` checkpoints do not survive process restarts.
- **Phase 4 features not implemented yet**: Compensation statistics, LLM skill extraction, final market intelligence reports, FastAPI endpoints, and the React frontend are planned for Phase 4+.
