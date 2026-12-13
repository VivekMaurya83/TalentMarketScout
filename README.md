# Talent Market Scout Agent

An evidence-backed talent market intelligence agent built with **LangGraph**, **LangChain**, **Google Gemini**, and the **Adzuna Jobs API**. It converts natural-language hiring requests into validated, evidence-backed JSON and Markdown talent market reports using real job postings.

> **Status: Phase 4 (Market Analysis, LLM Reliability & Evidence-Backed Reporting)**  
> Phases 1–4 are complete and verified: foundation & API checks, structured HITL intake (`interrupt` / `Command(resume=...)`), model-driven Adzuna retrieval (`@tool`, `bind_tools`, `title_only`), centralized multi-key Gemini reliability (`llm_manager.py`), batch LLM skill extraction (`>200` postings), deterministic demand/compensation/skill/confidence analytics, evidence validation, and JSON/Markdown report exports. FastAPI routes and the React + Vite frontend are deferred to Phase 5+.

---

## Technology Stack

- **Language**: Python 3.11 (`backend/venv`)
- **Agent Orchestration**: LangGraph (`langgraph==1.3.3` with `StateGraph`, `interrupt()`, `Command(resume=...)`, `InMemorySaver`, conditional edges)
- **LLM Integration**: LangChain (`langchain==1.6.0`, `langchain-google-genai==4.6.0`)
- **LLM Provider**: Google Gemini (`gemini-3.8-flash` primary, optional verified `GEMINI_FALLBACK_MODEL`)
- **Jobs Data Provider**: Adzuna REST API via `httpx`
- **Validation & Analytics**: Pydantic v2 + Pydantic Settings + deterministic Python statistics
- **Testing**: `pytest` (59 deterministic automated tests)
- **Planned Stack** *(Phase 5+)*: FastAPI + Uvicorn, React + Vite

---

## Project Structure

```text
TalentMarketScout/
├── backend/
│   ├── app/
│   │   ├── config.py                      # Settings, multi-key parsing, search & analysis budgets
│   │   ├── agent/
│   │   │   ├── state.py                   # ScoutState (TypedDict) & state helpers
│   │   │   ├── routing.py                 # Deterministic intake, retrieval, & analysis routing
│   │   │   ├── graph.py                   # build_intake_graph, build_retrieval_graph, build_scout_graph
│   │   │   └── nodes/
│   │   │       ├── intake.py              # intake_request (structured extraction + retry)
│   │   │       ├── clarification.py       # clarify_request (LangGraph native interrupt)
│   │   │       ├── planning.py            # plan_search (structured variants + exact-role fallback)
│   │   │       ├── retrieval.py           # fetch_postings (bind_tools + ToolMessage loop)
│   │   │       ├── processing.py          # process_postings (normalize, dedup, filter)
│   │   │       ├── broadening.py          # broaden_search (2-stage bounded expansion)
│   │   │       ├── analysis.py            # prepare_analysis & analyse_postings (batch LLM)
│   │   │       ├── aggregation.py         # aggregate_market_metrics
│   │   │       ├── reporting.py           # generate_market_brief (structured narrative + fallback)
│   │   │       └── validation.py          # validate_report (evidence, numerical & secret checks)
│   │   ├── prompts/
│   │   │   ├── intake.py                  # Intake extraction & ambiguity prompt
│   │   │   ├── search.py                  # Search planning prompt
│   │   │   ├── analysis.py                # Batch skill extraction prompt (anti-injection)
│   │   │   └── reporting.py               # Grounded MarketBrief narrative prompt
│   │   ├── schemas/
│   │   │   ├── hiring.py                  # HiringRequirements, IntakeResult, ClarificationRecord
│   │   │   ├── search.py                  # SearchPlan, SearchQuery, SearchExecutionRecord
│   │   │   ├── posting.py                 # NormalizedJobPosting
│   │   │   ├── analysis.py                # PostingAnalysis, DemandMetrics, CompensationMetrics, SkillMetrics, MarketMetrics
│   │   │   └── report.py                  # MarketBrief, MarketInsight, HiringRecommendations, HiringOutlook, RunNotes
│   │   ├── services/
│   │   │   ├── llm.py                     # Cached model discovery & ChatGoogleGenerativeAI factory
│   │   │   ├── llm_manager.py             # Multi-key GeminiClientManager, backoff retries & failover
│   │   │   ├── adzuna.py                  # HTTPX Adzuna client (title_only, pagination, retries)
│   │   │   ├── posting_processor.py       # Normalization, deduplication, deterministic relevance filter
│   │   │   ├── demand_analyzer.py         # UTC recency & employer demand analytics
│   │   │   ├── salary_analyzer.py         # Disclosed salary filtering & linear-percentile analytics
│   │   │   ├── skill_analyzer.py          # Conservative alias normalization & skill aggregation
│   │   │   ├── confidence.py              # Configurable evidence-based High/Medium/Low tags
│   │   │   └── report_exporter.py         # JSON & Markdown report renderers + export_report node
│   │   └── tools/
│   │       └── job_search.py              # @tool search_job_postings factory
│   ├── scripts/
│   │   ├── test_graph.py                  # Phase 1 standalone smoke test
│   │   ├── verify_apis.py                 # Phase 1 API verification
│   │   ├── test_intake.py                 # Phase 2 interactive HITL intake CLI
│   │   ├── test_retrieval.py              # Phase 3 retrieval-only CLI
│   │   └── test_market_scout.py           # Phase 4 complete end-to-end CLI
│   ├── tests/                             # 59 deterministic pytest unit & graph integration tests
│   ├── .env.example
│   └── requirements.txt
├── samples/
│   ├── data_analyst_bangalore/            # Live default-budget report.json & report.md
│   └── engineer_texas/                    # Live clarified Austin report.json & report.md
├── .gitignore
└── README.md
```

---

## Complete Core Graph Architecture

```text
START
  -> intake_request
  -> [route_after_intake]
       |--(clarification)--> clarify_request (interrupt / Command resume) --> intake_request
       |--(clear / limit / failed)--> finalize_intake
            |--(needs_input / failed)--> END
            |--(requirements_ready)--> plan_search
                 -> fetch_postings (bind_tools + ToolMessage loop)
                 -> process_postings (normalize + deduplicate + filter)
                 -> [route_after_processing]
                      |--(relevant < min & attempts/budget remain)--> broaden_search --> fetch_postings
                      |--(sufficient / exhausted)--> finalize_retrieval
                           |--(relevant > 0)--> prepare_analysis -> analyse_postings -> aggregate_market_metrics
                           |--(relevant == 0)--> aggregate_market_metrics
                           -> generate_market_brief -> validate_report -> export_report -> END
```

---

## Centralized Gemini Reliability & Credential Management

- **Multi-Key & Single-Key Support**:
  - `GOOGLE_API_KEYS=key1,key2,key3` (comma-separated, whitespace trimmed, empty entries ignored, deduplicated in order, wrapped individually in Pydantic `SecretStr` and labeled non-sensitively as `primary`, `backup_1`, `backup_2`, ...).
  - Backward-compatible with `GOOGLE_API_KEY=single_key` when `GOOGLE_API_KEYS` is empty.
- **Caching & Invocation**: `GeminiClientManager` ([llm_manager.py](file:///d:/Random/Plans/Joveo/TalentMarketScout/backend/app/services/llm_manager.py)) caches model discovery per key hash and caches `ChatGoogleGenerativeAI` clients per `(label, model)`. It wraps ordinary invocation, `with_structured_output()`, and `bind_tools()` uniformly.
- **Retry & Failover Policy**:
  - **Authentication/permission errors** (`401`/`403`): invalidates that label and fails over to the next eligible backup credential when `LLM_ENABLE_FAILOVER=true`.
  - **Rate limits & transient errors** (`429` throttling, `5xx`, network/timeouts): retries with bounded exponential backoff (`LLM_RETRY_BASE_DELAY=2` up to `LLM_RETRY_MAX_DELAY=15`) or provider-supplied retry delays up to `LLM_MAX_RETRIES=2`.
  - **Quota exhaustion**: Does **not** blindly rotate keys on shared project-level `RESOURCE_EXHAUSTED` errors. Uses an explicitly configured and verified `GEMINI_FALLBACK_MODEL` if set; otherwise halts further LLM calls cleanly (`is_quota_exhausted()`) and preserves partial/deterministic outputs.

---

## Analytics, Validation & Reporting Methodology

### Batch Processing Strategy (`prepare_analysis` & `analyse_postings`)
- Operates strictly on unique postings classified as `relevant`.
- Truncates individual descriptions to `ANALYSIS_MAX_DESCRIPTION_CHARS` (`3000`) and packs batches bounded by **both** `ANALYSIS_BATCH_SIZE` (`30` postings) and `ANALYSIS_MAX_BATCH_INPUT_CHARS` (`60000` chars). Collections exceeding 200 relevant postings are processed completely across multiple sequential batches within `ANALYSIS_MAX_LLM_CALLS` (`20`).
- Job descriptions are isolated inside `<job_descriptions>` tags and treated as untrusted data; unknown/fabricated `posting_id`s and duplicate IDs in LLM responses are rejected.

### Demand Analysis (`demand_analyzer.py`)
- Computes UTC recency counts for `7`, `14`, and `30` days (plus `60` days when broadened), excluding and disclosing missing, invalid, and future dates.
- Normalizes employer names conservatively (case and whitespace only; no fuzzy merging).

### Compensation Normalization & Eligibility (`salary_analyzer.py`)
- **Provider Convention & Limitation**: Adzuna search items provide `salary_min`, `salary_max`, and `salary_is_predicted` (`"0"`/`0` = disclosed, `"1"`/`1` = predicted) without an explicit `salary_period` field; annual figures are inferred only from documented Adzuna country conventions (`currency_source="adzuna_country_convention"`, `salary_period_source="adzuna_country_convention"`). Unverified per-posting period labels are explicitly disclosed as limitations.
- **Eligibility Rules**: Uses **only** valid employer-disclosed salaries (`salary_is_predicted is False`). Excludes predicted salaries (`True`), unknown prediction flags (`None`), missing bounds, non-finite or non-positive numbers, reversed ranges (`salary_min > salary_max`), unknown/unsupported periods (hourly converted via `2080 hrs/yr` only when `contract_time == "full_time"`), and incompatible currencies.
- **Percentile Method**: Computes `minimum`, `P25`, `median`, `P75`, and `maximum` over all eligible posting midpoints combined using R-7 linear interpolation (never averaging batch medians). Missing salary evidence produces `null` percentiles (`None`), never `0`.

### Skill Extraction & Alias Normalization (`skill_analyzer.py`)
- Merges per-posting LLM results across completed batches using a conservative alias map (e.g., `JS -> JavaScript`, `Postgres -> PostgreSQL`, `PowerBI -> Power BI`, `MS Excel -> Microsoft Excel`, `K8s -> Kubernetes`; never merges `Java` with `JavaScript`).
- Deduplicates skills per posting and computes `frequency = supporting_posting_count / successfully_analysed_postings` (never dividing by raw retrieved counts).

### Confidence Scoring (`confidence.py`)
- Configurable deterministic tags (`High`, `Medium`, `Low`) governed by `CONFIDENCE_HIGH_MIN_SUPPORT=50`, `CONFIDENCE_MEDIUM_MIN_SUPPORT=20`, `CONFIDENCE_HIGH_MIN_COVERAGE=0.70`, and `CONFIDENCE_MEDIUM_MIN_COVERAGE=0.30`, plus data-quality checks.
- **Hiring Outlook Policy**: Always directional (`Favourable`, `Competitive`, or `Hard to fill`), capped at `Medium` confidence (never `High`), because Adzuna job postings do not measure candidate supply, applicant volume, or time-to-fill. Confidence tags are heuristic indicators, not statistically calibrated probabilities.

### Evidence Validation & Exports (`validation.py`, `report_exporter.py`)
- `validate_report` verifies schema conformance, state consistency, valid `supporting_posting_ids`, count bounds, `P25 <= median <= P75`, absence of invented salary bands when disclosed salaries are `0`, and zero secret leakage (preserving Adzuna's public `utm_source=<app_id>` click-through parameter in `redirect_url` while blocking API keys and credential query params).
- `report_exporter.py` renders machine-readable `report.json` and 11-section `report.md` from the same validated `MarketBrief` object, including Adzuna attribution and permitted `redirect_url` citations without dumping full copyrighted descriptions.

---

## Running Tests & CLI Commands

Run from the project root (`TalentMarketScout`):

### Automated Tests (`pytest`, mocked LLM & HTTP, 0 live API calls)

```powershell
.\backend\venv\Scripts\python.exe -m pytest backend\tests -v
```

### Complete Phase 4 Scout CLI (Live Gemini + Adzuna + JSON/Markdown Export)

```powershell
# Default project budgets
.\backend\venv\Scripts\python.exe .\backend\scripts\test_market_scout.py --request "Data Analyst, Bangalore" --output-dir samples\data_analyst_bangalore

# Ambiguous request with HITL clarification & custom output folder
.\backend\venv\Scripts\python.exe .\backend\scripts\test_market_scout.py --request "Engineer, Texas" --output-dir samples\engineer_texas
```

### Sample Reports

- `Data Analyst, Bangalore` (default-budget live run): [report.json](file:///d:/Random/Plans/Joveo/TalentMarketScout/samples/data_analyst_bangalore/report.json) | [report.md](file:///d:/Random/Plans/Joveo/TalentMarketScout/samples/data_analyst_bangalore/report.md)
- `Engineer, Texas` -> `Software Engineer, Austin` (live clarified run): [report.json](file:///d:/Random/Plans/Joveo/TalentMarketScout/samples/engineer_texas/report.json) | [report.md](file:///d:/Random/Plans/Joveo/TalentMarketScout/samples/engineer_texas/report.md)

---

## Known Limitations

- **Advertised hiring activity only**: Observed Adzuna postings do not directly measure candidate supply, passive talent pools, or total labour market demand.
- **Provider salary & description gaps**: Adzuna search items lack an explicit `salary_period` field (annualized by documented country convention), and many listings omit salaries or rely on `salary_is_predicted=True`.
- **In-memory checkpoints**: `InMemorySaver` checkpoints live in process memory and do not survive process restarts.
- **Unverified provider conventions & heuristic confidence**: Confidence tags (`High`/`Medium`/`Low`) are deterministic evidence-quality heuristics, not statistically calibrated probabilities.
- **No REST API or UI yet**: FastAPI endpoints and the React + Vite frontend are deferred to Phase 5+.
