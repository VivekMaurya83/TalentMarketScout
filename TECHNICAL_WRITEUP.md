# Talent Market Scout Agent — Technical Write-Up

**Author:** Vivek Maurya — Joveo AI Enablement Engineer Fellowship

## 1. Architecture

Talent Market Scout is built on a single sequential LangGraph `StateGraph` (`build_scout_graph()`) with a typed `ScoutState` (`TypedDict`) and `InMemorySaver` checkpointing. Using one explicit graph rather than autonomous sub-agents enforces predictable budgets, deterministic branching, and clear auditability across intake, clarification, planning, retrieval, processing, broadening, sequential batch analysis, aggregation, validation, and export.

LLM calls route through `GeminiClientManager` (`with_structured_output()` for `IntakeResult`, `SearchPlan`, `BatchAnalysisLLMOutput`, and `ReportNarrativeLLMOutput`; `bind_tools()` for retrieval). During retrieval, Gemini calls `@tool("search_job_postings")` backed by an HTTPX Adzuna client while Python enforces location, `title_only=True`, `results_per_page <= 50`, and `SEARCH_MAX_HTTP_ATTEMPTS=30`. Only compact JSON summaries return via `ToolMessage`; full postings stay in `ScoutState`. All counting and statistics execute deterministically in Python: posting reconciliation, four-tier relevance classification, UTC recency windows, conservative employer normalization, linear compensation percentiles (`P25`, `Median`, `P75`), and evidence confidence scoring. A single-worker FastAPI service streams node updates from `graph.stream(..., stream_mode="updates")` via `RunManager` to a React + Vite dashboard with Recharts visualizations and JSON/Markdown exports. Verification spans 85 mocked backend tests, a clean Vite build, and live samples (`Data Analyst, Bangalore`: 30/30 analysed, median `INR 1,450,000`; `Engineer, Texas` clarified to Austin: 24/24 analysed, median `USD 147,345.75`).

## 2. Human-in-the-loop

Material ambiguity triggers native graph pauses rather than simulated UI state. After `intake_request` extracts structured requirements, `route_after_intake()` flags missing location/country fields, unsupported Adzuna markets, or bare generic roles (`GENERIC_STANDALONE_ROLES`, including `"Engineer"`). Execution branches to `clarify_request()`, which invokes LangGraph's `interrupt()` with at most three targeted questions without mutating counters before the pause.

`InMemorySaver` checkpoints the paused `ScoutState` under an isolated `thread_id` (e.g., `scout-2447b0dde9be`). FastAPI returns HTTP `202` and surfaces `awaiting_clarification` to the dashboard. Submitting `"Software Engineer, Austin, Texas."` to `POST /api/runs/{thread_id}/resume` executes `Command(resume=answers)` on the same thread configuration. LangGraph replays `clarify_request()`, records a structured `ClarificationRecord` in `clarification_history`, preserves `original_request`, and returns to `intake_request()` before unlocking search planning.

## 3. Failure modes

Clarification is capped at `MAX_CLARIFICATION_ROUNDS=2`, exiting with `needs_input` if essential ambiguity persists. Insufficient confirmed postings trigger up to two broadening attempts (`SEARCH_MAX_BROADENING_ATTEMPTS=2`: approved title variants, then `SEARCH_MAX_DAYS=60`) without relaxing seniority or work-mode constraints—role/location matches missing constraint details move separately into `broader_market_context`.

Adzuna `429`/`5xx` responses use bounded `Retry-After` retries while `401`/`403` abort immediately. `GeminiClientManager` performs one schema retry for malformed outputs, uses deterministic `SearchPlan` or `MarketBrief` fallbacks if needed, enforces per-credential/project scoped cooldowns without leaking `SecretStr` values, switches across backup keys or `GEMINI_FALLBACK_MODEL`, and caps calls via `LLM_RUN_MAX_CALLS=30`. Predicted salaries (`salary_is_predicted=True`) are excluded, partial analysis batches retain completed results, and hiring outlook confidence caps at `Low` when skill analysis or sample thresholds fail.

## 4. What's next

Four upgrades move this prototype toward multi-user production: (1) replacing `InMemorySaver` and the in-memory `RunManager` registry with Postgres checkpointing (`PostgresSaver`) for multi-worker scaling and durability; (2) parallelizing batch skill extraction via LangGraph's `Send` API where provider quotas permit; (3) adding an optional `SearchPlan` approval `interrupt()` and `Store`-backed preference memory; and (4) integrating additional authorized job APIs with authentication and deployment.
