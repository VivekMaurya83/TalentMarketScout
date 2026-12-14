# Talent Market Scout Agent — Architecture Reference

This document details the runtime architecture, compiled LangGraph workflow, typed state lifecycle, native human-in-the-loop execution sequence, tool-calling boundary, deterministic analytics pipeline, and reliability controls implemented in `TalentMarketScout`.

---

## 1. High-Level System Architecture

![System Architecture](../assets/diagrams/system-architecture.png)

Vector & editable sources: [system-architecture.svg](../assets/diagrams/system-architecture.svg) | [system-architecture.mmd](../assets/diagrams/system-architecture.mmd)

---

## 2. Compiled LangGraph Workflow (`build_scout_graph`)

Defined in [`backend/app/agent/graph.py`](../backend/app/agent/graph.py) and [`backend/app/agent/routing.py`](../backend/app/agent/routing.py):

![LangGraph Workflow](../assets/diagrams/langgraph-workflow.png)

Vector & editable sources: [langgraph-workflow.svg](../assets/diagrams/langgraph-workflow.svg) | [langgraph-workflow.mmd](../assets/diagrams/langgraph-workflow.mmd)

Two partial sub-workflows are also exposed for isolated testing and CLI verification: `build_intake_graph()` (terminating after `finalize_intake`) and `build_retrieval_graph()` (terminating after `finalize_retrieval`).

---

## 3. Typed State Lifecycle (`ScoutState`)

All node inputs and updates flow sequentially through [`ScoutState`](../backend/app/agent/state.py) initialized by `create_initial_state(original_request)`. Every field is JSON-serializable (`dict`, `list`, primitives) so `InMemorySaver` snapshots remain inspectable and free of live clients or secrets:

| Phase | Key State Fields Updated | Status Values Emitted |
| :--- | :--- | :--- |
| **Intake & HITL** | `requirements`, `needs_clarification`, `ambiguity_level`, `broad_scope_confirmed`, `questions`, `clarification_history`, `clarification_rounds`, `assumptions`, `llm_usage` | `running`, `awaiting_clarification` (via interrupt), `requirements_ready`, `needs_input`, `failed` |
| **Planning & Retrieval** | `search_plan`, `search_history`, `raw_postings`, `normalized_postings`, `relevant_postings`, `unverified_postings`, reconciliation counts (`relevant_count`, `unverified_constraint_count`, `explicit_conflict_count`, `omitted_unique_count`, `duplicate_count`, `irrelevant_count`, `invalid_posting_count`), `search_broadening_attempts`, `http_attempt_count`, `tool_call_history`, `retrieval_summary` | `planning_search`, `retrieving_postings`, `processing_postings`, `broadening_search`, `postings_ready`, `postings_ready_with_limitations`, `no_postings`, `failed` |
| **Batch Analysis & Aggregation** | `analysis_batches`, `batch_results`, `analysis_call_count`, `analysed_posting_ids`, `failed_analysis_posting_ids`, `analysis_summary`, `demand_metrics`, `compensation_metrics`, `skill_metrics`, `market_metrics` | `preparing_analysis`, `analysing_postings`, `aggregating_metrics` |
| **Reporting & Export** | `market_brief`, `markdown_report`, `report_validation`, `report_status` | `generating_report`, `validating_report`, `report_ready`, `report_ready_with_limitations` |

`original_request` is never modified across clarification or broadening rounds.

---

## 4. Native Human-in-the-Loop Execution Sequence

![Human-in-the-Loop Sequence](../assets/diagrams/hitl-sequence.png)

Vector & editable sources: [hitl-sequence.svg](../assets/diagrams/hitl-sequence.svg) | [hitl-sequence.mmd](../assets/diagrams/hitl-sequence.mmd)

---

## 5. Model-Tool Interaction & Broadening Loop

1. `plan_search()` asks Gemini for structured `SearchPlanOutput` (`canonical_role`, `title_variants`, `search_keywords`, rationale), applies one schema retry if malformed, and deterministically locks `location`, `country_code`, `search_window_days`, `target_postings`, `minimum_postings`, `seniority`, and `work_mode`.
2. `fetch_postings()` binds `@tool("search_job_postings", args_schema=JobSearchToolArgs)` via `GeminiClientManager.invoke_with_tools()`.
   - On stage `"initial"` (`broadening_attempts == 0`), only the canonical/primary title variant is exposed so alternative variants stay reserved for broadening stage 1.
   - Tool execution enforces `title_only=True`, `country_code`, `location`, `results_per_page <= 50`, `max_pages <= 5`, and remaining HTTP budget inside Python, returning a compact JSON summary in `ToolMessage`.
   - Every invocation is logged in `tool_call_history` with `origin="model_tool_call"`.
   - If the LLM fails, hits quota/budget, or returns no executable tool calls after one corrective prompt, Python runs one deterministic fallback query (`origin="deterministic_fallback"`).
3. `process_postings()` deduplicates globally by `posting_id`, reconciles counts, and assigns a 4-tier `EvidenceTier` (`confirmed`, `unverified_constraint`, `explicit_conflict`, `irrelevant`).
4. `route_after_processing()` loops via `broaden_search()` at most twice when `relevant_count < minimum_postings`:
   - **Attempt 1**: Supplies role-compatible alternative title variants (`title_variants`).
   - **Attempt 2**: Expands `search_window_days` to `SEARCH_MAX_DAYS=60`.
   - User constraints (`location`, `seniority`, `work_mode`) are never weakened during broadening.

---

## 6. Data Processing, Analysis, & Report Validation

1. `prepare_analysis()` filters valid `posting_id`s, truncates descriptions above `ANALYSIS_MAX_DESCRIPTION_CHARS=3000`, and packs sequential batches constrained by both `ANALYSIS_BATCH_SIZE=30` and `ANALYSIS_MAX_BATCH_INPUT_CHARS=60000`.
2. `analyse_postings()` runs sequential batches up to `ANALYSIS_MAX_LLM_CALLS=20`, continuing past individual failed batches while recording missing/unanalysed posting IDs.
3. `aggregate_market_metrics()` executes purely deterministic Python services:
   - `analyze_demand()`: rolling UTC `7`/`14`/`30`/`60`-day counts, conservative employer alias merging (`CDK Global`, `Johnson & Johnson`), explicit limitation note if `max_days_old=60` or provider boundaries yield valid postings beyond strict rolling 30x24h UTC.
   - `analyze_compensation()`: strictly `salary_is_predicted is False`, single reporting currency, `2080h` conversion only for explicit full-time hourly postings, linear interpolation percentiles (`P25`, `Median`, `P75`), and separate `broader_market_context` computation when `relevant_count == 0` and `unverified_constraint_count > 0`.
   - `analyze_skills()`: NFKC/case-insensitive canonical grouping, explicit alias mapping without conflating distinct technologies, and unique `posting_id` set union divided by `successfully_analysed_postings`.
   - `score_evidence_confidence()` & `score_outlook_confidence()`: `High`/`Medium`/`Low` evidence confidence; hiring outlook capped below `High` and forced to `Low` when sample size or skill analysis is insufficient.
4. `generate_market_brief()` synthesizes structured narrative with Gemini (or `build_deterministic_fallback_narrative()` when unavailable).
5. `validate_report()` strips unverified posting IDs, drops unsupported salary bands, enforces outlook confidence caps, scans for accidental secret patterns, and records validation status before `export_report()` renders JSON and Markdown.

---

## 7. Reliability Boundaries

- **Credential & Quota Isolation (`GeminiClientManager`)**: Individual `SecretStr` keys parsed from `GOOGLE_API_KEYS` (or `GOOGLE_API_KEY`) cache separate `ChatGoogleGenerativeAI` clients keyed by credential fingerprint and model. Cooldown state tracks `(credential_label, quota_scope, resolved_model)`, distinguishing transient errors (`30s` default cooldown), daily quota exhaustion (`3600s` default cooldown), auth failures, deprecated/unavailable models, and run-level call caps (`LLM_RUN_MAX_CALLS=30`).
- **Process-Memory Lifecycle (`RunManager`)**: Enforces `MAX_CONCURRENT_RUNS=1`, rejects duplicate `/resume` requests while busy or non-interrupted (`409`), and evicts oldest completed runs beyond `MAX_RETAINED_RUNS=20` along with their `InMemorySaver.storage` checkpoints so active/interrupted runs are never displaced.
