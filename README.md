# Talent Market Scout Agent

An evidence-backed talent market research assistant built with **LangGraph**, **LangChain**, **FastAPI**, and **Google Gemini**, using real job postings from the **Adzuna API**.

> **Status: Phase 2 (Intake & Human-in-the-Loop)**  
> Phase 1 (foundation, configuration, Gemini/Adzuna service clients) and Phase 2 (structured hiring intake, ambiguity detection, conditional routing, native LangGraph `interrupt()` clarification, `InMemorySaver` checkpointing, CLI runner, and automated tests) are complete. Job search planning, Adzuna retrieval/analysis, FastAPI endpoints, and the React frontend are not implemented yet.

---

## Technology Stack

- **Language**: Python 3.11 (`backend/venv`)
- **Agent Orchestration**: LangGraph (`langgraph==1.3.3` with `StateGraph`, `interrupt()`, `Command(resume=...)`, `InMemorySaver`)
- **LLM Integration**: LangChain (`langchain==1.6.0`, `langchain-google-genai==4.6.0`)
- **LLM Provider**: Google Gemini (Flash-family model discovery & process-cached client)
- **Jobs Data Provider**: Adzuna REST API via `httpx` *(Phase 1 verified; retrieval integration planned for Phase 3+)*
- **Configuration & Validation**: Pydantic v2 + Pydantic Settings + `python-dotenv`
- **Testing**: `pytest`
- **Planned Stack** *(later phases)*: FastAPI + Uvicorn, React + Vite

---

## Project Structure

```text
TalentMarketScout/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── config.py                  # Pydantic Settings loader for backend/.env
│   │   ├── agent/
│   │   │   ├── __init__.py
│   │   │   ├── state.py               # ScoutState (TypedDict) & state helpers
│   │   │   ├── routing.py             # Deterministic validation & route_after_intake
│   │   │   ├── graph.py               # Compiled intake StateGraph + InMemorySaver
│   │   │   └── nodes/
│   │   │       ├── __init__.py
│   │   │       ├── intake.py          # intake_request node (structured output + retry)
│   │   │       └── clarification.py   # clarify_request node (LangGraph interrupt)
│   │   ├── prompts/
│   │   │   ├── __init__.py
│   │   │   └── intake.py              # System/human prompt builder for intake
│   │   ├── schemas/
│   │   │   ├── __init__.py
│   │   │   └── hiring.py              # HiringRequirements, IntakeResult, ClarificationRecord
│   │   └── services/
│   │       ├── __init__.py
│   │       ├── llm.py                 # Reusable cached Gemini client factory
│   │       └── adzuna.py              # Minimal HTTPX client for Adzuna job search
│   ├── scripts/
│   │   ├── __init__.py
│   │   ├── test_graph.py              # Phase 1 standalone LangGraph smoke test
│   │   ├── test_intake.py             # Phase 2 interactive HITL intake CLI
│   │   └── verify_apis.py             # Phase 1 Gemini & Adzuna verification script
│   ├── tests/
│   │   ├── __init__.py
│   │   ├── test_schemas_and_routing.py
│   │   └── test_intake_graph.py
│   ├── venv/                          # Python 3.11 virtual environment (gitignored)
│   ├── .env                           # Local secrets (gitignored)
│   ├── .env.example                   # Environment variable template
│   └── requirements.txt               # Verified direct dependencies
├── .gitignore
└── README.md
```

---

## Intake Graph Architecture

```text
START --> intake_request --(clear / limit reached / failed)--> finalize_intake --> END
               ^   |
               |   +--(missing essential info or ambiguous, rounds < max)--> clarify_request
               |                                                                    |
               +----------------------------(Command(resume=...))-------------------+
```

1. **`intake_request`**: Calls Gemini via `with_structured_output(IntakeResult)` (with at most 1 retry for malformed structured output or transient errors) using the original request, previously confirmed fields, and full clarification history.
2. **`route_after_intake`**: Deterministically validates `HiringRequirements` (essential fields: `role`, `location`, `country_code`) instead of relying solely on LLM flags, checks the clarification round limit, and routes to either `clarify_request` or `finalize_intake`.
3. **`clarify_request`**: Calls LangGraph's native `interrupt()` with up to 3 targeted questions, pauses execution, and on `Command(resume=answers)` validates answers, records a `ClarificationRecord`, increments `clarification_rounds` exactly once, and routes back to `intake_request`.
4. **`finalize_intake`**: Ends with status `requirements_ready`, `needs_input` (if essential information is still missing after the clarification limit), or `failed` (if intake extraction failed).

### Human-in-the-Loop, Checkpointing & Clarification Limits

- **Native Interrupt & Resume**: When clarification is needed, `clarify_request` calls `langgraph.types.interrupt(...)`. LangGraph saves a checkpoint and suspends execution. Resuming uses `Command(resume=answers)` with the **same `thread_id`**, restarting `clarify_request` from the top so no counters or records are mutated before `interrupt()`.
- **Checkpointer & Thread IDs**: The compiled graph uses a single `InMemorySaver` checkpointer per graph instance. Each research run gets a unique `thread_id` (`{"configurable": {"thread_id": "..."}}`) so concurrent or sequential runs stay isolated.
- **Clarification Limit**: Default `max_clarification_rounds = 2` (configurable via `Settings.max_clarification_rounds` / `MAX_CLARIFICATION_ROUNDS`). Once reached, the graph stops asking questions and routes to `finalize_intake` (returning `requirements_ready` with warnings if essential fields are valid, or `needs_input` if essential fields are still missing).
- **Country & Currency Inference**: Unambiguous locations (e.g., `Bangalore` -> `in` / `INR`, `Austin, Texas` -> `us` / `USD`) infer country and currency and log them in `assumptions`. Missing optional preferences (`seniority`, `work_mode`, `currency`) never trigger clarification.

---

## Windows PowerShell Setup

```powershell
# Activate or call backend\venv directly
.\backend\venv\Scripts\Activate.ps1

# Install dependencies and verify compatibility
.\backend\venv\Scripts\python.exe -m pip install -r backend\requirements.txt
.\backend\venv\Scripts\python.exe -m pip check
```

Configure credentials in `backend\.env` (copied from `backend\.env.example`):

```dotenv
GOOGLE_API_KEY=your_gemini_api_key
GEMINI_MODEL=
ADZUNA_APP_ID=your_adzuna_app_id
ADZUNA_APP_KEY=your_adzuna_app_key
ADZUNA_BASE_URL=https://api.adzuna.com/v1/api/jobs
```

---

## Running Tests & Verification Commands

Run from the project root (`TalentMarketScout`):

### Automated Tests (`pytest`, mocked LLM, zero Gemini quota used)

```powershell
.\backend\venv\Scripts\python.exe -m pytest backend\tests -v
```

### Interactive Phase 2 Intake CLI (Live Gemini)

```powershell
.\backend\venv\Scripts\python.exe .\backend\scripts\test_intake.py
```

Or pass a request directly:

```powershell
.\backend\venv\Scripts\python.exe .\backend\scripts\test_intake.py --request "Data Analyst, Bangalore"
```

### Phase 1 Verification Scripts

```powershell
.\backend\venv\Scripts\python.exe .\backend\scripts\test_graph.py
.\backend\venv\Scripts\python.exe .\backend\scripts\verify_apis.py
```

---

## Current Limitations (Phase 2)

- **In-memory checkpoints only**: `InMemorySaver` stores checkpoints only in process memory; restarting the Python process loses active checkpoints.
- **Optional preferences do not trigger clarification**: Absent `seniority`, `work_mode`, or `currency` are left `None` unless explicitly stated or unambiguously inferred.
- **No job search or market analysis yet**: Adzuna search planning, live job retrieval, evidence synthesis, and reporting are not implemented in Phase 2.
- **No REST API or frontend yet**: FastAPI endpoints and the React + Vite UI are deferred to later phases.
