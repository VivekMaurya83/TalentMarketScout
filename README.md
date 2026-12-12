# Talent Market Scout Agent

An evidence-backed talent market research assistant built with **LangGraph**, **LangChain**, **FastAPI**, and **Google Gemini**, using real job postings from the **Adzuna API**.

> **Status: Phase 1 (Project Foundation)**  
> This repository currently implements only the Phase 1 foundation: directory layout, virtual environment, dependency management, secure configuration, reusable Gemini and Adzuna service clients, and verification scripts. The production LangGraph agent, human-in-the-loop workflow, FastAPI endpoints, and React frontend are not implemented yet.

---

## Technology Stack

- **Language**: Python 3.11 (`backend/venv`)
- **Agent Orchestration**: LangGraph (`langgraph`)
- **LLM Integration**: LangChain (`langchain`, `langchain-google-genai`)
- **LLM Provider**: Google Gemini (Flash-family model discovery & selection)
- **Jobs Data Provider**: Adzuna REST API via `httpx`
- **Backend Framework** *(planned for later phases)*: FastAPI + Uvicorn
- **Configuration & Validation**: Pydantic v2 + Pydantic Settings + `python-dotenv`
- **Testing**: `pytest`
- **Future Frontend** *(not yet scaffolded)*: React + Vite

---

## Initial Project Structure

```text
TalentMarketScout/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── config.py              # Pydantic Settings loader for backend/.env
│   │   └── services/
│   │       ├── __init__.py
│   │       ├── llm.py             # Reusable Gemini client factory + model check
│   │       └── adzuna.py          # Minimal HTTPX client for Adzuna job search
│   ├── scripts/
│   │   ├── __init__.py
│   │   ├── test_graph.py          # Standalone LangGraph smoke test (no APIs)
│   │   └── verify_apis.py         # Gemini & Adzuna capability/connectivity check
│   ├── venv/                      # Python 3.11 virtual environment (gitignored)
│   ├── .env                       # Local secrets (gitignored)
│   ├── .env.example               # Environment variable template
│   └── requirements.txt           # Direct dependency versions verified in Phase 1
├── .gitignore
└── README.md
```

---

## Windows PowerShell Setup

### 1. Create and activate the virtual environment

From the project root (`TalentMarketScout`):

```powershell
# Create virtual environment with Python 3.11 (skip if backend\venv already exists)
py -3.11 -m venv backend\venv

# Activate the virtual environment in PowerShell
.\backend\venv\Scripts\Activate.ps1
```

*(If PowerShell blocks script execution for `Activate.ps1`, you can either run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` or invoke `.\backend\venv\Scripts\python.exe` directly without activating.)*

### 2. Install dependencies

```powershell
.\backend\venv\Scripts\python.exe -m pip install -r backend\requirements.txt
.\backend\venv\Scripts\python.exe -m pip check
```

### 3. Configure environment variables

Copy `backend\.env.example` to `backend\.env` (if not already created) and populate your credentials:

```powershell
Copy-Item backend\.env.example backend\.env
```

Edit `backend\.env`:

```dotenv
GOOGLE_API_KEY=your_gemini_api_key
GEMINI_MODEL=
ADZUNA_APP_ID=your_adzuna_app_id
ADZUNA_APP_KEY=your_adzuna_app_key
ADZUNA_BASE_URL=https://api.adzuna.com/v1/api/jobs
```

- Leave `GEMINI_MODEL=` blank to auto-select an available stable Flash-family model for your account, or set a specific model ID (for example `gemini-2.5-flash`) to validate and pin it.
- Never commit `backend/.env` to Git.

---

## Running Verification Scripts

Run from the `backend\` directory (or from the project root using the full script path):

### LangGraph Smoke Test (No API keys required)

```powershell
cd backend
.\venv\Scripts\python.exe -m scripts.test_graph
```

### Gemini & Adzuna API Verification (Requires credentials in `backend\.env`)

```powershell
cd backend
.\venv\Scripts\python.exe -m scripts.verify_apis
```

If credentials are missing from `backend/.env`, `verify_apis.py` marks those checks as `SKIPPED` without failing or fabricating results.

---

## Current Phase 1 Limitations

- **No production agent yet**: `backend/scripts/test_graph.py` is an educational two-node smoke test only. It does not include `interrupt()`, checkpointing, conditional routing, or LLM/tool nodes.
- **No FastAPI routes yet**: `fastapi` and `uvicorn` are installed for upcoming phases, but no HTTP API server is implemented.
- **No React frontend yet**: Frontend scaffolding is deferred to a later phase.
- **Minimal Adzuna client**: Only single-page search requests are implemented; full pagination, query broadening, and LLM-driven tool calling are deferred.
- **Live API checks pending credentials**: Until `GOOGLE_API_KEY`, `ADZUNA_APP_ID`, and `ADZUNA_APP_KEY` are added to `backend/.env`, live Gemini and Adzuna verification remains `SKIPPED`.
