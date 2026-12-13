"""Automated FastAPI integration tests using TestClient, mocked Gemini, and mocked Adzuna."""

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings
from app.main import create_app
from app.schemas.analysis import BatchAnalysisLLMOutput, PostingAnalysis
from app.schemas.hiring import HiringRequirements, IntakeResult
from app.schemas.report import (
    HiringOutlook,
    HiringRecommendations,
    MarketInsight,
    ReportNarrativeLLMOutput,
    SalaryBandRecommendation,
)
from app.schemas.search import SearchPlanLLMOutput
from app.services.adzuna import AdzunaPaginatedResponse


class APIFakeLLM:
    """Thread-safe scripted LLM for FastAPI TestClient runs."""

    def __init__(
        self,
        intake_steps: list[Any],
        plan_steps: list[Any],
        tool_steps: list[AIMessage],
        batch_handler,
        report_steps: list[Any],
        gate: threading.Event | None = None,
    ):
        self.intake_steps = list(intake_steps)
        self.plan_steps = list(plan_steps)
        self.tool_steps = list(tool_steps)
        self.batch_handler = batch_handler
        self.report_steps = list(report_steps)
        self.gate = gate
        self.batch_calls = 0

    def with_structured_output(self, schema: Any):
        parent = self

        class _Runner:
            def invoke(self, messages: Any) -> Any:
                name = getattr(schema, "__name__", "")
                if name == "IntakeResult":
                    if parent.gate is not None:
                        parent.gate.wait(timeout=5.0)
                    item = parent.intake_steps.pop(0)
                elif name == "SearchPlanLLMOutput":
                    item = parent.plan_steps.pop(0)
                elif name == "BatchAnalysisLLMOutput":
                    parent.batch_calls += 1
                    item = parent.batch_handler(parent.batch_calls, messages)
                elif name == "ReportNarrativeLLMOutput":
                    item = parent.report_steps.pop(0)
                else:
                    raise ValueError(f"Unexpected schema {name}")
                if isinstance(item, Exception):
                    raise item
                return item

        return _Runner()

    def bind_tools(self, _tools: list[Any]):
        parent = self

        class _Tools:
            def invoke(self, _messages: Any) -> AIMessage:
                if not parent.tool_steps:
                    return AIMessage(content="Done.")
                item = parent.tool_steps.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item

        return _Tools()


def _test_settings(**overrides: Any) -> Settings:
    defaults = {
        "_env_file": None,
        "google_api_key": "AIzaFakeSecretApiTestKey1234567",
        "adzuna_app_id": "fake-adzuna-id",
        "adzuna_app_key": "fake-adzuna-key",
        "search_min_postings": 2,
        "search_target_postings": 3,
        "search_max_unique_postings": 50,
        "search_results_per_page": 20,
        "max_concurrent_runs": 1,
        "max_retained_runs": 20,
        "max_request_chars": 200,
        "max_clarification_chars": 200,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _posting(pid: str, title: str = "Data Analyst", loc: str = "Bangalore") -> dict[str, Any]:
    return {
        "id": pid,
        "title": title,
        "company": {"display_name": f"Company {pid}"},
        "location": {"display_name": loc},
        "description": f"{title} in {loc} requiring SQL and Python.",
        "created": "2026-12-10T10:00:00Z",
        "salary_min": 1000000,
        "salary_max": 1400000,
        "salary_is_predicted": "0",
        "redirect_url": f"https://www.adzuna.in/details/{pid}",
    }


def _narrative(pids: list[str], support: int) -> ReportNarrativeLLMOutput:
    return ReportNarrativeLLMOutput(
        executive_summary="Active demand observed across real Adzuna job postings.",
        key_insights=[
            MarketInsight(
                insight_text="SQL and Python recur across analysed postings.",
                category="skills",
                confidence="Low",
                supporting_posting_count=min(support, len(pids)),
                supporting_posting_ids=pids[:2],
            )
        ],
        hiring_recommendations=HiringRecommendations(
            suggested_job_title="Data Analyst",
            suggested_title_rationale="Matches observed postings.",
            salary_band=SalaryBandRecommendation(
                status="provisional",
                currency="INR",
                period="annual",
                recommended_min=1000000.0,
                recommended_max=1400000.0,
                rationale="Based on disclosed salaries.",
            ),
            priority_skills=["SQL", "Python"],
            priority_skills_rationale="Observed in analysed batch.",
        ),
        hiring_outlook=HiringOutlook(
            classification="Competitive",
            is_provisional=True,
            rationale="Directional signal only.",
            confidence="Low",
            supporting_posting_count=support,
        ),
    )


def _poll_until(client: TestClient, thread_id: str, target_statuses: set[str], timeout_s: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_data: dict[str, Any] = {}
    while time.monotonic() < deadline:
        resp = client.get(f"/api/runs/{thread_id}")
        assert resp.status_code == 200
        last_data = resp.json()
        if last_data["status"] in target_statuses:
            return last_data
        time.sleep(0.03)
    raise AssertionError(f"Timed out waiting for {target_statuses}; last={last_data}")


def test_health_and_validation_and_unknown_thread():
    cfg = _test_settings()
    app = create_app(settings=cfg)
    with TestClient(app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        body = h.json()
        assert body["status"] == "ok"
        assert body["service"] == "Talent Market Scout API"
        assert "AIza" not in h.text

        empty_res = client.post("/api/runs", json={"request": "   "})
        assert empty_res.status_code == 422

        long_res = client.post("/api/runs", json={"request": "x" * 201})
        assert long_res.status_code == 422

        unknown = client.get("/api/runs/scout-doesnotexist")
        assert unknown.status_code == 404


def test_clear_run_202_polling_report_and_exports():
    cfg = _test_settings()
    fake_llm = APIFakeLLM(
        intake_steps=[
            IntakeResult(
                requirements=HiringRequirements(
                    role="Data Analyst", location="Bangalore", country_code="in", currency="INR"
                ),
                needs_clarification=False,
            )
        ],
        plan_steps=[
            SearchPlanLLMOutput(
                canonical_role="Data Analyst",
                alternative_titles=["BI Analyst"],
                search_keywords=["SQL"],
                planning_rationale="Test",
            )
        ],
        tool_steps=[
            AIMessage(content="", tool_calls=[{"id": "c1", "name": "search_job_postings", "args": {"title_query": "Data Analyst"}}]),
        ],
        batch_handler=lambda _n, _m: BatchAnalysisLLMOutput(
            posting_analyses=[
                PostingAnalysis(posting_id="1", extracted_skills=["SQL", "Python"]),
                PostingAnalysis(posting_id="2", extracted_skills=["SQL"]),
            ]
        ),
        report_steps=[_narrative(["1", "2"], 2)],
    )

    def fake_adzuna(**kwargs: Any) -> AdzunaPaginatedResponse:
        return AdzunaPaginatedResponse(
            ok=True,
            country="in",
            job_title=kwargs["job_title"],
            location=kwargs["location"],
            max_days_old=kwargs["max_days_old"],
            results_per_page=kwargs["results_per_page"],
            api_total_count=2,
            pages_requested=1,
            http_attempts=1,
            results=[_posting("1"), _posting("2")],
        )

    app = create_app(settings=cfg, llm=fake_llm, adzuna_paginated_fn=fake_adzuna)
    with TestClient(app) as client:
        start = client.post("/api/runs", json={"request": "Data Analyst, Bangalore"})
        assert start.status_code == 202
        tid = start.json()["thread_id"]
        assert start.json()["status"] in ("queued", "running")

        final = _poll_until(client, tid, {"completed", "completed_with_limitations"})
        assert final["report_available"] is True
        assert len(final["events"]) >= 4
        assert final["progress_counts"]["relevant_posting_count"] == 2

        report_resp = client.get(f"/api/runs/{tid}/report")
        assert report_resp.status_code == 200
        report = report_resp.json()
        assert report["hiring_demand"]["relevant_posting_count"] == 2

        json_exp = client.get(f"/api/runs/{tid}/export?format=json")
        assert json_exp.status_code == 200
        assert "application/json" in json_exp.headers["content-type"]
        assert f"talent-market-report-{tid}.json" in json_exp.headers["content-disposition"]
        assert json.loads(json_exp.text)["metadata"]["report_id"] == report["metadata"]["report_id"]

        md_exp = client.get(f"/api/runs/{tid}/export?format=markdown")
        assert md_exp.status_code == 200
        assert "text/markdown" in md_exp.headers["content-type"]
        assert "# Talent Market Intelligence Report" in md_exp.text


def test_hitl_interrupt_same_thread_resume_and_duplicate_resume_blocked():
    cfg = _test_settings()
    fake_llm = APIFakeLLM(
        intake_steps=[
            IntakeResult(
                requirements=HiringRequirements(role="Engineer", location="Texas", country_code="us", currency="USD"),
                needs_clarification=True,
                ambiguity_level="material",
                questions=["What type of engineer?", "Which city in Texas?"],
            ),
            IntakeResult(
                requirements=HiringRequirements(role="Software Engineer", location="Austin, Texas", country_code="us", currency="USD"),
                needs_clarification=False,
            ),
        ],
        plan_steps=[
            SearchPlanLLMOutput(
                canonical_role="Software Engineer",
                alternative_titles=["Software Developer"],
                search_keywords=["Python"],
                planning_rationale="US software",
            )
        ],
        tool_steps=[
            AIMessage(content="", tool_calls=[{"id": "c1", "name": "search_job_postings", "args": {"title_query": "Software Engineer"}}]),
        ],
        batch_handler=lambda _n, _m: BatchAnalysisLLMOutput(
            posting_analyses=[
                PostingAnalysis(posting_id="10", extracted_skills=["Python"]),
                PostingAnalysis(posting_id="11", extracted_skills=["Python"]),
            ]
        ),
        report_steps=[_narrative(["10", "11"], 2)],
    )

    def fake_adzuna(**kwargs: Any) -> AdzunaPaginatedResponse:
        return AdzunaPaginatedResponse(
            ok=True,
            country="us",
            job_title=kwargs["job_title"],
            location=kwargs["location"],
            max_days_old=kwargs["max_days_old"],
            results_per_page=kwargs["results_per_page"],
            api_total_count=2,
            pages_requested=1,
            http_attempts=1,
            results=[_posting("10", "Software Engineer", "Austin, TX"), _posting("11", "Software Engineer", "Austin, TX")],
        )

    app = create_app(settings=cfg, llm=fake_llm, adzuna_paginated_fn=fake_adzuna)
    with TestClient(app) as client:
        tid = client.post("/api/runs", json={"request": "Engineer, Texas"}).json()["thread_id"]
        paused = _poll_until(client, tid, {"awaiting_clarification"})
        assert paused["clarification"]["clarification_round"] == 1
        assert len(paused["clarification"]["questions"]) == 2
        assert client.get(f"/api/runs/{tid}/report").status_code == 409

        resumed = client.post(f"/api/runs/{tid}/resume", json={"answers": "Software Engineer, Austin"})
        assert resumed.status_code == 202
        assert resumed.json()["thread_id"] == tid

        done = _poll_until(client, tid, {"completed", "completed_with_limitations"})
        assert len(done["clarification_history"]) == 1
        assert done["report_available"] is True

        # Duplicate resume after completion must fail with 409
        dup = client.post(f"/api/runs/{tid}/resume", json={"answers": "Another answer"})
        assert dup.status_code == 409


def test_concurrency_limit_retention_and_sanitized_failure():
    gate = threading.Event()
    cfg = _test_settings(max_concurrent_runs=1, max_retained_runs=2)
    fake_llm = APIFakeLLM(
        intake_steps=[
            RuntimeError("Boom with AIzaFakeSecretApiTestKey1234567"),
            RuntimeError("Boom again with AIzaFakeSecretApiTestKey1234567"),
            IntakeResult(
                requirements=HiringRequirements(role="Engineer", location="Texas", country_code="us"),
                needs_clarification=True,
                ambiguity_level="material",
                questions=["Which engineering field?"],
            ),
        ],
        plan_steps=[],
        tool_steps=[],
        batch_handler=lambda *_: None,
        report_steps=[],
        gate=gate,
    )

    app = create_app(settings=cfg, llm=fake_llm)
    with TestClient(app) as client:
        r1 = client.post("/api/runs", json={"request": "Data Analyst, Bangalore"})
        assert r1.status_code == 202
        tid1 = r1.json()["thread_id"]

        # While tid1 is blocked on gate, starting a 2nd concurrent run must return 429
        r_busy = client.post("/api/runs", json={"request": "Second concurrent run"})
        assert r_busy.status_code == 429

        gate.set()
        failed_state = _poll_until(client, tid1, {"failed"})
        assert "AIzaFakeSecretApiTestKey1234567" not in json.dumps(failed_state)

        # Start 2nd run that pauses on clarification; retention limit=2 keeps both (tid1 terminal, tid2 paused)
        r2 = client.post("/api/runs", json={"request": "Engineer, Texas"})
        assert r2.status_code == 202
        tid2 = r2.json()["thread_id"]
        _poll_until(client, tid2, {"awaiting_clarification"})

        # Starting 3rd run evicts terminal tid1, NOT paused tid2!
        fake_llm.intake_steps.append(RuntimeError("Fail 3"))
        fake_llm.intake_steps.append(RuntimeError("Fail 3b"))
        r3 = client.post("/api/runs", json={"request": "Third run"})
        assert r3.status_code == 202
        tid3 = r3.json()["thread_id"]
        _poll_until(client, tid3, {"failed"})

        assert client.get(f"/api/runs/{tid1}").status_code == 404  # Evicted terminal
        assert client.get(f"/api/runs/{tid2}").status_code == 200  # Paused run preserved!
        assert client.get(f"/api/runs/{tid3}").status_code == 200


def test_sample_report_endpoints():
    cfg = _test_settings()
    app = create_app(settings=cfg)
    with TestClient(app) as client:
        samples = client.get("/api/samples")
        assert samples.status_code == 200
        items = samples.json()
        assert len(items) >= 2
        sample_id = items[0]["sample_id"]
        detail = client.get(f"/api/samples/{sample_id}")
        assert detail.status_code == 200
        assert "metadata" in detail.json()
