"""Tests for search configuration, search planning, and Adzuna HTTPX client."""

import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agent.nodes.planning import plan_search
from app.agent.state import create_initial_state
from app.config import Settings
from app.schemas.hiring import HiringRequirements, WorkMode
from app.schemas.search import SearchPlanLLMOutput
from app.services.adzuna import search_jobs, search_jobs_paginated


class ScriptedPlannerRunnable:
    def __init__(self, steps: list[Any]):
        self._steps = list(steps)
        self.calls = 0

    def invoke(self, _messages: Any) -> Any:
        self.calls += 1
        step = self._steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


class FakePlannerLLM:
    def __init__(self, steps: list[Any]):
        self.runnable = ScriptedPlannerRunnable(steps)

    def with_structured_output(self, _schema: Any) -> ScriptedPlannerRunnable:
        return self.runnable


def _test_settings(**overrides: Any) -> Settings:
    defaults = {
        "google_api_key": "fake-google-key",
        "adzuna_app_id": "secret-app-id-999",
        "adzuna_app_key": "secret-app-key-888",
        "search_results_per_page": 10,
        "search_min_postings": 20,
        "search_target_postings": 50,
        "search_max_unique_postings": 100,
        "search_max_title_variants": 4,
        "search_max_http_attempts": 15,
        "adzuna_max_retries": 2,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def test_config_rejects_invalid_search_threshold_relationships():
    with pytest.raises(ValidationError):
        _test_settings(search_min_postings=60, search_target_postings=50)

    with pytest.raises(ValidationError):
        _test_settings(search_initial_days=90, search_max_days=60)

    with pytest.raises(ValidationError):
        _test_settings(search_results_per_page=100)


def test_plan_search_validates_dedupes_caps_and_locks_constraints():
    cfg = _test_settings(search_max_title_variants=3)
    fake_llm = FakePlannerLLM(
        [
            SearchPlanLLMOutput(
                canonical_role="Data Analyst",
                alternative_titles=[
                    "data analyst",  # duplicate of requested role
                    "Business Intelligence Analyst",
                    "Data Analytics Analyst",
                    "Reporting Analyst",  # exceeds cap of 3 total variants
                ],
                search_keywords=["SQL", "Python", "Tableau"],
                planning_rationale="Targets exact and BI analyst roles.",
                assumptions=["Focused on analytics titles."],
            )
        ]
    )
    state = create_initial_state("Senior Remote Data Analyst, Bangalore")
    state["requirements"] = HiringRequirements(
        role="Data Analyst",
        location="Bangalore",
        country_code="in",
        seniority="Senior",
        work_mode=WorkMode.REMOTE,
        currency="INR",
    ).model_dump(mode="json")

    update = plan_search(state, llm=fake_llm, settings=cfg)
    assert update["status"] == "planning_search"
    plan = update["search_plan"]
    assert plan["title_variants"] == [
        "Data Analyst",
        "Business Intelligence Analyst",
        "Data Analytics Analyst",
    ]
    assert plan["location"] == "Bangalore"
    assert plan["country_code"] == "in"
    assert plan["seniority"] == "Senior"
    assert plan["work_mode"] == "remote"
    assert plan["search_window_days"] == cfg.search_initial_days
    assert plan["target_postings"] == cfg.search_target_postings


def test_plan_search_retries_malformed_and_uses_exact_role_fallback():
    cfg = _test_settings()
    # 1st attempt fails, 2nd fails -> exact-role fallback
    fake_llm = FakePlannerLLM([ValueError("bad schema"), ValueError("still bad")])
    state = create_initial_state("Data Analyst, Bangalore")
    state["requirements"] = HiringRequirements(
        role="Data Analyst", location="Bangalore", country_code="in"
    ).model_dump(mode="json")

    update = plan_search(state, llm=fake_llm, settings=cfg)
    assert fake_llm.runnable.calls == 2
    assert update["status"] == "planning_search"
    assert update["search_plan"]["title_variants"] == ["Data Analyst"]
    assert any("fallback" in w.lower() for w in update["warnings"])


def test_adzuna_pagination_stops_when_partial_page_returned():
    cfg = _test_settings(search_results_per_page=2)
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if "/search/1" in request.url.path:
            body = {"count": 3, "results": [{"id": "1", "title": "A"}, {"id": "2", "title": "B"}]}
        else:
            body = {"count": 3, "results": [{"id": "3", "title": "C"}]}
        return httpx.Response(200, json=body)

    res = search_jobs_paginated(
        country="in",
        job_title="Data Analyst",
        location="Bangalore",
        max_pages=3,
        results_per_page=2,
        settings=cfg,
        transport=httpx.MockTransport(handler),
    )
    assert res.ok is True
    assert res.api_total_count == 3
    assert res.pages_requested == 2
    assert res.http_attempts == 2
    assert len(res.results) == 3
    assert len(seen_urls) == 2


def test_adzuna_empty_results_is_ok():
    cfg = _test_settings()
    transport = httpx.MockTransport(
        lambda _req: httpx.Response(200, json={"count": 0, "results": []})
    )
    res = search_jobs(
        country="in",
        job_title="Rare Quantum Role",
        location="Bangalore",
        settings=cfg,
        transport=transport,
    )
    assert res.ok is True
    assert res.total_count == 0
    assert res.results == []
    assert res.http_attempts == 1


def test_adzuna_429_retries_with_retry_after_and_respects_budget():
    cfg = _test_settings(adzuna_max_retries=2)
    calls = 0
    sleep_delays: list[float] = []

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "2"})
        return httpx.Response(200, json={"count": 1, "results": [{"id": "10", "title": "OK"}]})

    res = search_jobs(
        country="us",
        job_title="Software Engineer",
        location="Austin",
        settings=cfg,
        transport=httpx.MockTransport(handler),
        sleep_fn=lambda d: sleep_delays.append(d),
    )
    assert res.ok is True
    assert res.http_attempts == 2
    assert sleep_delays == [2.0]


def test_adzuna_401_does_not_retry_and_never_leaks_credentials():
    cfg = _test_settings(adzuna_max_retries=2)
    calls = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(401, json={"error": "unauthorized"})

    res = search_jobs(
        country="us",
        job_title="Software Engineer",
        location="Austin",
        settings=cfg,
        transport=httpx.MockTransport(handler),
    )
    assert res.ok is False
    assert calls == 1
    assert res.http_attempts == 1
    assert "secret-app-id-999" not in (res.error or "")
    assert "secret-app-key-888" not in (res.error or "")


def test_adzuna_5xx_and_timeout_respect_retry_limits_and_budget():
    cfg = _test_settings(adzuna_max_retries=2)
    calls_5xx = 0

    def handler_5xx(_req: httpx.Request) -> httpx.Response:
        nonlocal calls_5xx
        calls_5xx += 1
        return httpx.Response(503)

    res_5xx = search_jobs(
        country="in",
        job_title="Data Analyst",
        location="Bangalore",
        settings=cfg,
        remaining_http_budget=2,  # Caps 1 initial + 1 retry
        transport=httpx.MockTransport(handler_5xx),
        sleep_fn=lambda _d: None,
    )
    assert res_5xx.ok is False
    assert calls_5xx == 2
    assert res_5xx.http_attempts == 2

    timeout_calls = 0

    def handler_timeout(request: httpx.Request) -> httpx.Response:
        nonlocal timeout_calls
        timeout_calls += 1
        raise httpx.ReadTimeout("timed out", request=request)

    res_timeout = search_jobs(
        country="in",
        job_title="Data Analyst",
        location="Bangalore",
        settings=cfg,
        transport=httpx.MockTransport(handler_timeout),
        sleep_fn=lambda _d: None,
    )
    assert res_timeout.ok is False
    assert timeout_calls == 3  # 1 initial + 2 retries
    assert "secret-app-id-999" not in (res_timeout.error or "")
    assert "secret-app-key-888" not in (res_timeout.error or "")


def test_adzuna_title_only_parameter_sent_cleanly():
    cfg = _test_settings()
    captured_params: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_params.update(dict(request.url.params))
        return httpx.Response(200, json={"count": 1, "results": [{"id": "1", "title": "Software Engineer"}]})

    res = search_jobs(
        country="us",
        job_title="Software Engineer",
        title_only="Software Engineer",
        location="Austin, Texas",
        sort_by="relevance",
        settings=cfg,
        transport=httpx.MockTransport(handler),
    )
    assert res.ok is True
    assert captured_params.get("title_only") == "Software Engineer"
    assert "what" not in captured_params
    assert captured_params.get("sort_by") == "relevance"
