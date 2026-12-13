"""Comprehensive Phase 5.1 regression tests for Gemini reliability, failover, budgets & graph resilience."""

import sys
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from pydantic import BaseModel

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agent.graph import build_scout_graph, make_thread_config  # noqa: E402
from app.agent.state import create_initial_state  # noqa: E402
from app.config import Settings  # noqa: E402
from app.schemas.hiring import HiringRequirements, IntakeResult  # noqa: E402
from app.schemas.search import SearchPlanLLMOutput  # noqa: E402
from app.services.adzuna import AdzunaPaginatedResponse  # noqa: E402
from app.services.llm import (  # noqa: E402
    GeminiDeprecatedModelError,
    GeminiModelUnavailableError,
    is_deprecated_gemini_model,
    resolve_gemini_model,
)
from app.services.llm_manager import (  # noqa: E402
    GeminiClientManager,
    classify_provider_error,
    sanitize_secret_text,
)


class _Out(BaseModel):
    answer: str


@tool
def _ping_tool(code: str) -> str:
    """Ping test tool."""
    return code


class _FakeClock:
    def __init__(self, initial: float = 1000.0):
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _MultiModeLLM:
    def __init__(self, key_tag: str, model: str, actions: list[Any]):
        self.key_tag = key_tag
        self.model = model
        self._actions = list(actions)

    def invoke(self, _messages: Any) -> Any:
        item = self._actions.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def with_structured_output(self, _schema: Any):
        parent = self

        class _Structured:
            def invoke(self, messages: Any) -> Any:
                return parent.invoke(messages)

        return _Structured()

    def bind_tools(self, _tools: list[Any]):
        parent = self

        class _Tools:
            def invoke(self, messages: Any) -> Any:
                return parent.invoke(messages)

        return _Tools()


def test_env_parsing_whitespace_comma_only_empty_dedup_and_missing():
    """Verify comma-only, whitespace-only, duplicates, empty segments, and missing credentials."""
    whitespace_only = Settings(_env_file=None, google_api_keys="   \t  ", google_api_key="legacy-1")
    assert [s.get_secret_value() for s in whitespace_only.get_google_api_keys()] == ["legacy-1"]

    comma_only = Settings(_env_file=None, google_api_keys=" , ,  , ", google_api_key="legacy-2")
    assert [s.get_secret_value() for s in comma_only.get_google_api_keys()] == ["legacy-2"]

    multi = Settings(
        _env_file=None,
        google_api_keys=" k1 , , k2 , k1 , k3 ",
        google_api_key="legacy-ignored",
    )
    assert [s.get_secret_value() for s in multi.get_google_api_keys()] == ["k1", "k2", "k3"]

    none_cfg = Settings(_env_file=None, google_api_keys=" , ", google_api_key="  ")
    assert none_cfg.get_google_api_keys() == []
    assert none_cfg.has_gemini_credentials() is False


def test_scoped_quota_shared_project_vs_independent_accounts_and_complete_fallback():
    """Independent accounts rotate across primary/fallback; shared project scopes block together."""
    cfg_indep = Settings(
        _env_file=None,
        google_api_keys="k1,k2,k3",
        gemini_model="gemini-3.5-flash-lite",
        gemini_fallback_model="gemini-4-hydrogen",
        llm_enable_failover=True,
        llm_max_retries=0,
    )
    targets_seen: list[tuple[str, str]] = []

    def _indep_factory(**kw: Any) -> _MultiModeLLM:
        key, model = kw["api_key"], kw["model"]
        targets_seen.append((key, model))
        if (key, model) == ("k3", "gemini-4-hydrogen"):
            return _MultiModeLLM(key, model, [_Out(answer="ok-k3-fallback")])
        if model == "gemini-3.5-flash-lite":
            return _MultiModeLLM(
                key, model, [RuntimeError("429 RESOURCE_EXHAUSTED: You exceeded your current quota.")]
            )
        return _MultiModeLLM(key, model, [RuntimeError("503 UNAVAILABLE")])

    mgr = GeminiClientManager(
        settings=cfg_indep,
        client_factory=_indep_factory,
        model_resolver=lambda **kw: kw.get("requested_model") or "gemini-3.5-flash-lite",
        sleep_fn=lambda _s: None,
        jitter_fn=lambda _b: 0.0,
    )
    # Verify complete candidate list includes ALL 3 keys on primary AND ALL 3 keys on fallback (no early break!)
    assert [(lbl, mdl) for lbl, _sec, mdl in mgr._candidate_targets()] == [
        ("primary", "gemini-3.5-flash-lite"),
        ("backup_1", "gemini-3.5-flash-lite"),
        ("backup_2", "gemini-3.5-flash-lite"),
        ("primary", "gemini-4-hydrogen"),
        ("backup_1", "gemini-4-hydrogen"),
        ("backup_2", "gemini-4-hydrogen"),
    ]

    outcome = mgr.invoke_structured(["hi"], _Out)
    assert outcome.ok is True
    assert outcome.client_label == "backup_2"
    assert outcome.model_used == "gemini-4-hydrogen"
    assert outcome.credential_failovers >= 1
    assert outcome.model_fallbacks >= 1
    # Recent successful target (backup_2, gemini-4-hydrogen) should now be preferred at index 0
    assert mgr._candidate_targets()[0][0] == "backup_2"
    assert mgr._candidate_targets()[0][2] == "gemini-4-hydrogen"

    # Now test explicit shared GCP project scope: primary + backup_1 share scope 'proj_x'
    cfg_shared = Settings(
        _env_file=None,
        google_api_keys="sk1,sk2,sk3",
        google_key_project_groups="primary:proj_x,backup_1:proj_x,backup_2:proj_y",
        gemini_model="gemini-3.5-flash-lite",
        gemini_fallback_model="gemini-4-hydrogen",
        llm_enable_failover=True,
        llm_max_retries=0,
    )
    shared_calls: list[tuple[str, str]] = []

    def _shared_factory(**kw: Any) -> _MultiModeLLM:
        key, model = kw["api_key"], kw["model"]
        shared_calls.append((key, model))
        if key == "sk1" and model == "gemini-3.5-flash-lite":
            return _MultiModeLLM(
                key, model, [RuntimeError("429 RESOURCE_EXHAUSTED: exceeded your current quota")]
            )
        return _MultiModeLLM(key, model, [_Out(answer="ok-sk3")])

    mgr_shared = GeminiClientManager(
        settings=cfg_shared,
        client_factory=_shared_factory,
        model_resolver=lambda **kw: kw.get("requested_model") or "gemini-3.5-flash-lite",
        sleep_fn=lambda _s: None,
        jitter_fn=lambda _b: 0.0,
    )
    out_shared = mgr_shared.invoke_structured(["hi"], _Out)
    assert out_shared.ok is True
    # sk2 was skipped cleanly because it shares proj_x with sk1; sk3 (proj_y) succeeded!
    assert shared_calls == [("sk1", "gemini-3.5-flash-lite"), ("sk3", "gemini-3.5-flash-lite")]


def test_error_classification_and_deprecated_model_exclusion():
    """Verify distinct classification of provider errors, timeouts, invalid requests, and deprecated models."""
    assert classify_provider_error(RuntimeError("API_KEY_INVALID")).category == "invalid_api_key"
    assert classify_provider_error(RuntimeError("HTTP 401 unauthorized")).category == "auth_failure"
    assert classify_provider_error(RuntimeError("403 PERMISSION_DENIED")).category == "permission_denied"
    assert classify_provider_error(GeminiModelUnavailableError("missing")).category == "model_unavailable"
    assert classify_provider_error(GeminiDeprecatedModelError("retired")).category == "deprecated_model"
    assert classify_provider_error(RuntimeError("429 rate limit exceeded, retry in 4s")).category == "rate_limit"
    assert classify_provider_error(RuntimeError("429 RESOURCE_EXHAUSTED: exceeded your current quota")).category == "daily_quota_exhausted"
    assert classify_provider_error(RuntimeError("500 internal server error")).category == "http_500"
    assert classify_provider_error(RuntimeError("503 service unavailable")).category == "http_503"
    assert classify_provider_error(RuntimeError("504 DEADLINE_EXCEEDED")).category == "http_504"
    assert classify_provider_error(TimeoutError("Read timed out")).category == "network_timeout"
    assert classify_provider_error(ConnectionError("Connection refused")).category == "connection_failure"
    assert classify_provider_error(RuntimeError("400 INVALID_ARGUMENT")).category == "invalid_request"
    assert classify_provider_error(ValueError("JSON validation failed")).category == "malformed_output"

    assert is_deprecated_gemini_model("gemini-4-argon") is True
    assert is_deprecated_gemini_model("gemini-2.5-flash") is True
    assert is_deprecated_gemini_model("gemini-3.5-flash-lite") is False

    cfg = Settings(_env_file=None, google_api_key="k1", gemini_model="gemini-4-argon")
    try:
        resolve_gemini_model(settings=cfg, verify_availability=False)
        assert False, "Deprecated model must raise GeminiDeprecatedModelError"
    except GeminiDeprecatedModelError:
        pass


def test_cooldown_expiry_with_controllable_clock_and_model_unavailable_not_disabling_key():
    """Verify transient cooldown expires cleanly and unavailable primary model still tries fallback on same key."""
    clock = _FakeClock(100.0)
    cfg = Settings(
        _env_file=None,
        google_api_keys="k1,k2",
        gemini_model="gemini-3.5-flash-lite",
        gemini_fallback_model="gemini-4-hydrogen",
        llm_max_retries=0,
        llm_transient_cooldown_seconds=30.0,
    )
    calls: list[tuple[str, str]] = []

    def _factory(**kw: Any) -> _MultiModeLLM:
        key, model = kw["api_key"], kw["model"]
        calls.append((key, model))
        if key == "k1" and model == "gemini-3.5-flash-lite":
            return _MultiModeLLM(key, model, [RuntimeError("503 UNAVAILABLE"), AIMessage(content="k1-recovered")])
        return _MultiModeLLM(key, model, [AIMessage(content="k2-ok"), AIMessage(content="k2-ok2")])

    mgr = GeminiClientManager(
        settings=cfg,
        client_factory=_factory,
        model_resolver=lambda **kw: kw.get("requested_model") or "gemini-3.5-flash-lite",
        sleep_fn=lambda _s: None,
        clock_fn=clock,
        jitter_fn=lambda _b: 0.0,
    )
    out1 = mgr.invoke_plain(["hello"])
    assert out1.ok is True
    assert out1.client_label == "backup_1"
    # k1 is currently in 30s transient cooldown; backup_1 is eligible
    assert mgr.get_availability_status() == "eligible"
    snap = {item["label"]: item for item in mgr.get_availability_snapshot()}
    assert snap["primary"]["status"] == "temporarily_unavailable"

    # Advance clock past 30s cooldown -> primary should expire back to 'available'
    clock.advance(31.0)
    snap_after = {item["label"]: item for item in mgr.get_availability_snapshot()}
    assert snap_after["primary"]["status"] == "available"

    # Model unavailable on primary only must NOT invalidate Key 1 for fallback model!
    cfg_single_fallback = Settings(
        _env_file=None,
        google_api_key="k_only",
        gemini_model="gemini-missing-model",
        gemini_fallback_model="gemini-4-hydrogen",
        llm_max_retries=0,
    )

    def _resolver(**kw: Any) -> str:
        req = kw.get("requested_model")
        if req == "gemini-missing-model":
            raise GeminiModelUnavailableError("not available")
        return req or "gemini-4-hydrogen"

    mgr2 = GeminiClientManager(
        settings=cfg_single_fallback,
        client_factory=lambda **kw: _MultiModeLLM(kw["api_key"], kw["model"], [AIMessage(content="fallback-ok")]),
        model_resolver=_resolver,
        sleep_fn=lambda _s: None,
    )
    assert mgr2.is_quota_exhausted() is False
    out2 = mgr2.invoke_plain(["test"])
    assert out2.ok is True
    assert out2.model_used == "gemini-4-hydrogen"


def test_run_level_budget_and_graph_preservation_on_quota_exhaustion():
    """Run-level budget prevents excessive calls across nodes while preserving retrieved postings and partial report."""
    cfg = Settings(
        _env_file=None,
        google_api_keys="AIzaFakeKey111111111111,AIzaFakeKey222222222222",
        adzuna_app_id="fake-id",
        adzuna_app_key="fake-key",
        gemini_model="gemini-3.5-flash-lite",
        gemini_fallback_model="gemini-4-hydrogen",
        llm_max_retries=0,
        llm_run_max_calls=4,  # Tight run-level cap: Intake(1) + Planning(1) + Retrieval(1) + Batch(1) -> Report falls back cleanly!
        search_min_postings=1,
        search_target_postings=2,
        search_results_per_page=10,
        analysis_batch_size=10,
    )

    class _QuotaLaterLLM:
        def with_structured_output(self, schema: Any):
            class _Struct:
                def invoke(self, _msgs: Any) -> Any:
                    if schema.__name__ == "IntakeResult":
                        return IntakeResult(
                            requirements=HiringRequirements(
                                role="Data Analyst", location="Bangalore", country_code="in", currency="INR"
                            ),
                            needs_clarification=False,
                        )
                    if schema.__name__ == "SearchPlanLLMOutput":
                        return SearchPlanLLMOutput(
                            canonical_role="Data Analyst",
                            alternative_titles=["Data Analyst"],
                            search_keywords=["sql"],
                            planning_rationale="Test",
                        )
                    raise RuntimeError("429 RESOURCE_EXHAUSTED: exceeded your current quota")

            return _Struct()

        def bind_tools(self, _tools: list[Any]):
            class _Bound:
                def invoke(self, _msgs: Any) -> AIMessage:
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "tc_1",
                                "name": "search_job_postings",
                                "args": {"title_query": "Data Analyst"},
                            }
                        ],
                    )

            return _Bound()

    def _fake_adzuna(**kwargs: Any) -> AdzunaPaginatedResponse:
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
            results=[
                {
                    "id": "p1",
                    "title": "Data Analyst",
                    "company": {"display_name": "Acme"},
                    "location": {"display_name": "Bangalore"},
                    "description": "Data Analyst with SQL and Python.",
                    "created": "2026-12-10T10:00:00Z",
                    "salary_min": 1000000,
                    "salary_max": 1200000,
                    "salary_is_predicted": "0",
                    "redirect_url": "https://example.com/p1",
                }
            ],
        )

    mgr = GeminiClientManager(
        settings=cfg,
        injected_llm=_QuotaLaterLLM(),
        sleep_fn=lambda _s: None,
    )
    graph = build_scout_graph(settings=cfg, adzuna_paginated_fn=_fake_adzuna, llm_manager=mgr)
    final_state = graph.invoke(
        create_initial_state("Data Analyst, Bangalore"),
        config=make_thread_config("phase51-budget-test"),
    )

    assert final_state["llm_usage"]["provider_attempts"] <= cfg.llm_run_max_calls
    assert len(final_state["relevant_postings"]) == 1
    assert final_state["market_brief"] is not None
    assert final_state["report_status"] == "report_ready_with_limitations"
    assert final_state["market_brief"]["hiring_demand"]["relevant_posting_count"] == 1
    assert final_state["market_brief"]["hiring_outlook"]["confidence"] == "Low"
    assert sanitize_secret_text("AIzaFakeKey111111111111", cfg) == "[REDACTED]"


def test_sdk_max_retries_one_attempt_and_hitl_resume_budget_persistence():
    """Verify create_gemini_llm enforces max_retries=1 and HITL resume preserves prior LLM attempt budget."""
    from langgraph.types import Command
    from app.services.llm import create_gemini_llm

    cfg = Settings(
        _env_file=None,
        google_api_key="fake-key-for-client-init",
        gemini_model="gemini-3.5-flash-lite",
        llm_request_timeout_seconds=25.0,
        llm_run_max_calls=3,  # Intake Round 1 (1) + Intake Round 2 after resume (1) + Planning (1) -> Retrieval skipped!
        adzuna_app_id="fake-id",
        adzuna_app_key="fake-key",
        search_min_postings=1,
        search_target_postings=2,
        search_results_per_page=10,
    )
    client = create_gemini_llm(settings=cfg, verify_model=False)
    assert client.max_retries == 1
    assert float(client.timeout) == 25.0

    call_log: list[str] = []

    class _HitlLLM:
        def with_structured_output(self, schema: Any):
            class _Struct:
                def invoke(self, _msgs: Any) -> Any:
                    call_log.append(schema.__name__)
                    if schema.__name__ == "IntakeResult":
                        if call_log.count("IntakeResult") == 1:
                            return IntakeResult(
                                requirements=HiringRequirements(role="Engineer", location="Texas", country_code="us", currency="USD"),
                                needs_clarification=True,
                                questions=["Which engineering discipline?"],
                            )
                        return IntakeResult(
                            requirements=HiringRequirements(role="Software Engineer", location="Austin, Texas", country_code="us", currency="USD"),
                            needs_clarification=False,
                        )
                    return SearchPlanLLMOutput(
                        canonical_role="Software Engineer",
                        alternative_titles=["Software Engineer"],
                        search_keywords=["python"],
                        planning_rationale="Test",
                    )

            return _Struct()

        def bind_tools(self, _tools: list[Any]):
            class _Bound:
                def invoke(self, _msgs: Any) -> AIMessage:
                    call_log.append("bind_tools")
                    return AIMessage(content="Should not be called after run budget exhausted")

            return _Bound()

    def _fake_adzuna(**kwargs: Any) -> AdzunaPaginatedResponse:
        return AdzunaPaginatedResponse(
            ok=True,
            country="us",
            job_title=kwargs["job_title"],
            location=kwargs["location"],
            max_days_old=kwargs["max_days_old"],
            results_per_page=kwargs["results_per_page"],
            api_total_count=1,
            pages_requested=1,
            http_attempts=1,
            results=[],
        )

    mgr = GeminiClientManager(settings=cfg, injected_llm=_HitlLLM(), sleep_fn=lambda _s: None)
    graph = build_scout_graph(settings=cfg, adzuna_paginated_fn=_fake_adzuna, llm_manager=mgr)
    thread_cfg = make_thread_config("phase51-hitl-budget")

    paused = graph.invoke(create_initial_state("Engineer, Texas"), config=thread_cfg)
    assert paused["llm_usage"]["provider_attempts"] == 1
    assert "__interrupt__" in paused

    resumed = graph.invoke(Command(resume="Software Engineer in Austin"), config=thread_cfg)
    # 1 (intake round 1) + 1 (intake round 2) + 1 (planning) == 3 == llm_run_max_calls
    assert resumed["llm_usage"]["provider_attempts"] == 3
    assert "bind_tools" not in call_log
    assert any("budget exhausted" in w.lower() for w in resumed["warnings"])
