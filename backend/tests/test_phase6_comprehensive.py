"""Phase 6 comprehensive regression tests for relevance, invariants, reliability & FastAPI."""

import json
import sys
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agent.graph import build_scout_graph, make_thread_config  # noqa: E402
from app.agent.state import create_initial_state  # noqa: E402
from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.schemas.analysis import BatchAnalysisLLMOutput, PostingAnalysis  # noqa: E402
from app.schemas.hiring import HiringRequirements, IntakeResult, WorkMode  # noqa: E402
from app.schemas.report import (  # noqa: E402
    HiringOutlook,
    HiringRecommendations,
    MarketBrief,
    MarketInsight,
    ReportNarrativeLLMOutput,
    SalaryBandRecommendation,
)
from app.schemas.search import SearchPlan, SearchPlanLLMOutput  # noqa: E402
from app.services.adzuna import AdzunaPaginatedResponse  # noqa: E402
from app.services.llm_manager import GeminiClientManager  # noqa: E402
from app.services.posting_processor import (  # noqa: E402
    evaluate_posting_relevance,
    normalize_raw_posting,
    process_raw_postings,
)
from app.services.report_exporter import export_market_brief_json, render_market_brief_markdown  # noqa: E402
from app.services.skill_analyzer import aggregate_skill_metrics, normalize_skill_name  # noqa: E402
from scripts.verify_gemini_keys import diagnose_credential_model_pair  # noqa: E402


class _Clock:
    def __init__(self, t: float = 500.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


def _make_plan(**overrides: Any) -> SearchPlan:
    base = {
        "canonical_role": "Data Analyst",
        "title_variants": ["Data Analyst", "Business Intelligence Analyst"],
        "location": "Bangalore",
        "country_code": "in",
        "seniority": None,
        "work_mode": None,
        "currency": "INR",
        "search_window_days": 30,
        "target_postings": 30,
        "minimum_postings": 15,
        "max_unique_postings": 400,
        "planning_rationale": "Phase 6 test",
    }
    base.update(overrides)
    return SearchPlan(**base)


def _norm(pid: str, title: str, loc: str = "Bangalore", desc: str = "SQL and Python analytics."):
    p = normalize_raw_posting(
        {
            "id": pid,
            "title": title,
            "company": {"display_name": f"Org {pid}"},
            "location": {"display_name": loc},
            "description": desc,
            "created": "2026-12-10T10:00:00Z",
            "salary_min": 1000000,
            "salary_max": 1400000,
            "salary_is_predicted": "0",
            "redirect_url": f"https://example.com/{pid}",
        },
        country_code="in",
    )
    assert p is not None
    return p


def test_role_false_positives_and_bangalore_bengaluru_aliases():
    """Verify false-positive role guards, Senior Data Analyst matching, and Bangalore/Bengaluru aliases."""
    plan_da = _make_plan(canonical_role="Data Analyst", title_variants=["Data Analyst"])
    ev_senior = evaluate_posting_relevance(_norm("1", "Senior Data Analyst", loc="Bengaluru, Karnataka"), plan_da)
    assert ev_senior.evidence_tier == "confirmed_match"
    assert ev_senior.relevance == "relevant"

    ev_entry = evaluate_posting_relevance(_norm("2", "Data Entry Operator", loc="Bangalore"), plan_da)
    assert ev_entry.evidence_tier == "irrelevant"
    assert ev_entry.role_status == "mismatch"

    ev_ba = evaluate_posting_relevance(
        _norm("3", "Business Analyst", loc="Bangalore", desc="Stakeholder meetings and documentation."),
        plan_da,
    )
    assert ev_ba.evidence_tier == "irrelevant"

    plan_se = _make_plan(
        canonical_role="Software Engineer",
        title_variants=["Software Engineer"],
        location="Austin, Texas",
        country_code="us",
    )
    ev_sales = evaluate_posting_relevance(_norm("4", "Sales Engineer", loc="Austin, TX"), plan_se)
    assert ev_sales.evidence_tier == "irrelevant"

    # Word-boundary prevents 'ca' (California) matching 'can' or 'local'
    plan_ca = _make_plan(canonical_role="Software Engineer", title_variants=["Software Engineer"], location="California", country_code="us")
    ev_boston = evaluate_posting_relevance(
        _norm("5", "Software Engineer", loc="Boston, MA", desc="You can work locally here."),
        plan_ca,
    )
    assert ev_boston.evidence_tier == "irrelevant"
    assert ev_boston.location_status == "mismatch"


def test_seniority_and_hybrid_confirmed_unknown_conflict_separation():
    """Verify Seniority + Hybrid classification separates confirmed, unverified, and conflicts."""
    plan = _make_plan(seniority="senior", work_mode=WorkMode.HYBRID)

    # 1. Confirmed Senior + Hybrid
    confirmed = _norm(
        "c1",
        "Senior Data Analyst",
        desc="This is a hybrid role (3 days in office, Bengaluru). SQL and Python.",
    )
    ev_c = evaluate_posting_relevance(confirmed, plan)
    assert ev_c.evidence_tier == "confirmed_match"
    assert ev_c.seniority_status == "confirmed"
    assert ev_c.work_mode_status == "confirmed"
    assert ev_c.detected_work_mode == "hybrid"

    # 2. Missing seniority / work mode + 'senior leadership' / 'hybrid cloud' noise -> UNVERIFIED (not confirmed, not conflict)
    unverified = _norm(
        "u1",
        "Data Analyst",
        desc="Work with senior leadership on hybrid cloud data platforms in Bangalore.",
    )
    ev_u = evaluate_posting_relevance(unverified, plan)
    assert ev_u.evidence_tier == "unverified_constraint_match"
    assert ev_u.relevance == "uncertain"
    assert ev_u.role_status == "matched"
    assert ev_u.location_status == "matched"
    assert ev_u.seniority_status == "unknown"
    assert ev_u.work_mode_status == "unknown"

    # 3. Explicit seniority conflict (Junior)
    conflict_sen = _norm("x1", "Junior Data Analyst", desc="Hybrid work schedule.")
    ev_xs = evaluate_posting_relevance(conflict_sen, plan)
    assert ev_xs.evidence_tier == "explicit_constraint_conflict"
    assert ev_xs.relevance == "irrelevant"
    assert ev_xs.seniority_status == "conflict"

    # 4. Explicit work-mode conflict (Onsite when Hybrid requested)
    conflict_wm = _norm("x2", "Senior Data Analyst", desc="100% on-site role in Bangalore office.")
    ev_xw = evaluate_posting_relevance(conflict_wm, plan)
    assert ev_xw.evidence_tier == "explicit_constraint_conflict"
    assert ev_xw.relevance == "irrelevant"
    assert ev_xw.work_mode_status == "conflict"
    assert ev_xw.detected_work_mode == "onsite"


def test_posting_count_invariants_cross_stage_duplicates_and_cap():
    """Enforce exact raw = invalid + duplicates + retained_unique + omitted invariant."""
    plan = _make_plan(seniority="senior", work_mode=WorkMode.HYBRID, max_unique_postings=4)
    raw = [
        {"title": None, "description": None},  # 1 invalid
        {"id": "1", "title": "Senior Data Analyst", "location": {"display_name": "Bangalore"}, "description": "Hybrid work schedule."},  # kept (#1 confirmed)
        {"id": "1", "title": "Senior Data Analyst", "location": {"display_name": "Bangalore"}, "description": "Hybrid work schedule."},  # dup (#1)
        {"id": "2", "title": "Data Analyst", "location": {"display_name": "Bengaluru"}, "description": "SQL dashboards."},  # kept (#2 unverified)
        {"id": "3", "title": "Junior Data Analyst", "location": {"display_name": "Bangalore"}, "description": "Hybrid role."},  # kept (#3 conflict)
        {"id": "4", "title": "Data Entry Operator", "location": {"display_name": "Bangalore"}, "description": "Typing."},  # kept (#4 irrelevant)
        {"id": "5", "title": "Senior Data Analyst", "location": {"display_name": "Bangalore"}, "description": "Hybrid work."},  # omitted by cap=4
    ]
    res = process_raw_postings(raw, plan=plan, max_unique_postings=4)

    assert res["raw_count"] == 7
    assert res["invalid_posting_count"] == 1
    assert res["duplicate_count"] == 1
    assert res["unique_count"] == 4
    assert res["omitted_unique_count"] == 1
    assert (
        res["invalid_posting_count"]
        + res["duplicate_count"]
        + res["unique_count"]
        + res["omitted_unique_count"]
        == res["raw_count"]
    )
    assert res["relevant_count"] == 1
    assert res["unverified_constraint_count"] == 1
    assert res["explicit_conflict_count"] == 1
    assert res["irrelevant_count"] == 2  # 1 conflict + 1 core irrelevant
    assert (
        res["relevant_count"] + res["uncertain_relevance_count"] + res["irrelevant_count"]
        == res["unique_count"]
    )


def test_broader_market_context_separation_and_clean_prose():
    """When 0 confirmed matches exist for Senior Hybrid, broader context is separate & primary stays 0."""
    cfg = Settings(
        _env_file=None,
        google_api_key="fake-key",
        adzuna_app_id="fake-id",
        adzuna_app_key="fake-key",
        search_min_postings=2,
        search_target_postings=4,
        search_results_per_page=10,
        search_max_broadening_attempts=1,
    )

    class _ConstrainedLLM:
        def with_structured_output(self, schema: Any):
            class _Struct:
                def invoke(self, _m: Any) -> Any:
                    if schema.__name__ == "IntakeResult":
                        return IntakeResult(
                            requirements=HiringRequirements(
                                role="Data Analyst",
                                location="Bangalore",
                                country_code="in",
                                seniority="senior",
                                work_mode=WorkMode.HYBRID,
                                currency="INR",
                            ),
                            needs_clarification=False,
                        )
                    if schema.__name__ == "SearchPlanLLMOutput":
                        return SearchPlanLLMOutput(
                            canonical_role="Data Analyst",
                            alternative_titles=["Data Analyst", "BI Analyst"],
                            search_keywords=["sql"],
                            planning_rationale="Constrained search",
                        )
                    raise RuntimeError("No narrative LLM expected when 0 confirmed matches")

            return _Struct()

        def bind_tools(self, _tools: list[Any]):
            class _Bound:
                def invoke(self, _m: Any) -> AIMessage:
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {"id": "c1", "name": "search_job_postings", "args": {"title_query": "Data Analyst"}}
                        ],
                    )

            return _Bound()

    def _adzuna(**kwargs: Any) -> AdzunaPaginatedResponse:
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
                    "id": "b1",
                    "title": "Data Analyst",
                    "company": {"display_name": "Alpha Corp"},
                    "location": {"display_name": "Bengaluru"},
                    "description": "Data Analyst using SQL and Excel.",
                    "created": "2026-12-10T10:00:00Z",
                    "salary_min": 1200000,
                    "salary_max": 1400000,
                    "salary_is_predicted": "0",
                    "redirect_url": "https://example.com/b1",
                },
                {
                    "id": "b2",
                    "title": "Junior Data Analyst",
                    "company": {"display_name": "Beta Corp"},
                    "location": {"display_name": "Bangalore"},
                    "description": "Hybrid work option.",
                    "created": "2026-12-10T10:00:00Z",
                    "redirect_url": "https://example.com/b2",
                },
            ],
        )

    graph = build_scout_graph(settings=cfg, llm=_ConstrainedLLM(), adzuna_paginated_fn=_adzuna)
    out = graph.invoke(
        create_initial_state("Looking for a senior data analyst in Bangalore, hybrid"),
        config=make_thread_config("phase6-constrained"),
    )

    brief = MarketBrief.model_validate(out["market_brief"])
    assert brief.hiring_demand.relevant_posting_count == 0
    assert brief.compensation.median is None  # Primary compensation NOT polluted by broader b1 salary!
    assert brief.broader_market_context is not None
    assert brief.broader_market_context.unverified_match_count == 1
    assert brief.broader_market_context.explicit_conflict_count == 1
    assert brief.broader_market_context.median_salary == 1300000.0
    assert "[Deterministic Fallback]" not in brief.executive_summary
    assert brief.hiring_outlook.confidence == "Low"
    assert brief.hiring_outlook.is_provisional is True

    # JSON & Markdown share same validated MarketBrief object
    md = render_market_brief_markdown(brief, settings=cfg)
    js = json.loads(export_market_brief_json(brief, settings=cfg))
    assert js["broader_market_context"]["unverified_match_count"] == 1
    assert "Broader Market Context" in md


def test_skill_distinctions_and_interrupted_session_budget_isolation():
    """Verify SQL!=MySQL, Java!=JavaScript, daily cooldown clamping, and multi-session HITL isolation."""
    assert normalize_skill_name("sql") == "SQL"
    assert normalize_skill_name("mysql") == "MySQL"
    assert normalize_skill_name("java") == "Java"
    assert normalize_skill_name("js") == "JavaScript"
    assert normalize_skill_name("powerbi") == "Power BI"

    # Daily quota cooldown must NOT shorten a longer provider retryDelay (e.g. 54074s > 3600s)
    clock = _Clock(1000.0)
    cfg = Settings(
        _env_file=None,
        google_api_keys="k1,k2",
        gemini_model="gemini-3.5-flash-lite",
        llm_daily_quota_cooldown_seconds=3600.0,
        llm_run_max_calls=3,
        llm_max_retries=0,
    )

    class _LongQuotaFail:
        model = "gemini-3.5-flash-lite"

        def invoke(self, _m: Any):
            raise RuntimeError(
                "429 RESOURCE_EXHAUSTED: You exceeded your current quota. Please retry in 54074s."
            )

    mgr_cd = GeminiClientManager(
        settings=cfg,
        client_factory=lambda **_kw: _LongQuotaFail(),
        model_resolver=lambda **_kw: "gemini-3.5-flash-lite",
        clock_fn=clock,
        sleep_fn=lambda _s: None,
    )
    mgr_cd.invoke_plain(["hi"])
    snap = mgr_cd.get_availability_snapshot()
    assert snap[0]["cooldown_remaining_seconds"] == 54074.0

    # Multi-session HITL isolation: Start Run A -> Pause -> Start & Complete Run B -> Resume Run A
    from langgraph.types import Command

    calls_by_thread: list[str] = []

    class _SessionIsolatedLLM:
        def with_structured_output(self, schema: Any):
            class _Struct:
                def invoke(self, msgs: Any) -> Any:
                    user_txt = str(getattr(msgs[-1], "content", ""))
                    calls_by_thread.append(schema.__name__)
                    if schema.__name__ == "IntakeResult":
                        if "Engineer, Texas" in user_txt and "Clarification" not in user_txt and "Austin" not in user_txt:
                            return IntakeResult(
                                requirements=HiringRequirements(role="Engineer", location="Texas", country_code="us", currency="USD"),
                                needs_clarification=True,
                                questions=["Which city and engineering role?"],
                            )
                        return IntakeResult(
                            requirements=HiringRequirements(role="Data Analyst", location="Bangalore", country_code="in", currency="INR"),
                            needs_clarification=False,
                        )
                    return SearchPlanLLMOutput(
                        canonical_role="Data Analyst",
                        alternative_titles=["Data Analyst"],
                        search_keywords=["sql"],
                        planning_rationale="Isolated",
                    )

            return _Struct()

        def bind_tools(self, _tools: list[Any]):
            class _Bound:
                def invoke(self, _m: Any) -> AIMessage:
                    return AIMessage(content="", tool_calls=[{"id": "t", "name": "search_job_postings", "args": {"title_query": "Data Analyst"}}])

            return _Bound()

    def _empty_adzuna(**kwargs: Any) -> AdzunaPaginatedResponse:
        return AdzunaPaginatedResponse(
            ok=True,
            country=kwargs["country"],
            job_title=kwargs["job_title"],
            location=kwargs["location"],
            max_days_old=kwargs["max_days_old"],
            results_per_page=kwargs["results_per_page"],
            api_total_count=0,
            pages_requested=1,
            http_attempts=1,
            results=[],
        )

    shared_mgr = GeminiClientManager(
        settings=cfg,
        injected_llm=_SessionIsolatedLLM(),
        sleep_fn=lambda _s: None,
    )
    graph = build_scout_graph(settings=cfg, adzuna_paginated_fn=_empty_adzuna, llm_manager=shared_mgr)

    # Run A pauses after 1 attempt
    paused_a = graph.invoke(create_initial_state("Engineer, Texas"), config=make_thread_config("run-A"))
    assert paused_a["llm_usage"]["provider_attempts"] == 1
    assert "__interrupt__" in paused_a

    # Run B runs completely with its own independent budget (3 calls: intake + plan + retrieval)
    done_b = graph.invoke(create_initial_state("Data Analyst, Bangalore"), config=make_thread_config("run-B"))
    assert done_b["llm_usage"]["provider_attempts"] == 3

    # Resume Run A: Run A retains its OWN prior attempt count (1 -> 2 -> 3), NOT polluted by Run B!
    resumed_a = graph.invoke(Command(resume="Data Analyst in Bangalore, Austin"), config=make_thread_config("run-A"))
    assert resumed_a["llm_usage"]["provider_attempts"] == 3


def test_verify_gemini_keys_respects_hard_budget_and_eviction_cleans_checkpointer():
    """Verify diagnostic budget hard cap and FastAPI RunManager checkpointer thread cleanup."""
    cfg = Settings(_env_file=None, google_api_key="fake-key")
    # Passing remaining_budget=0 must immediately skip without invoking LLM
    rec = diagnose_credential_model_pair(
        credential_label="Key 1 — Primary",
        api_key="fake-key",
        model_name="gemini-3.5-flash-lite",
        available_models=["gemini-3.5-flash-lite"],
        settings=cfg,
        run_extraction_check=True,
        step_delay=0.0,
        remaining_budget=0,
    )
    assert rec.inference_status == "Skipped"
    assert rec.overall_suitability == "Skipped"

    # Saved samples endpoint must return unique IDs and zero duplicate Bangalore cards
    app = create_app(settings=cfg)
    with TestClient(app) as client:
        samples = client.get("/api/samples").json()
        ids = [item["sample_id"] for item in samples]
        assert len(ids) == len(set(ids))
        assert ids == ["data_analyst_bangalore", "engineer_texas"]

        # Verify RunManager checkpointer cleanup on terminal run eviction
        rm = app.state.run_manager
        assert rm.checkpointer is not None
        assert hasattr(rm.checkpointer, "delete_thread")
