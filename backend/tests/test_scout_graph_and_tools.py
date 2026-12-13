"""Tests for LangChain tool calling and full Phase 3 LangGraph retrieval workflow."""

import json
import sys
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agent.graph import (
    build_retrieval_graph,
    get_interrupt_payload,
    make_thread_config,
    resume_scout,
    start_scout,
)
from app.agent.nodes.retrieval import fetch_postings
from app.agent.state import create_initial_state
from app.config import Settings
from app.schemas.hiring import HiringRequirements, IntakeResult
from app.schemas.search import SearchPlan, SearchPlanLLMOutput
from app.services.adzuna import AdzunaPaginatedResponse


class HybridFakeLLM:
    """Supports both with_structured_output() and bind_tools() for full graph tests."""

    def __init__(
        self,
        structured_responses: list[Any],
        tool_responses: list[AIMessage] | None = None,
    ):
        self._structured = list(structured_responses)
        self._tool_msgs = list(tool_responses or [])
        self.bound_tools: list[Any] = []
        self.tool_conversations: list[list[Any]] = []

    def with_structured_output(self, _schema: Any):
        parent = self

        class _Runner:
            def invoke(self, _messages: Any) -> Any:
                item = parent._structured.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item

        return _Runner()

    def bind_tools(self, tools: list[Any]):
        self.bound_tools = list(tools)
        parent = self

        class _ToolRunner:
            def invoke(self, messages: list[Any]) -> AIMessage:
                parent.tool_conversations.append(list(messages))
                if not parent._tool_msgs:
                    return AIMessage(content="Retrieval complete.")
                item = parent._tool_msgs.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item

        return _ToolRunner()


def _test_settings(**overrides: Any) -> Settings:
    defaults = {
        "google_api_key": "fake-google-key",
        "adzuna_app_id": "fake-adzuna-id",
        "adzuna_app_key": "fake-adzuna-key",
        "search_results_per_page": 10,
        "search_min_postings": 2,
        "search_target_postings": 4,
        "search_max_unique_postings": 20,
        "search_max_title_variants": 4,
        "search_max_broadening_attempts": 2,
        "search_max_http_attempts": 10,
        "search_max_tool_rounds": 3,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _make_posting(pid: str, title: str = "Data Analyst", loc: str = "Bangalore") -> dict[str, Any]:
    return {
        "id": pid,
        "title": title,
        "company": {"display_name": f"Company {pid}"},
        "location": {"display_name": loc},
        "description": f"{title} role using SQL and Python in {loc}.",
        "created": "2026-12-10T10:00:00Z",
        "salary_min": 800000,
        "salary_max": 1200000,
        "salary_is_predicted": "0",
        "redirect_url": f"https://example.com/job/{pid}",
    }


def test_tool_calling_validation_dedup_ToolMessage_and_compact_output():
    cfg = _test_settings(search_max_tool_rounds=4, search_max_http_attempts=5)
    plan = SearchPlan(
        canonical_role="Data Analyst",
        title_variants=["Data Analyst", "BI Analyst"],
        location="Bangalore",
        country_code="in",
        search_window_days=30,
        target_postings=10,
        minimum_postings=2,
        max_unique_postings=20,
        planning_rationale="Test",
    )
    state = create_initial_state("Data Analyst, Bangalore")
    state["search_plan"] = plan.model_dump(mode="json")

    fake_llm = HybridFakeLLM(
        structured_responses=[],
        tool_responses=[
            # Round 1: unknown tool + invalid args + valid call
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "call_bad_tool", "name": "other_tool", "args": {}},
                    {"id": "call_bad_args", "name": "search_job_postings", "args": {"title_query": "   "}},
                    {"id": "call_good_1", "name": "search_job_postings", "args": {"title_query": "Data Analyst"}},
                ],
            ),
            # Round 2: repeated identical call (must be skipped!)
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "call_dup", "name": "search_job_postings", "args": {"title_query": "Data Analyst"}},
                ],
            ),
            # Round 3: finish
            AIMessage(content="Done."),
        ],
    )

    adzuna_calls: list[str] = []

    def fake_adzuna(**kwargs: Any) -> AdzunaPaginatedResponse:
        adzuna_calls.append(kwargs["job_title"])
        return AdzunaPaginatedResponse(
            ok=True,
            country="in",
            job_title=kwargs["job_title"],
            location=kwargs["location"],
            max_days_old=kwargs["max_days_old"],
            results_per_page=kwargs["results_per_page"],
            api_total_count=25,
            pages_requested=1,
            http_attempts=1,
            results=[_make_posting("1")],
        )

    out = fetch_postings(state, llm=fake_llm, settings=cfg, adzuna_paginated_fn=fake_adzuna)

    assert len(fake_llm.bound_tools) == 1
    assert fake_llm.bound_tools[0].name == "search_job_postings"
    assert adzuna_calls == ["Data Analyst"]  # Duplicate was skipped
    assert out["http_attempt_count"] == 1

    statuses = {tc["tool_call_id"]: tc["status"] for tc in out["tool_call_history"]}
    assert statuses["call_bad_tool"] == "rejected_unknown_tool"
    assert statuses["call_bad_args"] == "rejected_invalid_args"
    assert statuses["call_good_1"] == "executed"
    assert statuses["call_dup"] == "skipped_duplicate_call"

    # Verify ToolMessage ordering & compact payload (no full job description sent to LLM).
    second_conv = fake_llm.tool_conversations[1]
    tool_msgs = [m for m in second_conv if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in tool_msgs] == ["call_bad_tool", "call_bad_args", "call_good_1"]
    good_payload = json.loads(tool_msgs[2].content)
    assert good_payload["postings_returned"] == 1
    assert "SQL and Python" not in tool_msgs[2].content


def test_no_tool_call_corrective_retry_and_deterministic_fallback():
    cfg = _test_settings()
    plan = SearchPlan(
        canonical_role="Data Analyst",
        title_variants=["Data Analyst"],
        location="Bangalore",
        country_code="in",
        search_window_days=30,
        target_postings=5,
        minimum_postings=1,
        max_unique_postings=20,
        planning_rationale="Test",
    )
    state = create_initial_state("Data Analyst, Bangalore")
    state["search_plan"] = plan.model_dump(mode="json")

    fake_llm = HybridFakeLLM(
        structured_responses=[],
        tool_responses=[
            AIMessage(content="I will think about it."),
            AIMessage(content="Still no tool call."),
        ],
    )

    def fake_adzuna(**kwargs: Any) -> AdzunaPaginatedResponse:
        return AdzunaPaginatedResponse(
            ok=True,
            country="in",
            job_title=kwargs["job_title"],
            location=kwargs["location"],
            max_days_old=kwargs["max_days_old"],
            results_per_page=kwargs["results_per_page"],
            api_total_count=1,
            pages_requested=1,
            http_attempts=1,
            results=[_make_posting("99")],
        )

    out = fetch_postings(state, llm=fake_llm, settings=cfg, adzuna_paginated_fn=fake_adzuna)
    assert len(fake_llm.tool_conversations) == 2  # Initial + 1 corrective attempt
    assert out["tool_call_history"][0]["origin"] == "deterministic_fallback"
    assert len(out["raw_postings"]) == 1


def test_full_scout_graph_clear_request_terminates_without_broadening():
    cfg = _test_settings(search_min_postings=2, search_target_postings=4)
    fake_llm = HybridFakeLLM(
        structured_responses=[
            IntakeResult(
                requirements=HiringRequirements(
                    role="Data Analyst", location="Bangalore", country_code="in", currency="INR"
                ),
                needs_clarification=False,
            ),
            SearchPlanLLMOutput(
                canonical_role="Data Analyst",
                alternative_titles=["BI Analyst"],
                search_keywords=["sql"],
                planning_rationale="Analytics search",
            ),
        ],
        tool_responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "c1", "name": "search_job_postings", "args": {"title_query": "Data Analyst"}},
                ],
            ),
            AIMessage(content="Finished retrieval."),
        ],
    )

    def fake_adzuna(**kwargs: Any) -> AdzunaPaginatedResponse:
        return AdzunaPaginatedResponse(
            ok=True,
            country="in",
            job_title=kwargs["job_title"],
            location=kwargs["location"],
            max_days_old=kwargs["max_days_old"],
            results_per_page=kwargs["results_per_page"],
            api_total_count=100,
            pages_requested=1,
            http_attempts=1,
            results=[_make_posting("1"), _make_posting("2"), _make_posting("3")],
        )

    graph = build_retrieval_graph(llm=fake_llm, settings=cfg, adzuna_paginated_fn=fake_adzuna)
    _, res = start_scout(graph, "Data Analyst, Bangalore")

    assert res["status"] == "postings_ready"
    assert res["search_broadening_attempts"] == 0
    assert res["relevant_count"] == 3
    assert res["retrieval_summary"]["minimum_reached"] is True


def test_full_scout_graph_ambiguous_interrupt_resume_and_broadening_cap():
    cfg = _test_settings(
        search_min_postings=3,
        search_target_postings=5,
        search_max_broadening_attempts=2,
    )
    fake_llm = HybridFakeLLM(
        structured_responses=[
            # 1. Ambiguous intake -> interrupt
            IntakeResult(
                requirements=HiringRequirements(role="Engineer", location="Texas", country_code="us", currency="USD"),
                needs_clarification=True,
                ambiguity_level="material",
                questions=["What type of engineer and which city in Texas?"],
            ),
            # 2. Post-clarification intake -> clear
            IntakeResult(
                requirements=HiringRequirements(role="Software Engineer", location="Austin, Texas", country_code="us", currency="USD"),
                needs_clarification=False,
            ),
            # 3. Search plan
            SearchPlanLLMOutput(
                canonical_role="Software Engineer",
                alternative_titles=["Backend Engineer"],
                search_keywords=["python"],
                planning_rationale="Software roles in Austin",
            ),
        ],
        tool_responses=[
            # Initial retrieval: 1 posting (< min 3 -> triggers broadening 1)
            AIMessage(
                content="",
                tool_calls=[{"id": "c_init", "name": "search_job_postings", "args": {"title_query": "Software Engineer"}}],
            ),
            AIMessage(content="Done initial."),
            # Broadening 1: 1 more posting (total 2 < min 3 -> triggers broadening 2)
            AIMessage(
                content="",
                tool_calls=[{"id": "c_b1", "name": "search_job_postings", "args": {"title_query": "Backend Engineer"}}],
            ),
            AIMessage(content="Done b1."),
            # Broadening 2 (window expanded to 60d): returns 0 new postings -> max broadening 2 stops loop
            AIMessage(
                content="",
                tool_calls=[{"id": "c_b2", "name": "search_job_postings", "args": {"title_query": "Software Engineer", "max_days_old": 60}}],
            ),
            AIMessage(content="Done b2."),
        ],
    )

    def fake_adzuna(**kwargs: Any) -> AdzunaPaginatedResponse:
        if kwargs["job_title"] == "Software Engineer" and kwargs["max_days_old"] == 30:
            items = [_make_posting("10", "Software Engineer", "Austin, TX")]
        elif kwargs["job_title"] == "Backend Engineer":
            items = [_make_posting("11", "Backend Engineer", "Austin, TX")]
        else:
            items = []
        return AdzunaPaginatedResponse(
            ok=True,
            country="us",
            job_title=kwargs["job_title"],
            location=kwargs["location"],
            max_days_old=kwargs["max_days_old"],
            results_per_page=kwargs["results_per_page"],
            api_total_count=len(items),
            pages_requested=1,
            http_attempts=1,
            results=items,
        )

    graph = build_retrieval_graph(llm=fake_llm, settings=cfg, adzuna_paginated_fn=fake_adzuna)
    tid, res1 = start_scout(graph, "Engineer, Texas")
    assert get_interrupt_payload(graph, make_thread_config(tid), res1) is not None

    res2 = resume_scout(graph, tid, "Software Engineer, Austin")
    assert res2["search_broadening_attempts"] == 2
    assert res2["relevant_count"] == 2
    assert len(res2["raw_postings"]) == 2
    assert res2["status"] == "postings_ready_with_limitations"
    assert res2["retrieval_summary"]["unique_normalized_postings"] == 2


def test_unresolved_ambiguity_stops_before_retrieval_and_zero_postings_handled():
    cfg = _test_settings(max_clarification_rounds=1)
    # 1. Unresolved generic role -> stops at needs_input with zero search calls
    unresolved_llm = HybridFakeLLM(
        structured_responses=[
            IntakeResult(
                requirements=HiringRequirements(role="Engineer", location="Texas", country_code="us"),
                needs_clarification=True,
                ambiguity_level="material",
                questions=["What kind of engineer?"],
            ),
            IntakeResult(
                requirements=HiringRequirements(role="Engineer", location="Texas", country_code="us"),
                needs_clarification=True,
                ambiguity_level="material",
                questions=["Specify engineering field?"],
            ),
        ]
    )
    adzuna_called = False

    def spy_adzuna(**_kwargs: Any) -> AdzunaPaginatedResponse:
        nonlocal adzuna_called
        adzuna_called = True
        raise AssertionError("Adzuna must not be called when intake ends in needs_input.")

    g1 = build_retrieval_graph(llm=unresolved_llm, max_clarification_rounds=1, settings=cfg, adzuna_paginated_fn=spy_adzuna)
    tid, r1 = start_scout(g1, "Engineer, Texas")
    assert get_interrupt_payload(g1, make_thread_config(tid), r1) is not None
    r2 = resume_scout(g1, tid, "Not sure")
    assert r2["status"] == "needs_input"
    assert adzuna_called is False

    # 2. Zero postings with ok=True -> status='no_postings'
    empty_llm = HybridFakeLLM(
        structured_responses=[
            IntakeResult(
                requirements=HiringRequirements(role="Data Analyst", location="Bangalore", country_code="in"),
                needs_clarification=False,
            ),
            SearchPlanLLMOutput(
                canonical_role="Data Analyst",
                alternative_titles=[],
                search_keywords=["sql"],
                planning_rationale="Test",
            ),
        ],
        tool_responses=[
            AIMessage(content="", tool_calls=[{"id": "c1", "name": "search_job_postings", "args": {"title_query": "Data Analyst"}}]),
            AIMessage(content="Done"),
        ],
    )

    def empty_adzuna(**kwargs: Any) -> AdzunaPaginatedResponse:
        return AdzunaPaginatedResponse(
            ok=True,
            country="in",
            job_title=kwargs["job_title"],
            location=kwargs["location"],
            max_days_old=kwargs["max_days_old"],
            results_per_page=kwargs["results_per_page"],
            api_total_count=0,
            pages_requested=1,
            http_attempts=1,
            results=[],
        )

    g2 = build_retrieval_graph(llm=empty_llm, settings=_test_settings(search_max_broadening_attempts=0), adzuna_paginated_fn=empty_adzuna)
    _, r_empty = start_scout(g2, "Data Analyst, Bangalore")
    assert r_empty["status"] == "no_postings"


def test_partial_api_failure_preserves_results_and_budget_exhaustion_stops():
    cfg = _test_settings(search_min_postings=3, search_target_postings=5, search_max_broadening_attempts=1, search_max_http_attempts=2)
    fake_llm = HybridFakeLLM(
        structured_responses=[
            IntakeResult(
                requirements=HiringRequirements(role="Data Analyst", location="Bangalore", country_code="in"),
                needs_clarification=False,
            ),
            SearchPlanLLMOutput(
                canonical_role="Data Analyst",
                alternative_titles=["BI Analyst"],
                search_keywords=["sql"],
                planning_rationale="Test",
            ),
        ],
        tool_responses=[
            AIMessage(content="", tool_calls=[{"id": "c1", "name": "search_job_postings", "args": {"title_query": "Data Analyst"}}]),
            AIMessage(content="Next."),
            AIMessage(content="", tool_calls=[{"id": "c2", "name": "search_job_postings", "args": {"title_query": "BI Analyst"}}]),
            AIMessage(content="Done."),
        ],
    )

    def partial_fail_adzuna(**kwargs: Any) -> AdzunaPaginatedResponse:
        if kwargs["job_title"] == "Data Analyst":
            return AdzunaPaginatedResponse(
                ok=True,
                country="in",
                job_title=kwargs["job_title"],
                location=kwargs["location"],
                max_days_old=kwargs["max_days_old"],
                results_per_page=kwargs["results_per_page"],
                api_total_count=10,
                pages_requested=1,
                http_attempts=1,
                results=[_make_posting("1")],
            )
        return AdzunaPaginatedResponse(
            ok=False,
            country="in",
            job_title=kwargs["job_title"],
            location=kwargs["location"],
            max_days_old=kwargs["max_days_old"],
            results_per_page=kwargs["results_per_page"],
            pages_requested=1,
            http_attempts=1,
            results=[],
            error="Adzuna API rate limit exceeded (HTTP 429).",
        )

    graph = build_retrieval_graph(llm=fake_llm, settings=cfg, adzuna_paginated_fn=partial_fail_adzuna)
    _, res = start_scout(graph, "Data Analyst, Bangalore")
    assert res["status"] == "postings_ready_with_limitations"
    assert res["relevant_count"] == 1
    assert res["http_attempt_count"] == 2
    assert any("rate limit" in e.lower() for e in res["errors"])


def test_full_scout_graph_separate_thread_ids_remain_isolated():
    cfg = _test_settings(search_min_postings=1, search_target_postings=2)
    fake_llm = HybridFakeLLM(
        structured_responses=[
            # Thread A: ambiguous intake
            IntakeResult(
                requirements=HiringRequirements(role="Engineer", location="Texas", country_code="us"),
                needs_clarification=True,
                ambiguity_level="material",
                questions=["What type of engineer and city?"],
            ),
            # Thread B: clear intake + search plan
            IntakeResult(
                requirements=HiringRequirements(role="Data Analyst", location="Bangalore", country_code="in"),
                needs_clarification=False,
            ),
            SearchPlanLLMOutput(
                canonical_role="Data Analyst",
                alternative_titles=[],
                search_keywords=["sql"],
                planning_rationale="India analytics",
            ),
            # Thread A resumed: clear intake + search plan
            IntakeResult(
                requirements=HiringRequirements(role="Software Engineer", location="Austin, Texas", country_code="us"),
                needs_clarification=False,
            ),
            SearchPlanLLMOutput(
                canonical_role="Software Engineer",
                alternative_titles=[],
                search_keywords=["python"],
                planning_rationale="US software",
            ),
        ],
        tool_responses=[
            # Thread B tool round
            AIMessage(content="", tool_calls=[{"id": "cb", "name": "search_job_postings", "args": {"title_query": "Data Analyst"}}]),
            AIMessage(content="Done B"),
            # Thread A tool round
            AIMessage(content="", tool_calls=[{"id": "ca", "name": "search_job_postings", "args": {"title_query": "Software Engineer"}}]),
            AIMessage(content="Done A"),
        ],
    )

    def fake_adzuna(**kwargs: Any) -> AdzunaPaginatedResponse:
        loc = "Bangalore" if kwargs["country"] == "in" else "Austin, TX"
        return AdzunaPaginatedResponse(
            ok=True,
            country=kwargs["country"],
            job_title=kwargs["job_title"],
            location=kwargs["location"],
            max_days_old=kwargs["max_days_old"],
            results_per_page=kwargs["results_per_page"],
            api_total_count=1,
            pages_requested=1,
            http_attempts=1,
            results=[_make_posting(f"{kwargs['country']}-1", kwargs["job_title"], loc)],
        )

    graph = build_retrieval_graph(llm=fake_llm, settings=cfg, adzuna_paginated_fn=fake_adzuna)
    tid_a, res_a1 = start_scout(graph, "Engineer, Texas", thread_id="scout-thread-a")
    tid_b, res_b = start_scout(graph, "Data Analyst, Bangalore", thread_id="scout-thread-b")

    assert get_interrupt_payload(graph, make_thread_config(tid_a), res_a1) is not None
    assert res_b["status"] == "postings_ready"
    assert res_b["requirements"]["country_code"] == "in"

    res_a2 = resume_scout(graph, tid_a, "Software Engineer, Austin")
    assert res_a2["status"] == "postings_ready"
    assert res_a2["original_request"] == "Engineer, Texas"
    assert res_a2["requirements"]["country_code"] == "us"
    assert res_a2["relevant_postings"][0]["posting_id"] == "us-1"
