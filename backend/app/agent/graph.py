"""Compiled LangGraph workflows for intake (Phase 2), retrieval (Phase 3), and full scout (Phase 4)."""

import uuid
from typing import Any, Callable, Optional

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from app.agent.nodes.aggregation import aggregate_market_metrics
from app.agent.nodes.analysis import analyse_postings, prepare_analysis
from app.agent.nodes.broadening import broaden_search
from app.agent.nodes.clarification import clarify_request
from app.agent.nodes.intake import intake_request
from app.agent.nodes.planning import plan_search
from app.agent.nodes.processing import process_postings
from app.agent.nodes.reporting import generate_market_brief
from app.agent.nodes.retrieval import fetch_postings
from app.agent.nodes.validation import validate_report
from app.agent.routing import (
    has_material_ambiguity,
    has_usable_questions,
    route_after_intake,
    route_after_intake_finalization,
    route_after_planning,
    route_after_processing,
    route_after_retrieval,
    validate_requirements_dict,
)
from app.agent.state import (
    ScoutState,
    ScoutStatus,
    consolidate_assumptions,
    create_initial_state,
    merge_unique_items,
)
from app.config import Settings, get_settings
from app.services.adzuna import AdzunaPaginatedResponse, search_jobs_paginated
from app.services.llm_manager import GeminiClientManager
from app.services.report_exporter import export_report


def finalize_intake(
    state: ScoutState,
    max_clarification_rounds: Optional[int] = None,
) -> dict[str, Any]:
    """Finalize intake into one of: 'requirements_ready', 'needs_input', or 'failed'."""
    if state.get("status") == "failed" or state.get("errors"):
        return {
            "needs_clarification": False,
            "questions": [],
            "status": "failed",
        }

    max_rounds = (
        max_clarification_rounds
        if max_clarification_rounds is not None
        else get_settings().max_clarification_rounds
    )
    rounds = int(state.get("clarification_rounds", 0))
    existing_warnings = list(state.get("warnings", []))
    existing_assumptions = list(state.get("assumptions", []))

    validated_req, _ = validate_requirements_dict(state.get("requirements"))
    material_ambiguous, material_reasons = has_material_ambiguity(state)

    if validated_req is None or material_ambiguous:
        return {
            "needs_clarification": False,
            "questions": [],
            "warnings": merge_unique_items(
                existing_warnings,
                [
                    "Cannot proceed to retrieval because essential requirements or material ambiguity remain unresolved: "
                    f"{', '.join(material_reasons)}."
                ],
            ),
            "status": "needs_input",
        }

    new_warnings: list[str] = []
    new_assumptions: list[str] = []

    if state.get("broad_scope_confirmed") or validated_req.broad_scope_confirmed:
        new_assumptions.append("User confirmed broad role or geographical scope.")

    if state.get("needs_clarification"):
        if rounds >= max_rounds:
            new_warnings.append(
                f"Maximum clarification rounds ({max_rounds}) reached; proceeding with validated essential requirements."
            )
            new_assumptions.append(
                "Proceeding with available essential hiring scope after reaching clarification round limit."
            )
        elif not has_usable_questions(state.get("questions")):
            new_warnings.append(
                "Model flagged clarification without providing usable questions; proceeding with validated requirements."
            )

    return {
        "requirements": validated_req.model_dump(mode="json"),
        "needs_clarification": False,
        "questions": [],
        "assumptions": consolidate_assumptions(existing_assumptions, new_assumptions),
        "warnings": merge_unique_items(existing_warnings, new_warnings),
        "status": "requirements_ready",
    }


def finalize_retrieval(
    state: ScoutState,
    settings: Optional[Settings] = None,
) -> dict[str, Any]:
    """Summarize retrieval evidence, counts, limitations, and retrieval status."""
    cfg = settings or get_settings()
    plan = state.get("search_plan") or {}
    search_history = list(state.get("search_history", []))
    raw_postings = list(state.get("raw_postings", []))
    normalized_postings = list(state.get("normalized_postings", []))
    relevant_count = int(state.get("relevant_count", 0))
    unverified_constraint_count = int(state.get("unverified_constraint_count", 0))
    explicit_conflict_count = int(state.get("explicit_conflict_count", 0))
    omitted_unique_count = int(state.get("omitted_unique_count", 0))
    irrelevant_count = int(state.get("irrelevant_count", 0))
    uncertain_count = int(state.get("uncertain_relevance_count", 0))
    duplicate_count = int(state.get("duplicate_count", 0))
    invalid_count = int(state.get("invalid_posting_count", 0))
    broadening_attempts = int(state.get("search_broadening_attempts", 0))
    http_attempts = int(state.get("http_attempt_count", 0))

    target_postings = int(plan.get("target_postings", cfg.search_target_postings))
    min_postings = int(plan.get("minimum_postings", cfg.search_min_postings))

    existing_warnings = list(state.get("warnings", []))
    existing_errors = list(state.get("errors", []))
    existing_assumptions = list(state.get("assumptions", []))

    executed_queries = [rec.get("query") for rec in search_history if rec.get("query")]
    api_counts_per_query = [
        {
            "keyword": (rec.get("query") or {}).get("keyword"),
            "location": (rec.get("query") or {}).get("location"),
            "country_code": (rec.get("query") or {}).get("country_code"),
            "max_days_old": (rec.get("query") or {}).get("max_days_old"),
            "stage": rec.get("stage"),
            "api_total_count": rec.get("api_total_count"),
            "postings_returned": rec.get("postings_returned"),
            "ok": rec.get("ok"),
            "error": rec.get("error"),
        }
        for rec in search_history
    ]

    any_query_ok = any(bool(rec.get("ok")) for rec in search_history)
    failed_queries = [rec for rec in search_history if not rec.get("ok")]
    query_errors = [str(rec.get("error")) for rec in failed_queries if rec.get("error")]
    merged_errors = merge_unique_items(existing_errors, query_errors)
    new_warnings: list[str] = []

    target_reached = relevant_count >= target_postings
    minimum_reached = relevant_count >= min_postings

    final_status: ScoutStatus
    if state.get("status") == "failed" or (
        len(normalized_postings) == 0 and not any_query_ok and (merged_errors or failed_queries)
    ):
        final_status = "failed"
    elif len(normalized_postings) == 0 and any_query_ok:
        final_status = "no_postings"
        new_warnings.append(
            "Adzuna API calls succeeded, but zero postings were returned for the approved queries."
        )
    elif relevant_count == 0 and len(normalized_postings) > 0:
        final_status = "postings_ready_with_limitations"
        if unverified_constraint_count > 0:
            new_warnings.append(
                f"{len(normalized_postings)} unique posting(s) were retrieved, and {unverified_constraint_count} matched role and location with undisclosed seniority/work-mode constraints, but 0 explicitly confirmed all requested constraints."
            )
        else:
            new_warnings.append(
                f"{len(normalized_postings)} unique posting(s) were retrieved, but 0 satisfied the deterministic relevance filter."
            )
    elif minimum_reached and not failed_queries:
        final_status = "postings_ready"
        if not target_reached:
            new_warnings.append(
                f"Minimum relevant posting threshold ({min_postings}) reached ({relevant_count}), below target ({target_postings})."
            )
    else:
        final_status = "postings_ready_with_limitations"
        if failed_queries:
            new_warnings.append(
                f"Partial retrieval completed with {len(failed_queries)} failed query attempt(s)."
            )
        if not minimum_reached:
            new_warnings.append(
                f"Retrieved {relevant_count} relevant posting(s), below configured minimum ({min_postings})."
            )
        if http_attempts >= cfg.search_max_http_attempts:
            new_warnings.append(
                f"Reached HTTP attempt budget ({cfg.search_max_http_attempts})."
            )

    all_warnings = merge_unique_items(existing_warnings, new_warnings)
    all_assumptions = consolidate_assumptions(existing_assumptions, [])

    summary = {
        "original_request": state.get("original_request"),
        "validated_requirements": state.get("requirements"),
        "clarification_history": list(state.get("clarification_history", [])),
        "initial_search_plan": plan or None,
        "executed_queries": executed_queries,
        "api_counts_per_query": api_counts_per_query,
        "raw_records_retrieved": len(raw_postings),
        "unique_normalized_postings": len(normalized_postings),
        "omitted_unique_count": omitted_unique_count,
        "relevant_postings_count": relevant_count,
        "unverified_constraint_count": unverified_constraint_count,
        "explicit_conflict_count": explicit_conflict_count,
        "irrelevant_postings_count": irrelevant_count,
        "uncertain_relevance_count": uncertain_count,
        "duplicate_count": duplicate_count,
        "invalid_record_count": invalid_count,
        "search_broadening_attempts": broadening_attempts,
        "http_attempt_count": http_attempts,
        "target_postings": target_postings,
        "minimum_postings": min_postings,
        "target_reached": target_reached,
        "minimum_reached": minimum_reached,
        "warnings": all_warnings,
        "assumptions": all_assumptions,
        "errors": merged_errors,
        "status": final_status,
    }

    return {
        "warnings": all_warnings,
        "assumptions": all_assumptions,
        "errors": merged_errors,
        "retrieval_summary": summary,
        "status": final_status,
    }


def _add_intake_nodes_and_edges(
    builder: StateGraph,
    llm: Optional[Any],
    llm_manager: Optional[GeminiClientManager],
    max_clarification_rounds: Optional[int],
) -> None:
    """Register shared Phase 2 intake, clarification, and finalization nodes."""

    def _intake_node(state: ScoutState) -> dict[str, Any]:
        return intake_request(state, llm=llm, llm_manager=llm_manager)

    def _clarify_node(state: ScoutState) -> dict[str, Any]:
        return clarify_request(state, max_clarification_rounds=max_clarification_rounds)

    def _finalize_intake_node(state: ScoutState) -> dict[str, Any]:
        return finalize_intake(state, max_clarification_rounds=max_clarification_rounds)

    def _intake_router(state: ScoutState) -> str:
        return route_after_intake(state, max_clarification_rounds=max_clarification_rounds)

    builder.add_node("intake_request", _intake_node)
    builder.add_node("clarify_request", _clarify_node)
    builder.add_node("finalize_intake", _finalize_intake_node)

    builder.add_edge(START, "intake_request")
    builder.add_conditional_edges(
        "intake_request",
        _intake_router,
        {
            "clarify_request": "clarify_request",
            "finalize_intake": "finalize_intake",
        },
    )
    builder.add_edge("clarify_request", "intake_request")


def _add_retrieval_nodes_and_edges(
    builder: StateGraph,
    llm: Optional[Any],
    llm_manager: Optional[GeminiClientManager],
    settings: Optional[Settings],
    adzuna_paginated_fn: Callable[..., AdzunaPaginatedResponse],
) -> None:
    """Register shared Phase 3 planning, retrieval, processing, broadening, and retrieval-finalization nodes."""

    def _plan_node(state: ScoutState) -> dict[str, Any]:
        return plan_search(state, llm=llm, llm_manager=llm_manager, settings=settings)

    def _fetch_node(state: ScoutState) -> dict[str, Any]:
        return fetch_postings(
            state,
            llm=llm,
            llm_manager=llm_manager,
            settings=settings,
            adzuna_paginated_fn=adzuna_paginated_fn,
        )

    def _process_node(state: ScoutState) -> dict[str, Any]:
        return process_postings(state)

    def _broaden_node(state: ScoutState) -> dict[str, Any]:
        return broaden_search(state, settings=settings)

    def _finalize_retrieval_node(state: ScoutState) -> dict[str, Any]:
        return finalize_retrieval(state, settings=settings)

    def _post_processing_router(state: ScoutState) -> str:
        return route_after_processing(state, settings=settings)

    builder.add_node("plan_search", _plan_node)
    builder.add_node("fetch_postings", _fetch_node)
    builder.add_node("process_postings", _process_node)
    builder.add_node("broaden_search", _broaden_node)
    builder.add_node("finalize_retrieval", _finalize_retrieval_node)

    builder.add_conditional_edges(
        "finalize_intake",
        route_after_intake_finalization,
        {
            "plan_search": "plan_search",
            "end": END,
        },
    )
    builder.add_conditional_edges(
        "plan_search",
        route_after_planning,
        {
            "fetch_postings": "fetch_postings",
            "finalize_retrieval": "finalize_retrieval",
        },
    )
    builder.add_edge("fetch_postings", "process_postings")
    builder.add_conditional_edges(
        "process_postings",
        _post_processing_router,
        {
            "broaden_search": "broaden_search",
            "finalize_retrieval": "finalize_retrieval",
        },
    )
    builder.add_edge("broaden_search", "fetch_postings")


def build_intake_graph(
    llm: Optional[Any] = None,
    checkpointer: Optional[InMemorySaver] = None,
    max_clarification_rounds: Optional[int] = None,
    llm_manager: Optional[GeminiClientManager] = None,
):
    """Build and compile the Phase 2 intake-only StateGraph."""
    saver = checkpointer if checkpointer is not None else InMemorySaver()
    builder = StateGraph(ScoutState)
    _add_intake_nodes_and_edges(
        builder,
        llm=llm,
        llm_manager=llm_manager,
        max_clarification_rounds=max_clarification_rounds,
    )
    builder.add_edge("finalize_intake", END)
    return builder.compile(checkpointer=saver)


def build_retrieval_graph(
    llm: Optional[Any] = None,
    checkpointer: Optional[InMemorySaver] = None,
    max_clarification_rounds: Optional[int] = None,
    settings: Optional[Settings] = None,
    adzuna_paginated_fn: Callable[..., AdzunaPaginatedResponse] = search_jobs_paginated,
    llm_manager: Optional[GeminiClientManager] = None,
):
    """Build and compile the Phase 3 retrieval-only workflow (stops after finalize_retrieval)."""
    saver = checkpointer if checkpointer is not None else InMemorySaver()
    builder = StateGraph(ScoutState)
    _add_intake_nodes_and_edges(
        builder,
        llm=llm,
        llm_manager=llm_manager,
        max_clarification_rounds=max_clarification_rounds,
    )
    _add_retrieval_nodes_and_edges(
        builder,
        llm=llm,
        llm_manager=llm_manager,
        settings=settings,
        adzuna_paginated_fn=adzuna_paginated_fn,
    )
    builder.add_edge("finalize_retrieval", END)
    return builder.compile(checkpointer=saver)


def build_scout_graph(
    llm: Optional[Any] = None,
    checkpointer: Optional[InMemorySaver] = None,
    max_clarification_rounds: Optional[int] = None,
    settings: Optional[Settings] = None,
    adzuna_paginated_fn: Callable[..., AdzunaPaginatedResponse] = search_jobs_paginated,
    llm_manager: Optional[GeminiClientManager] = None,
):
    """Build and compile the complete Phase 4 Talent Market Scout workflow."""
    saver = checkpointer if checkpointer is not None else InMemorySaver()
    builder = StateGraph(ScoutState)
    _add_intake_nodes_and_edges(
        builder,
        llm=llm,
        llm_manager=llm_manager,
        max_clarification_rounds=max_clarification_rounds,
    )
    _add_retrieval_nodes_and_edges(
        builder,
        llm=llm,
        llm_manager=llm_manager,
        settings=settings,
        adzuna_paginated_fn=adzuna_paginated_fn,
    )

    def _prepare_node(state: ScoutState) -> dict[str, Any]:
        return prepare_analysis(state, settings=settings)

    def _analyse_node(state: ScoutState) -> dict[str, Any]:
        return analyse_postings(
            state,
            llm=llm,
            llm_manager=llm_manager,
            settings=settings,
        )

    def _aggregate_node(state: ScoutState) -> dict[str, Any]:
        return aggregate_market_metrics(state, settings=settings)

    def _report_node(state: ScoutState) -> dict[str, Any]:
        return generate_market_brief(
            state,
            llm=llm,
            llm_manager=llm_manager,
            settings=settings,
        )

    def _validate_node(state: ScoutState) -> dict[str, Any]:
        return validate_report(
            state,
            llm=llm,
            llm_manager=llm_manager,
            settings=settings,
        )

    def _export_node(state: ScoutState) -> dict[str, Any]:
        return export_report(state, settings=settings)

    builder.add_node("prepare_analysis", _prepare_node)
    builder.add_node("analyse_postings", _analyse_node)
    builder.add_node("aggregate_market_metrics", _aggregate_node)
    builder.add_node("generate_market_brief", _report_node)
    builder.add_node("validate_report", _validate_node)
    builder.add_node("export_report", _export_node)

    builder.add_conditional_edges(
        "finalize_retrieval",
        route_after_retrieval,
        {
            "prepare_analysis": "prepare_analysis",
            "aggregate_market_metrics": "aggregate_market_metrics",
        },
    )
    builder.add_edge("prepare_analysis", "analyse_postings")
    builder.add_edge("analyse_postings", "aggregate_market_metrics")
    builder.add_edge("aggregate_market_metrics", "generate_market_brief")
    builder.add_edge("generate_market_brief", "validate_report")
    builder.add_edge("validate_report", "export_report")
    builder.add_edge("export_report", END)

    return builder.compile(checkpointer=saver)


def new_thread_id() -> str:
    """Generate a unique thread ID for an isolated scout run."""
    return f"scout-{uuid.uuid4().hex[:12]}"


def make_thread_config(thread_id: str) -> dict[str, dict[str, str]]:
    """Build the LangGraph runnable config dict for a given thread_id."""
    return {"configurable": {"thread_id": thread_id}}


def get_interrupt_payload(
    graph: Any,
    config: dict[str, Any],
    result: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """Detect a real LangGraph pause from the invoke result or checkpoint snapshot.

    Never infers an interrupt solely from an ordinary status field.
    """
    interrupts = result.get("__interrupt__") if isinstance(result, dict) else None
    if not interrupts:
        snapshot = graph.get_state(config)
        interrupts = getattr(snapshot, "interrupts", None)

    if not interrupts:
        return None

    first = interrupts[0]
    value = getattr(first, "value", first)
    if isinstance(value, dict):
        return value
    return {"type": "clarification", "questions": [str(value)]}


def start_intake(
    graph: Any,
    request: str,
    thread_id: Optional[str] = None,
) -> tuple[str, dict[str, Any]]:
    """Initialize state and start a run on a compiled intake, retrieval, or scout graph."""
    tid = thread_id or new_thread_id()
    config = make_thread_config(tid)
    initial_state = create_initial_state(request)
    result = graph.invoke(initial_state, config=config)
    return tid, result


def resume_intake(
    graph: Any,
    thread_id: str,
    answers: Any,
) -> dict[str, Any]:
    """Resume a paused thread using LangGraph's Command(resume=...)."""
    config = make_thread_config(thread_id)
    return graph.invoke(Command(resume=answers), config=config)


start_scout = start_intake
resume_scout = resume_intake
