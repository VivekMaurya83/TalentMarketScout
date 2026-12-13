"""Compiled LangGraph intake workflow with conditional routing, HITL interrupt, and InMemorySaver."""

import uuid
from typing import Any, Optional

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from app.agent.nodes.clarification import clarify_request
from app.agent.nodes.intake import intake_request
from app.agent.routing import (
    has_usable_questions,
    route_after_intake,
    validate_requirements_dict,
)
from app.agent.state import ScoutState, create_initial_state, merge_unique_items
from app.config import get_settings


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

    validated_req, missing_fields = validate_requirements_dict(state.get("requirements"))
    if validated_req is None or missing_fields:
        return {
            "needs_clarification": False,
            "questions": [],
            "warnings": merge_unique_items(
                existing_warnings,
                [
                    f"Cannot finalize requirements because essential field(s) are missing or invalid: "
                    f"{', '.join(missing_fields)}."
                ],
            ),
            "status": "needs_input",
        }

    new_warnings: list[str] = []
    new_assumptions: list[str] = []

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
        "assumptions": merge_unique_items(existing_assumptions, new_assumptions),
        "warnings": merge_unique_items(existing_warnings, new_warnings),
        "status": "requirements_ready",
    }


def build_intake_graph(
    llm: Optional[Any] = None,
    checkpointer: Optional[InMemorySaver] = None,
    max_clarification_rounds: Optional[int] = None,
):
    """Build and compile the Phase 2 intake StateGraph.

    Note: InMemorySaver keeps checkpoints only in process memory; restarting
    the Python process clears active checkpoints.
    """
    saver = checkpointer if checkpointer is not None else InMemorySaver()
    builder = StateGraph(ScoutState)

    def _intake_node(state: ScoutState) -> dict[str, Any]:
        return intake_request(state, llm=llm)

    def _clarify_node(state: ScoutState) -> dict[str, Any]:
        return clarify_request(state, max_clarification_rounds=max_clarification_rounds)

    def _finalize_node(state: ScoutState) -> dict[str, Any]:
        return finalize_intake(state, max_clarification_rounds=max_clarification_rounds)

    def _router(state: ScoutState) -> str:
        return route_after_intake(state, max_clarification_rounds=max_clarification_rounds)

    builder.add_node("intake_request", _intake_node)
    builder.add_node("clarify_request", _clarify_node)
    builder.add_node("finalize_intake", _finalize_node)

    builder.add_edge(START, "intake_request")
    builder.add_conditional_edges(
        "intake_request",
        _router,
        {
            "clarify_request": "clarify_request",
            "finalize_intake": "finalize_intake",
        },
    )
    builder.add_edge("clarify_request", "intake_request")
    builder.add_edge("finalize_intake", END)

    return builder.compile(checkpointer=saver)


def new_thread_id() -> str:
    """Generate a unique thread ID for an isolated intake run."""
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
    """Initialize state and start an intake run on a compiled graph."""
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
    """Resume a paused intake thread using LangGraph's Command(resume=...)."""
    config = make_thread_config(thread_id)
    return graph.invoke(Command(resume=answers), config=config)
