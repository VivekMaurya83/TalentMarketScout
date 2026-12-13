"""Typed LangGraph state definition and initialization helpers."""

from typing import Any, Literal, TypedDict

from app.schemas.hiring import HiringRequirements

ScoutStatus = Literal[
    "running",
    "awaiting_clarification",
    "requirements_ready",
    "needs_input",
    "failed",
]


class ScoutState(TypedDict):
    """Shared sequential state for the Talent Market Scout intake workflow.

    All fields use plain Python primitives, lists, and dicts (via Pydantic's
    model_dump) so LangGraph checkpoints remain cleanly serializable and easy
    to inspect.
    """

    original_request: str
    requirements: dict[str, Any]
    needs_clarification: bool
    questions: list[str]
    clarification_history: list[dict[str, Any]]
    clarification_rounds: int
    assumptions: list[str]
    warnings: list[str]
    errors: list[str]
    status: ScoutStatus


def create_initial_state(original_request: str) -> ScoutState:
    """Create an explicitly initialized ScoutState for a new research thread."""
    return {
        "original_request": original_request.strip(),
        "requirements": HiringRequirements().model_dump(mode="json"),
        "needs_clarification": False,
        "questions": [],
        "clarification_history": [],
        "clarification_rounds": 0,
        "assumptions": [],
        "warnings": [],
        "errors": [],
        "status": "running",
    }


def merge_unique_items(existing: list[str], incoming: list[str]) -> list[str]:
    """Append non-empty items while preserving order and avoiding duplicates."""
    merged: list[str] = []
    seen: set[str] = set()
    for item in [*existing, *incoming]:
        cleaned = item.strip() if isinstance(item, str) else ""
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            merged.append(cleaned)
    return merged
