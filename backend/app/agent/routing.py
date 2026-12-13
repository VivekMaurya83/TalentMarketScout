"""Deterministic validation and conditional routing for the intake workflow."""

from typing import Any, Literal, Optional

from pydantic import ValidationError

from app.agent.state import ScoutState
from app.config import get_settings
from app.schemas.hiring import HiringRequirements

RouteTarget = Literal["clarify_request", "finalize_intake"]


def validate_requirements_dict(
    raw_requirements: Any,
) -> tuple[Optional[HiringRequirements], list[str]]:
    """Validate serialized requirements and list any missing essential fields.

    Essential fields for Phase 2 are: role, location, and 2-letter country_code.
    Optional fields (seniority, work_mode, currency) never block completion.
    """
    if not isinstance(raw_requirements, dict):
        return None, ["role", "location", "country_code"]

    try:
        model = HiringRequirements.model_validate(raw_requirements)
    except ValidationError:
        return None, ["role", "location", "country_code"]

    missing: list[str] = []
    if not model.role:
        missing.append("role")
    if not model.location:
        missing.append("location")
    if not model.country_code:
        missing.append("country_code")
    return model, missing


def has_usable_questions(questions: Any) -> bool:
    """Return True if at least one non-empty clarification question exists."""
    if not isinstance(questions, list):
        return False
    return any(
        isinstance(item, str) and len(item.strip()) >= 3 and any(ch.isalnum() for ch in item)
        for item in questions
    )


def build_missing_field_questions(missing_fields: list[str]) -> list[str]:
    """Generate targeted fallback questions for missing essential fields."""
    questions: list[str] = []
    if "role" in missing_fields:
        questions.append("What specific job title or role are you hiring for?")
    if "location" in missing_fields or "country_code" in missing_fields:
        questions.append(
            "What city, state, or country should this talent market search cover?"
        )
    return questions[:3]


def route_after_intake(
    state: ScoutState,
    max_clarification_rounds: Optional[int] = None,
) -> RouteTarget:
    """Deterministically route after intake_request without trusting LLM flags alone.

    Routing rules:
    1. If intake failed (status='failed' or errors present) -> finalize_intake.
    2. If clarification limit has been reached -> finalize_intake.
    3. If essential fields are missing/invalid -> clarify_request.
    4. If clarification is requested with usable questions -> clarify_request.
    5. Otherwise -> finalize_intake.
    """
    if state.get("status") == "failed" or state.get("errors"):
        return "finalize_intake"

    max_rounds = (
        max_clarification_rounds
        if max_clarification_rounds is not None
        else get_settings().max_clarification_rounds
    )
    rounds = int(state.get("clarification_rounds", 0))
    if rounds >= max_rounds:
        return "finalize_intake"

    validated_req, missing_fields = validate_requirements_dict(state.get("requirements"))
    if validated_req is None or missing_fields:
        return "clarify_request"

    if state.get("needs_clarification") and has_usable_questions(state.get("questions")):
        return "clarify_request"

    return "finalize_intake"
