"""Deterministic validation and conditional routing for intake and retrieval."""

from typing import Any, Literal, Optional

from pydantic import ValidationError

from app.agent.state import ScoutState
from app.config import Settings, get_settings
from app.schemas.hiring import HiringRequirements
from app.schemas.search import ADZUNA_SUPPORTED_COUNTRIES, is_supported_adzuna_country

IntakeRouteTarget = Literal["clarify_request", "finalize_intake"]
PostIntakeFinalizationTarget = Literal["plan_search", "end"]
PostPlanningTarget = Literal["fetch_postings", "finalize_retrieval"]
PostProcessingTarget = Literal["broaden_search", "finalize_retrieval"]
PostRetrievalTarget = Literal["prepare_analysis", "aggregate_market_metrics"]

# Small set of standalone broad role nouns that are materially ambiguous unless
# qualified (e.g., "Software Engineer") or explicitly confirmed by the user.
GENERIC_STANDALONE_ROLES: frozenset[str] = frozenset(
    {
        "engineer",
        "developer",
        "analyst",
        "manager",
        "specialist",
        "consultant",
        "architect",
        "designer",
        "associate",
        "coordinator",
        "lead",
        "director",
        "intern",
        "staff",
        "worker",
    }
)


def is_generic_role(role: Optional[str]) -> bool:
    """Return True if the role is a bare generic noun like 'Engineer' or 'Manager'."""
    if not role or not isinstance(role, str):
        return False
    normalized = " ".join(role.strip().lower().split())
    return normalized in GENERIC_STANDALONE_ROLES


def validate_requirements_dict(
    raw_requirements: Any,
) -> tuple[Optional[HiringRequirements], list[str]]:
    """Validate serialized requirements and list any missing or unsupported essential fields.

    Essential fields are: role, location, and an Adzuna-supported 2-letter country_code.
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
    elif not is_supported_adzuna_country(model.country_code):
        missing.append("unsupported_country_code")
    return model, missing


def has_material_ambiguity(state: ScoutState) -> tuple[bool, list[str]]:
    """Check deterministically whether material ambiguity or missing fields block search."""
    validated_req, missing_fields = validate_requirements_dict(state.get("requirements"))
    reasons: list[str] = []

    if validated_req is None:
        return True, ["invalid_requirements"]

    if missing_fields:
        reasons.extend(missing_fields)

    broad_confirmed = bool(
        state.get("broad_scope_confirmed") or validated_req.broad_scope_confirmed
    )
    if validated_req.role and is_generic_role(validated_req.role) and not broad_confirmed:
        reasons.append("generic_role")

    if state.get("ambiguity_level") == "material" and not broad_confirmed:
        if "generic_role" not in reasons and not missing_fields:
            reasons.append("material_ambiguity")

    return bool(reasons), reasons


def has_usable_questions(questions: Any) -> bool:
    """Return True if at least one non-empty clarification question exists."""
    if not isinstance(questions, list):
        return False
    return any(
        isinstance(item, str) and len(item.strip()) >= 3 and any(ch.isalnum() for ch in item)
        for item in questions
    )


def build_missing_field_questions(
    reasons: list[str],
    role: Optional[str] = None,
    country_code: Optional[str] = None,
) -> list[str]:
    """Generate targeted fallback questions for missing fields or material ambiguity."""
    questions: list[str] = []
    if "role" in reasons:
        questions.append("What specific job title or role are you hiring for?")
    elif "generic_role" in reasons or "material_ambiguity" in reasons:
        role_label = role or "role"
        questions.append(
            f"What specific type of {role_label.lower()} are you hiring for "
            f"(or confirm if you want broad '{role_label}' results)?"
        )

    if "unsupported_country_code" in reasons:
        supported = ", ".join(sorted(ADZUNA_SUPPORTED_COUNTRIES))
        questions.append(
            f"Country code '{country_code}' is not supported by Adzuna (supported: {supported}). "
            "Which supported country should we search instead?"
        )
    elif "location" in reasons or "country_code" in reasons:
        questions.append(
            "What city, state, or country should this talent market search cover?"
        )

    if not questions:
        questions.append(
            "Could you clarify the exact job title and target location for this hiring request?"
        )
    return questions[:3]


def route_after_intake(
    state: ScoutState,
    max_clarification_rounds: Optional[int] = None,
) -> IntakeRouteTarget:
    """Deterministically route after intake_request without trusting LLM flags alone."""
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

    material_ambiguous, _ = has_material_ambiguity(state)
    if material_ambiguous:
        return "clarify_request"

    if state.get("needs_clarification") and has_usable_questions(state.get("questions")):
        return "clarify_request"

    return "finalize_intake"


def route_after_intake_finalization(state: ScoutState) -> PostIntakeFinalizationTarget:
    """Proceed to search planning only when intake ended with 'requirements_ready'."""
    if state.get("status") == "requirements_ready":
        return "plan_search"
    return "end"


def route_after_planning(state: ScoutState) -> PostPlanningTarget:
    """Proceed to job retrieval only when a valid SearchPlan was constructed."""
    if state.get("status") in ("failed", "needs_input") or not state.get("search_plan"):
        return "finalize_retrieval"
    return "fetch_postings"


def route_after_processing(
    state: ScoutState,
    settings: Optional[Settings] = None,
) -> PostProcessingTarget:
    """Decide whether to broaden search or finalize retrieval using unique relevant postings."""
    if state.get("status") == "failed":
        return "finalize_retrieval"

    cfg = settings or get_settings()
    plan = state.get("search_plan") or {}

    target_postings = int(plan.get("target_postings", cfg.search_target_postings))
    min_postings = int(plan.get("minimum_postings", cfg.search_min_postings))
    relevant_count = int(state.get("relevant_count", 0))
    broadening_attempts = int(state.get("search_broadening_attempts", 0))
    http_attempts = int(state.get("http_attempt_count", 0))

    if relevant_count >= target_postings:
        return "finalize_retrieval"

    if relevant_count >= min_postings:
        return "finalize_retrieval"

    if http_attempts >= cfg.search_max_http_attempts:
        return "finalize_retrieval"

    if broadening_attempts >= cfg.search_max_broadening_attempts:
        return "finalize_retrieval"

    # Do not waste broadening attempts if credentials or API auth failed globally.
    history = state.get("search_history") or []
    if history and all(
        not rec.get("ok") and "authentication failed" in str(rec.get("error", "")).lower()
        for rec in history
    ):
        return "finalize_retrieval"

    return "broaden_search"


def route_after_retrieval(state: ScoutState) -> PostRetrievalTarget:
    """Skip LLM batch analysis when zero relevant postings exist."""
    if int(state.get("relevant_count", 0)) > 0:
        return "prepare_analysis"
    return "aggregate_market_metrics"
