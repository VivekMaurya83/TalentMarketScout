"""Intake node: extracts structured HiringRequirements and detects ambiguity."""

from typing import Any, Optional

from app.agent.routing import (
    build_missing_field_questions,
    has_usable_questions,
    is_generic_role,
    validate_requirements_dict,
)
from app.agent.state import ScoutState, consolidate_assumptions, merge_unique_items
from app.config import get_settings
from app.prompts.intake import build_intake_messages
from app.schemas.hiring import HiringRequirements, IntakeResult
from app.schemas.search import is_supported_adzuna_country
from app.services.llm_manager import (
    GeminiClientManager,
    accumulate_llm_usage,
    get_llm_manager,
    sanitize_secret_text,
)

MAX_INTAKE_ATTEMPTS = 2  # Initial attempt + at most 1 bounded schema retry


def _sanitize_error_message(exc: Exception) -> str:
    """Format an exception message without exposing API keys or URL secrets."""
    raw = str(exc) or type(exc).__name__
    return f"{type(exc).__name__}: {sanitize_secret_text(raw)[:300]}"


def _merge_confirmed_requirements(
    previous_raw: dict[str, Any],
    extracted: HiringRequirements,
) -> HiringRequirements:
    """Preserve previously confirmed fields if a follow-up round omits them."""
    prev_model, _ = validate_requirements_dict(previous_raw)
    if prev_model is None:
        return extracted

    merged_data = extracted.model_dump()
    for field_name, prev_value in prev_model.model_dump().items():
        if field_name == "broad_scope_confirmed":
            merged_data[field_name] = bool(prev_value or merged_data.get(field_name))
        elif merged_data.get(field_name) is None and prev_value is not None:
            merged_data[field_name] = prev_value
    return HiringRequirements.model_validate(merged_data)


def intake_request(
    state: ScoutState,
    llm: Optional[Any] = None,
    llm_manager: Optional[GeminiClientManager] = None,
) -> dict[str, Any]:
    """Extract structured HiringRequirements using centralized Gemini reliability."""
    original_request = state.get("original_request", "")
    previous_requirements = state.get("requirements") or {}
    clarification_history = state.get("clarification_history") or []
    existing_assumptions = state.get("assumptions") or []
    existing_warnings = state.get("warnings") or []
    prior_broad_confirmed = bool(state.get("broad_scope_confirmed"))

    messages = build_intake_messages(
        original_request=original_request,
        previous_requirements=previous_requirements,
        clarification_history=clarification_history,
    )

    manager = (
        llm_manager
        if llm_manager is not None
        else (
            GeminiClientManager(settings=get_settings(), injected_llm=llm)
            if llm is not None
            else get_llm_manager()
        )
    )

    llm_usage = dict(state.get("llm_usage") or {})
    prior_attempts = int(llm_usage.get("provider_attempts", 0))
    outcome = manager.invoke_structured(
        messages,
        IntakeResult,
        max_schema_retries=MAX_INTAKE_ATTEMPTS - 1,
        prior_run_attempts=prior_attempts,
    )
    llm_usage = accumulate_llm_usage(llm_usage, outcome)

    if not outcome.ok or not isinstance(outcome.value, IntakeResult):
        safe_err = f"Intake extraction failed ({outcome.error or 'unknown error'})"
        return {
            "needs_clarification": False,
            "questions": [],
            "errors": merge_unique_items(state.get("errors", []), [safe_err]),
            "warnings": merge_unique_items(existing_warnings, outcome.warnings),
            "llm_usage": llm_usage,
            "status": "failed",
        }

    parsed_result: IntakeResult = outcome.value
    merged_requirements = _merge_confirmed_requirements(
        previous_requirements, parsed_result.requirements
    )
    broad_confirmed = bool(
        prior_broad_confirmed
        or parsed_result.broad_scope_confirmed
        or merged_requirements.broad_scope_confirmed
    )
    if broad_confirmed and not merged_requirements.broad_scope_confirmed:
        merged_requirements = merged_requirements.model_copy(
            update={"broad_scope_confirmed": True}
        )

    req_dict = merged_requirements.model_dump(mode="json")
    _, missing_fields = validate_requirements_dict(req_dict)

    material_reasons = list(missing_fields)
    if (
        merged_requirements.role
        and is_generic_role(merged_requirements.role)
        and not broad_confirmed
    ):
        material_reasons.append("generic_role")
    if (
        merged_requirements.country_code
        and not is_supported_adzuna_country(merged_requirements.country_code)
        and "unsupported_country_code" not in material_reasons
    ):
        material_reasons.append("unsupported_country_code")

    ambiguity_level = parsed_result.ambiguity_level
    if material_reasons and not broad_confirmed:
        ambiguity_level = "material"
    elif parsed_result.needs_clarification and ambiguity_level == "none":
        ambiguity_level = "non_critical"

    needs_clarification = parsed_result.needs_clarification
    questions = list(parsed_result.questions)
    new_warnings: list[str] = list(outcome.warnings)
    new_assumptions = list(parsed_result.assumptions)

    if broad_confirmed:
        new_assumptions.append("User confirmed broad role or geographical scope.")

    if material_reasons and not broad_confirmed:
        if not needs_clarification or not has_usable_questions(questions):
            needs_clarification = True
            questions = build_missing_field_questions(
                material_reasons,
                role=merged_requirements.role,
                country_code=merged_requirements.country_code,
            )
            new_warnings.append(
                f"Material ambiguity or missing requirement(s) ({', '.join(material_reasons)}); clarification requested."
            )
    elif needs_clarification and not has_usable_questions(questions):
        needs_clarification = False
        questions = []
        new_warnings.append(
            "Model flagged clarification without providing usable questions; proceeding with extracted requirements."
        )

    return {
        "requirements": req_dict,
        "needs_clarification": needs_clarification,
        "ambiguity_level": ambiguity_level,
        "broad_scope_confirmed": broad_confirmed,
        "questions": questions[:3],
        "assumptions": consolidate_assumptions(existing_assumptions, new_assumptions),
        "warnings": merge_unique_items(existing_warnings, new_warnings),
        "llm_usage": llm_usage,
        "status": "running",
    }
