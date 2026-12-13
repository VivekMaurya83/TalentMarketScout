"""Intake node: extracts structured HiringRequirements and detects ambiguity."""

import re
from typing import Any, Optional

from pydantic import ValidationError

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
from app.services.llm import get_gemini_llm

MAX_INTAKE_ATTEMPTS = 2  # Initial attempt + at most 1 bounded retry


def _sanitize_error_message(exc: Exception) -> str:
    """Format an exception message without exposing API keys or URL secrets."""
    raw = str(exc) or type(exc).__name__
    try:
        settings = get_settings()
        for secret in (settings.google_api_key, settings.adzuna_app_id, settings.adzuna_app_key):
            if secret and secret.get_secret_value():
                raw = raw.replace(secret.get_secret_value(), "[REDACTED]")
    except Exception:
        pass

    raw = re.sub(r"AIza[0-9A-Za-z_\-]{16,}", "[REDACTED]", raw)
    raw = re.sub(r"([?&](?:key|app_id|app_key)=)[^&\s]+", r"\1[REDACTED]", raw)
    return f"{type(exc).__name__}: {raw[:300]}"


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


def intake_request(state: ScoutState, llm: Optional[Any] = None) -> dict[str, Any]:
    """Extract structured HiringRequirements using Gemini structured output.

    Does not make routing decisions itself; updates state deterministically so
    route_after_intake can decide the next step.
    """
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

    try:
        client = llm if llm is not None else get_gemini_llm()
        structured_llm = client.with_structured_output(IntakeResult)
    except Exception as exc:
        safe_err = _sanitize_error_message(exc)
        return {
            "needs_clarification": False,
            "questions": [],
            "errors": merge_unique_items(state.get("errors", []), [safe_err]),
            "status": "failed",
        }

    parsed_result: Optional[IntakeResult] = None
    last_error: Optional[Exception] = None

    for attempt in range(1, MAX_INTAKE_ATTEMPTS + 1):
        try:
            raw_output = structured_llm.invoke(messages)
            if raw_output is None:
                raise ValueError("Structured output returned None.")
            parsed_result = (
                raw_output
                if isinstance(raw_output, IntakeResult)
                else IntakeResult.model_validate(raw_output)
            )
            break
        except (ValidationError, ValueError, TypeError) as exc:
            last_error = exc
        except Exception as exc:
            last_error = exc

        if attempt >= MAX_INTAKE_ATTEMPTS:
            break

    if parsed_result is None:
        assert last_error is not None
        safe_err = f"Intake extraction failed after {MAX_INTAKE_ATTEMPTS} attempts ({_sanitize_error_message(last_error)})"
        return {
            "needs_clarification": False,
            "questions": [],
            "errors": merge_unique_items(state.get("errors", []), [safe_err]),
            "status": "failed",
        }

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
    new_warnings: list[str] = []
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
        "status": "running",
    }
