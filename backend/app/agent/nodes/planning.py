"""Search planning node: generates a constrained SearchPlan from validated requirements."""

from typing import Any, Optional

from app.agent.routing import validate_requirements_dict
from app.agent.state import ScoutState, consolidate_assumptions, merge_unique_items
from app.config import Settings, get_settings
from app.prompts.search import build_search_planning_messages
from app.schemas.search import SearchPlan, SearchPlanLLMOutput
from app.services.llm_manager import (
    GeminiClientManager,
    LLMCallOutcome,
    accumulate_llm_usage,
    get_llm_manager,
)

MAX_PLANNING_ATTEMPTS = 2  # Initial attempt + at most 1 bounded schema retry


def _build_bounded_title_variants(
    requested_role: str,
    canonical_role: Optional[str],
    alternative_titles: list[str],
    max_variants: int,
) -> list[str]:
    """Ensure the exact requested role is included and variants are unique and bounded."""
    candidates = [requested_role]
    if canonical_role:
        candidates.append(canonical_role)
    candidates.extend(alternative_titles)

    unique: list[str] = []
    seen: set[str] = set()
    for title in candidates:
        cleaned = " ".join(title.strip().split())
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            unique.append(cleaned)
        if len(unique) >= max_variants:
            break
    return unique


def plan_search(
    state: ScoutState,
    llm: Optional[Any] = None,
    llm_manager: Optional[GeminiClientManager] = None,
    settings: Optional[Settings] = None,
) -> dict[str, Any]:
    """Generate a validated SearchPlan using Gemini structured output with deterministic fallback."""
    cfg = settings or get_settings()
    existing_warnings = list(state.get("warnings", []))
    existing_assumptions = list(state.get("assumptions", []))

    validated_req, missing_fields = validate_requirements_dict(state.get("requirements"))
    if validated_req is None or missing_fields:
        return {
            "warnings": merge_unique_items(
                existing_warnings,
                [
                    f"Cannot build search plan because essential requirement(s) are invalid or missing: "
                    f"{', '.join(missing_fields)}."
                ],
            ),
            "status": "needs_input",
        }

    assert validated_req.role is not None
    assert validated_req.location is not None
    assert validated_req.country_code is not None

    messages = build_search_planning_messages(
        requirements=validated_req,
        max_title_variants=cfg.search_max_title_variants,
        original_request=state.get("original_request", ""),
    )

    manager = (
        llm_manager
        if llm_manager is not None
        else (
            GeminiClientManager(settings=cfg, injected_llm=llm)
            if llm is not None
            else get_llm_manager(cfg)
        )
    )

    llm_usage = dict(state.get("llm_usage") or {})
    prior_attempts = int(llm_usage.get("provider_attempts", 0))
    avail_status = manager.get_availability_status(run_attempts_used=prior_attempts)

    if avail_status != "eligible":
        outcome = LLMCallOutcome(
            ok=False,
            attempts=0,
            error_category=avail_status,
            quota_exhausted=(avail_status == "quota_exhausted"),
            error=f"LLM unavailable before search planning ({avail_status}).",
        )
    else:
        outcome = manager.invoke_structured(
            messages,
            SearchPlanLLMOutput,
            max_schema_retries=MAX_PLANNING_ATTEMPTS - 1,
            prior_run_attempts=prior_attempts,
        )
    llm_usage = accumulate_llm_usage(llm_usage, outcome)

    new_warnings: list[str] = list(outcome.warnings)
    new_assumptions: list[str] = []

    if not outcome.ok or not isinstance(outcome.value, SearchPlanLLMOutput):
        reason = outcome.error or "unknown error"
        new_warnings.append(
            f"LLM search planning failed ({reason}); using deterministic exact-role fallback."
        )
        new_assumptions.append(
            f"Deterministic exact-role search plan created for '{validated_req.role}'."
        )
        canonical_role = validated_req.role
        title_variants = [validated_req.role]
        search_keywords = [
            tok for tok in validated_req.role.lower().split() if len(tok) > 2
        ]
        rationale = f"Deterministic exact-role fallback search for '{validated_req.role}'."
    else:
        llm_output: SearchPlanLLMOutput = outcome.value
        canonical_role = validated_req.role
        title_variants = _build_bounded_title_variants(
            requested_role=validated_req.role,
            canonical_role=llm_output.canonical_role,
            alternative_titles=llm_output.alternative_titles,
            max_variants=cfg.search_max_title_variants,
        )
        search_keywords = llm_output.search_keywords
        rationale = llm_output.planning_rationale
        new_assumptions.extend(llm_output.assumptions)

    plan = SearchPlan(
        canonical_role=canonical_role,
        title_variants=title_variants,
        search_keywords=search_keywords,
        location=validated_req.location,
        country_code=validated_req.country_code,
        seniority=validated_req.seniority,
        work_mode=validated_req.work_mode,
        currency=validated_req.currency,
        search_window_days=cfg.search_initial_days,
        target_postings=cfg.search_target_postings,
        minimum_postings=cfg.search_min_postings,
        max_unique_postings=cfg.search_max_unique_postings,
        planning_rationale=rationale,
        assumptions=consolidate_assumptions(existing_assumptions, new_assumptions),
    )

    return {
        "search_plan": plan.model_dump(mode="json"),
        "assumptions": consolidate_assumptions(existing_assumptions, new_assumptions),
        "warnings": merge_unique_items(existing_warnings, new_warnings),
        "llm_usage": llm_usage,
        "status": "planning_search",
    }
