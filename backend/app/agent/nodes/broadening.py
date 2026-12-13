"""Broadening node: controlled two-stage search expansion when relevant postings are low."""

from typing import Any, Optional

from app.agent.state import ScoutState, consolidate_assumptions, merge_unique_items
from app.config import Settings, get_settings
from app.schemas.search import SearchPlan


def _compatible_extra_variants(canonical_role: str) -> list[str]:
    """Suggest conservative role-compatible variants without drifting occupations."""
    role_lower = canonical_role.lower()
    if "data analyst" in role_lower:
        return ["Business Intelligence Analyst", "Data Analytics Analyst", "Reporting Analyst"]
    if "software engineer" in role_lower:
        return ["Software Developer", "Backend Engineer", "Full Stack Engineer"]
    if "data engineer" in role_lower:
        return ["Analytics Engineer", "ETL Developer", "Big Data Engineer"]
    if "data scientist" in role_lower:
        return ["Applied Scientist", "Machine Learning Scientist"]
    if "product manager" in role_lower:
        return ["Technical Product Manager", "Associate Product Manager"]
    return []


def broaden_search(
    state: ScoutState,
    settings: Optional[Settings] = None,
) -> dict[str, Any]:
    """Expand search scope conservatively across at most two controlled stages.

    Attempt 1: Ensures closely related title variants are available for unexecuted queries.
    Attempt 2: Expands the posting age window up to SEARCH_MAX_DAYS (default 60).
    Geography, seniority, and work_mode constraints are never relaxed.
    """
    cfg = settings or get_settings()
    current_attempts = int(state.get("search_broadening_attempts", 0))
    next_attempt = current_attempts + 1

    existing_assumptions = list(state.get("assumptions", []))
    existing_warnings = list(state.get("warnings", []))
    raw_plan = dict(state.get("search_plan") or {})
    plan = SearchPlan.model_validate(raw_plan)

    new_assumptions: list[str] = []
    new_warnings: list[str] = []

    if next_attempt == 1:
        executed_keywords = {
            str((rec.get("query") or {}).get("keyword", "")).strip().lower()
            for rec in (state.get("search_history") or [])
        }
        updated_variants = list(plan.title_variants)
        existing_lower = {v.lower() for v in updated_variants}

        for candidate in _compatible_extra_variants(plan.canonical_role):
            if len(updated_variants) >= cfg.search_max_title_variants:
                break
            if candidate.lower() not in existing_lower:
                updated_variants.append(candidate)
                existing_lower.add(candidate.lower())

        unexecuted = [v for v in updated_variants if v.lower() not in executed_keywords]
        plan = plan.model_copy(update={"title_variants": updated_variants})
        new_assumptions.append(
            f"Broadening stage 1: targeting additional role-compatible title variants ({unexecuted or updated_variants}) without changing location or constraints."
        )
        new_warnings.append(
            f"Relevant postings ({state.get('relevant_count', 0)}) below minimum ({plan.minimum_postings}); executing broadening stage 1 (title variants)."
        )
    else:
        expanded_days = max(plan.search_window_days, cfg.search_max_days)
        plan = plan.model_copy(update={"search_window_days": expanded_days})
        new_assumptions.append(
            f"Broadening stage {next_attempt}: expanded search window to {expanded_days} days while preserving '{plan.location}' and explicit constraints."
        )
        new_warnings.append(
            f"Relevant postings ({state.get('relevant_count', 0)}) still below minimum ({plan.minimum_postings}); executing broadening stage {next_attempt} (window {expanded_days} days)."
        )

    return {
        "search_plan": plan.model_dump(mode="json"),
        "search_broadening_attempts": next_attempt,
        "assumptions": consolidate_assumptions(existing_assumptions, new_assumptions),
        "warnings": merge_unique_items(existing_warnings, new_warnings),
        "status": "broadening_search",
    }
