"""Processing node: normalizes, deduplicates, and filters retrieved postings."""

from typing import Any

from pydantic import ValidationError

from app.agent.state import ScoutState, merge_unique_items
from app.schemas.search import SearchPlan
from app.services.posting_processor import process_raw_postings


def process_postings(state: ScoutState) -> dict[str, Any]:
    """Normalize raw_postings, deduplicate deterministically, and compute relevance counts."""
    existing_errors = list(state.get("errors", []))
    raw_plan = state.get("search_plan")
    if not raw_plan:
        return {
            "errors": merge_unique_items(existing_errors, ["Missing search_plan in process_postings."]),
            "status": "failed",
        }

    try:
        plan = SearchPlan.model_validate(raw_plan)
    except ValidationError as exc:
        return {
            "errors": merge_unique_items(existing_errors, [f"Invalid search_plan: {exc}"]),
            "status": "failed",
        }

    raw_postings = list(state.get("raw_postings", []))
    processed = process_raw_postings(
        raw_postings,
        plan=plan,
        max_unique_postings=plan.max_unique_postings,
    )

    return {
        "normalized_postings": processed["normalized_postings"],
        "relevant_postings": processed["relevant_postings"],
        "unverified_postings": processed["unverified_postings"],
        "relevant_count": processed["relevant_count"],
        "unverified_constraint_count": processed["unverified_constraint_count"],
        "explicit_conflict_count": processed["explicit_conflict_count"],
        "omitted_unique_count": processed["omitted_unique_count"],
        "duplicate_count": processed["duplicate_count"],
        "irrelevant_count": processed["irrelevant_count"],
        "invalid_posting_count": processed["invalid_posting_count"],
        "uncertain_relevance_count": processed["uncertain_relevance_count"],
        "status": "processing_postings",
    }
