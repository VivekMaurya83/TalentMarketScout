"""Aggregation node: combines deterministic demand, compensation, and skill metrics."""

from datetime import datetime, timezone
from typing import Any, Optional

from app.agent.state import ScoutState, merge_unique_items
from app.config import Settings, get_settings
from app.schemas.analysis import MarketMetrics
from app.services.demand_analyzer import analyze_demand
from app.services.salary_analyzer import analyze_compensation
from app.services.skill_analyzer import aggregate_skill_metrics


def aggregate_market_metrics(
    state: ScoutState,
    settings: Optional[Settings] = None,
) -> dict[str, Any]:
    """Compute unified MarketMetrics from combined eligible observations."""
    cfg = settings or get_settings()
    relevant = list(state.get("relevant_postings", []))
    raw_count = len(state.get("raw_postings", []))
    unique_count = len(state.get("normalized_postings", []))
    search_plan = state.get("search_plan") or {}
    req = state.get("requirements") or {}
    summary = dict(state.get("analysis_summary") or {})
    batch_results = list(state.get("batch_results", []))
    existing_warnings = list(state.get("warnings", []))

    obs_ts = str(
        summary.get("observation_timestamp")
        or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    )

    demand = analyze_demand(
        relevant_postings=relevant,
        raw_retrieved_count=raw_count,
        unique_retrieved_count=unique_count,
        search_plan=search_plan,
        observation_timestamp=obs_ts,
        settings=cfg,
    )

    preferred_currency = req.get("currency") or search_plan.get("currency")
    compensation = analyze_compensation(
        relevant_postings=relevant,
        preferred_currency=preferred_currency,
        settings=cfg,
    )

    eligible_descriptions = int(summary.get("eligible_descriptions", 0))
    failed_or_unanalysed = len(state.get("failed_analysis_posting_ids", []))
    skills = aggregate_skill_metrics(
        total_relevant_postings=len(relevant),
        eligible_descriptions=eligible_descriptions,
        batch_results=batch_results,
        failed_or_unanalysed_count=failed_or_unanalysed,
        settings=cfg,
    )

    batch_count = int(summary.get("batch_count", len(batch_results)))
    successful_batches = int(summary.get("successful_batches", 0))
    failed_batches = int(summary.get("failed_batches", 0))

    combined_limitations = merge_unique_items(
        demand.evidence_limitations,
        [*compensation.limitations, *skills.limitations],
    )
    if failed_batches > 0:
        combined_limitations = merge_unique_items(
            combined_limitations,
            [f"{failed_batches} of {batch_count} LLM skill-analysis batch(es) failed or were skipped."],
        )

    market_metrics = MarketMetrics(
        demand=demand,
        compensation=compensation,
        skills=skills,
        observation_timestamp=obs_ts,
        batch_count=batch_count,
        successful_batches=successful_batches,
        failed_batches=failed_batches,
        evidence_limitations=combined_limitations,
    )

    return {
        "demand_metrics": demand.model_dump(mode="json"),
        "compensation_metrics": compensation.model_dump(mode="json"),
        "skill_metrics": skills.model_dump(mode="json"),
        "market_metrics": market_metrics.model_dump(mode="json"),
        "warnings": existing_warnings,
        "status": "aggregating_metrics",
    }
