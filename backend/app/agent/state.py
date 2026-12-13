"""Typed LangGraph state definition and initialization helpers."""

import re
from typing import Any, Literal, Optional, TypedDict

from app.schemas.hiring import HiringRequirements

ScoutStatus = Literal[
    "running",
    "awaiting_clarification",
    "requirements_ready",
    "needs_input",
    "planning_search",
    "retrieving_postings",
    "processing_postings",
    "broadening_search",
    "postings_ready",
    "postings_ready_with_limitations",
    "no_postings",
    "preparing_analysis",
    "analysing_postings",
    "aggregating_metrics",
    "generating_report",
    "validating_report",
    "report_ready",
    "report_ready_with_limitations",
    "failed",
]


class ScoutState(TypedDict):
    """Shared sequential state for the Talent Market Scout workflow.

    All fields use plain Python primitives, lists, and dicts (via Pydantic's
    model_dump) so LangGraph checkpoints remain serializable and inspectable.
    Runtime-only objects such as LLM clients and secrets are never stored here.
    """

    # Phase 2 intake & clarification fields
    original_request: str
    requirements: dict[str, Any]
    needs_clarification: bool
    ambiguity_level: Literal["none", "non_critical", "material"]
    broad_scope_confirmed: bool
    questions: list[str]
    clarification_history: list[dict[str, Any]]
    clarification_rounds: int
    assumptions: list[str]
    warnings: list[str]
    errors: list[str]
    status: ScoutStatus

    # Phase 3 search planning, retrieval, and processing fields
    search_plan: Optional[dict[str, Any]]
    search_history: list[dict[str, Any]]
    raw_postings: list[dict[str, Any]]
    normalized_postings: list[dict[str, Any]]
    relevant_postings: list[dict[str, Any]]
    unverified_postings: list[dict[str, Any]]
    relevant_count: int
    unverified_constraint_count: int
    explicit_conflict_count: int
    omitted_unique_count: int
    duplicate_count: int
    irrelevant_count: int
    invalid_posting_count: int
    uncertain_relevance_count: int
    search_broadening_attempts: int
    http_attempt_count: int
    tool_call_history: list[dict[str, Any]]
    retrieval_summary: Optional[dict[str, Any]]

    # Phase 4 analysis, metrics, and reporting fields
    analysis_batches: list[dict[str, Any]]
    batch_results: list[dict[str, Any]]
    analysis_call_count: int
    analysed_posting_ids: list[str]
    failed_analysis_posting_ids: list[str]
    analysis_summary: Optional[dict[str, Any]]
    demand_metrics: Optional[dict[str, Any]]
    compensation_metrics: Optional[dict[str, Any]]
    skill_metrics: Optional[dict[str, Any]]
    market_metrics: Optional[dict[str, Any]]
    market_brief: Optional[dict[str, Any]]
    markdown_report: Optional[str]
    report_validation: Optional[dict[str, Any]]
    report_status: Optional[str]
    llm_usage: dict[str, int]


def create_initial_state(original_request: str) -> ScoutState:
    """Create an explicitly initialized ScoutState for a new research thread."""
    return {
        "original_request": original_request.strip(),
        "requirements": HiringRequirements().model_dump(mode="json"),
        "needs_clarification": False,
        "ambiguity_level": "none",
        "broad_scope_confirmed": False,
        "questions": [],
        "clarification_history": [],
        "clarification_rounds": 0,
        "assumptions": [],
        "warnings": [],
        "errors": [],
        "status": "running",
        "search_plan": None,
        "search_history": [],
        "raw_postings": [],
        "normalized_postings": [],
        "relevant_postings": [],
        "unverified_postings": [],
        "relevant_count": 0,
        "unverified_constraint_count": 0,
        "explicit_conflict_count": 0,
        "omitted_unique_count": 0,
        "duplicate_count": 0,
        "irrelevant_count": 0,
        "invalid_posting_count": 0,
        "uncertain_relevance_count": 0,
        "search_broadening_attempts": 0,
        "http_attempt_count": 0,
        "tool_call_history": [],
        "retrieval_summary": None,
        "analysis_batches": [],
        "batch_results": [],
        "analysis_call_count": 0,
        "analysed_posting_ids": [],
        "failed_analysis_posting_ids": [],
        "analysis_summary": None,
        "demand_metrics": None,
        "compensation_metrics": None,
        "skill_metrics": None,
        "market_metrics": None,
        "market_brief": None,
        "markdown_report": None,
        "report_validation": None,
        "report_status": None,
        "llm_usage": {
            "logical_operations": 0,
            "provider_attempts": 0,
            "successful_attempts": 0,
            "failed_attempts": 0,
            "retry_attempts": 0,
            "credential_failovers": 0,
            "model_fallbacks": 0,
            "skipped_budget_exhausted": 0,
            "model_discovery_requests": 0,
        },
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


def _assumption_tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def consolidate_assumptions(existing: list[str], incoming: list[str]) -> list[str]:
    """Merge assumptions while removing exact and redundant shorter duplicates."""
    unique = merge_unique_items(existing, incoming)
    consolidated: list[str] = []
    token_sets: list[set[str]] = []
    negations = {"not", "no", "never", "without", "cannot", "missing"}

    for item in unique:
        tokens = _assumption_tokens(item)
        item_neg = tokens & negations

        # Skip if an already kept assumption covers all tokens with the same polarity.
        if any(
            (tokens == prev_tokens or (len(tokens) >= 4 and tokens.issubset(prev_tokens)))
            and item_neg == (prev_tokens & negations)
            for prev_tokens in token_sets
        ):
            continue

        # Replace shorter earlier entries superseded by this fuller assumption.
        kept: list[tuple[str, set[str]]] = []
        for orig, prev_tokens in zip(consolidated, token_sets):
            if (
                len(prev_tokens) >= 4
                and prev_tokens.issubset(tokens)
                and (prev_tokens & negations) == item_neg
            ):
                continue
            kept.append((orig, prev_tokens))

        consolidated = [orig for orig, _ in kept]
        token_sets = [pt for _, pt in kept]
        consolidated.append(item)
        token_sets.append(tokens)

    return consolidated
