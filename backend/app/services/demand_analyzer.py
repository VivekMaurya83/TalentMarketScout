"""Deterministic hiring demand analysis from unique relevant job postings."""

from collections import Counter, defaultdict
from datetime import datetime, timezone
import html
import unicodedata
from typing import Any, Optional

from app.config import Settings, get_settings
from app.schemas.analysis import DemandMetrics, EmployerMetric
from app.services.confidence import score_evidence_confidence

# Explicitly verified employer display-name aliases (never fuzzily merge unverified companies).
VERIFIED_EMPLOYER_ALIASES: dict[str, str] = {
    "cdk": "CDK Global",
    "cdk global": "CDK Global",
    "j&j family of companies": "Johnson & Johnson",
    "j & j family of companies": "Johnson & Johnson",
    "johnson & johnson": "Johnson & Johnson",
    "johnson and johnson": "Johnson & Johnson",
}


def _parse_utc_timestamp(value: Optional[str]) -> Optional[datetime]:
    if not value or not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    try:
        iso_candidate = cleaned[:-1] + "+00:00" if cleaned.endswith("Z") else cleaned
        dt = datetime.fromisoformat(iso_candidate)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _normalize_employer_name(raw_name: Optional[str]) -> Optional[str]:
    """Normalize employer casing, whitespace, punctuation, and verified aliases conservatively."""
    if not raw_name or not isinstance(raw_name, str):
        return None
    unescaped = html.unescape(unicodedata.normalize("NFKC", raw_name))
    cleaned = " ".join(unescaped.strip().split()).rstrip(".,;")
    if not cleaned or cleaned.casefold() in ("unknown", "n/a", "confidential", "undisclosed"):
        return None
    alias_hit = VERIFIED_EMPLOYER_ALIASES.get(cleaned.casefold())
    return alias_hit if alias_hit else cleaned


def analyze_demand(
    relevant_postings: list[dict[str, Any]],
    raw_retrieved_count: int,
    unique_retrieved_count: int,
    search_plan: Optional[dict[str, Any]],
    observation_timestamp: str,
    settings: Optional[Settings] = None,
) -> DemandMetrics:
    """Compute deterministic demand, recency, and employer metrics in Python."""
    cfg = settings or get_settings()
    obs_dt = _parse_utc_timestamp(observation_timestamp) or datetime.now(timezone.utc)
    obs_iso = obs_dt.isoformat().replace("+00:00", "Z")

    plan = search_plan or {}
    actual_window = int(plan.get("search_window_days", cfg.search_initial_days))
    target_postings = int(plan.get("target_postings", cfg.search_target_postings))
    min_postings = int(plan.get("minimum_postings", cfg.search_min_postings))
    relevant_count = len(relevant_postings)

    recent_7 = 0
    recent_14 = 0
    recent_30 = 0
    recent_60 = 0 if actual_window > 30 else None
    missing_or_invalid_dates = 0
    future_dates_excluded = 0

    employer_ids_by_key: dict[str, list[str]] = defaultdict(list)
    employer_display_counts: dict[str, Counter[str]] = defaultdict(Counter)
    unknown_employer_count = 0

    for idx, posting in enumerate(relevant_postings):
        pid = str(posting.get("posting_id") or f"unknown_{idx}")

        # Recency calculation using exact rolling 24h UTC boundaries.
        created_dt = _parse_utc_timestamp(posting.get("created_at"))
        if created_dt is None:
            missing_or_invalid_dates += 1
        elif created_dt > obs_dt:
            future_dates_excluded += 1
        else:
            age_days = (obs_dt - created_dt).total_seconds() / 86400.0
            if age_days <= 7.0:
                recent_7 += 1
            if age_days <= 14.0:
                recent_14 += 1
            if age_days <= 30.0:
                recent_30 += 1
            if recent_60 is not None and age_days <= 60.0:
                recent_60 += 1

        # Conservative employer normalization (no unverified corporate subsidiary merging).
        norm_emp = _normalize_employer_name(posting.get("company"))
        if norm_emp is None:
            unknown_employer_count += 1
        else:
            emp_key = norm_emp.casefold()
            employer_display_counts[emp_key][norm_emp] += 1
            if pid not in employer_ids_by_key[emp_key]:
                employer_ids_by_key[emp_key].append(pid)

    ranked_employers: list[EmployerMetric] = []
    for emp_key, ids in sorted(
        employer_ids_by_key.items(),
        key=lambda item: (-len(item[1]), item[0]),
    )[:10]:
        display_name = employer_display_counts[emp_key].most_common(1)[0][0]
        ranked_employers.append(
            EmployerMetric(
                employer=display_name,
                posting_count=len(ids),
                supporting_posting_ids=ids,
            )
        )

    target_reached = relevant_count >= target_postings
    minimum_reached = relevant_count >= min_postings
    valid_dated_count = max(0, relevant_count - missing_or_invalid_dates - future_dates_excluded)
    date_coverage = (valid_dated_count / relevant_count) if relevant_count > 0 else 0.0
    has_quality_issues = (
        not minimum_reached
        or future_dates_excluded > 0
        or (relevant_count > 0 and date_coverage < 0.70)
    )
    confidence, conf_rationale = score_evidence_confidence(
        support_count=relevant_count,
        coverage=date_coverage if relevant_count > 0 else 0.0,
        has_quality_issues=has_quality_issues,
        settings=cfg,
        context_label="observed demand sample",
    )

    limitations: list[str] = [
        "Observed postings reflect active Adzuna job advertisements only, not total market vacancies or candidate supply.",
        "Employer normalization merges only whitespace, punctuation, case variants, and verified explicit aliases; unverified subsidiaries remain distinct.",
    ]
    if actual_window > 30:
        limitations.append(
            f"Search window expanded to {actual_window} days; 30-day subset ({recent_30}) is reported alongside full window ({recent_60})."
        )
    if valid_dated_count > recent_30:
        older_count = valid_dated_count - recent_30
        limitations.append(
            f"{older_count} valid-dated posting(s) fell outside the exact rolling 30x24h UTC cutoff "
            f"(Adzuna max_days_old filters by provider calendar/index boundaries or expanded {actual_window}-day windows)."
        )
    if missing_or_invalid_dates > 0:
        limitations.append(
            f"{missing_or_invalid_dates} posting(s) had missing or invalid creation dates and were excluded from recency counts."
        )
    if future_dates_excluded > 0:
        limitations.append(
            f"{future_dates_excluded} posting(s) had future creation timestamps relative to observation time and were excluded from recency counts."
        )
    if unknown_employer_count > 0:
        limitations.append(
            f"{unknown_employer_count} posting(s) did not list an identifiable employer name."
        )

    return DemandMetrics(
        relevant_posting_count=relevant_count,
        raw_retrieved_count=raw_retrieved_count,
        unique_retrieved_count=unique_retrieved_count,
        recent_7_days_count=recent_7 if relevant_count > 0 else None,
        recent_14_days_count=recent_14 if relevant_count > 0 else None,
        recent_30_days_count=recent_30 if relevant_count > 0 else None,
        recent_60_days_count=recent_60 if (relevant_count > 0 and recent_60 is not None) else None,
        missing_or_invalid_date_count=missing_or_invalid_dates,
        future_date_excluded_count=future_dates_excluded,
        distinct_identifiable_employers=len(employer_ids_by_key),
        unknown_employer_count=unknown_employer_count,
        top_employers=ranked_employers,
        actual_search_window_days=actual_window,
        observation_timestamp=obs_iso,
        target_postings=target_postings,
        minimum_postings=min_postings,
        target_reached=target_reached,
        minimum_reached=minimum_reached,
        confidence=confidence,
        confidence_rationale=conf_rationale,
        evidence_limitations=limitations,
    )
