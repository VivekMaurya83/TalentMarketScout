"""Deterministic, evidence-based confidence scoring (non-probabilistic)."""

from typing import Optional

from app.config import Settings, get_settings
from app.schemas.analysis import (
    CompensationMetrics,
    ConfidenceLevel,
    DemandMetrics,
    SkillMetrics,
)


def score_evidence_confidence(
    support_count: int,
    coverage: float = 1.0,
    has_quality_issues: bool = False,
    settings: Optional[Settings] = None,
    context_label: str = "observed sample evidence",
) -> tuple[ConfidenceLevel, str]:
    """Assign High, Medium, or Low confidence in observed sample evidence.

    Confidence reflects the completeness and size of the observed Adzuna
    posting sample—not confidence in the entire labour market or candidate supply.
    """
    cfg = settings or get_settings()
    high_support = cfg.confidence_high_min_support
    med_support = cfg.confidence_medium_min_support
    high_cov = cfg.confidence_high_min_coverage
    med_cov = cfg.confidence_medium_min_coverage

    if (
        support_count >= high_support
        and coverage >= high_cov
        and not has_quality_issues
    ):
        return (
            "High",
            f"High {context_label} confidence: {support_count} supporting postings (>= {high_support}) "
            f"with {coverage:.0%} coverage (>= {high_cov:.0%}) in the observed Adzuna sample; "
            "does not measure total labour market demand or candidate supply.",
        )

    if support_count >= med_support and coverage >= med_cov:
        reason = (
            f"Medium {context_label} confidence: {support_count} supporting postings "
            f"and {coverage:.0%} coverage in the observed sample"
        )
        if has_quality_issues:
            reason += " (capped below High due to partial data-quality or coverage limitations)"
        return "Medium", reason + "; does not measure total labour market demand or candidate supply."

    return (
        "Low",
        f"Low {context_label} confidence: {support_count} supporting postings "
        f"and {coverage:.0%} coverage in the observed sample (requires >= {med_support} support and >= {med_cov:.0%} coverage for Medium).",
    )


def score_outlook_confidence(
    demand: DemandMetrics,
    compensation: CompensationMetrics,
    skills: SkillMetrics,
    settings: Optional[Settings] = None,
) -> tuple[ConfidenceLevel, str]:
    """Conservative confidence policy for directional Hiring Outlook.

    Hiring outlook confidence never reaches 'High' because candidate supply,
    applicant volume, and time-to-fill are not observable from job advertisements,
    and is capped at 'Low' whenever major analytical components are unavailable.
    """
    cfg = settings or get_settings()
    support = demand.relevant_posting_count
    if support < cfg.confidence_medium_min_support or not demand.minimum_reached:
        return (
            "Low",
            f"Low outlook confidence: only {support} relevant postings observed and candidate supply/time-to-fill are unavailable.",
        )

    if skills.extraction_method == "unavailable" or skills.successfully_analysed_postings == 0:
        return (
            "Low",
            f"Low outlook confidence: {support} postings observed, but LLM skill analysis is unavailable and candidate supply is unknown.",
        )

    has_partial_skill_coverage = (
        skills.analysis_coverage < cfg.confidence_medium_min_coverage
        and skills.total_relevant_postings > 0
    )
    if has_partial_skill_coverage and (
        compensation.usable_disclosed_salary_count == 0 or compensation.confidence == "Low"
    ):
        return (
            "Low",
            f"Low outlook confidence: {support} postings observed, but skill and compensation evidence are limited and candidate supply is unknown.",
        )

    return (
        "Medium",
        f"Medium outlook confidence (capped): {support} relevant postings observed, "
        "but job ads alone cannot measure candidate supply or hiring competition.",
    )
