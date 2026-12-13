"""Evidence and report validation node ensuring zero unsupported claims or secret leaks."""

from typing import Any, Optional

from pydantic import ValidationError

from app.agent.nodes.reporting import (
    assemble_market_brief,
    build_deterministic_fallback_narrative,
)
from app.agent.state import ScoutState, merge_unique_items
from app.config import Settings, get_settings
from app.prompts.reporting import build_reporting_messages
from app.schemas.analysis import MarketMetrics
from app.schemas.report import (
    MarketBrief,
    ReportNarrativeLLMOutput,
    SalaryBandRecommendation,
)
from app.services.confidence import score_outlook_confidence
from app.services.llm_manager import (
    GeminiClientManager,
    accumulate_llm_usage,
    get_llm_manager,
    sanitize_secret_text,
)


def _validate_brief_evidence(
    brief: MarketBrief,
    state: ScoutState,
    settings: Settings,
) -> list[str]:
    """Run deterministic structural, numerical, evidence, and secret checks on MarketBrief."""
    issues: list[str] = []

    if brief.metadata.original_request != state.get("original_request", ""):
        issues.append("Report original_request does not match ScoutState.")
    if brief.metadata.validated_requirements != (state.get("requirements") or {}):
        issues.append("Report validated_requirements do not match ScoutState.")

    if brief.hiring_outlook.classification not in ("Favourable", "Competitive", "Hard to fill"):
        issues.append(f"Invalid hiring outlook classification: {brief.hiring_outlook.classification}")

    # Conservative outlook confidence check: never 'High' and capped at 'Low' when major components are unavailable.
    expected_outlook_conf, _ = score_outlook_confidence(
        brief.hiring_demand,
        brief.compensation,
        brief.in_demand_skills,
        settings=settings,
    )
    if brief.hiring_outlook.confidence == "High":
        issues.append("Hiring outlook confidence cannot be 'High' without candidate supply data.")
    elif expected_outlook_conf == "Low" and brief.hiring_outlook.confidence != "Low":
        issues.append(
            "Hiring outlook confidence must be 'Low' when sample size or major analytical components are unavailable."
        )

    valid_ids = {
        str(p.get("posting_id")).strip()
        for p in state.get("relevant_postings", [])
        if p.get("posting_id")
    }
    relevant_total = brief.hiring_demand.relevant_posting_count
    analysed_total = brief.in_demand_skills.successfully_analysed_postings

    # Validate insights' posting IDs and counts.
    for idx, insight in enumerate(brief.key_insights):
        for pid in insight.supporting_posting_ids:
            if pid not in valid_ids:
                issues.append(f"Insight #{idx + 1} cites unknown posting_id '{pid}'.")
        if insight.supporting_posting_count > relevant_total:
            issues.append(
                f"Insight #{idx + 1} supporting_posting_count ({insight.supporting_posting_count}) "
                f"exceeds relevant_posting_count ({relevant_total})."
            )
        if insight.supporting_posting_ids and insight.supporting_posting_count < len(
            set(insight.supporting_posting_ids)
        ):
            issues.append(
                f"Insight #{idx + 1} supporting_posting_count is smaller than cited unique posting IDs."
            )

    # Validate outlook supporting count.
    if brief.hiring_outlook.supporting_posting_count > relevant_total:
        issues.append("Hiring outlook supporting_posting_count exceeds relevant_posting_count.")

    # Validate skill denominators & counts.
    for sk in brief.in_demand_skills.ranked_skill_metrics:
        if sk.supporting_posting_count > analysed_total:
            issues.append(
                f"Skill '{sk.canonical_skill}' count ({sk.supporting_posting_count}) exceeds analysed postings ({analysed_total})."
            )
        if not (0.0 <= sk.frequency <= 1.0):
            issues.append(f"Skill '{sk.canonical_skill}' frequency out of bounds [0, 1].")

    if not (0.0 <= brief.in_demand_skills.analysis_coverage <= 1.0):
        issues.append("Skill analysis_coverage out of bounds [0, 1].")
    if not (0.0 <= brief.compensation.disclosure_coverage <= 1.0):
        issues.append("Compensation disclosure_coverage out of bounds [0, 1].")
    if not (0.0 <= brief.compensation.usable_salary_coverage <= 1.0):
        issues.append("Compensation usable_salary_coverage out of bounds [0, 1].")

    comp = brief.compensation
    if comp.p25 is not None and comp.median is not None and comp.p25 > comp.median:
        issues.append("Compensation invariant violated: P25 > median.")
    if comp.median is not None and comp.p75 is not None and comp.median > comp.p75:
        issues.append("Compensation invariant violated: median > P75.")

    sb = brief.hiring_recommendations.salary_band
    if comp.usable_disclosed_salary_count == 0 and (
        sb.recommended_min is not None or sb.recommended_max is not None or sb.status == "supported"
    ):
        issues.append(
            "Salary band recommendation provided numeric bounds despite 0 usable disclosed salaries."
        )

    if len(brief.run_notes.clarification_history) != len(state.get("clarification_history", [])):
        issues.append("Clarification history in run_notes does not match ScoutState.")

    if brief.in_demand_skills.total_relevant_postings > 0 and brief.run_notes.analysed_posting_count != analysed_total:
        issues.append("Run notes analysed_posting_count mismatches SkillMetrics.")

    # Secret leakage check across serialized report JSON.
    raw_json = brief.model_dump_json()
    if sanitize_secret_text(raw_json, settings) != raw_json:
        issues.append("Potential secret or credential pattern detected in serialized MarketBrief.")

    return issues


def _repair_brief(brief: MarketBrief, state: ScoutState, settings: Settings) -> MarketBrief:
    """Deterministically strip/fix minor LLM-generated narrative violations."""
    valid_ids = {
        str(p.get("posting_id")).strip()
        for p in state.get("relevant_postings", [])
        if p.get("posting_id")
    }
    relevant_total = brief.hiring_demand.relevant_posting_count

    cleaned_insights = []
    for insight in brief.key_insights:
        kept_ids = [pid for pid in insight.supporting_posting_ids if pid in valid_ids]
        if insight.supporting_posting_ids and not kept_ids:
            # Drop insight that cited only fabricated posting IDs.
            continue
        fixed_count = min(insight.supporting_posting_count, relevant_total)
        if kept_ids and fixed_count < len(set(kept_ids)):
            fixed_count = len(set(kept_ids))
        cleaned_insights.append(
            insight.model_copy(
                update={
                    "supporting_posting_ids": list(dict.fromkeys(kept_ids)),
                    "supporting_posting_count": fixed_count,
                }
            )
        )

    sb = brief.hiring_recommendations.salary_band
    if brief.compensation.usable_disclosed_salary_count == 0:
        sb = SalaryBandRecommendation(
            status="unavailable",
            currency=brief.compensation.reporting_currency,
            period=brief.compensation.salary_period,
            recommended_min=None,
            recommended_max=None,
            rationale="Insufficient disclosed salary evidence to recommend a salary band.",
            evidence_references=["compensation.usable_disclosed_salary_count"],
        )

    expected_outlook_conf, _ = score_outlook_confidence(
        brief.hiring_demand,
        brief.compensation,
        brief.in_demand_skills,
        settings=settings,
    )
    outlook = brief.hiring_outlook
    if expected_outlook_conf == "Low" and outlook.confidence != "Low":
        outlook = outlook.model_copy(update={"confidence": "Low"})
    elif outlook.confidence == "High":
        outlook = outlook.model_copy(update={"confidence": "Medium"})
    if outlook.supporting_posting_count > relevant_total:
        outlook = outlook.model_copy(update={"supporting_posting_count": relevant_total})

    recs = brief.hiring_recommendations.model_copy(update={"salary_band": sb})
    return brief.model_copy(
        update={
            "key_insights": cleaned_insights,
            "hiring_recommendations": recs,
            "hiring_outlook": outlook,
        }
    )


def validate_report(
    state: ScoutState,
    llm: Optional[Any] = None,
    llm_manager: Optional[GeminiClientManager] = None,
    settings: Optional[Settings] = None,
) -> dict[str, Any]:
    """Validate MarketBrief against deterministic metrics, attempting at most one corrective pass."""
    cfg = settings or get_settings()
    existing_warnings = list(state.get("warnings", []))
    raw_brief = state.get("market_brief")
    raw_metrics = state.get("market_metrics")

    if not raw_brief or not raw_metrics:
        return {
            "errors": merge_unique_items(
                list(state.get("errors", [])),
                ["Cannot validate report because market_brief or market_metrics is missing."],
            ),
            "report_validation": {"valid": False, "issues": ["Missing market_brief or market_metrics."]},
            "report_status": "failed",
            "status": "failed",
        }

    metrics = MarketMetrics.model_validate(raw_metrics)
    try:
        brief = MarketBrief.model_validate(raw_brief)
    except ValidationError as exc:
        brief = assemble_market_brief(
            state=state,
            metrics=metrics,
            narrative=build_deterministic_fallback_narrative(state, metrics, settings=cfg),
            representative=[],
            report_status="report_ready_with_limitations",
        )
        existing_warnings = merge_unique_items(
            existing_warnings,
            [f"Initial MarketBrief failed schema validation ({exc}); substituted deterministic fallback."],
        )

    issues = _validate_brief_evidence(brief, state, cfg)
    prior_validation = dict(state.get("report_validation") or {})
    used_fallback = bool(prior_validation.get("narrative_fallback_used", False))
    corrective_attempted = False

    llm_usage = dict(state.get("llm_usage") or {})
    run_attempts = int(llm_usage.get("provider_attempts", 0))

    if issues and not used_fallback:
        manager = (
            llm_manager
            if llm_manager is not None
            else (
                GeminiClientManager(settings=cfg, injected_llm=llm)
                if llm is not None
                else get_llm_manager(cfg)
            )
        )
        if manager.get_availability_status(run_attempts_used=run_attempts) == "eligible":
            corrective_attempted = True
            messages = build_reporting_messages(
                original_request=state.get("original_request", ""),
                requirements=dict(state.get("requirements") or {}),
                metrics=metrics,
                representative_evidence=brief.representative_evidence,
                warnings=[*existing_warnings, f"Fix these validation issues: {issues}"],
                assumptions=list(state.get("assumptions", [])),
            )
            outcome = manager.invoke_structured(
                messages,
                ReportNarrativeLLMOutput,
                max_schema_retries=0,
                prior_run_attempts=run_attempts,
            )
            llm_usage = accumulate_llm_usage(llm_usage, outcome)
            if outcome.ok and isinstance(outcome.value, ReportNarrativeLLMOutput):
                brief = assemble_market_brief(
                    state=state,
                    metrics=metrics,
                    narrative=outcome.value,
                    representative=brief.representative_evidence,
                    report_status=brief.metadata.report_status,
                    report_id=brief.metadata.report_id,
                )
                issues = _validate_brief_evidence(brief, state, cfg)

    if issues:
        brief = _repair_brief(brief, state, cfg)
        remaining_issues = _validate_brief_evidence(brief, state, cfg)
        if remaining_issues:
            used_fallback = True
            brief = assemble_market_brief(
                state=state,
                metrics=metrics,
                narrative=build_deterministic_fallback_narrative(state, metrics, settings=cfg),
                representative=brief.representative_evidence,
                report_status="report_ready_with_limitations",
                report_id=brief.metadata.report_id,
            )
            existing_warnings = merge_unique_items(
                existing_warnings,
                [
                    f"Report validation issues persisted ({'; '.join(remaining_issues)}); "
                    "substituted deterministic fallback report."
                ],
            )
            issues = _validate_brief_evidence(brief, state, cfg)
        else:
            existing_warnings = merge_unique_items(
                existing_warnings,
                [f"Repaired minor report validation issues automatically: {'; '.join(issues)}"],
            )
            issues = []

    has_limitations = (
        used_fallback
        or metrics.failed_batches > 0
        or not metrics.demand.minimum_reached
        or metrics.demand.relevant_posting_count == 0
        or metrics.compensation.usable_disclosed_salary_count == 0
        or metrics.skills.analysis_coverage < cfg.confidence_medium_min_coverage
    )
    final_report_status = (
        "report_ready_with_limitations" if has_limitations else "report_ready"
    )
    updated_meta = brief.metadata.model_copy(update={"report_status": final_report_status})
    brief = brief.model_copy(update={"metadata": updated_meta})

    return {
        "market_brief": brief.model_dump(mode="json"),
        "report_validation": {
            "valid": len(issues) == 0,
            "issues": issues,
            "corrective_attempted": corrective_attempted,
            "narrative_fallback_used": used_fallback,
        },
        "report_status": final_report_status,
        "warnings": existing_warnings,
        "llm_usage": llm_usage,
        "status": "validating_report",
    }
