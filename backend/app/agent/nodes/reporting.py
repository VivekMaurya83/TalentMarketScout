"""Market brief assembly and Gemini narrative generation node."""

import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from app.agent.state import ScoutState, merge_unique_items
from app.config import Settings, get_settings
from app.prompts.reporting import build_reporting_messages
from app.schemas.analysis import MarketMetrics
from app.schemas.report import (
    HiringOutlook,
    HiringRecommendations,
    MarketBrief,
    MarketInsight,
    ReportMetadata,
    ReportNarrativeLLMOutput,
    RepresentativeEvidence,
    RunNotes,
    SalaryBandRecommendation,
)
from app.services.confidence import score_outlook_confidence
from app.services.llm_manager import (
    GeminiClientManager,
    accumulate_llm_usage,
    get_llm_manager,
)


def _build_representative_evidence(
    relevant_postings: list[dict[str, Any]],
    limit: int = 10,
) -> list[RepresentativeEvidence]:
    items: list[RepresentativeEvidence] = []
    seen: set[str] = set()
    for p in relevant_postings:
        pid = str(p.get("posting_id") or "").strip()
        if not pid or pid in seen:
            continue
        seen.add(pid)
        items.append(
            RepresentativeEvidence(
                posting_id=pid,
                title=p.get("title"),
                company=p.get("company"),
                location=p.get("location"),
                created_at=p.get("created_at"),
                redirect_url=p.get("redirect_url"),
            )
        )
        if len(items) >= limit:
            break
    return items


def build_run_notes(state: ScoutState, metrics: MarketMetrics) -> RunNotes:
    """Build deterministic audit trail RunNotes from ScoutState and MarketMetrics."""
    retrieval = dict(state.get("retrieval_summary") or {})
    search_history = list(state.get("search_history", []))
    tool_history = list(state.get("tool_call_history", []))
    analysis_summary = dict(state.get("analysis_summary") or {})

    executed_queries = [rec.get("query") for rec in search_history if rec.get("query")]
    api_summary = [
        {
            "stage": rec.get("stage"),
            "keyword": (rec.get("query") or {}).get("keyword"),
            "location": (rec.get("query") or {}).get("location"),
            "country_code": (rec.get("query") or {}).get("country_code"),
            "api_total_count": rec.get("api_total_count"),
            "postings_returned": rec.get("postings_returned"),
            "http_attempts": rec.get("http_attempts"),
            "ok": rec.get("ok"),
            "error": rec.get("error"),
        }
        for rec in search_history
    ]
    compact_tools = [
        {
            "stage": tc.get("stage"),
            "origin": tc.get("origin"),
            "tool_name": tc.get("tool_name"),
            "args": tc.get("args"),
            "status": tc.get("status"),
        }
        for tc in tool_history
    ]

    return RunNotes(
        original_request=state.get("original_request", ""),
        clarification_history=list(state.get("clarification_history", [])),
        validated_requirements=dict(state.get("requirements") or {}),
        search_plan=state.get("search_plan"),
        executed_search_queries=executed_queries,
        broadening_attempts=int(state.get("search_broadening_attempts", 0)),
        retrieved_posting_counts={
            "raw": len(state.get("raw_postings", [])),
            "unique": len(state.get("normalized_postings", [])),
            "relevant": metrics.demand.relevant_posting_count,
            "irrelevant": int(state.get("irrelevant_count", 0)),
            "uncertain": int(state.get("uncertain_relevance_count", 0)),
            "duplicates": int(state.get("duplicate_count", 0)),
            "invalid": int(state.get("invalid_posting_count", 0)),
        },
        relevant_posting_count=metrics.demand.relevant_posting_count,
        analysed_posting_count=metrics.skills.successfully_analysed_postings,
        target_coverage={
            "minimum_postings": metrics.demand.minimum_postings,
            "target_postings": metrics.demand.target_postings,
            "minimum_reached": metrics.demand.minimum_reached,
            "target_reached": metrics.demand.target_reached,
            "http_attempt_count": int(state.get("http_attempt_count", 0)),
            "retrieval_status": retrieval.get("status"),
        },
        salary_coverage={
            "disclosed_salary_count": metrics.compensation.disclosed_salary_count,
            "usable_disclosed_salary_count": metrics.compensation.usable_disclosed_salary_count,
            "predicted_salary_count": metrics.compensation.predicted_salary_count,
            "disclosure_coverage": metrics.compensation.disclosure_coverage,
            "usable_salary_coverage": metrics.compensation.usable_salary_coverage,
        },
        assumptions=list(state.get("assumptions", [])),
        warnings=list(state.get("warnings", [])),
        errors=list(state.get("errors", [])),
        limitations=merge_unique_items(
            metrics.evidence_limitations,
            [
                f"LLM batch calls used: {analysis_summary.get('analysis_call_count', state.get('analysis_call_count', 0))}"
            ]
            if analysis_summary
            else [],
        ),
        tool_call_summary=compact_tools,
        api_execution_summary=api_summary,
    )


def build_deterministic_fallback_narrative(
    state: ScoutState,
    metrics: MarketMetrics,
    settings: Optional[Settings] = None,
) -> ReportNarrativeLLMOutput:
    """Create a strictly evidence-backed deterministic narrative when LLM reporting is unavailable or skipped."""
    req = state.get("requirements") or {}
    role = str(req.get("role") or "Target Role")
    location = str(req.get("location") or "Target Location")
    d = metrics.demand
    c = metrics.compensation
    s = metrics.skills

    if d.relevant_posting_count == 0:
        exec_summary = (
            f"[Deterministic Fallback] No usable relevant job postings were retrieved on Adzuna for "
            f"'{role}' in '{location}' within the {d.actual_search_window_days}-day window. "
            "No compensation or skill distributions could be established from observed postings."
        )
        insights = [
            MarketInsight(
                insight_text="Zero relevant job postings were available for analysis after retrieval and relevance filtering.",
                category="evidence_quality",
                confidence="Low",
                supporting_posting_count=0,
                metric_references=["demand.relevant_posting_count"],
                limitations=d.evidence_limitations,
            )
        ]
        outlook_conf, outlook_reason = score_outlook_confidence(d, c, s, settings=settings)
        return ReportNarrativeLLMOutput(
            executive_summary=exec_summary,
            key_insights=insights,
            hiring_recommendations=HiringRecommendations(
                suggested_job_title=role,
                suggested_title_rationale="Preserves validated user role because no posting evidence was retrieved.",
                salary_band=SalaryBandRecommendation(
                    status="unavailable",
                    currency=c.reporting_currency,
                    period=c.salary_period,
                    rationale="Insufficient disclosed salary evidence: 0 relevant postings retrieved.",
                    evidence_references=["compensation.usable_disclosed_salary_count"],
                ),
                priority_skills=[],
                priority_skills_rationale="Skill extraction skipped because 0 relevant postings were available.",
                evidence_references=["demand.relevant_posting_count"],
            ),
            hiring_outlook=HiringOutlook(
                classification="Competitive",
                is_provisional=True,
                rationale=(
                    "Provisional placeholder only: no job-posting evidence was retrieved, so the actual "
                    "hiring outlook cannot be established. Missing data is not evidence of favourable conditions."
                ),
                confidence=outlook_conf,
                supporting_posting_count=0,
                evidence_references=["demand.relevant_posting_count"],
                limitations=[
                    "Provisional placeholder: insufficient evidence to determine market conditions.",
                    *d.evidence_limitations,
                ],
            ),
        )

    top_emp_text = (
        f" Top hiring employer in the observed sample is {d.top_employers[0].employer} ({d.top_employers[0].posting_count} postings)."
        if d.top_employers
        else ""
    )
    if c.usable_disclosed_salary_count > 0 and c.median is not None:
        comp_sentence = (
            f" Based on {c.usable_disclosed_salary_count} employer-disclosed posting(s), "
            f"observed annual median pay is {c.reporting_currency} {c.median:,.0f} "
            f"(P25 {c.p25:,.0f} to P75 {c.p75:,.0f})."
        )
    else:
        comp_sentence = " Disclosed employer salary evidence was insufficient for a reliable compensation benchmark."

    exec_summary = (
        f"[Deterministic Fallback] Observed {d.relevant_posting_count} unique relevant Adzuna postings "
        f"for '{role}' in '{location}' across {d.distinct_identifiable_employers} identifiable employers "
        f"over {d.actual_search_window_days} days.{top_emp_text}{comp_sentence}"
    )

    insights: list[MarketInsight] = [
        MarketInsight(
            insight_text=(
                f"Observed {d.relevant_posting_count} unique relevant postings across "
                f"{d.distinct_identifiable_employers} identifiable employers (30-day count: {d.recent_30_days_count or 0})."
            ),
            category="demand",
            confidence=d.confidence,
            supporting_posting_count=d.relevant_posting_count,
            metric_references=["demand.relevant_posting_count", "demand.recent_30_days_count"],
            limitations=d.evidence_limitations[:1],
        )
    ]

    if c.usable_disclosed_salary_count > 0 and c.median is not None:
        insights.append(
            MarketInsight(
                insight_text=(
                    f"Employer-disclosed salary median is {c.reporting_currency} {c.median:,.0f} "
                    f"(P25 {c.p25:,.0f}, P75 {c.p75:,.0f}) across {c.usable_disclosed_salary_count} postings "
                    f"({c.usable_salary_coverage:.0%} usable coverage)."
                ),
                category="compensation",
                confidence=c.confidence,
                supporting_posting_count=c.usable_disclosed_salary_count,
                supporting_posting_ids=c.supporting_posting_ids[:10],
                metric_references=["compensation.median", "compensation.p25", "compensation.p75"],
                limitations=c.limitations[:2],
            )
        )
    else:
        insights.append(
            MarketInsight(
                insight_text=(
                    f"No usable employer-disclosed salaries were available among {d.relevant_posting_count} relevant postings "
                    f"({c.predicted_salary_count} predicted, {c.missing_salary_count} missing)."
                ),
                category="compensation",
                confidence="Low",
                supporting_posting_count=0,
                metric_references=["compensation.usable_disclosed_salary_count"],
                limitations=c.limitations[:2],
            )
        )

    if s.ranked_skill_metrics:
        top_skills = s.ranked_skill_metrics[:5]
        skills_summary = ", ".join(
            f"{sk.canonical_skill} ({sk.supporting_posting_count}/{sk.analysed_posting_denominator})"
            for sk in top_skills
        )
        insights.append(
            MarketInsight(
                insight_text=f"Most frequently cited skills across {s.successfully_analysed_postings} analysed postings: {skills_summary}.",
                category="skills",
                confidence=top_skills[0].confidence,
                supporting_posting_count=s.successfully_analysed_postings,
                supporting_posting_ids=top_skills[0].supporting_posting_ids[:10],
                metric_references=["skills.ranked_skill_metrics"],
                limitations=s.limitations[:2],
            )
        )

    if c.usable_disclosed_salary_count >= 5 and c.p25 is not None and c.p75 is not None:
        salary_rec = SalaryBandRecommendation(
            status="supported" if c.confidence != "Low" else "provisional",
            currency=c.reporting_currency,
            period=c.salary_period,
            recommended_min=c.p25,
            recommended_max=c.p75,
            rationale=(
                f"Anchored to observed P25-P75 ({c.reporting_currency} {c.p25:,.0f}-{c.p75:,.0f}) "
                f"from {c.usable_disclosed_salary_count} employer-disclosed posting(s)."
            ),
            evidence_references=["compensation.p25", "compensation.p75"],
        )
    else:
        salary_rec = SalaryBandRecommendation(
            status="unavailable",
            currency=c.reporting_currency,
            period=c.salary_period,
            rationale="Insufficient disclosed salary evidence to recommend a quantitative salary band.",
            evidence_references=["compensation.usable_disclosed_salary_count"],
        )

    priority_skills = [sk.canonical_skill for sk in s.ranked_skill_metrics[:5]]
    outlook_conf, outlook_rationale = score_outlook_confidence(d, c, s, settings=settings)

    if d.relevant_posting_count < d.minimum_postings:
        outlook_label = "Competitive"
        is_provisional = True
        outlook_text = (
            f"Provisional directional outlook only: observed {d.relevant_posting_count} postings is below the "
            f"minimum sample ({d.minimum_postings}), and candidate supply is unmeasured."
        )
    else:
        outlook_label = "Competitive"
        is_provisional = False
        outlook_text = (
            f"Directional signal based on {d.relevant_posting_count} active postings across "
            f"{d.distinct_identifiable_employers} employers; candidate supply and time-to-fill are not observable."
        )

    return ReportNarrativeLLMOutput(
        executive_summary=exec_summary,
        key_insights=insights,
        hiring_recommendations=HiringRecommendations(
            suggested_job_title=role,
            suggested_title_rationale=f"Matches validated target role '{role}' observed in {d.relevant_posting_count} relevant postings.",
            salary_band=salary_rec,
            priority_skills=priority_skills,
            priority_skills_rationale=(
                f"Top recurring skills across {s.successfully_analysed_postings} analysed posting(s)."
                if priority_skills
                else "No LLM-extracted skills available."
            ),
            evidence_references=["demand.relevant_posting_count", "skills.ranked_skill_metrics"],
        ),
        hiring_outlook=HiringOutlook(
            classification=outlook_label,
            is_provisional=is_provisional,
            rationale=f"{outlook_text} ({outlook_rationale})",
            confidence=outlook_conf,
            supporting_posting_count=d.relevant_posting_count,
            evidence_references=["demand.relevant_posting_count"],
            limitations=[
                "Directional assessment only; job advertisements do not measure candidate supply or applicant competition."
            ],
        ),
    )


def assemble_market_brief(
    state: ScoutState,
    metrics: MarketMetrics,
    narrative: ReportNarrativeLLMOutput,
    representative: list[RepresentativeEvidence],
    report_status: str,
    report_id: Optional[str] = None,
) -> MarketBrief:
    """Assemble final MarketBrief in Python, locking all deterministic statistics."""
    meta = ReportMetadata(
        report_id=report_id or f"brief-{uuid.uuid4().hex[:10]}",
        generated_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        original_request=state.get("original_request", ""),
        validated_requirements=dict(state.get("requirements") or {}),
        observation_window_days=metrics.demand.actual_search_window_days,
        report_status=report_status,
    )
    run_notes = build_run_notes(state, metrics)
    return MarketBrief(
        metadata=meta,
        executive_summary=narrative.executive_summary,
        hiring_demand=metrics.demand,
        compensation=metrics.compensation,
        in_demand_skills=metrics.skills,
        key_insights=narrative.key_insights,
        hiring_recommendations=narrative.hiring_recommendations,
        hiring_outlook=narrative.hiring_outlook,
        representative_evidence=representative,
        run_notes=run_notes,
    )


def generate_market_brief(
    state: ScoutState,
    llm: Optional[Any] = None,
    llm_manager: Optional[GeminiClientManager] = None,
    settings: Optional[Settings] = None,
) -> dict[str, Any]:
    """Generate narrative sections via Gemini structured output and assemble MarketBrief."""
    cfg = settings or get_settings()
    existing_warnings = list(state.get("warnings", []))
    raw_metrics = state.get("market_metrics")
    if not raw_metrics:
        return {
            "errors": merge_unique_items(
                list(state.get("errors", [])),
                ["Missing market_metrics in generate_market_brief."],
            ),
            "status": "failed",
        }

    metrics = MarketMetrics.model_validate(raw_metrics)
    relevant_postings = list(state.get("relevant_postings", []))
    representative = _build_representative_evidence(relevant_postings, limit=10)

    manager = (
        llm_manager
        if llm_manager is not None
        else (
            GeminiClientManager(settings=cfg, injected_llm=llm)
            if llm is not None
            else get_llm_manager(cfg)
        )
    )

    narrative: Optional[ReportNarrativeLLMOutput] = None
    new_warnings: list[str] = []
    used_fallback = False
    llm_usage = dict(state.get("llm_usage") or {})
    run_attempts = int(llm_usage.get("provider_attempts", 0))
    avail_status = manager.get_availability_status(run_attempts_used=run_attempts)

    if metrics.demand.relevant_posting_count == 0 or avail_status != "eligible":
        used_fallback = True
        if metrics.demand.relevant_posting_count > 0 and avail_status != "eligible":
            msg = (
                f"LLM run request budget ({cfg.llm_run_max_calls}) exhausted"
                if avail_status == "budget_exhausted"
                else f"Gemini unavailable ({avail_status})"
            )
            new_warnings.append(
                f"{msg}; assembled deterministic fallback MarketBrief from validated metrics."
            )
        narrative = build_deterministic_fallback_narrative(state, metrics, settings=cfg)
    else:
        messages = build_reporting_messages(
            original_request=state.get("original_request", ""),
            requirements=dict(state.get("requirements") or {}),
            metrics=metrics,
            representative_evidence=representative,
            warnings=existing_warnings,
            assumptions=list(state.get("assumptions", [])),
        )
        outcome = manager.invoke_structured(
            messages,
            ReportNarrativeLLMOutput,
            max_schema_retries=1,
            prior_run_attempts=run_attempts,
        )
        llm_usage = accumulate_llm_usage(llm_usage, outcome)
        new_warnings.extend(outcome.warnings)
        if outcome.ok and isinstance(outcome.value, ReportNarrativeLLMOutput):
            narrative = outcome.value
        else:
            used_fallback = True
            new_warnings.append(
                f"LLM report generation failed ({outcome.error or 'unknown error'}); "
                "using deterministic evidence-backed partial report."
            )
            narrative = build_deterministic_fallback_narrative(state, metrics, settings=cfg)

    preliminary_status = (
        "report_ready_with_limitations"
        if (
            used_fallback
            or metrics.failed_batches > 0
            or not metrics.demand.minimum_reached
            or metrics.demand.relevant_posting_count == 0
        )
        else "report_ready"
    )

    brief = assemble_market_brief(
        state=state,
        metrics=metrics,
        narrative=narrative,
        representative=representative,
        report_status=preliminary_status,
    )

    return {
        "market_brief": brief.model_dump(mode="json"),
        "report_status": preliminary_status,
        "report_validation": {"narrative_fallback_used": used_fallback},
        "warnings": merge_unique_items(existing_warnings, new_warnings),
        "llm_usage": llm_usage,
        "status": "generating_report",
    }
