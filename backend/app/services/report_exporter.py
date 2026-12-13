"""Deterministic JSON and Markdown exporters built from a single MarketBrief."""

from typing import Any, Optional

from app.agent.state import ScoutState
from app.config import Settings, get_settings
from app.schemas.report import MarketBrief
from app.services.llm_manager import sanitize_secret_text

ADZUNA_COUNTRY_URLS: dict[str, str] = {
    "in": "https://www.adzuna.in",
    "us": "https://www.adzuna.com",
    "gb": "https://www.adzuna.co.uk",
    "au": "https://www.adzuna.com.au",
    "ca": "https://www.adzuna.ca",
    "de": "https://www.adzuna.de",
    "fr": "https://www.adzuna.fr",
}


def _fmt_money(value: Optional[float], currency: Optional[str]) -> str:
    if value is None:
        return "N/A"
    prefix = f"{currency} " if currency else ""
    return f"{prefix}{value:,.0f}"


def export_market_brief_json(
    brief: MarketBrief,
    settings: Optional[Settings] = None,
) -> str:
    """Serialize MarketBrief to machine-readable JSON without credentials."""
    cfg = settings or get_settings()
    return sanitize_secret_text(brief.model_dump_json(indent=2), cfg)


def render_market_brief_markdown(
    brief: MarketBrief,
    settings: Optional[Settings] = None,
) -> str:
    """Render a consistent Markdown report from a validated MarketBrief."""
    cfg = settings or get_settings()
    meta = brief.metadata
    req = meta.validated_requirements
    d = brief.hiring_demand
    c = brief.compensation
    s = brief.in_demand_skills
    recs = brief.hiring_recommendations
    outlook = brief.hiring_outlook
    notes = brief.run_notes

    country_code = str(req.get("country_code") or "").lower()
    adzuna_home = ADZUNA_COUNTRY_URLS.get(country_code, "https://www.adzuna.com")

    counts = notes.retrieved_posting_counts or {}
    lines: list[str] = [
        "# Talent Market Intelligence Report",
        "",
        f"- **Report ID**: `{meta.report_id}`",
        f"- **Generated At (UTC)**: `{meta.generated_at}`",
        f"- **Schema Version**: `{meta.schema_version}`",
        f"- **Report Status**: `{meta.report_status}`",
        f"- **Data Source**: [Adzuna]({adzuna_home}) ({meta.data_source})",
        f"- **Observation Window**: `{meta.observation_window_days}` days",
        "",
        "## Executive Summary",
        "",
        brief.executive_summary,
        "",
        "## Hiring Requirements",
        "",
        f"- **Original Request**: {meta.original_request}",
        f"- **Role**: {req.get('role') or 'N/A'}",
        f"- **Location**: {req.get('location') or 'N/A'} (`{req.get('country_code') or 'N/A'}`)",
        f"- **Seniority**: {req.get('seniority') or 'Unspecified'}",
        f"- **Work Mode**: {req.get('work_mode') or 'Unspecified'}",
        f"- **Currency**: {req.get('currency') or 'Unspecified'}",
        "",
        "## Hiring Demand (Primary Confirmed Evidence)",
        "",
        f"- **Confirmed Relevant Postings**: {d.relevant_posting_count} (Raw retrieved: {counts.get('raw', d.raw_retrieved_count)} | Invalid: {counts.get('invalid', 0)} | Duplicates removed: {counts.get('duplicates', 0)} | Omitted by cap: {counts.get('omitted_by_cap', 0)} | Unique retained: {counts.get('unique', d.unique_retrieved_count)} | Unverified constraint matches: {counts.get('unverified_constraints', 0)} | Excluded/Irrelevant: {counts.get('irrelevant', 0)})",
        f"- **Recent 7 / 14 / 30 Days**: {d.recent_7_days_count if d.recent_7_days_count is not None else 'N/A'} / "
        f"{d.recent_14_days_count if d.recent_14_days_count is not None else 'N/A'} / "
        f"{d.recent_30_days_count if d.recent_30_days_count is not None else 'N/A'}",
        f"- **Distinct Identifiable Employers**: {d.distinct_identifiable_employers} (Unknown employer postings: {d.unknown_employer_count})",
        f"- **Target Coverage**: Minimum {d.minimum_postings} ({'Reached' if d.minimum_reached else 'Not reached'}) | "
        f"Target {d.target_postings} ({'Reached' if d.target_reached else 'Not reached'})",
        f"- **Demand Sample Confidence**: **{d.confidence}** — {d.confidence_rationale}",
        "",
    ]

    if d.recent_60_days_count is not None:
        lines.append(f"- **Recent 60 Days (Expanded Window)**: {d.recent_60_days_count}")
        lines.append("")

    if d.top_employers:
        lines.extend(
            [
                "| Rank | Employer | Supporting Postings |",
                "| ---: | --- | ---: |",
            ]
        )
        for idx, emp in enumerate(d.top_employers, start=1):
            lines.append(f"| {idx} | {emp.employer} | {emp.posting_count} |")
        lines.append("")
    else:
        lines.extend(["No identifiable hiring employers in the observed sample.", ""])

    lines.extend(
        [
            "## Compensation Analysis",
            "",
            f"- **Compensation Confidence**: **{c.confidence}** — {c.confidence_rationale}",
            f"- **Disclosed vs. Usable Coverage**: {c.disclosed_salary_count}/{c.total_relevant_postings} disclosed ({c.disclosure_coverage:.1%}), "
            f"{c.usable_disclosed_salary_count}/{c.total_relevant_postings} usable ({c.usable_salary_coverage:.1%})",
            f"- **Excluded Postings**: {c.predicted_salary_count} predicted, {c.unknown_prediction_flag_count} unknown prediction flag, "
            f"{c.missing_salary_count} missing, {c.invalid_or_incompatible_salary_count} invalid/incompatible",
            "",
        ]
    )

    if c.usable_disclosed_salary_count > 0 and c.median is not None:
        lines.extend(
            [
                "| Metric | Value |",
                "| --- | ---: |",
                f"| Reporting Currency / Period | {c.reporting_currency or 'N/A'} / {c.salary_period or 'N/A'} |",
                f"| Minimum Observation | {_fmt_money(c.minimum_observation, c.reporting_currency)} |",
                f"| 25th Percentile (P25) | {_fmt_money(c.p25, c.reporting_currency)} |",
                f"| Median (P50) | {_fmt_money(c.median, c.reporting_currency)} |",
                f"| 75th Percentile (P75) | {_fmt_money(c.p75, c.reporting_currency)} |",
                f"| Maximum Observation | {_fmt_money(c.maximum_observation, c.reporting_currency)} |",
                "",
            ]
        )
    else:
        lines.extend(["Insufficient disclosed salary evidence.", ""])

    lines.extend(
        [
            "## In-Demand Skills",
            "",
            f"- **Extraction Method**: `{s.extraction_method}`",
            f"- **Analysis Coverage**: {s.successfully_analysed_postings}/{s.total_relevant_postings} relevant postings "
            f"({s.analysis_coverage:.1%}); eligible descriptions: {s.eligible_descriptions}",
            "",
        ]
    )

    if s.ranked_skill_metrics:
        lines.extend(
            [
                "| Rank | Skill | Supporting Postings | Frequency (Analysed) | Confidence |",
                "| ---: | --- | ---: | ---: | --- |",
            ]
        )
        for idx, sk in enumerate(s.ranked_skill_metrics[:15], start=1):
            lines.append(
                f"| {idx} | {sk.canonical_skill} | {sk.supporting_posting_count}/{sk.analysed_posting_denominator} "
                f"| {sk.frequency:.1%} | {sk.confidence} |"
            )
        lines.append("")
    else:
        lines.extend(["Skill extraction unavailable for this run.", ""])

    if brief.broader_market_context is not None:
        bmc = brief.broader_market_context
        lines.extend(
            [
                "## Broader Market Context (Unverified Constraints — Separate Population)",
                "",
                bmc.note,
                "",
                f"- **Unverified Constraint Matches**: {bmc.unverified_match_count} (excluded from primary confirmed metrics)",
                f"- **Explicit Constraint Conflicts Excluded**: {bmc.explicit_conflict_count}",
                f"- **Distinct Identifiable Employers (Broader Sample)**: {bmc.distinct_employers}",
                f"- **Disclosed / Usable Salaries (Broader Sample)**: {bmc.disclosed_salary_count} / {bmc.usable_salary_count}"
                + (
                    f" (Median: {_fmt_money(bmc.median_salary, bmc.reporting_currency)} / {bmc.salary_period or 'annual'})"
                    if bmc.median_salary is not None
                    else ""
                ),
                "",
            ]
        )

    lines.extend(["## Key Market Insights", ""])
    if brief.key_insights:
        for insight in brief.key_insights:
            lines.append(
                f"- **[{insight.category.upper()} | Confidence: {insight.confidence} | Support: {insight.supporting_posting_count} postings]** "
                f"{insight.insight_text}"
            )
    else:
        lines.append("- No validated market insights available.")
    lines.append("")

    sb = recs.salary_band
    if sb.recommended_min is not None and sb.recommended_max is not None:
        band_text = (
            f"{_fmt_money(sb.recommended_min, sb.currency)} – {_fmt_money(sb.recommended_max, sb.currency)} "
            f"({sb.period or 'annual'}, status: `{sb.status}`)"
        )
    else:
        band_text = f"Unavailable (`{sb.status}`)"

    lines.extend(
        [
            "## Hiring Recommendations",
            "",
            f"- **Suggested Job Title**: {recs.suggested_job_title} — {recs.suggested_title_rationale}",
            f"- **Salary Band**: {band_text} — {sb.rationale}",
            f"- **Priority Skills**: {', '.join(recs.priority_skills) if recs.priority_skills else 'Unavailable'} — {recs.priority_skills_rationale}",
            "",
            "## Hiring Outlook",
            "",
            f"- **Classification**: **{outlook.classification}** ({'Provisional' if outlook.is_provisional else 'Directional'})",
            f"- **Confidence**: **{outlook.confidence}** (Support: {outlook.supporting_posting_count} postings)",
            f"- **Rationale**: {outlook.rationale}",
            "",
            "## Evidence and Methodology",
            "",
            f"- Market statistics are calculated deterministically in Python over unique relevant [Adzuna]({adzuna_home}) postings.",
            "- Predicted salaries (`salary_is_predicted=True`) and unknown prediction flags are excluded from compensation percentiles.",
            "- Confidence tags reflect sample size, coverage, and data quality rather than calibrated statistical probabilities.",
            "",
        ]
    )

    if brief.representative_evidence:
        lines.append("### Representative Posting Evidence")
        lines.append("")
        for ev in brief.representative_evidence[:5]:
            link_part = f" ([View on Adzuna]({ev.redirect_url}))" if ev.redirect_url else ""
            lines.append(
                f"- `{ev.posting_id}`: {ev.title or 'Untitled'} — {ev.company or 'Unknown Employer'} "
                f"({ev.location or 'Unknown Location'}, {ev.created_at or 'Unknown Date'}){link_part}"
            )
        lines.append("")

    lines.extend(
        [
            "## Run Notes and Limitations",
            "",
            f"- **Clarification Rounds**: {len(notes.clarification_history)}",
            f"- **Broadening Attempts**: {notes.broadening_attempts}",
            f"- **HTTP Attempts**: {notes.target_coverage.get('http_attempt_count', 0)}",
            "",
        ]
    )

    if notes.llm_usage:
        lu = notes.llm_usage
        lines.extend(
            [
                "### Gemini Usage and Budget Summary",
                "",
                f"- **Logical LLM Operations**: {lu.get('logical_operations', 0)}",
                f"- **Actual Provider Inference Attempts**: {lu.get('provider_attempts', 0)} "
                f"(Succeeded: {lu.get('successful_attempts', 0)}, Failed: {lu.get('failed_attempts', 0)}, Retries: {lu.get('retry_attempts', 0)})",
                f"- **Failovers & Fallbacks**: Credential failovers={lu.get('credential_failovers', 0)}, Model fallbacks={lu.get('model_fallbacks', 0)}",
                f"- **Skipped (Budget Exhausted)**: {lu.get('skipped_budget_exhausted', 0)} | **Model Discovery Requests**: {lu.get('model_discovery_requests', 0)}",
                "",
            ]
        )

    if notes.clarification_history:
        lines.append("### Clarification History")
        lines.append("")
        for rec in notes.clarification_history:
            lines.append(
                f"- Round {rec.get('round_number')}: Questions={rec.get('questions')} | Answers={rec.get('answers')}"
            )
        lines.append("")

    if notes.assumptions:
        lines.append("### Assumptions")
        lines.append("")
        for item in notes.assumptions:
            lines.append(f"- {item}")
        lines.append("")

    if notes.warnings:
        lines.append("### Warnings")
        lines.append("")
        for item in notes.warnings:
            lines.append(f"- {item}")
        lines.append("")

    if notes.limitations:
        lines.append("### Limitations")
        lines.append("")
        for item in notes.limitations:
            lines.append(f"- {item}")
        lines.append("")

    if notes.errors:
        lines.append("### Errors")
        lines.append("")
        for item in notes.errors:
            lines.append(f"- {item}")
        lines.append("")

    return sanitize_secret_text("\n".join(lines).strip() + "\n", cfg)


def export_report(
    state: ScoutState,
    settings: Optional[Settings] = None,
) -> dict[str, Any]:
    """Export validated MarketBrief to Markdown and finalize Phase 4 status."""
    cfg = settings or get_settings()
    raw_brief = state.get("market_brief")
    if not raw_brief:
        return {
            "errors": [*list(state.get("errors", [])), "Missing market_brief in export_report."],
            "report_status": "failed",
            "status": "failed",
        }

    brief = MarketBrief.model_validate(raw_brief)
    markdown = render_market_brief_markdown(brief, settings=cfg)
    final_status = brief.metadata.report_status
    if final_status not in ("report_ready", "report_ready_with_limitations", "failed"):
        final_status = "report_ready_with_limitations"

    return {
        "market_brief": brief.model_dump(mode="json"),
        "markdown_report": markdown,
        "report_status": final_status,
        "status": final_status,
    }
