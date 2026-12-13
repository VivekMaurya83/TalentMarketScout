"""Prompt builder for evidence-backed MarketBrief narrative generation."""

import json
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from app.schemas.analysis import MarketMetrics
from app.schemas.report import RepresentativeEvidence

REPORTING_SYSTEM_PROMPT = """You are generating the narrative sections of a Talent Market Intelligence Report.
Return ONLY the structured ReportNarrativeLLMOutput schema.

STRICT EVIDENCE RULES:
1. Base every claim strictly on the validated MarketMetrics and RepresentativeEvidence provided below.
2. NEVER invent employers, skills, salaries, posting counts, or posting IDs.
3. Every `supporting_posting_ids` entry must be copied verbatim from `representative_evidence` or `top_employers` / `ranked_skill_metrics` supporting IDs, or left empty when referencing an aggregate metric in `metric_references`.
4. Ensure `supporting_posting_count` matches the actual supporting count from the cited IDs or validated metric (never exceeding `relevant_posting_count`).
5. Distinguish observed hiring demand (advertised postings) from candidate supply (which is NOT measured by job boards).
6. If `usable_disclosed_salary_count == 0`, set `salary_band.status = "unavailable"` (with `recommended_min=null`, `recommended_max=null`) and explain why. Do NOT invent salary numbers.
7. Set `hiring_outlook.classification` to one of: "Favourable", "Competitive", or "Hard to fill".
   - Always treat it as directional (never a calibrated recruitment guarantee) and cap `hiring_outlook.confidence` at "Medium" or "Low".
   - Do NOT interpret missing data as favourable conditions.
8. Preserve the exact geographical scope and user constraints; disclose low sample sizes, partial skill coverage, and salary limitations.
"""


def build_reporting_messages(
    original_request: str,
    requirements: dict[str, Any],
    metrics: MarketMetrics,
    representative_evidence: list[RepresentativeEvidence],
    warnings: list[str],
    assumptions: list[str],
) -> list[BaseMessage]:
    """Construct SystemMessage and HumanMessage from validated aggregate metrics."""
    payload = {
        "original_request": original_request,
        "validated_requirements": requirements,
        "market_metrics": metrics.model_dump(mode="json"),
        "representative_evidence": [ev.model_dump(mode="json") for ev in representative_evidence],
        "warnings": warnings,
        "assumptions": assumptions,
    }
    human_text = (
        "Generate an evidence-backed executive summary (2-3 sentences), 3 to 5 key insights, "
        "hiring recommendations, and a directional hiring outlook from these validated metrics:\n\n"
        f"{json.dumps(payload, indent=2, ensure_ascii=True)}"
    )
    return [
        SystemMessage(content=REPORTING_SYSTEM_PROMPT),
        HumanMessage(content=human_text),
    ]
