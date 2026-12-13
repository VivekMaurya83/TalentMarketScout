"""Focused prompt builder for role-oriented search planning."""

import json

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from app.schemas.hiring import HiringRequirements

SEARCH_PLAN_SYSTEM_PROMPT = """You are the search planning module for a Talent Market Scout assistant.
Your ONLY job is to suggest closely aligned job-title variants and focused keywords for job-board retrieval.

RULES:
1. Keep `canonical_role` faithful to the validated hiring role.
2. Include up to the requested maximum number of closely related `alternative_titles` within the SAME occupation.
   - Example: "Data Analyst" -> ["Data Analytics Analyst", "Business Intelligence Analyst", "Reporting Analyst"].
   - NEVER include unrelated or lower-skill roles solely to increase count (e.g., do NOT suggest "Data Entry Operator" for "Data Analyst", or "Helpdesk" for "Software Engineer").
3. Provide focused `search_keywords` (3 to 6 domain terms) to help filter relevant postings.
4. Keep `planning_rationale` concise (1-2 sentences).
5. Do NOT change the location, country, seniority, or work mode.
6. Do NOT fabricate job postings, counts, or salary statistics.
"""


def build_search_planning_messages(
    requirements: HiringRequirements,
    max_title_variants: int,
    original_request: str = "",
) -> list[BaseMessage]:
    """Build SystemMessage and HumanMessage for structured SearchPlanLLMOutput generation."""
    req_json = json.dumps(requirements.model_dump(mode="json"), indent=2, ensure_ascii=True)
    max_alts = max(0, max_title_variants - 1)

    human_prompt = f"""Generate a focused search title strategy for these validated hiring requirements.
Provide at most {max_alts} alternative_titles (the exact requested role will always be included automatically).

<original_request>
{original_request}
</original_request>

<validated_requirements>
{req_json}
</validated_requirements>"""

    return [
        SystemMessage(content=SEARCH_PLAN_SYSTEM_PROMPT),
        HumanMessage(content=human_prompt),
    ]
