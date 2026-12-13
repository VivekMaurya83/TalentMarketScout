"""Validated LangChain @tool wrapper around the Adzuna job search client."""

import json
import math
from typing import Any, Callable, Literal, Optional

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field, field_validator

from app.config import Settings
from app.schemas.search import SearchExecutionRecord, SearchPlan, SearchQuery
from app.services.adzuna import AdzunaPaginatedResponse, search_jobs_paginated


class JobSearchToolArgs(BaseModel):
    """Arguments exposed to the LLM when calling search_job_postings."""

    title_query: str = Field(
        min_length=1,
        description="Job title or role keyword to search on Adzuna (e.g., 'Data Analyst').",
    )
    max_days_old: Optional[int] = Field(
        default=None,
        ge=1,
        le=365,
        description="Maximum posting age in days; capped by the approved search window.",
    )
    sort_by: Optional[Literal["relevance", "date", "salary"]] = Field(
        default="relevance",
        description="Adzuna sort order ('relevance', 'date', or 'salary'). Defaults to 'relevance' for higher title match quality.",
    )

    @field_validator("title_query", mode="before")
    @classmethod
    def _clean_title(cls, value: Any) -> str:
        cleaned = " ".join(str(value).strip().split()) if value is not None else ""
        if not cleaned:
            raise ValueError("title_query cannot be empty.")
        return cleaned


def build_search_job_postings_tool(
    plan: SearchPlan,
    runtime: dict[str, Any],
    settings: Settings,
    stage: str = "initial",
    adzuna_paginated_fn: Callable[..., AdzunaPaginatedResponse] = search_jobs_paginated,
) -> BaseTool:
    """Create a search_job_postings LangChain tool bound to Python-enforced constraints.

    The tool closes over the validated SearchPlan, Settings, and a mutable per-node
    runtime buffer so the LLM never sees credentials and cannot override country,
    location, results-per-page, or HTTP budget limits.
    """

    @tool("search_job_postings", args_schema=JobSearchToolArgs)
    def search_job_postings(
        title_query: str,
        max_days_old: Optional[int] = None,
        sort_by: Optional[Literal["relevance", "date", "salary"]] = "relevance",
    ) -> str:
        """Search real job postings on Adzuna for the approved target market.

        Purpose:
            Retrieve real, current job postings for one approved job-title query.
        Expected arguments:
            - title_query: Role title or keyword from the approved SearchPlan.
            - max_days_old: Optional maximum posting age in days (clamped to plan limit).
            - sort_by: Optional sort order ('relevance', 'date', or 'salary').
        Geographical scope & constraints:
            Location and country_code are locked to the validated user requirements.
            Results per page (<= 50), pagination, and HTTP attempt budgets are
            enforced automatically in Python.
        Returns:
            Compact JSON summary with query executed, API-reported total, pages
            fetched, postings returned, status, and remaining HTTP budget.
        """
        budget_left = int(runtime.get("http_budget_remaining", 0))
        if budget_left <= 0:
            summary = {
                "ok": False,
                "query_executed": {
                    "keyword": title_query,
                    "location": plan.location,
                    "country_code": plan.country_code,
                    "max_days_old": plan.search_window_days,
                    "sort_by": sort_by,
                },
                "api_total_count": None,
                "pages_fetched": 0,
                "postings_returned": 0,
                "partial": False,
                "remaining_http_budget": 0,
                "error": "HTTP attempt budget exhausted.",
            }
            return json.dumps(summary, ensure_ascii=True)

        effective_days = (
            min(max_days_old, plan.search_window_days)
            if max_days_old is not None
            else plan.search_window_days
        )
        results_per_page = min(50, settings.search_results_per_page)
        desired_pages = max(1, math.ceil(plan.target_postings / results_per_page))
        # Leave headroom for retries/variants while capping per-query page count cleanly.
        max_pages = min(desired_pages, 5, budget_left)

        effective_sort = sort_by or "relevance"
        validated_query = SearchQuery(
            keyword=title_query,
            title_only=True,
            location=plan.location,
            country_code=plan.country_code,
            max_days_old=effective_days,
            page=1,
            results_per_page=results_per_page,
            sort_by=effective_sort,
        )

        # AdzunaPaginatedResponse comes from real HTTPX client (or test double).
        res = adzuna_paginated_fn(
            country=validated_query.country_code,
            job_title=validated_query.keyword,
            title_only=validated_query.keyword,
            location=validated_query.location,
            max_pages=max_pages,
            results_per_page=validated_query.results_per_page,
            max_days_old=validated_query.max_days_old,
            sort_by=validated_query.sort_by,
            settings=settings,
            remaining_http_budget=budget_left,
            max_total_results=plan.max_unique_postings,
        )

        runtime["http_budget_remaining"] = max(0, budget_left - res.http_attempts)
        runtime["http_attempts_used"] = int(runtime.get("http_attempts_used", 0)) + res.http_attempts

        query_label = (
            f"{validated_query.keyword} | {validated_query.location} "
            f"({validated_query.country_code}, <= {validated_query.max_days_old}d)"
        )
        for item in res.results:
            if isinstance(item, dict):
                tagged = dict(item)
                tagged["_source_query"] = query_label
                runtime["raw_postings"].append(tagged)

        query_snapshot = validated_query.model_dump(mode="json")
        exec_record = SearchExecutionRecord(
            query=query_snapshot,
            stage=stage,
            api_total_count=res.api_total_count,
            pages_requested=res.pages_requested,
            http_attempts=res.http_attempts,
            postings_returned=len(res.results),
            ok=res.ok,
            error=res.error,
        )
        runtime["search_history"].append(exec_record.model_dump(mode="json"))

        compact_summary = {
            "ok": res.ok,
            "query_executed": {
                "keyword": validated_query.keyword,
                "location": validated_query.location,
                "country_code": validated_query.country_code,
                "max_days_old": validated_query.max_days_old,
                "sort_by": validated_query.sort_by,
            },
            "api_total_count": res.api_total_count,
            "pages_fetched": res.pages_requested,
            "http_attempts_used": res.http_attempts,
            "postings_returned": len(res.results),
            "partial": res.partial,
            "remaining_http_budget": runtime["http_budget_remaining"],
            "error": res.error,
        }
        return json.dumps(compact_summary, ensure_ascii=True)

    return search_job_postings
