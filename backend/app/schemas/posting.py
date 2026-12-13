"""Normalized job posting schema preserving real provider evidence."""

from typing import Literal, Optional

from pydantic import BaseModel, Field

RelevanceClassification = Literal["relevant", "uncertain", "irrelevant"]


class NormalizedJobPosting(BaseModel):
    """Normalized representation of a real job posting without fabricated fields."""

    posting_id: Optional[str] = None
    source: str = "adzuna"
    title: Optional[str] = None
    company: Optional[str] = None
    location: Optional[str] = None
    country_code: Optional[str] = None
    description: Optional[str] = None
    created_at: Optional[str] = None
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    salary_is_predicted: Optional[bool] = None
    currency: Optional[str] = None
    currency_source: Optional[str] = None
    salary_period: Optional[str] = None
    salary_period_source: Optional[str] = None
    contract_type: Optional[str] = None
    contract_time: Optional[str] = None
    category: Optional[str] = None
    redirect_url: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    source_query: Optional[str] = None
    source_queries: list[str] = Field(default_factory=list)
    relevance: RelevanceClassification = "uncertain"
    relevance_reason: Optional[str] = None
