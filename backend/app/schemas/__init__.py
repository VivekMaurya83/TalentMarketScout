"""Pydantic schemas for Talent Market Scout."""

from app.schemas.hiring import (
    ClarificationRecord,
    HiringRequirements,
    IntakeResult,
    WorkMode,
)
from app.schemas.posting import NormalizedJobPosting, RelevanceClassification
from app.schemas.search import (
    ADZUNA_SUPPORTED_COUNTRIES,
    SearchExecutionRecord,
    SearchPlan,
    SearchPlanLLMOutput,
    SearchQuery,
    is_supported_adzuna_country,
)

__all__ = [
    "ADZUNA_SUPPORTED_COUNTRIES",
    "ClarificationRecord",
    "HiringRequirements",
    "IntakeResult",
    "NormalizedJobPosting",
    "RelevanceClassification",
    "SearchExecutionRecord",
    "SearchPlan",
    "SearchPlanLLMOutput",
    "SearchQuery",
    "WorkMode",
    "is_supported_adzuna_country",
]
