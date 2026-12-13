"""Pydantic schemas for batch LLM posting analysis and deterministic market metrics."""

from typing import Literal, Optional

from pydantic import BaseModel, Field

ConfidenceLevel = Literal["High", "Medium", "Low"]


class PostingAnalysis(BaseModel):
    """Structured extraction result for a single job posting."""

    posting_id: str
    extracted_skills: list[str] = Field(default_factory=list)
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    qualifications: list[str] = Field(default_factory=list)
    experience_requirements: Optional[str] = None
    evidence_snippets: list[str] = Field(default_factory=list)
    analysis_limitations: list[str] = Field(default_factory=list)


class BatchAnalysisLLMOutput(BaseModel):
    """Structured output returned by Gemini for one batch of job descriptions."""

    posting_analyses: list[PostingAnalysis] = Field(default_factory=list)
    batch_observations: list[str] = Field(default_factory=list)


class BatchAnalysisResult(BaseModel):
    """Validated result of one batch analysis step with exact submitted/analysed tracking."""

    batch_id: str
    submitted_posting_ids: list[str]
    successfully_analysed_posting_ids: list[str] = Field(default_factory=list)
    per_posting_results: list[PostingAnalysis] = Field(default_factory=list)
    failed_or_missing_posting_ids: list[str] = Field(default_factory=list)
    batch_observations: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class EmployerMetric(BaseModel):
    """Employer posting count backed by supporting posting IDs."""

    employer: str
    posting_count: int = Field(ge=1)
    supporting_posting_ids: list[str] = Field(default_factory=list)


class DemandMetrics(BaseModel):
    """Deterministic hiring demand metrics computed from unique relevant postings."""

    relevant_posting_count: int = Field(ge=0)
    raw_retrieved_count: int = Field(ge=0)
    unique_retrieved_count: int = Field(ge=0)
    recent_7_days_count: Optional[int] = None
    recent_14_days_count: Optional[int] = None
    recent_30_days_count: Optional[int] = None
    recent_60_days_count: Optional[int] = None
    missing_or_invalid_date_count: int = Field(default=0, ge=0)
    future_date_excluded_count: int = Field(default=0, ge=0)
    distinct_identifiable_employers: int = Field(ge=0)
    unknown_employer_count: int = Field(ge=0)
    top_employers: list[EmployerMetric] = Field(default_factory=list)
    actual_search_window_days: int = Field(ge=1)
    observation_timestamp: str
    target_postings: int = Field(ge=1)
    minimum_postings: int = Field(ge=1)
    target_reached: bool
    minimum_reached: bool
    confidence: ConfidenceLevel
    confidence_rationale: str
    evidence_limitations: list[str] = Field(default_factory=list)


class CompensationMetrics(BaseModel):
    """Deterministic compensation statistics computed strictly over valid disclosed salaries."""

    reporting_currency: Optional[str] = None
    salary_period: Optional[str] = None
    total_relevant_postings: int = Field(ge=0)
    disclosed_salary_count: int = Field(ge=0)
    usable_disclosed_salary_count: int = Field(ge=0)
    one_sided_bound_count: int = Field(default=0, ge=0)
    predicted_salary_count: int = Field(ge=0)
    unknown_prediction_flag_count: int = Field(ge=0)
    missing_salary_count: int = Field(ge=0)
    invalid_or_incompatible_salary_count: int = Field(ge=0)
    disclosure_coverage: float = Field(ge=0.0, le=1.0)
    usable_salary_coverage: float = Field(ge=0.0, le=1.0)
    median: Optional[float] = None
    p25: Optional[float] = None
    p75: Optional[float] = None
    minimum_observation: Optional[float] = None
    maximum_observation: Optional[float] = None
    confidence: ConfidenceLevel
    confidence_rationale: str
    normalization_assumptions: list[str] = Field(default_factory=list)
    supporting_posting_ids: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class SkillMetric(BaseModel):
    """Aggregated frequency and confidence for one normalized canonical skill."""

    canonical_skill: str
    supporting_posting_count: int = Field(ge=1)
    frequency: float = Field(ge=0.0, le=1.0)
    analysed_posting_denominator: int = Field(ge=1)
    supporting_posting_ids: list[str] = Field(default_factory=list)
    confidence: ConfidenceLevel
    confidence_rationale: str


class SkillMetrics(BaseModel):
    """Aggregated skill extraction metrics across completed analysis batches."""

    total_relevant_postings: int = Field(ge=0)
    eligible_descriptions: int = Field(ge=0)
    successfully_analysed_postings: int = Field(ge=0)
    analysis_coverage: float = Field(ge=0.0, le=1.0)
    failed_or_unanalysed_posting_count: int = Field(ge=0)
    ranked_skill_metrics: list[SkillMetric] = Field(default_factory=list)
    extraction_method: Literal["llm_batch", "unavailable"] = "llm_batch"
    limitations: list[str] = Field(default_factory=list)


class MarketMetrics(BaseModel):
    """Combined deterministic market analytics and batch coverage summary."""

    demand: DemandMetrics
    compensation: CompensationMetrics
    skills: SkillMetrics
    observation_timestamp: str
    batch_count: int = Field(ge=0)
    successful_batches: int = Field(ge=0)
    failed_batches: int = Field(ge=0)
    evidence_limitations: list[str] = Field(default_factory=list)
