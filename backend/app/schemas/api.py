"""Pydantic request and response schemas for the FastAPI layer."""

from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator

AppRunStatus = Literal[
    "queued",
    "running",
    "awaiting_clarification",
    "completed",
    "completed_with_limitations",
    "needs_input",
    "failed",
]

WorkflowEventStatus = Literal[
    "pending",
    "running",
    "completed",
    "paused",
    "skipped",
    "failed",
]


class HealthResponse(BaseModel):
    """Service health response (never exposes secrets or sensitive config)."""

    status: Literal["ok"] = "ok"
    service: str
    version: str
    environment: str


class WorkflowEvent(BaseModel):
    """Timestamped execution event emitted from real LangGraph node transitions."""

    timestamp: str
    node: str
    stage: str
    status: WorkflowEventStatus
    message: str
    counts: dict[str, Any] = Field(default_factory=dict)


class ClarificationPayload(BaseModel):
    """Human-in-the-loop clarification payload surfaced from LangGraph interrupt()."""

    type: str = "clarification"
    questions: list[str] = Field(default_factory=list)
    clarification_round: int = Field(default=1, ge=1)
    maximum_clarification_rounds: int = Field(default=2, ge=1)


class StartRunRequest(BaseModel):
    """Request body for starting a new Talent Market Scout analysis."""

    request: str = Field(
        ...,
        description="Natural-language hiring request (e.g., 'Data Analyst, Bangalore').",
    )

    @field_validator("request", mode="before")
    @classmethod
    def _clean_request(cls, value: Any) -> str:
        cleaned = value.strip() if isinstance(value, str) else ""
        if not cleaned:
            raise ValueError("Hiring request cannot be empty.")
        return cleaned


class StartRunResponse(BaseModel):
    """Immediate HTTP 202 acknowledgement containing the unique thread_id."""

    thread_id: str
    status: AppRunStatus
    current_stage: str
    created_at: str


class ResumeRunRequest(BaseModel):
    """Request body for resuming a paused clarification thread."""

    answers: Union[str, list[str], dict[str, str]]

    @field_validator("answers", mode="before")
    @classmethod
    def _validate_non_empty_answers(cls, value: Any) -> Any:
        if isinstance(value, str):
            cleaned = value.strip()
            if not cleaned:
                raise ValueError("Clarification answer cannot be empty.")
            return cleaned
        if isinstance(value, list):
            cleaned_list = [str(item).strip() for item in value if str(item).strip()]
            if not cleaned_list:
                raise ValueError("Clarification answer list cannot be empty.")
            return cleaned_list
        if isinstance(value, dict):
            cleaned_dict = {
                str(k).strip(): str(v).strip()
                for k, v in value.items()
                if str(k).strip() and str(v).strip()
            }
            if not cleaned_dict:
                raise ValueError("Clarification answer mapping cannot be empty.")
            return cleaned_dict
        raise ValueError("Answers must be a non-empty string, list of strings, or mapping.")


class RunStatusResponse(BaseModel):
    """Safe polling payload for run status, stage progress, clarification, and summaries."""

    thread_id: str
    original_request: str
    status: AppRunStatus
    current_stage: str
    created_at: str
    updated_at: str
    clarification: Optional[ClarificationPayload] = None
    clarification_round: int = 0
    clarification_history: list[dict[str, Any]] = Field(default_factory=list)
    events: list[WorkflowEvent] = Field(default_factory=list)
    progress_counts: dict[str, Any] = Field(default_factory=dict)
    retrieval_summary: Optional[dict[str, Any]] = None
    analysis_summary: Optional[dict[str, Any]] = None
    llm_usage: dict[str, int] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    report_available: bool = False


class SampleSummary(BaseModel):
    """Metadata for a previously generated, validated sample report."""

    sample_id: str
    title: str
    original_request: str
    report_status: str
    relevant_posting_count: int
    analysed_posting_count: int
    generated_at: str


class APIErrorResponse(BaseModel):
    """Sanitized API error structure."""

    detail: str
    error_code: str
