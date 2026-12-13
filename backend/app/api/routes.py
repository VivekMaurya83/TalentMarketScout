"""Modular FastAPI routes for runs, HITL clarification, reports, exports, and saved samples."""

import json
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request, Response

from app.config import BACKEND_DIR
from app.schemas.api import (
    HealthResponse,
    ResumeRunRequest,
    RunStatusResponse,
    SampleSummary,
    StartRunRequest,
    StartRunResponse,
)
from app.schemas.report import MarketBrief
from app.services.run_manager import (
    CapacityExceededError,
    RunConflictError,
    RunManager,
    RunNotFoundError,
    ValidationInputError,
)

router = APIRouter(prefix="/api", tags=["Talent Market Scout"])

SAMPLES_DIR = BACKEND_DIR.parent / "samples"
SAMPLE_LABELS: dict[str, str] = {
    "data_analyst_bangalore": "Data Analyst — Bangalore (Saved Live Sample)",
    "data_analyst_bangalore_partial": "Data Analyst — Bangalore (Saved Quota-Limited Partial Sample)",
    "engineer_texas": "Engineer, Texas -> Software Engineer, Austin (Saved Clarified Live Sample)",
}


def _get_manager(request: Request) -> RunManager:
    manager = getattr(request.app.state, "run_manager", None)
    if manager is None:
        raise HTTPException(status_code=503, detail="Run manager is not initialized.")
    return manager


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    settings = request.app.state.settings
    return HealthResponse(
        status="ok",
        service="Talent Market Scout API",
        version=settings.app_version,
        environment=settings.app_env,
    )


@router.post("/runs", response_model=StartRunResponse, status_code=202)
def start_run(payload: StartRunRequest, request: Request) -> StartRunResponse:
    manager = _get_manager(request)
    try:
        return manager.start_run(payload.request)
    except ValidationInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except CapacityExceededError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from None
    except RunConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None


@router.get("/runs/{thread_id}", response_model=RunStatusResponse)
def get_run_status(thread_id: str, request: Request) -> RunStatusResponse:
    manager = _get_manager(request)
    try:
        return manager.get_status(thread_id)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None


@router.post("/runs/{thread_id}/resume", response_model=StartRunResponse, status_code=202)
def resume_run(
    thread_id: str,
    payload: ResumeRunRequest,
    request: Request,
) -> StartRunResponse:
    manager = _get_manager(request)
    try:
        return manager.resume_run(thread_id, payload.answers)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    except ValidationInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except CapacityExceededError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from None
    except RunConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None


@router.get("/runs/{thread_id}/report", response_model=MarketBrief)
def get_run_report(thread_id: str, request: Request) -> MarketBrief:
    manager = _get_manager(request)
    try:
        return manager.get_report(thread_id)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    except RunConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None


@router.get("/runs/{thread_id}/export")
def export_run_report(
    thread_id: str,
    request: Request,
    format: Literal["json", "markdown"] = Query(default="json"),
) -> Response:
    manager = _get_manager(request)
    try:
        content, media_type, filename = manager.export_report_data(thread_id, format)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    except RunConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    except ValidationInputError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None

    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/samples", response_model=list[SampleSummary])
def list_sample_reports() -> list[SampleSummary]:
    """List genuine saved sample reports for offline inspection (no API calls)."""
    if not SAMPLES_DIR.exists():
        return []

    summaries: list[SampleSummary] = []
    for folder in sorted(SAMPLES_DIR.iterdir()):
        report_file = folder / "report.json"
        if not folder.is_dir() or not report_file.exists():
            continue
        try:
            data = json.loads(report_file.read_text(encoding="utf-8"))
            brief = MarketBrief.model_validate(data)
            summaries.append(
                SampleSummary(
                    sample_id=folder.name,
                    title=SAMPLE_LABELS.get(folder.name, folder.name),
                    original_request=brief.metadata.original_request,
                    report_status=brief.metadata.report_status,
                    relevant_posting_count=brief.hiring_demand.relevant_posting_count,
                    analysed_posting_count=brief.in_demand_skills.successfully_analysed_postings,
                    generated_at=brief.metadata.generated_at,
                )
            )
        except Exception:
            continue
    return summaries


@router.get("/samples/{sample_id}", response_model=MarketBrief)
def get_sample_report(sample_id: str) -> MarketBrief:
    """Return a validated saved sample MarketBrief without invoking any external APIs."""
    if "/" in sample_id or "\\" in sample_id or ".." in sample_id:
        raise HTTPException(status_code=400, detail="Invalid sample_id.")

    report_file = SAMPLES_DIR / sample_id / "report.json"
    if not report_file.exists():
        raise HTTPException(status_code=404, detail=f"Sample report '{sample_id}' not found.")

    try:
        data = json.loads(report_file.read_text(encoding="utf-8"))
        return MarketBrief.model_validate(data)
    except Exception:
        raise HTTPException(status_code=500, detail="Failed to load sample report.") from None
