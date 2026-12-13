"""In-memory run registry and threaded LangGraph execution manager."""

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from langgraph.types import Command

from app.agent.graph import get_interrupt_payload, make_thread_config, new_thread_id
from app.agent.state import create_initial_state
from app.config import Settings, get_settings
from app.schemas.api import (
    AppRunStatus,
    ClarificationPayload,
    RunStatusResponse,
    StartRunResponse,
    WorkflowEvent,
)
from app.schemas.report import MarketBrief
from app.services.llm_manager import sanitize_secret_text
from app.services.report_exporter import export_market_brief_json, render_market_brief_markdown

NODE_TO_STAGE: dict[str, str] = {
    "intake_request": "Intake",
    "finalize_intake": "Intake",
    "clarify_request": "Clarification",
    "plan_search": "Search planning",
    "fetch_postings": "Job retrieval",
    "process_postings": "Relevance filtering",
    "finalize_retrieval": "Relevance filtering",
    "broaden_search": "Search broadening",
    "prepare_analysis": "Batch analysis",
    "analyse_postings": "Batch analysis",
    "aggregate_market_metrics": "Market aggregation",
    "generate_market_brief": "Report generation",
    "validate_report": "Validation and export",
    "export_report": "Validation and export",
}

TERMINAL_APP_STATUSES: frozenset[AppRunStatus] = frozenset(
    {"completed", "completed_with_limitations", "needs_input", "failed"}
)


class RunNotFoundError(Exception):
    """Raised when a thread_id does not exist in the in-memory registry."""


class RunConflictError(Exception):
    """Raised when an operation conflicts with the run's current state."""


class CapacityExceededError(Exception):
    """Raised when concurrent run or retained-session limits are reached."""


class ValidationInputError(Exception):
    """Raised when request or clarification input violates length/content rules."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass
class RunRecord:
    """In-memory metadata and safe outputs for a single scout run."""

    thread_id: str
    original_request: str
    status: AppRunStatus
    current_stage: str
    created_at: str
    updated_at: str
    is_busy: bool = False
    clarification: Optional[ClarificationPayload] = None
    clarification_round: int = 0
    clarification_history: list[dict[str, Any]] = field(default_factory=list)
    events: list[WorkflowEvent] = field(default_factory=list)
    progress_counts: dict[str, Any] = field(default_factory=dict)
    retrieval_summary: Optional[dict[str, Any]] = None
    analysis_summary: Optional[dict[str, Any]] = None
    llm_usage: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    market_brief: Optional[dict[str, Any]] = None
    markdown_report: Optional[str] = None


class RunManager:
    """Manages bounded background execution of a single compiled LangGraph instance."""

    def __init__(
        self,
        graph: Any,
        settings: Optional[Settings] = None,
        llm_manager: Optional[Any] = None,
        checkpointer: Optional[Any] = None,
    ):
        self.graph = graph
        self.settings = settings or get_settings()
        self.llm_manager = llm_manager
        self.checkpointer = checkpointer
        self._lock = threading.RLock()
        self._runs: dict[str, RunRecord] = {}
        self._executor = ThreadPoolExecutor(
            max_workers=self.settings.max_concurrent_runs,
            thread_name_prefix="scout-worker",
        )
        self._shutdown = False

    def shutdown(self, wait: bool = True) -> None:
        with self._lock:
            if self._shutdown:
                return
            self._shutdown = True
        self._executor.shutdown(wait=wait, cancel_futures=False)

    def _evict_oldest_terminal_if_needed(self) -> None:
        """Retain bounded history without ever evicting active or interrupted runs."""
        if len(self._runs) < self.settings.max_retained_runs:
            return

        terminal_candidates = [
            rec
            for rec in self._runs.values()
            if rec.status in TERMINAL_APP_STATUSES and not rec.is_busy
        ]
        if not terminal_candidates:
            raise CapacityExceededError(
                f"Maximum retained active/interrupted runs ({self.settings.max_retained_runs}) reached."
            )

        oldest = min(terminal_candidates, key=lambda rec: rec.created_at)
        self._runs.pop(oldest.thread_id, None)
        if self.checkpointer is not None and hasattr(self.checkpointer, "delete_thread"):
            try:
                self.checkpointer.delete_thread(oldest.thread_id)
            except Exception:
                pass

    def start_run(self, request_text: str) -> StartRunResponse:
        cleaned = request_text.strip()
        if not cleaned:
            raise ValidationInputError("Hiring request cannot be empty.")
        if len(cleaned) > self.settings.max_request_chars:
            raise ValidationInputError(
                f"Hiring request exceeds maximum length of {self.settings.max_request_chars} characters."
            )

        with self._lock:
            if self._shutdown:
                raise RunConflictError("RunManager is shutting down.")

            active_count = sum(
                1
                for rec in self._runs.values()
                if rec.is_busy or rec.status in ("queued", "running")
            )
            if active_count >= self.settings.max_concurrent_runs:
                raise CapacityExceededError(
                    f"Execution capacity reached ({self.settings.max_concurrent_runs} concurrent run(s)). "
                    "Please wait for the active analysis to finish or pause for clarification."
                )

            self._evict_oldest_terminal_if_needed()

            now = _utc_now()
            tid = new_thread_id()
            record = RunRecord(
                thread_id=tid,
                original_request=cleaned,
                status="queued",
                current_stage="Intake",
                created_at=now,
                updated_at=now,
                is_busy=True,
                events=[
                    WorkflowEvent(
                        timestamp=now,
                        node="start",
                        stage="Intake",
                        status="running",
                        message="Analysis run queued.",
                    )
                ],
            )
            self._runs[tid] = record
            initial_state = create_initial_state(cleaned)
            self._executor.submit(self._execute_graph, tid, initial_state, False)

            return StartRunResponse(
                thread_id=tid,
                status=record.status,
                current_stage=record.current_stage,
                created_at=record.created_at,
            )

    def resume_run(self, thread_id: str, answers: Any) -> StartRunResponse:
        serialized_len = len(str(answers))
        if serialized_len > self.settings.max_clarification_chars:
            raise ValidationInputError(
                f"Clarification response exceeds maximum length of {self.settings.max_clarification_chars} characters."
            )

        with self._lock:
            if self._shutdown:
                raise RunConflictError("RunManager is shutting down.")

            record = self._runs.get(thread_id)
            if record is None:
                raise RunNotFoundError(
                    f"Unknown thread_id '{thread_id}'. In-memory sessions are cleared when the backend restarts."
                )
            if record.is_busy or record.status in ("queued", "running"):
                raise RunConflictError(
                    f"Thread '{thread_id}' is already executing; duplicate resume rejected."
                )
            if record.status != "awaiting_clarification":
                raise RunConflictError(
                    f"Thread '{thread_id}' is in status '{record.status}' and is not awaiting clarification."
                )

            config = make_thread_config(thread_id)
            pending_interrupt = get_interrupt_payload(self.graph, config)
            if not pending_interrupt:
                raise RunConflictError(
                    f"Thread '{thread_id}' has no pending LangGraph interrupt checkpoint."
                )

            active_count = sum(
                1
                for rec in self._runs.values()
                if rec.is_busy or rec.status in ("queued", "running")
            )
            if active_count >= self.settings.max_concurrent_runs:
                raise CapacityExceededError(
                    f"Execution capacity reached ({self.settings.max_concurrent_runs} concurrent run(s))."
                )

            now = _utc_now()
            record.status = "running"
            record.current_stage = "Clarification"
            record.updated_at = now
            record.is_busy = True
            record.clarification = None
            record.events.append(
                WorkflowEvent(
                    timestamp=now,
                    node="clarify_request",
                    stage="Clarification",
                    status="running",
                    message="Clarification submitted; resuming LangGraph execution.",
                )
            )
            self._executor.submit(self._execute_graph, thread_id, Command(resume=answers), True)

            return StartRunResponse(
                thread_id=thread_id,
                status=record.status,
                current_stage=record.current_stage,
                created_at=record.created_at,
            )

    def get_status(self, thread_id: str) -> RunStatusResponse:
        with self._lock:
            record = self._runs.get(thread_id)
            if record is None:
                raise RunNotFoundError(
                    f"Unknown thread_id '{thread_id}'. In-memory sessions are cleared when the backend restarts."
                )
            return RunStatusResponse(
                thread_id=record.thread_id,
                original_request=record.original_request,
                status=record.status,
                current_stage=record.current_stage,
                created_at=record.created_at,
                updated_at=record.updated_at,
                clarification=record.clarification,
                clarification_round=record.clarification_round,
                clarification_history=list(record.clarification_history),
                events=list(record.events),
                progress_counts=dict(record.progress_counts),
                retrieval_summary=record.retrieval_summary,
                analysis_summary=record.analysis_summary,
                llm_usage=dict(record.llm_usage),
                warnings=list(record.warnings),
                errors=list(record.errors),
                report_available=record.market_brief is not None,
            )

    def get_report(self, thread_id: str) -> MarketBrief:
        with self._lock:
            record = self._runs.get(thread_id)
            if record is None:
                raise RunNotFoundError(
                    f"Unknown thread_id '{thread_id}'. In-memory sessions are cleared when the backend restarts."
                )
            if record.market_brief is None:
                raise RunConflictError(
                    f"Report is not available yet for thread '{thread_id}' (current status: '{record.status}')."
                )
            return MarketBrief.model_validate(record.market_brief)

    def export_report_data(self, thread_id: str, fmt: str) -> tuple[str, str, str]:
        """Return (content, media_type, filename) from the validated MarketBrief."""
        brief = self.get_report(thread_id)
        if fmt == "json":
            return (
                export_market_brief_json(brief, settings=self.settings),
                "application/json",
                f"talent-market-report-{thread_id}.json",
            )
        if fmt == "markdown":
            with self._lock:
                cached_md = self._runs[thread_id].markdown_report
            content = cached_md or render_market_brief_markdown(brief, settings=self.settings)
            return (
                content,
                "text/markdown; charset=utf-8",
                f"talent-market-report-{thread_id}.md",
            )
        raise ValidationInputError("Unsupported export format. Use 'json' or 'markdown'.")

    def _apply_node_update(self, record: RunRecord, node_name: str, update: dict[str, Any]) -> None:
        """Record real node completion event and extract safe summary counts."""
        now = _utc_now()
        stage = NODE_TO_STAGE.get(node_name, node_name)
        counts: dict[str, Any] = {}

        if "raw_postings" in update and isinstance(update["raw_postings"], list):
            record.progress_counts["postings_retrieved"] = len(update["raw_postings"])
            counts["postings_retrieved"] = len(update["raw_postings"])

        if "relevant_count" in update:
            record.progress_counts["relevant_posting_count"] = int(update["relevant_count"])
            counts["relevant_posting_count"] = int(update["relevant_count"])

        if "search_history" in update and isinstance(update["search_history"], list):
            record.progress_counts["completed_search_queries"] = len(update["search_history"])
            counts["completed_search_queries"] = len(update["search_history"])

        if "search_broadening_attempts" in update:
            record.progress_counts["broadening_attempts"] = int(update["search_broadening_attempts"])
            counts["broadening_attempts"] = int(update["search_broadening_attempts"])

        if "analysis_batches" in update and isinstance(update["analysis_batches"], list):
            record.progress_counts["total_analysis_batches"] = len(update["analysis_batches"])
            counts["total_analysis_batches"] = len(update["analysis_batches"])

        if "batch_results" in update and isinstance(update["batch_results"], list):
            record.progress_counts["completed_analysis_batches"] = len(update["batch_results"])
            counts["completed_analysis_batches"] = len(update["batch_results"])

        if "clarification_rounds" in update:
            record.clarification_round = int(update["clarification_rounds"])

        if "clarification_history" in update and isinstance(update["clarification_history"], list):
            record.clarification_history = list(update["clarification_history"])

        if "retrieval_summary" in update and isinstance(update["retrieval_summary"], dict):
            record.retrieval_summary = update["retrieval_summary"]

        if "analysis_summary" in update and isinstance(update["analysis_summary"], dict):
            record.analysis_summary = update["analysis_summary"]
            if "batch_count" in update["analysis_summary"]:
                record.progress_counts["total_analysis_batches"] = int(
                    update["analysis_summary"]["batch_count"]
                )
            if "successful_batches" in update["analysis_summary"]:
                record.progress_counts["completed_analysis_batches"] = int(
                    update["analysis_summary"]["successful_batches"]
                ) + int(update["analysis_summary"].get("failed_batches", 0))

        if "llm_usage" in update and isinstance(update["llm_usage"], dict):
            record.llm_usage = {
                str(k): int(v) for k, v in update["llm_usage"].items() if isinstance(v, (int, float))
            }
            record.progress_counts["llm_provider_attempts"] = int(
                record.llm_usage.get("provider_attempts", 0)
            )
            record.progress_counts["llm_logical_operations"] = int(
                record.llm_usage.get("logical_operations", 0)
            )

        if "warnings" in update and isinstance(update["warnings"], list):
            record.warnings = [
                sanitize_secret_text(str(w), self.settings) for w in update["warnings"]
            ]

        if "errors" in update and isinstance(update["errors"], list):
            record.errors = [
                sanitize_secret_text(str(e), self.settings) for e in update["errors"]
            ]

        if "market_brief" in update and isinstance(update["market_brief"], dict):
            record.market_brief = update["market_brief"]

        if "markdown_report" in update and isinstance(update["markdown_report"], str):
            record.markdown_report = update["markdown_report"]

        node_status = "failed" if update.get("status") == "failed" else "completed"
        record.events.append(
            WorkflowEvent(
                timestamp=now,
                node=node_name,
                stage=stage,
                status=node_status,
                message=f"Node '{node_name}' finished ({stage}).",
                counts=counts,
            )
        )
        record.updated_at = now

    def _execute_graph(self, thread_id: str, input_payload: Any, is_resume: bool) -> None:
        """Worker function running synchronous LangGraph streaming off the event loop."""
        config = make_thread_config(thread_id)
        with self._lock:
            record = self._runs.get(thread_id)
            if record is None:
                return
            record.status = "running"
            record.current_stage = "Clarification" if is_resume else "Intake"
            record.updated_at = _utc_now()

        try:
            for chunk in self.graph.stream(input_payload, config=config, stream_mode="updates"):
                if not isinstance(chunk, dict):
                    continue

                if "__interrupt__" in chunk:
                    payload = get_interrupt_payload(self.graph, config, chunk)
                    with self._lock:
                        rec = self._runs.get(thread_id)
                        if rec is not None:
                            now = _utc_now()
                            rec.status = "awaiting_clarification"
                            rec.current_stage = "Clarification"
                            rec.updated_at = now
                            rec.is_busy = False
                            if payload:
                                rec.clarification = ClarificationPayload(
                                    type=str(payload.get("type", "clarification")),
                                    questions=list(payload.get("questions", [])),
                                    clarification_round=int(payload.get("clarification_round", 1)),
                                    maximum_clarification_rounds=int(
                                        payload.get(
                                            "maximum_clarification_rounds",
                                            self.settings.max_clarification_rounds,
                                        )
                                    ),
                                )
                            rec.events.append(
                                WorkflowEvent(
                                    timestamp=now,
                                    node="clarify_request",
                                    stage="Clarification",
                                    status="paused",
                                    message="Execution paused for user clarification.",
                                )
                            )
                    return

                with self._lock:
                    rec = self._runs.get(thread_id)
                    if rec is None:
                        return
                    for node_name, update in chunk.items():
                        if isinstance(update, dict):
                            self._apply_node_update(rec, node_name, update)

                    # Reflect the actual next executing stage from checkpoint snapshot.
                    try:
                        snap = self.graph.get_state(config)
                        next_nodes = getattr(snap, "next", ()) or ()
                        if next_nodes:
                            rec.current_stage = NODE_TO_STAGE.get(next_nodes[0], next_nodes[0])
                    except Exception:
                        pass

            # Stream finished cleanly: inspect checkpoint for either interrupt or terminal state.
            pending = get_interrupt_payload(self.graph, config)
            snapshot = self.graph.get_state(config)
            values = getattr(snapshot, "values", {}) or {}

            with self._lock:
                rec = self._runs.get(thread_id)
                if rec is None:
                    return
                now = _utc_now()
                rec.updated_at = now
                rec.is_busy = False

                if pending:
                    rec.status = "awaiting_clarification"
                    rec.current_stage = "Clarification"
                    rec.clarification = ClarificationPayload(
                        type=str(pending.get("type", "clarification")),
                        questions=list(pending.get("questions", [])),
                        clarification_round=int(pending.get("clarification_round", 1)),
                        maximum_clarification_rounds=int(
                            pending.get(
                                "maximum_clarification_rounds",
                                self.settings.max_clarification_rounds,
                            )
                        ),
                    )
                    return

                scout_status = values.get("status")
                if values.get("market_brief"):
                    rec.market_brief = values["market_brief"]
                if values.get("markdown_report"):
                    rec.markdown_report = values["markdown_report"]
                if values.get("retrieval_summary"):
                    rec.retrieval_summary = values["retrieval_summary"]
                if values.get("analysis_summary"):
                    rec.analysis_summary = values["analysis_summary"]
                if values.get("llm_usage"):
                    rec.llm_usage = {
                        str(k): int(v)
                        for k, v in values["llm_usage"].items()
                        if isinstance(v, (int, float))
                    }
                if values.get("clarification_history"):
                    rec.clarification_history = list(values["clarification_history"])
                if values.get("warnings"):
                    rec.warnings = [
                        sanitize_secret_text(str(w), self.settings) for w in values["warnings"]
                    ]
                if values.get("errors"):
                    rec.errors = [
                        sanitize_secret_text(str(e), self.settings) for e in values["errors"]
                    ]

                if scout_status == "report_ready":
                    rec.status = "completed"
                elif scout_status == "report_ready_with_limitations":
                    rec.status = "completed_with_limitations"
                elif scout_status == "needs_input":
                    rec.status = "needs_input"
                elif scout_status == "failed":
                    rec.status = "failed"
                elif rec.market_brief is not None:
                    rec.status = "completed_with_limitations" if rec.warnings else "completed"
                else:
                    rec.status = "failed"

                if rec.status in ("completed", "completed_with_limitations"):
                    rec.current_stage = "Validation and export"

        except Exception as exc:
            safe_err = sanitize_secret_text(f"{type(exc).__name__}: {exc}", self.settings)
            with self._lock:
                rec = self._runs.get(thread_id)
                if rec is None:
                    return
                now = _utc_now()
                rec.status = "failed"
                rec.is_busy = False
                rec.updated_at = now
                if safe_err not in rec.errors:
                    rec.errors.append(safe_err)
                rec.events.append(
                    WorkflowEvent(
                        timestamp=now,
                        node="worker",
                        stage=rec.current_stage,
                        status="failed",
                        message=f"Execution failed: {safe_err}",
                    )
                )
