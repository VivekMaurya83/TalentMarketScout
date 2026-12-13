import React, { useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Circle,
  Loader2,
  PauseCircle,
  SkipForward,
  XCircle,
} from "lucide-react";
import { formatShortTime } from "../utils/formatters";

const PIPELINE_STEPS = [
  {
    key: "understanding",
    label: "Understanding request",
    stages: ["Intake"],
  },
  {
    key: "clarifying",
    label: "Clarifying requirements",
    stages: ["Clarification"],
  },
  {
    key: "planning",
    label: "Planning search",
    stages: ["Search planning"],
  },
  {
    key: "retrieving",
    label: "Retrieving postings",
    stages: ["Job retrieval"],
  },
  {
    key: "filtering",
    label: "Filtering and broadening",
    stages: ["Relevance filtering", "Search broadening"],
  },
  {
    key: "analysing",
    label: "Analysing market evidence",
    stages: ["Batch analysis", "Market aggregation"],
  },
  {
    key: "generating",
    label: "Generating report",
    stages: ["Report generation"],
  },
  {
    key: "validating",
    label: "Validating and exporting",
    stages: ["Validation and export"],
  },
];

function resolveStepState(step, runStatus) {
  const events = runStatus?.events || [];
  const matchingEvents = events.filter((ev) => step.stages.includes(ev.stage));
  const latest = matchingEvents[matchingEvents.length - 1];

  if (latest) {
    if (latest.status === "running") return "running";
    if (latest.status === "paused") return "paused";
    if (latest.status === "failed") return "failed";
    if (latest.status === "completed") return "completed";
  }

  // If clarification stage never ran and downstream planning/completion already occurred, mark skipped.
  const isTerminal = [
    "completed",
    "completed_with_limitations",
    "needs_input",
    "failed",
  ].includes(runStatus?.status);
  const downstreamStarted = events.some((ev) =>
    [
      "Search planning",
      "Job retrieval",
      "Relevance filtering",
      "Batch analysis",
      "Report generation",
      "Validation and export",
    ].includes(ev.stage)
  );

  if (step.key === "clarifying" && !latest && (downstreamStarted || isTerminal)) {
    return "skipped";
  }
  if (isTerminal && !latest && runStatus?.status === "failed") {
    return "skipped";
  }
  return "pending";
}

function StepIcon({ status }) {
  switch (status) {
    case "completed":
      return <CheckCircle2 className="h-4 w-4 text-emerald-400 shrink-0" />;
    case "running":
      return <Loader2 className="h-4 w-4 text-indigo-400 animate-spin shrink-0" />;
    case "paused":
      return <PauseCircle className="h-4 w-4 text-amber-400 shrink-0" />;
    case "failed":
      return <XCircle className="h-4 w-4 text-rose-400 shrink-0" />;
    case "skipped":
      return <SkipForward className="h-4 w-4 text-slate-500 shrink-0" />;
    default:
      return <Circle className="h-4 w-4 text-slate-600 shrink-0" />;
  }
}

export default function WorkflowProgress({ runStatus, defaultExpandedTrace = false }) {
  const [traceOpen, setTraceOpen] = useState(defaultExpandedTrace);

  if (!runStatus) return null;

  const events = runStatus.events || [];
  const counts = runStatus.progress_counts || {};
  const warnings = runStatus.warnings || [];
  const errors = runStatus.errors || [];

  return (
    <section className="rounded-xl bg-navy-900 border border-slate-800/90 p-5 space-y-4">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold text-slate-100">
            Workflow Execution Progress
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">
            Current stage:{" "}
            <span className="text-indigo-300 font-medium">
              {runStatus.current_stage || "Queued"}
            </span>
          </p>
        </div>

        {/* Real observed counters (only rendered when available) */}
        <div className="flex flex-wrap items-center gap-2 text-xs font-mono">
          {counts.postings_retrieved !== undefined && (
            <span className="px-2 py-1 rounded bg-slate-800/80 border border-slate-700/80 text-slate-300">
              Retrieved: {counts.postings_retrieved}
            </span>
          )}
          {counts.relevant_posting_count !== undefined && (
            <span className="px-2 py-1 rounded bg-slate-800/80 border border-slate-700/80 text-emerald-300">
              Relevant: {counts.relevant_posting_count}
            </span>
          )}
          {counts.completed_search_queries !== undefined && (
            <span className="px-2 py-1 rounded bg-slate-800/80 border border-slate-700/80 text-slate-300">
              Queries: {counts.completed_search_queries}
            </span>
          )}
          {counts.broadening_attempts !== undefined && counts.broadening_attempts > 0 && (
            <span className="px-2 py-1 rounded bg-slate-800/80 border border-slate-700/80 text-amber-300">
              Broadening: {counts.broadening_attempts}
            </span>
          )}
          {counts.total_analysis_batches !== undefined && (
            <span className="px-2 py-1 rounded bg-slate-800/80 border border-slate-700/80 text-indigo-300">
              Batches: {counts.completed_analysis_batches || 0}/
              {counts.total_analysis_batches}
            </span>
          )}
          {runStatus.llm_usage?.logical_operations > 0 && (
            <span
              className="px-2 py-1 rounded bg-slate-800/80 border border-slate-700/80 text-slate-300"
              title="Logical operations vs actual provider inference attempts"
            >
              Gemini: {runStatus.llm_usage.logical_operations} ops /{" "}
              {runStatus.llm_usage.provider_attempts || 0} attempts
              {runStatus.llm_usage.retry_attempts > 0
                ? ` (${runStatus.llm_usage.retry_attempts} retries)`
                : ""}
            </span>
          )}
        </div>
      </div>

      {/* Stepper Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
        {PIPELINE_STEPS.map((step) => {
          const stepStatus = resolveStepState(step, runStatus);
          const matchingEvents = events.filter((ev) => step.stages.includes(ev.stage));
          const latestEvent = matchingEvents[matchingEvents.length - 1];

          const borderTone =
            stepStatus === "running"
              ? "border-indigo-500/50 bg-indigo-500/10"
              : stepStatus === "completed"
              ? "border-emerald-500/30 bg-emerald-500/5"
              : stepStatus === "paused"
              ? "border-amber-500/40 bg-amber-500/10"
              : stepStatus === "failed"
              ? "border-rose-500/40 bg-rose-500/10"
              : "border-slate-800 bg-navy-950/60";

          return (
            <div
              key={step.key}
              className={`rounded-lg border px-3 py-2.5 flex items-start gap-2.5 ${borderTone}`}
            >
              <div className="mt-0.5">
                <StepIcon status={stepStatus} />
              </div>
              <div className="min-w-0 flex-1">
                <div className="text-xs font-medium text-slate-200 truncate">
                  {step.label}
                </div>
                <div className="text-[11px] text-slate-400 mt-0.5 flex items-center justify-between gap-2">
                  <span className="capitalize">{stepStatus}</span>
                  {latestEvent?.timestamp && (
                    <span className="font-mono text-slate-500">
                      {formatShortTime(latestEvent.timestamp)}
                    </span>
                  )}
                </div>
              </div>
            </div>
          );
        })}
      </div>

      {/* Warnings or sanitized errors */}
      {(warnings.length > 0 || errors.length > 0) && (
        <div className="space-y-2">
          {errors.map((err, i) => (
            <div
              key={`err-${i}`}
              className="flex items-start gap-2 rounded-lg bg-rose-500/10 border border-rose-500/30 px-3 py-2 text-xs text-rose-200"
            >
              <XCircle className="h-4 w-4 text-rose-400 shrink-0 mt-0.5" />
              <span>{err}</span>
            </div>
          ))}
          {warnings.map((warn, i) => (
            <div
              key={`warn-${i}`}
              className="flex items-start gap-2 rounded-lg bg-amber-500/10 border border-amber-500/30 px-3 py-2 text-xs text-amber-200"
            >
              <AlertTriangle className="h-4 w-4 text-amber-400 shrink-0 mt-0.5" />
              <span>{warn}</span>
            </div>
          ))}
        </div>
      )}

      {/* Expandable Execution Trace */}
      <div className="border-t border-slate-800/80 pt-3">
        <button
          type="button"
          onClick={() => setTraceOpen((prev) => !prev)}
          className="flex items-center justify-between w-full text-xs font-medium text-slate-300 hover:text-slate-100"
        >
          <span>Execution Trace ({events.length} events)</span>
          {traceOpen ? (
            <ChevronUp className="h-4 w-4 text-slate-400" />
          ) : (
            <ChevronDown className="h-4 w-4 text-slate-400" />
          )}
        </button>

        {traceOpen && (
          <div className="mt-3 max-h-72 overflow-y-auto space-y-1.5 pr-1">
            {events.length === 0 ? (
              <p className="text-xs text-slate-500">
                Waiting for the first LangGraph node update...
              </p>
            ) : (
              events.map((ev, index) => (
                <div
                  key={`${ev.timestamp}-${index}`}
                  className="rounded-md bg-navy-950 border border-slate-800/80 px-3 py-2 text-xs flex flex-col sm:flex-row sm:items-center sm:justify-between gap-1"
                >
                  <div className="flex items-center gap-2 min-w-0">
                    <StepIcon status={ev.status} />
                    <span className="font-mono text-slate-400 shrink-0">
                      {formatShortTime(ev.timestamp)}
                    </span>
                    <span className="font-medium text-slate-200 shrink-0">
                      {ev.stage}
                    </span>
                    <span className="text-slate-400 truncate">{ev.message}</span>
                  </div>
                  <span className="font-mono text-[11px] text-slate-500 shrink-0">
                    {ev.node}
                  </span>
                </div>
              ))
            )}
          </div>
        )}
      </div>
    </section>
  );
}
