import React from "react";
import { ArrowRight, FileArchive, Info, Loader2, Sparkles } from "lucide-react";

const EXAMPLE_REQUESTS = [
  "Data Analyst, Bangalore",
  "Engineer, Texas",
  "Senior Backend Engineer, London, hybrid",
];

export default function IntakeWorkspace({
  requestInput,
  onChangeInput,
  onSubmit,
  isSubmitting,
  isRunning,
  samples,
  onOpenSample,
  backendOffline,
}) {
  const handleKeyDown = (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      if (!isSubmitting && !isRunning) {
        onSubmit();
      }
    }
  };

  return (
    <div className="space-y-6">
      {/* Main Request Card */}
      <section className="rounded-xl bg-navy-900 border border-slate-800/90 p-5 sm:p-6 shadow-sm">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 mb-4">
          <div>
            <h1 className="text-lg font-semibold text-slate-100">
              Natural-Language Hiring Request
            </h1>
            <p className="text-sm text-slate-400 mt-0.5">
              Convert an open hiring brief into an evidence-backed talent market report built from live Adzuna job postings.
            </p>
          </div>
          <span className="inline-flex items-center gap-1.5 text-xs text-slate-400 bg-slate-800/70 border border-slate-700/70 px-2.5 py-1 rounded-md self-start">
            <Sparkles className="h-3.5 w-3.5 text-indigo-400" />
            Human-in-the-Loop Intake
          </span>
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            onSubmit();
          }}
          className="space-y-4"
        >
          <div>
            <label
              htmlFor="hiring-request-input"
              className="block text-xs font-medium uppercase tracking-wider text-slate-400 mb-2"
            >
              Hiring Brief
            </label>
            <textarea
              id="hiring-request-input"
              rows={3}
              maxLength={2000}
              value={requestInput}
              onChange={(e) => onChangeInput(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="e.g., Looking for a Senior Data Analyst in Bangalore, hybrid"
              disabled={isSubmitting || isRunning}
              className="w-full rounded-lg bg-navy-950 border border-slate-700/90 px-4 py-3 text-sm text-slate-100 placeholder-slate-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/60 focus:border-indigo-500 disabled:opacity-60 resize-y"
            />
            <div className="mt-2 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 text-xs text-slate-400">
              <div className="flex items-start sm:items-center gap-1.5">
                <Info className="h-3.5 w-3.5 text-slate-400 shrink-0 mt-0.5 sm:mt-0" />
                <span>
                  <strong className="text-slate-300 font-medium">Role</strong> and{" "}
                  <strong className="text-slate-300 font-medium">location</strong> are essential. Seniority, work mode, and currency are optional.
                </span>
              </div>
              <span className="font-mono text-[11px] text-slate-500 shrink-0">
                {requestInput.length} / 2000 chars
              </span>
            </div>
          </div>

          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 pt-1">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-xs text-slate-400 mr-1">Examples:</span>
              {EXAMPLE_REQUESTS.map((example) => (
                <button
                  key={example}
                  type="button"
                  disabled={isSubmitting || isRunning}
                  onClick={() => onChangeInput(example)}
                  className="px-2.5 py-1 rounded-md text-xs bg-slate-800/80 hover:bg-slate-800 text-slate-300 border border-slate-700/80 transition-colors disabled:opacity-50"
                >
                  {example}
                </button>
              ))}
            </div>

            <button
              type="submit"
              disabled={isSubmitting || isRunning || !requestInput.trim() || backendOffline}
              className="inline-flex items-center justify-center gap-2 px-5 py-2.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:bg-slate-800 disabled:text-slate-500 text-white text-sm font-medium transition-colors shadow-sm shrink-0"
            >
              {isSubmitting || isRunning ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  <span>{isSubmitting ? "Starting Run..." : "Workflow Running..."}</span>
                </>
              ) : (
                <>
                  <span>Analyse Market</span>
                  <ArrowRight className="h-4 w-4" />
                </>
              )}
            </button>
          </div>
        </form>
      </section>

      {/* Optional Saved Sample Reports (zero API quota) */}
      {samples && samples.length > 0 && (
        <section className="rounded-xl bg-navy-900 border border-slate-800/90 p-5">
          <div className="flex items-center justify-between gap-2 mb-3">
            <div className="flex items-center gap-2">
              <FileArchive className="h-4 w-4 text-indigo-400" />
              <h2 className="text-sm font-semibold text-slate-200">
                View Saved Sample Reports
              </h2>
            </div>
            <span className="text-xs text-slate-400">
              Genuine recorded outputs — zero live API calls
            </span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {samples.map((sample) => (
              <button
                key={sample.sample_id}
                type="button"
                onClick={() => onOpenSample(sample.sample_id)}
                className="text-left rounded-lg bg-navy-950/80 hover:bg-slate-800/60 border border-slate-800 hover:border-indigo-500/40 p-3.5 transition-colors group"
              >
                <div className="flex items-start justify-between gap-2">
                  <span className="text-sm font-medium text-slate-100 group-hover:text-indigo-300 break-words">
                    {sample.title}
                  </span>
                  <span
                    className={`text-[11px] px-2 py-0.5 rounded border shrink-0 ${
                      sample.report_status === "report_ready"
                        ? "bg-emerald-500/10 text-emerald-300 border-emerald-500/25"
                        : "bg-amber-500/10 text-amber-300 border-amber-500/25"
                    }`}
                  >
                    {sample.report_status === "report_ready" ? "Full" : "Partial"}
                  </span>
                </div>
                <p className="text-xs text-slate-400 mt-1 break-words">
                  Request: “{sample.original_request}”
                </p>
                <div className="mt-2.5 flex flex-wrap items-center gap-2 text-[11px] text-slate-400 font-mono">
                  <span>{sample.relevant_posting_count} confirmed relevant</span>
                  <span>•</span>
                  <span>
                    {sample.analysed_posting_count}/{sample.relevant_posting_count} postings analysed
                  </span>
                </div>
              </button>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
