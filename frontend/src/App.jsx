import React, { useEffect, useState } from "react";
import { AlertCircle, CheckCircle2, Info, X } from "lucide-react";
import ClarificationPanel from "./components/ClarificationPanel";
import IntakeWorkspace from "./components/IntakeWorkspace";
import LayoutShell from "./components/LayoutShell";
import MarketReportDashboard from "./components/MarketReportDashboard";
import MethodologyView from "./components/MethodologyView";
import WorkflowProgress from "./components/WorkflowProgress";
import { useScoutRun } from "./hooks/useScoutRun";

export default function App() {
  const {
    requestInput,
    setRequestInput,
    activeThreadId,
    runStatus,
    report,
    samples,
    activeSample,
    health,
    isSubmitting,
    isResuming,
    isLoadingReport,
    isExporting,
    error,
    setError,
    sessionExpiredMessage,
    submitAnalysis,
    submitClarification,
    openSavedSample,
    resetWorkspace,
    exportReport,
  } = useScoutRun();

  const [activeTab, setActiveTab] = useState("workspace");

  // Automatically bring report tab into view when a sample or freshly completed run report arrives.
  useEffect(() => {
    if (report && (activeSample || activeTab === "workspace")) {
      setActiveTab("report");
    }
  }, [activeSample, report]);

  const isRunning =
    runStatus?.status === "queued" || runStatus?.status === "running";

  const handleStartNewAnalysis = () => {
    resetWorkspace();
    setActiveTab("workspace");
  };

  const handleStartSubmit = async () => {
    const started = await submitAnalysis();
    if (started) {
      setActiveTab("workspace");
    }
  };

  const handleOpenSample = async (sampleId) => {
    const loaded = await openSavedSample(sampleId);
    if (loaded) {
      setActiveTab("report");
    }
  };

  return (
    <LayoutShell
      activeTab={activeTab}
      onSelectTab={setActiveTab}
      health={health}
      runStatus={runStatus}
      activeSample={activeSample}
      reportAvailable={Boolean(report)}
      hasActiveRun={Boolean(runStatus)}
      onNewAnalysis={handleStartNewAnalysis}
    >
      <div className="space-y-6">
        {/* Session Expired Alert */}
        {sessionExpiredMessage && (
          <div className="rounded-xl bg-amber-500/10 border border-amber-500/30 px-4 py-3 flex items-center justify-between gap-3 text-xs text-amber-200">
            <div className="flex items-center gap-2">
              <Info className="h-4 w-4 text-amber-400 shrink-0" />
              <span>{sessionExpiredMessage}</span>
            </div>
          </div>
        )}

        {/* Global Error Banner */}
        {error && (
          <div className="rounded-xl bg-rose-500/10 border border-rose-500/35 px-4 py-3 flex items-center justify-between gap-3 text-xs text-rose-200">
            <div className="flex items-center gap-2">
              <AlertCircle className="h-4 w-4 text-rose-400 shrink-0" />
              <span>{error}</span>
            </div>
            <button
              type="button"
              onClick={() => setError(null)}
              className="text-rose-300 hover:text-rose-100"
              aria-label="Dismiss error"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        )}

        {/* Active Tab Content */}
        {activeTab === "workspace" && (
          <div className="space-y-6">
            <IntakeWorkspace
              requestInput={requestInput}
              onChangeInput={setRequestInput}
              onSubmit={handleStartSubmit}
              isSubmitting={isSubmitting}
              isRunning={isRunning}
              samples={samples}
              onOpenSample={handleOpenSample}
              backendOffline={health.state === "offline"}
            />

            {runStatus?.status === "awaiting_clarification" && (
              <ClarificationPanel
                clarification={runStatus.clarification}
                clarificationHistory={runStatus.clarification_history}
                threadId={activeThreadId}
                isResuming={isResuming}
                onSubmitResume={submitClarification}
              />
            )}

            {runStatus?.status === "needs_input" && (
              <div className="rounded-xl bg-amber-500/10 border border-amber-500/30 p-5 text-sm text-amber-200 space-y-2">
                <div className="font-semibold">
                  Essential Hiring Information Still Missing
                </div>
                <p className="text-xs text-slate-300">
                  The intake workflow stopped without running external retrieval because essential role or location details could not be confirmed within the clarification limit. Start a new analysis with explicit role and location details.
                </p>
              </div>
            )}

            {runStatus && (
              <WorkflowProgress runStatus={runStatus} defaultExpandedTrace={false} />
            )}

            {report && !activeSample && (
              <div className="rounded-xl bg-emerald-500/10 border border-emerald-500/30 px-4 py-3 flex items-center justify-between gap-3">
                <div className="flex items-center gap-2 text-xs text-emerald-200">
                  <CheckCircle2 className="h-4 w-4 text-emerald-400 shrink-0" />
                  <span>Validated market intelligence report is ready.</span>
                </div>
                <button
                  type="button"
                  onClick={() => setActiveTab("report")}
                  className="px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium transition-colors"
                >
                  Open Market Report
                </button>
              </div>
            )}
          </div>
        )}

        {activeTab === "report" && (
          <div className="space-y-6">
            {isLoadingReport ? (
              <div className="rounded-xl bg-navy-900 border border-slate-800 p-8 text-center text-sm text-slate-400">
                Loading validated market brief...
              </div>
            ) : report ? (
              <MarketReportDashboard
                report={report}
                activeThreadId={activeThreadId}
                activeSample={activeSample}
                isExporting={isExporting}
                onExportReport={exportReport}
              />
            ) : (
              <div className="rounded-xl bg-navy-900 border border-slate-800 p-8 text-center text-sm text-slate-400">
                No validated market report is loaded yet. Start a run or open a saved sample.
              </div>
            )}
          </div>
        )}

        {activeTab === "trace" && (
          <div className="space-y-6">
            {runStatus ? (
              <WorkflowProgress runStatus={runStatus} defaultExpandedTrace={true} />
            ) : activeSample && report ? (
              <div className="rounded-xl bg-navy-900 border border-slate-800 p-6 space-y-4">
                <h2 className="text-base font-semibold text-slate-100">
                  Saved Sample Audit Summary ({activeSample.title})
                </h2>
                <pre className="text-xs font-mono text-slate-300 bg-navy-950 border border-slate-800 rounded-lg p-4 overflow-x-auto max-h-[32rem]">
                  {JSON.stringify(report.run_notes, null, 2)}
                </pre>
              </div>
            ) : (
              <div className="rounded-xl bg-navy-900 border border-slate-800 p-8 text-center text-sm text-slate-400">
                No active execution trace available yet.
              </div>
            )}
          </div>
        )}

        {activeTab === "methodology" && <MethodologyView />}
      </div>
    </LayoutShell>
  );
}
