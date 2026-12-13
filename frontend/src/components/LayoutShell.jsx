import React, { useState } from "react";
import {
  Activity,
  BookOpen,
  FileBarChart2,
  Menu,
  PlusCircle,
  Search,
  Sparkles,
  Wifi,
  WifiOff,
  X,
} from "lucide-react";
import { getStatusBadgeMeta } from "../utils/formatters";

const NAV_ITEMS = [
  { id: "workspace", label: "New Analysis", icon: Search },
  { id: "report", label: "Market Report", icon: FileBarChart2 },
  { id: "trace", label: "Agent Trace", icon: Activity },
  { id: "methodology", label: "Methodology", icon: BookOpen },
];

export default function LayoutShell({
  activeTab,
  onSelectTab,
  health,
  runStatus,
  activeSample,
  reportAvailable,
  hasActiveRun,
  onNewAnalysis,
  children,
}) {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const effectiveStatus = activeSample
    ? activeSample.report_status || "completed"
    : runStatus?.status || "idle";
  const statusMeta = getStatusBadgeMeta(effectiveStatus);

  const isNavDisabled = (itemId) => {
    if (itemId === "report") return !reportAvailable;
    if (itemId === "trace") return !hasActiveRun && !activeSample;
    return false;
  };

  return (
    <div className="min-h-screen bg-navy-950 text-slate-100 flex flex-col lg:flex-row">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:flex lg:w-64 lg:flex-col lg:fixed lg:inset-y-0 bg-navy-900 border-r border-slate-800/80">
        <div className="px-5 py-5 border-b border-slate-800/80 flex items-center gap-3">
          <div className="h-9 w-9 rounded-lg bg-indigo-500/15 border border-indigo-500/30 flex items-center justify-center text-indigo-400">
            <Sparkles className="h-5 w-5" />
          </div>
          <div>
            <p className="text-sm font-semibold tracking-tight text-slate-100">
              Talent Market Scout
            </p>
            <p className="text-xs text-slate-400">Agentic Recruitment Intel</p>
          </div>
        </div>

        <nav className="flex-1 px-3 py-4 space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const disabled = isNavDisabled(item.id);
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                disabled={disabled}
                onClick={() => onSelectTab(item.id)}
                className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-colors ${
                  active
                    ? "bg-indigo-500/15 text-indigo-300 border border-indigo-500/30"
                    : disabled
                    ? "text-slate-600 cursor-not-allowed border border-transparent"
                    : "text-slate-300 hover:bg-slate-800/60 hover:text-slate-100 border border-transparent"
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="p-4 border-t border-slate-800/80 text-xs text-slate-400 space-y-1.5">
          <div className="flex items-center justify-between">
            <span>Architecture</span>
            <span className="text-slate-300 font-mono">LangGraph HITL</span>
          </div>
          <div className="flex items-center justify-between">
            <span>Evidence Source</span>
            <span className="text-slate-300 font-mono">Adzuna Live API</span>
          </div>
          <div className="pt-1 text-[11px] text-slate-500 leading-relaxed">
            In-memory checkpoints; restarting the backend clears active threads.
          </div>
        </div>
      </aside>

      {/* Main Container */}
      <div className="flex-1 lg:pl-64 flex flex-col min-h-screen">
        {/* Top Header */}
        <header className="sticky top-0 z-30 bg-navy-900/90 backdrop-blur border-b border-slate-800/80">
          <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-4">
            <div className="flex items-center gap-3">
              <button
                type="button"
                onClick={() => setMobileMenuOpen((prev) => !prev)}
                className="lg:hidden p-2 rounded-lg border border-slate-700/80 text-slate-300 hover:bg-slate-800"
                aria-label="Toggle navigation menu"
              >
                {mobileMenuOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
              </button>
              <div className="lg:hidden">
                <span className="text-sm font-semibold text-slate-100">
                  Talent Market Scout
                </span>
              </div>
              {runStatus?.thread_id && !activeSample && (
                <div className="hidden sm:flex items-center gap-2 text-xs text-slate-400">
                  <span>Thread</span>
                  <code className="px-2 py-0.5 rounded bg-slate-800/90 border border-slate-700/70 text-slate-300 font-mono">
                    {runStatus.thread_id}
                  </code>
                </div>
              )}
              {activeSample && (
                <div className="hidden sm:flex items-center gap-2 text-xs text-amber-300 bg-amber-500/10 border border-amber-500/25 px-2.5 py-1 rounded-md">
                  Saved Sample: {activeSample.title || activeSample.sample_id}
                </div>
              )}
            </div>

            <div className="flex items-center gap-2.5 sm:gap-3">
              {/* Backend connectivity badge */}
              <div
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md border text-xs font-medium ${
                  health.state === "online"
                    ? "bg-emerald-500/10 text-emerald-300 border-emerald-500/25"
                    : health.state === "offline"
                    ? "bg-rose-500/10 text-rose-300 border-rose-500/25"
                    : "bg-slate-800 text-slate-300 border-slate-700"
                }`}
                title="FastAPI backend status"
              >
                {health.state === "online" ? (
                  <Wifi className="h-3.5 w-3.5" />
                ) : (
                  <WifiOff className="h-3.5 w-3.5" />
                )}
                <span className="hidden sm:inline">
                  {health.state === "online"
                    ? `API Online${health.version ? ` v${health.version}` : ""}`
                    : health.state === "offline"
                    ? "API Offline"
                    : "Checking API"}
                </span>
              </div>

              {/* Run status badge */}
              <span
                className={`inline-flex items-center px-2.5 py-1 rounded-md border text-xs font-medium ${statusMeta.classes}`}
              >
                {statusMeta.label}
              </span>

              {/* New Analysis trigger */}
              <button
                type="button"
                onClick={onNewAnalysis}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-medium transition-colors shadow-sm"
              >
                <PlusCircle className="h-3.5 w-3.5" />
                <span>New Analysis</span>
              </button>
            </div>
          </div>

          {/* Mobile Navigation Drawer */}
          {mobileMenuOpen && (
            <nav className="lg:hidden px-4 pb-3 pt-1 border-t border-slate-800/80 grid grid-cols-2 gap-2">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const disabled = isNavDisabled(item.id);
                const active = activeTab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    disabled={disabled}
                    onClick={() => {
                      onSelectTab(item.id);
                      setMobileMenuOpen(false);
                    }}
                    className={`flex items-center gap-2 px-3 py-2 rounded-lg text-xs font-medium border ${
                      active
                        ? "bg-indigo-500/15 text-indigo-300 border-indigo-500/30"
                        : disabled
                        ? "text-slate-600 border-slate-800/50 cursor-not-allowed"
                        : "text-slate-300 border-slate-800 hover:bg-slate-800/60"
                    }`}
                  >
                    <Icon className="h-3.5 w-3.5" />
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </nav>
          )}
        </header>

        {/* Main Workspace */}
        <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-6">
          {children}
        </main>
      </div>
    </div>
  );
}
