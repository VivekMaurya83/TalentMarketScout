import React, { useState } from "react";
import {
  AlertTriangle,
  Award,
  BarChart3,
  Briefcase,
  Building2,
  Calendar,
  ChevronDown,
  ChevronUp,
  Compass,
  DollarSign,
  Download,
  ExternalLink,
  FileText,
  MapPin,
  ShieldCheck,
  Target,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  formatCompactCurrency,
  formatCurrencyValue,
  formatInteger,
  formatPercent,
  formatTimestamp,
  getConfidenceBadgeClasses,
  getStatusBadgeMeta,
  isSafeHttpUrl,
} from "../utils/formatters";

function ConfidenceBadge({ confidence }) {
  return (
    <span
      className={`inline-flex items-center px-2 py-0.5 rounded border text-[11px] font-medium ${getConfidenceBadgeClasses(
        confidence
      )}`}
    >
      {confidence || "Unknown"} Confidence
    </span>
  );
}

function SalaryRangePlot({ compensation }) {
  const {
    minimum_observation: minVal,
    p25,
    median,
    p75,
    maximum_observation: maxVal,
    reporting_currency: currency,
    salary_period: period,
  } = compensation;

  if (
    median === null ||
    median === undefined ||
    p25 === null ||
    p25 === undefined ||
    p75 === null ||
    p75 === undefined
  ) {
    return null;
  }

  const lowBound = minVal !== null && minVal !== undefined ? Number(minVal) : Number(p25);
  const highBound = maxVal !== null && maxVal !== undefined ? Number(maxVal) : Number(p75);
  const span = highBound - lowBound;
  const pct = (val) => {
    if (span <= 0) return 50;
    const raw = ((Number(val) - lowBound) / span) * 100;
    return Math.max(0, Math.min(100, raw));
  };

  const p25Pct = pct(p25);
  const medianPct = pct(median);
  const p75Pct = pct(p75);
  const boxWidth = Math.max(2, p75Pct - p25Pct);

  return (
    <div className="rounded-lg bg-navy-950/90 border border-slate-800 p-4 space-y-3">
      <div className="flex items-center justify-between text-xs text-slate-400">
        <span>Observed Disclosed Salary Distribution (Min / P25 / Median / P75 / Max)</span>
        <span className="font-mono text-slate-300">
          {currency || "Unknown"} / {period || "annual"}
        </span>
      </div>

      <div className="relative h-12 flex items-center">
        {/* Min-to-max whisker line */}
        <div className="w-full h-1 bg-slate-700 rounded-full relative">
          {/* IQR Box (P25 to P75) */}
          <div
            className="absolute top-1/2 -translate-y-1/2 h-6 bg-indigo-500/35 border border-indigo-400 rounded"
            style={{
              left: `${p25Pct}%`,
              width: `${boxWidth}%`,
            }}
            title={`IQR: ${formatCompactCurrency(p25, currency)} – ${formatCompactCurrency(
              p75,
              currency
            )}`}
          />
          {/* Median marker */}
          <div
            className="absolute top-1/2 -translate-y-1/2 w-1 h-8 bg-emerald-400 rounded shadow"
            style={{ left: `calc(${medianPct}% - 2px)` }}
            title={`Median: ${formatCompactCurrency(median, currency)}`}
          />
        </div>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 text-xs">
        <div className="rounded bg-slate-900/80 border border-slate-800 px-2.5 py-1.5">
          <div className="text-slate-400 text-[11px]">Min</div>
          <div className="font-mono text-slate-200 mt-0.5">
            {formatCompactCurrency(lowBound, currency)}
          </div>
        </div>
        <div className="rounded bg-slate-900/80 border border-slate-800 px-2.5 py-1.5">
          <div className="text-slate-400 text-[11px]">P25</div>
          <div className="font-mono text-indigo-300 mt-0.5">
            {formatCompactCurrency(p25, currency)}
          </div>
        </div>
        <div className="rounded bg-emerald-500/10 border border-emerald-500/30 px-2.5 py-1.5">
          <div className="text-emerald-300 text-[11px]">Median</div>
          <div className="font-mono text-emerald-200 font-semibold mt-0.5">
            {formatCompactCurrency(median, currency)}
          </div>
        </div>
        <div className="rounded bg-slate-900/80 border border-slate-800 px-2.5 py-1.5">
          <div className="text-slate-400 text-[11px]">P75</div>
          <div className="font-mono text-indigo-300 mt-0.5">
            {formatCompactCurrency(p75, currency)}
          </div>
        </div>
        <div className="rounded bg-slate-900/80 border border-slate-800 px-2.5 py-1.5">
          <div className="text-slate-400 text-[11px]">Max</div>
          <div className="font-mono text-slate-200 mt-0.5">
            {formatCompactCurrency(highBound, currency)}
          </div>
        </div>
      </div>
    </div>
  );
}

function CollapsibleRunNotes({ runNotes }) {
  const [openSection, setOpenSection] = useState(null);
  if (!runNotes) return null;

  const sections = [
    {
      id: "queries",
      title: `Executed Search Queries (${runNotes.executed_search_queries?.length || 0})`,
      content: runNotes.executed_search_queries,
    },
    {
      id: "plan",
      title: "Search Plan & Tool Call Summary",
      content: {
        search_plan: runNotes.search_plan,
        tool_call_summary: runNotes.tool_call_summary,
        api_execution_summary: runNotes.api_execution_summary,
      },
    },
    {
      id: "clarifications",
      title: `Clarification History & Requirements (${
        runNotes.clarification_history?.length || 0
      } rounds)`,
      content: {
        original_request: runNotes.original_request,
        validated_requirements: runNotes.validated_requirements,
        clarification_history: runNotes.clarification_history,
        assumptions: runNotes.assumptions,
      },
    },
    {
      id: "limitations",
      title: `Warnings, Limitations & Errors (${
        (runNotes.warnings?.length || 0) +
        (runNotes.limitations?.length || 0) +
        (runNotes.errors?.length || 0)
      })`,
      content: {
        warnings: runNotes.warnings,
        limitations: runNotes.limitations,
        errors: runNotes.errors,
        target_coverage: runNotes.target_coverage,
        salary_coverage: runNotes.salary_coverage,
      },
    },
  ];

  if (runNotes.llm_usage && Object.keys(runNotes.llm_usage).length > 0) {
    sections.push({
      id: "gemini_usage",
      title: `Gemini Usage & Budget (${runNotes.llm_usage.logical_operations ?? 0} logical ops / ${runNotes.llm_usage.provider_attempts ?? 0} attempts)`,
      content: runNotes.llm_usage,
    });
  }

  return (
    <section className="rounded-xl bg-navy-900 border border-slate-800/90 p-5 space-y-3">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
        <h2 className="text-base font-semibold text-slate-100">
          Run Notes &amp; Technical Audit Trail
        </h2>
        <div className="flex flex-wrap gap-2 text-xs font-mono text-slate-400">
          <span>Broadening: {runNotes.broadening_attempts}</span>
          <span>•</span>
          <span>Relevant: {runNotes.relevant_posting_count}</span>
          <span>•</span>
          <span>Analysed: {runNotes.analysed_posting_count}</span>
        </div>
      </div>

      <div className="space-y-2">
        {sections.map((section) => {
          const isOpen = openSection === section.id;
          return (
            <div
              key={section.id}
              className="rounded-lg bg-navy-950/80 border border-slate-800 overflow-hidden"
            >
              <button
                type="button"
                onClick={() => setOpenSection(isOpen ? null : section.id)}
                className="w-full px-4 py-2.5 flex items-center justify-between text-xs font-medium text-slate-200 hover:bg-slate-800/40 transition-colors"
              >
                <span>{section.title}</span>
                {isOpen ? (
                  <ChevronUp className="h-4 w-4 text-slate-400" />
                ) : (
                  <ChevronDown className="h-4 w-4 text-slate-400" />
                )}
              </button>
              {isOpen && (
                <pre className="px-4 py-3 text-[11px] font-mono text-slate-300 bg-navy-950 border-t border-slate-800 overflow-x-auto max-h-80">
                  {JSON.stringify(section.content, null, 2)}
                </pre>
              )}
            </div>
          );
        })}
      </div>
    </section>
  );
}

export default function MarketReportDashboard({
  report,
  activeThreadId,
  activeSample,
  isExporting,
  onExportReport,
}) {
  if (!report) return null;

  const {
    metadata,
    executive_summary: executiveSummary,
    hiring_demand: demand,
    compensation,
    in_demand_skills: skills,
    broader_market_context: broaderContext,
    key_insights: keyInsights = [],
    hiring_recommendations: recommendations,
    hiring_outlook: outlook,
    representative_evidence: evidence = [],
    run_notes: runNotes,
  } = report;

  const counts = runNotes?.retrieved_posting_counts || {};
  const duplicatesRemoved = counts.duplicates ?? counts.duplicate ?? 0;
  const unverifiedMatches =
    counts.unverified_constraints ?? broaderContext?.unverified_match_count ?? 0;
  const excludedCount = counts.irrelevant ?? 0;
  const invalidCount = counts.invalid ?? 0;

  const partialReasons = [];
  if ((demand?.unique_retrieved_count ?? 0) === 0) {
    partialReasons.push("No job postings were retrieved from Adzuna.");
  } else if ((demand?.relevant_posting_count ?? 0) === 0) {
    partialReasons.push(
      unverifiedMatches > 0
        ? `No confirmed constraint matches (0 confirmed; ${unverifiedMatches} broader role/location match(es) lacked explicit constraint details).`
        : "No postings matched all requested core role, location, and constraint rules."
    );
  }
  if ((compensation?.usable_disclosed_salary_count ?? 0) === 0) {
    partialReasons.push("Insufficient employer-disclosed salary data.");
  }
  if (skills?.extraction_method === "unavailable") {
    partialReasons.push("Skill extraction unavailable (see provider/budget caveats).");
  } else if ((skills?.analysis_coverage ?? 1) < 1 && (demand?.relevant_posting_count ?? 0) > 0) {
    partialReasons.push(
      `Incomplete skill analysis (${skills?.successfully_analysed_postings ?? 0}/${skills?.total_relevant_postings ?? 0} postings analysed).`
    );
  }
  (runNotes?.warnings || []).forEach((w) => {
    const low = String(w).toLowerCase();
    if (low.includes("quota") || low.includes("budget") || low.includes("temporarily unavailable")) {
      partialReasons.push(String(w));
    }
  });

  const reqs = metadata?.validated_requirements || {};
  const statusMeta = getStatusBadgeMeta(metadata?.report_status);
  const canDownloadExport = Boolean(activeThreadId || activeSample?.sample_id);

  const recencyData = [
    { window: "Last 7 Days", count: demand?.recent_7_days_count ?? 0 },
    { window: "Last 14 Days", count: demand?.recent_14_days_count ?? 0 },
    { window: "Last 30 Days", count: demand?.recent_30_days_count ?? 0 },
  ];
  if (
    demand?.actual_search_window_days > 30 &&
    demand?.recent_60_days_count !== null &&
    demand?.recent_60_days_count !== undefined
  ) {
    recencyData.push({
      window: "Last 60 Days",
      count: demand.recent_60_days_count,
    });
  }

  const topEmployersData = (demand?.top_employers || []).slice(0, 8).map((item) => ({
    name:
      item.employer.length > 26 ? `${item.employer.slice(0, 24)}…` : item.employer,
    fullName: item.employer,
    count: item.posting_count,
  }));

  const skillsData = (skills?.ranked_skill_metrics || [])
    .slice(0, 12)
    .map((item) => ({
      name: item.canonical_skill,
      percentage: Number(((item.frequency || 0) * 100).toFixed(1)),
      count: item.supporting_posting_count,
      denominator: item.analysed_posting_denominator,
      confidence: item.confidence,
    }));

  const outlookTone =
    outlook?.classification === "Favourable"
      ? "bg-emerald-500/15 text-emerald-300 border-emerald-500/30"
      : outlook?.classification === "Competitive"
      ? "bg-amber-500/15 text-amber-300 border-amber-500/30"
      : "bg-rose-500/15 text-rose-300 border-rose-500/30";

  return (
    <div className="space-y-6">
      {/* Sample Banner if applicable */}
      {activeSample && (
        <div className="rounded-xl bg-amber-500/10 border border-amber-500/30 px-4 py-3 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 text-xs text-amber-200">
          <div>
            <strong>Saved Sample Report:</strong> Viewing previously validated output for{" "}
            <span className="font-semibold">{activeSample.title}</span>. No live API calls were made.
          </div>
          <span className="font-mono text-amber-300 shrink-0">
            Sample ID: {activeSample.sample_id}
          </span>
        </div>
      )}

      {/* Report Header & Download Actions */}
      <section className="rounded-xl bg-navy-900 border border-slate-800/90 p-5 sm:p-6 space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-start lg:justify-between gap-4">
          <div className="space-y-2">
            <div className="flex flex-wrap items-center gap-2">
              <span
                className={`inline-flex items-center px-2.5 py-0.5 rounded border text-xs font-medium ${statusMeta.classes}`}
              >
                {statusMeta.label}
              </span>
              <span className="text-xs text-slate-400 font-mono">
                {metadata?.report_id}
              </span>
            </div>

            <h1 className="text-xl sm:text-2xl font-bold text-slate-50 tracking-tight break-words">
              {reqs.role || "Talent Market Report"}
              {reqs.location ? ` — ${reqs.location}` : ""}
            </h1>

            <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 text-xs text-slate-300">
              {reqs.location && (
                <span className="inline-flex items-center gap-1.5">
                  <MapPin className="h-3.5 w-3.5 text-indigo-400" />
                  {reqs.location}
                  {reqs.country_code ? ` (${reqs.country_code.toUpperCase()})` : ""}
                </span>
              )}
              {reqs.seniority && (
                <span className="inline-flex items-center gap-1.5">
                  <Briefcase className="h-3.5 w-3.5 text-indigo-400" />
                  Seniority: {reqs.seniority}
                </span>
              )}
              {reqs.work_mode && (
                <span className="inline-flex items-center gap-1.5">
                  <Compass className="h-3.5 w-3.5 text-indigo-400" />
                  Work Mode: {reqs.work_mode}
                </span>
              )}
              <span className="inline-flex items-center gap-1.5">
                <Calendar className="h-3.5 w-3.5 text-indigo-400" />
                Window: {metadata?.observation_window_days} days
              </span>
              <span className="text-slate-400">
                Source: {metadata?.data_source || "Adzuna Jobs API"}
              </span>
              <span className="text-slate-400">
                Generated: {formatTimestamp(metadata?.generated_at)}
              </span>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 shrink-0">
            <button
              type="button"
              disabled={!canDownloadExport || isExporting}
              onClick={() => onExportReport("json")}
              title={
                canDownloadExport
                  ? activeSample
                    ? "Download saved sample report as JSON"
                    : "Download validated report as JSON"
                  : "Report download unavailable"
              }
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-45 disabled:cursor-not-allowed border border-slate-700 text-xs font-medium text-slate-100 transition-colors"
            >
              <Download className="h-3.5 w-3.5 text-indigo-400" />
              <span>Download JSON</span>
            </button>
            <button
              type="button"
              disabled={!canDownloadExport || isExporting}
              onClick={() => onExportReport("markdown")}
              title={
                canDownloadExport
                  ? activeSample
                    ? "Download saved sample report as Markdown"
                    : "Download formatted executive brief as Markdown"
                  : "Report download unavailable"
              }
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:bg-slate-800 disabled:text-slate-500 disabled:cursor-not-allowed text-xs font-medium text-white transition-colors"
            >
              <FileText className="h-3.5 w-3.5" />
              <span>Download Markdown</span>
            </button>
          </div>
        </div>

        {/* Executive Summary */}
        <div className="rounded-lg bg-navy-950/90 border border-slate-800 p-4">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-indigo-300 mb-1.5">
            Executive Summary
          </div>
          <p className="text-sm text-slate-200 leading-relaxed">{executiveSummary}</p>
        </div>

        {/* Report limitations banner when report_ready_with_limitations */}
        {metadata?.report_status === "report_ready_with_limitations" && (
          <div className="rounded-lg bg-amber-500/10 border border-amber-500/30 px-4 py-3 space-y-1 text-xs text-amber-200">
            <div className="flex items-start gap-2.5 font-medium">
              <AlertTriangle className="h-4 w-4 text-amber-400 shrink-0 mt-0.5" />
              <span>
                Completed with analytical or retrieval limitations. Missing values are explicitly marked Unavailable rather than zero.
              </span>
            </div>
            {partialReasons.length > 0 && (
              <ul className="list-disc pl-8 space-y-0.5 text-[11px] text-amber-200/90">
                {partialReasons.slice(0, 5).map((reason, idx) => (
                  <li key={idx}>{reason}</li>
                ))}
              </ul>
            )}
          </div>
        )}
      </section>

      {/* KPI Summary Cards */}
      <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="rounded-xl bg-navy-900 border border-slate-800/90 p-4 space-y-1.5">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Confirmed Relevant</span>
            <Target className="h-4 w-4 text-indigo-400" />
          </div>
          <div className="text-2xl font-bold font-mono text-slate-50">
            {formatInteger(demand?.relevant_posting_count)}
          </div>
          <div className="text-xs text-slate-400">
            {formatInteger(demand?.unique_retrieved_count)} unique retained (
            {formatInteger(demand?.raw_retrieved_count)} raw)
          </div>
        </div>

        <div className="rounded-xl bg-navy-900 border border-slate-800/90 p-4 space-y-1.5">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Identifiable Employers</span>
            <Building2 className="h-4 w-4 text-emerald-400" />
          </div>
          <div className="text-2xl font-bold font-mono text-slate-50">
            {formatInteger(demand?.distinct_identifiable_employers)}
          </div>
          <div className="text-xs text-slate-400">
            Unknown employer in {formatInteger(demand?.unknown_employer_count)} postings
          </div>
        </div>

        <div className="rounded-xl bg-navy-900 border border-slate-800/90 p-4 space-y-1.5">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Median Disclosed Salary</span>
            <DollarSign className="h-4 w-4 text-amber-400" />
          </div>
          <div className="text-xl font-bold font-mono text-slate-50 truncate">
            {formatCurrencyValue(
              compensation?.median,
              compensation?.reporting_currency,
              compensation?.salary_period
            )}
          </div>
          <div className="text-xs text-slate-400">
            {compensation?.usable_disclosed_salary_count || 0} usable disclosed (
            {formatPercent(compensation?.usable_salary_coverage)} coverage)
          </div>
        </div>

        <div className="rounded-xl bg-navy-900 border border-slate-800/90 p-4 space-y-1.5">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Skill Analysis Coverage</span>
            <BarChart3 className="h-4 w-4 text-indigo-400" />
          </div>
          <div className="text-2xl font-bold font-mono text-slate-50">
            {skills?.extraction_method === "unavailable"
              ? "Unavailable"
              : formatPercent(skills?.analysis_coverage)}
          </div>
          <div className="text-xs text-slate-400">
            {formatInteger(skills?.successfully_analysed_postings)} /{" "}
            {formatInteger(skills?.total_relevant_postings)} postings analysed
          </div>
        </div>
      </section>

      {/* Demand + Top Employers */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Hiring Demand & Cumulative Recency */}
        <section className="rounded-xl bg-navy-900 border border-slate-800/90 p-5 space-y-4">
          <div className="flex items-start justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-slate-100">
                Hiring Demand &amp; Cumulative Recency
              </h2>
              <p className="text-xs text-slate-400 mt-0.5">
                Recency buckets are cumulative windows (non-exclusive) from UTC observation time.
              </p>
            </div>
            <ConfidenceBadge confidence={demand?.confidence} />
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 text-xs">
            <div className="rounded-lg bg-navy-950/80 border border-slate-800 p-3">
              <div className="text-slate-400">Target / Min</div>
              <div className="font-mono text-slate-100 mt-1">
                {demand?.target_postings} / {demand?.minimum_postings}
              </div>
              <div className="text-[11px] text-slate-400 mt-0.5">
                {demand?.target_reached
                  ? "Target reached"
                  : demand?.minimum_reached
                  ? "Minimum reached"
                  : "Below minimum"}
              </div>
            </div>
            <div className="rounded-lg bg-navy-950/80 border border-slate-800 p-3">
              <div className="text-slate-400">Evidence Classification</div>
              <div className="font-mono text-slate-100 mt-1">
                {demand?.relevant_posting_count} confirmed
              </div>
              <div className="text-[11px] text-slate-400 mt-0.5">
                {unverifiedMatches} unverified / {excludedCount} excluded
              </div>
            </div>
            <div className="rounded-lg bg-navy-950/80 border border-slate-800 p-3">
              <div className="text-slate-400">Reconciliation</div>
              <div className="font-mono text-slate-100 mt-1">
                {duplicatesRemoved} duplicates
              </div>
              <div className="text-[11px] text-slate-400 mt-0.5">
                {invalidCount} invalid • {formatInteger(skills?.successfully_analysed_postings ?? 0)} analysed
              </div>
            </div>
          </div>

          <div className="h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={recencyData}
                margin={{ top: 8, right: 12, left: -12, bottom: 0 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis
                  dataKey="window"
                  tick={{ fill: "#94a3b8", fontSize: 11 }}
                  axisLine={{ stroke: "#334155" }}
                />
                <YAxis
                  tick={{ fill: "#94a3b8", fontSize: 11 }}
                  axisLine={{ stroke: "#334155" }}
                  allowDecimals={false}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0b1120",
                    borderColor: "#334155",
                    borderRadius: "8px",
                    fontSize: "12px",
                  }}
                />
                <Bar dataKey="count" name="Cumulative Postings" fill="#6366f1" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>

          {demand?.confidence_rationale && (
            <p className="text-xs text-slate-400 leading-relaxed">
              {demand.confidence_rationale}
            </p>
          )}
        </section>

        {/* Top Hiring Employers */}
        <section className="rounded-xl bg-navy-900 border border-slate-800/90 p-5 space-y-4">
          <div className="flex items-start justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-slate-100">
                Top Observed Employers
              </h2>
              <p className="text-xs text-slate-400 mt-0.5">
                Ranked by unique relevant postings observed in the sample.
              </p>
            </div>
            <span className="text-xs font-mono text-slate-400">
              {demand?.distinct_identifiable_employers || 0} total
            </span>
          </div>

          {topEmployersData.length === 0 ? (
            <div className="rounded-lg bg-navy-950/70 border border-slate-800 p-6 text-center text-xs text-slate-400">
              No identifiable employer names were returned in the relevant postings.
            </div>
          ) : (
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={topEmployersData}
                  layout="vertical"
                  margin={{ top: 4, right: 20, left: 10, bottom: 4 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
                  <XAxis
                    type="number"
                    allowDecimals={false}
                    tick={{ fill: "#94a3b8", fontSize: 11 }}
                    axisLine={{ stroke: "#334155" }}
                  />
                  <YAxis
                    type="category"
                    dataKey="name"
                    width={150}
                    tick={{ fill: "#cbd5e1", fontSize: 11 }}
                    axisLine={{ stroke: "#334155" }}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0b1120",
                      borderColor: "#334155",
                      borderRadius: "8px",
                      fontSize: "12px",
                    }}
                    formatter={(value, _name, props) => [
                      `${value} postings`,
                      props?.payload?.fullName || "Employer",
                    ]}
                  />
                  <Bar dataKey="count" fill="#10b981" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </section>
      </div>

      {/* Compensation Intelligence */}
      <section className="rounded-xl bg-navy-900 border border-slate-800/90 p-5 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-100">
              Compensation Intelligence
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Calculated strictly from employer-disclosed, non-predicted salaries.
            </p>
          </div>
          <ConfidenceBadge confidence={compensation?.confidence} />
        </div>

        {compensation?.usable_disclosed_salary_count > 0 ? (
          <SalaryRangePlot compensation={compensation} />
        ) : (
          <div className="rounded-lg bg-navy-950/80 border border-slate-800 p-5 text-xs text-slate-300">
            No usable employer-disclosed salaries were available for statistical percentiles. Predicted and missing salary entries are excluded from compensation statistics.
          </div>
        )}

        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5 text-xs">
          <div className="rounded-lg bg-navy-950/70 border border-slate-800 p-3">
            <div className="text-slate-400">Usable Disclosed</div>
            <div className="font-mono text-slate-100 mt-1">
              {compensation?.usable_disclosed_salary_count ?? 0} /{" "}
              {compensation?.total_relevant_postings ?? 0}
            </div>
          </div>
          <div className="rounded-lg bg-navy-950/70 border border-slate-800 p-3">
            <div className="text-slate-400">Disclosed Coverage</div>
            <div className="font-mono text-slate-100 mt-1">
              {formatPercent(compensation?.disclosure_coverage)}
            </div>
          </div>
          <div className="rounded-lg bg-navy-950/70 border border-slate-800 p-3">
            <div className="text-slate-400">Usable Coverage</div>
            <div className="font-mono text-slate-100 mt-1">
              {formatPercent(compensation?.usable_salary_coverage)}
            </div>
          </div>
          <div className="rounded-lg bg-navy-950/70 border border-slate-800 p-3">
            <div className="text-slate-400">Predicted Excluded</div>
            <div className="font-mono text-amber-300 mt-1">
              {compensation?.predicted_salary_count ?? 0}
            </div>
          </div>
          <div className="rounded-lg bg-navy-950/70 border border-slate-800 p-3">
            <div className="text-slate-400">Missing Salary</div>
            <div className="font-mono text-slate-300 mt-1">
              {compensation?.missing_salary_count ?? 0}
            </div>
          </div>
          <div className="rounded-lg bg-navy-950/70 border border-slate-800 p-3">
            <div className="text-slate-400">Invalid / Incompatible</div>
            <div className="font-mono text-slate-300 mt-1">
              {compensation?.invalid_or_incompatible_salary_count ?? 0}
            </div>
          </div>
        </div>

        {compensation?.limitations && compensation.limitations.length > 0 && (
          <ul className="text-xs text-amber-200/90 space-y-1 list-disc pl-4">
            {compensation.limitations.map((item, idx) => (
              <li key={idx}>{item}</li>
            ))}
          </ul>
        )}
      </section>

      {/* In-Demand Skills */}
      <section className="rounded-xl bg-navy-900 border border-slate-800/90 p-5 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-100">
              In-Demand Skills
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Frequency across {formatInteger(skills?.successfully_analysed_postings)} analysed postings (
              {skills?.extraction_method === "unavailable"
                ? "skill analysis unavailable"
                : `${formatPercent(skills?.analysis_coverage)} overall coverage`}
              ).
            </p>
          </div>
        </div>

          {skills?.extraction_method === "unavailable" || skillsData.length === 0 ? (
          <div className="rounded-lg bg-amber-500/10 border border-amber-500/30 p-4 space-y-2 text-xs text-amber-200">
            <div className="font-semibold">
              Skill Extraction Unavailable for This Run
            </div>
            {(skills?.limitations || []).map((lim, idx) => (
              <p key={idx}>{lim}</p>
            ))}
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-5 items-start">
            <div className="lg:col-span-2 h-80 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={skillsData}
                  layout="vertical"
                  margin={{ top: 4, right: 24, left: 10, bottom: 4 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
                  <XAxis
                    type="number"
                    domain={[0, 100]}
                    unit="%"
                    tick={{ fill: "#94a3b8", fontSize: 11 }}
                    axisLine={{ stroke: "#334155" }}
                  />
                  <YAxis
                    type="category"
                    dataKey="name"
                    width={130}
                    tick={{ fill: "#cbd5e1", fontSize: 11 }}
                    axisLine={{ stroke: "#334155" }}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0b1120",
                      borderColor: "#334155",
                      borderRadius: "8px",
                      fontSize: "12px",
                    }}
                    formatter={(value, _name, props) => [
                      `${value}% (${props.payload.count}/${props.payload.denominator} postings)`,
                      props.payload.name,
                    ]}
                  />
                  <Bar dataKey="percentage" radius={[0, 4, 4, 0]}>
                    {skillsData.map((entry, idx) => (
                      <Cell
                        key={`cell-${idx}`}
                        fill={idx < 3 ? "#6366f1" : "#3b82f6"}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="space-y-2 max-h-80 overflow-y-auto pr-1">
              {skillsData.map((skill) => (
                <div
                  key={skill.name}
                  className="rounded-lg bg-navy-950/80 border border-slate-800 px-3 py-2 flex items-center justify-between gap-2 text-xs"
                >
                  <div>
                    <div className="font-medium text-slate-200">{skill.name}</div>
                    <div className="text-[11px] text-slate-400 font-mono">
                      {skill.count}/{skill.denominator} postings ({skill.percentage}%)
                    </div>
                  </div>
                  <ConfidenceBadge confidence={skill.confidence} />
                </div>
              ))}
            </div>
          </div>
        )}
      </section>

      {/* Broader Market Context (Separately Labelled Unverified Constraints) */}
      {broaderContext && (
        <section className="rounded-xl bg-amber-950/15 border border-amber-500/35 p-5 space-y-3">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-amber-200">
                Broader Market Context (Unverified Constraints)
              </h2>
              <p className="text-xs text-slate-300 mt-0.5">
                Separate population of role/location matches missing explicit seniority or work-mode disclosures — never merged into primary confirmed metrics.
              </p>
            </div>
            <span className="px-2.5 py-1 rounded border border-amber-500/30 bg-amber-500/10 text-xs font-mono text-amber-200 shrink-0">
              {broaderContext.unverified_match_count} unverified match(es)
            </span>
          </div>

          <p className="text-xs sm:text-sm text-slate-200 leading-relaxed">
            {broaderContext.note}
          </p>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 text-xs">
            <div className="rounded-lg bg-navy-950/75 border border-slate-800 p-3">
              <div className="text-slate-400">Broader Employers</div>
              <div className="font-mono text-slate-100 mt-1">
                {formatInteger(broaderContext.distinct_employers)}
              </div>
            </div>
            <div className="rounded-lg bg-navy-950/75 border border-slate-800 p-3">
              <div className="text-slate-400">Explicit Conflicts Excluded</div>
              <div className="font-mono text-rose-300 mt-1">
                {formatInteger(broaderContext.explicit_conflict_count)}
              </div>
            </div>
            <div className="rounded-lg bg-navy-950/75 border border-slate-800 p-3">
              <div className="text-slate-400">Broader Median Salary</div>
              <div className="font-mono text-slate-100 mt-1">
                {broaderContext.median_salary !== null && broaderContext.median_salary !== undefined
                  ? formatCurrencyValue(
                      broaderContext.median_salary,
                      broaderContext.reporting_currency,
                      broaderContext.salary_period
                    )
                  : "Unavailable"}
              </div>
            </div>
          </div>
        </section>
      )}

      {/* Recommendations + Hiring Outlook */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <section className="lg:col-span-2 rounded-xl bg-navy-900 border border-slate-800/90 p-5 space-y-4">
          <div className="flex items-center gap-2">
            <Award className="h-4 w-4 text-indigo-400" />
            <h2 className="text-base font-semibold text-slate-100">
              Hiring Recommendations
            </h2>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div className="rounded-lg bg-navy-950/80 border border-slate-800 p-4 space-y-1.5">
              <div className="text-xs text-slate-400">Suggested Job Title</div>
              <div className="text-sm font-semibold text-slate-100">
                {recommendations?.suggested_job_title || reqs.role}
              </div>
              <p className="text-xs text-slate-400 leading-relaxed">
                {recommendations?.suggested_title_rationale}
              </p>
            </div>

            <div className="rounded-lg bg-navy-950/80 border border-slate-800 p-4 space-y-1.5">
              <div className="text-xs text-slate-400">Recommended Salary Band</div>
              {recommendations?.salary_band?.status === "unavailable" ? (
                <div className="text-sm font-semibold text-amber-300">Unavailable</div>
              ) : (
                <div className="text-sm font-semibold font-mono text-emerald-300">
                  {formatCompactCurrency(
                    recommendations?.salary_band?.recommended_min,
                    recommendations?.salary_band?.currency
                  )}{" "}
                  –{" "}
                  {formatCompactCurrency(
                    recommendations?.salary_band?.recommended_max,
                    recommendations?.salary_band?.currency
                  )}
                  {recommendations?.salary_band?.period
                    ? ` / ${recommendations.salary_band.period}`
                    : ""}
                </div>
              )}
              <p className="text-xs text-slate-400 leading-relaxed">
                {recommendations?.salary_band?.rationale}
              </p>
            </div>
          </div>

          <div className="rounded-lg bg-navy-950/80 border border-slate-800 p-4 space-y-2">
            <div className="text-xs text-slate-400">Priority Skills</div>
            {recommendations?.priority_skills?.length > 0 ? (
              <div className="flex flex-wrap gap-1.5">
                {recommendations.priority_skills.map((skill) => (
                  <span
                    key={skill}
                    className="px-2.5 py-1 rounded-md bg-indigo-500/15 border border-indigo-500/30 text-xs font-medium text-indigo-200"
                  >
                    {skill}
                  </span>
                ))}
              </div>
            ) : (
              <div className="text-xs text-amber-300">
                {demand?.relevant_posting_count === 0
                  ? "Priority skills unavailable (no postings confirmed all requested constraints)."
                  : "Priority skills unavailable due to missing skill extraction coverage."}
              </div>
            )}
            <p className="text-xs text-slate-400 leading-relaxed">
              {recommendations?.priority_skills_rationale}
            </p>
          </div>
        </section>

        {/* Hiring Outlook */}
        <section className="rounded-xl bg-navy-900 border border-slate-800/90 p-5 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-base font-semibold text-slate-100">
              Hiring Outlook
            </h2>
            <ConfidenceBadge confidence={outlook?.confidence} />
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <span
              className={`px-3 py-1 rounded-lg border text-sm font-semibold ${outlookTone}`}
            >
              {outlook?.classification || "Competitive"}
            </span>
            {outlook?.is_provisional && (
              <span className="px-2 py-0.5 rounded bg-amber-500/15 border border-amber-500/35 text-[11px] font-medium text-amber-200">
                {outlook?.supporting_posting_count === 0
                  ? "Provisional — Not Established by Confirmed Evidence"
                  : "Provisional"}
              </span>
            )}
          </div>

          <p className="text-xs text-slate-300 leading-relaxed">
            {outlook?.rationale}
          </p>

          <div className="rounded-lg bg-navy-950/80 border border-slate-800 p-3 text-[11px] text-slate-400 leading-relaxed">
            Directional assessment based strictly on observed job advertisements — not a measured prediction of candidate supply or time-to-fill.
          </div>

          {outlook?.limitations?.length > 0 && (
            <ul className="text-[11px] text-amber-200/90 space-y-1 list-disc pl-4">
              {outlook.limitations.map((lim, i) => (
                <li key={i}>{lim}</li>
              ))}
            </ul>
          )}
        </section>
      </div>

      {/* Key Insights */}
      {keyInsights.length > 0 && (
        <section className="rounded-xl bg-navy-900 border border-slate-800/90 p-5 space-y-4">
          <h2 className="text-base font-semibold text-slate-100">
            Evidence-Backed Key Insights
          </h2>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
            {keyInsights.map((insight, index) => (
              <div
                key={index}
                className="rounded-lg bg-navy-950/80 border border-slate-800 p-4 space-y-2"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[11px] uppercase tracking-wider font-semibold text-indigo-300">
                    {insight.category?.replace("_", " ")}
                  </span>
                  <ConfidenceBadge confidence={insight.confidence} />
                </div>
                <p className="text-xs sm:text-sm text-slate-200 leading-relaxed">
                  {insight.insight_text}
                </p>
                <div className="text-[11px] text-slate-400 font-mono">
                  Support: {insight.supporting_posting_count} postings
                  {insight.metric_references?.length > 0
                    ? ` • Refs: ${insight.metric_references.join(", ")}`
                    : ""}
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Representative Evidence & Threshold Methodology */}
      <section className="rounded-xl bg-navy-900 border border-slate-800/90 p-5 space-y-4">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <ShieldCheck className="h-4 w-4 text-emerald-400" />
            <h2 className="text-base font-semibold text-slate-100">
              Representative Evidence Links
            </h2>
          </div>
          <span className="text-xs text-slate-400">
            Verified Adzuna source records ({evidence.length} shown)
          </span>
        </div>

        {evidence.length === 0 ? (
          <p className="text-xs text-slate-400">
            No representative evidence records are attached to this report.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-2 pr-3 font-medium">Posting ID</th>
                  <th className="py-2 pr-3 font-medium">Job Title</th>
                  <th className="py-2 pr-3 font-medium">Employer</th>
                  <th className="py-2 pr-3 font-medium">Location</th>
                  <th className="py-2 font-medium text-right">Source Link</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {evidence.map((row) => (
                  <tr key={row.posting_id} className="hover:bg-slate-800/30">
                    <td className="py-2.5 pr-3 font-mono text-slate-400">
                      {row.posting_id}
                    </td>
                    <td className="py-2.5 pr-3 text-slate-200 font-medium">
                      {row.title || "Untitled"}
                    </td>
                    <td className="py-2.5 pr-3 text-slate-300">
                      {row.company || "Unknown"}
                    </td>
                    <td className="py-2.5 pr-3 text-slate-400">
                      {row.location || "Unspecified"}
                    </td>
                    <td className="py-2.5 text-right">
                      {isSafeHttpUrl(row.redirect_url) ? (
                        <a
                          href={row.redirect_url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="inline-flex items-center gap-1 text-indigo-300 hover:text-indigo-200 underline underline-offset-2"
                        >
                          <span>View Posting</span>
                          <ExternalLink className="h-3 w-3" />
                        </a>
                      ) : (
                        <span className="text-slate-500">No URL</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Run Notes */}
      <CollapsibleRunNotes runNotes={runNotes} />
    </div>
  );
}
