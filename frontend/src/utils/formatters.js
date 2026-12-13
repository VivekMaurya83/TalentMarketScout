/**
 * Formatting helpers for compensation, percentages, timestamps, and status badges.
 * Never returns 0 for unavailable numeric metrics.
 */

export function formatCurrencyValue(value, currency, period) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "Unavailable";
  }
  const numeric = Math.round(Number(value));
  const code = (currency || "").toUpperCase();

  let formattedNumber;
  if (code === "INR") {
    formattedNumber = new Intl.NumberFormat("en-IN", {
      maximumFractionDigits: 0,
    }).format(numeric);
  } else {
    formattedNumber = new Intl.NumberFormat("en-US", {
      maximumFractionDigits: 0,
    }).format(numeric);
  }

  const prefix = code ? `${code} ` : "";
  const suffix = period ? ` / ${period}` : "";
  return `${prefix}${formattedNumber}${suffix}`;
}

export function formatCompactCurrency(value, currency) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "Unavailable";
  }
  const numeric = Math.round(Number(value));
  const code = (currency || "").toUpperCase();
  const locale = code === "INR" ? "en-IN" : "en-US";
  const formattedNumber = new Intl.NumberFormat(locale, {
    maximumFractionDigits: 0,
  }).format(numeric);
  return code ? `${code} ${formattedNumber}` : formattedNumber;
}

export function formatPercent(ratio) {
  if (ratio === null || ratio === undefined || Number.isNaN(Number(ratio))) {
    return "Unavailable";
  }
  return `${(Number(ratio) * 100).toFixed(1)}%`;
}

export function formatInteger(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "Unavailable";
  }
  return new Intl.NumberFormat("en-US").format(Number(value));
}

export function formatTimestamp(isoString) {
  if (!isoString) return "Unavailable";
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) return String(isoString);
  return date.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

export function formatShortTime(isoString) {
  if (!isoString) return "--:--:--";
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) return "--:--:--";
  return date.toLocaleTimeString(undefined, {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

export function getConfidenceBadgeClasses(confidence) {
  switch ((confidence || "").toLowerCase()) {
    case "high":
      return "bg-emerald-500/15 text-emerald-300 border-emerald-500/30";
    case "medium":
      return "bg-amber-500/15 text-amber-300 border-amber-500/30";
    case "low":
      return "bg-rose-500/15 text-rose-300 border-rose-500/30";
    default:
      return "bg-slate-700/40 text-slate-300 border-slate-600/40";
  }
}

export function getStatusBadgeMeta(status) {
  switch (status) {
    case "queued":
      return {
        label: "Queued",
        classes: "bg-indigo-500/15 text-indigo-300 border-indigo-500/30",
      };
    case "running":
      return {
        label: "Running",
        classes: "bg-indigo-500/15 text-indigo-300 border-indigo-500/30",
      };
    case "awaiting_clarification":
      return {
        label: "Awaiting Clarification",
        classes: "bg-amber-500/15 text-amber-300 border-amber-500/30",
      };
    case "completed":
    case "report_ready":
      return {
        label: "Completed",
        classes: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
      };
    case "completed_with_limitations":
    case "report_ready_with_limitations":
      return {
        label: "Completed with Limitations",
        classes: "bg-amber-500/15 text-amber-300 border-amber-500/30",
      };
    case "needs_input":
      return {
        label: "Needs Input",
        classes: "bg-amber-500/15 text-amber-300 border-amber-500/30",
      };
    case "failed":
      return {
        label: "Failed",
        classes: "bg-rose-500/15 text-rose-300 border-rose-500/30",
      };
    default:
      return {
        label: "Idle",
        classes: "bg-slate-800 text-slate-300 border-slate-700",
      };
  }
}

export function isSafeHttpUrl(url) {
  if (!url || typeof url !== "string") return false;
  try {
    const parsed = new URL(url);
    return parsed.protocol === "https:" || parsed.protocol === "http:";
  } catch {
    return false;
  }
}
