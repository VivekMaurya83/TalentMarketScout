const DEFAULT_API_BASE_URL = "http://localhost:8000";

export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || DEFAULT_API_BASE_URL
).replace(/\/+$/, "");

export class ApiClientError extends Error {
  constructor(message, { status = 0, code = "network_error", detail = "" } = {}) {
    super(message);
    this.name = "ApiClientError";
    this.status = status;
    this.code = code;
    this.detail = detail;
  }
}

async function requestJson(path, { method = "GET", body, signal } = {}) {
  const url = `${API_BASE_URL}${path}`;
  const headers = {};
  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
  }

  let response;
  try {
    response = await fetch(url, {
      method,
      headers,
      body: body !== undefined ? JSON.stringify(body) : undefined,
      signal,
    });
  } catch (err) {
    if (err.name === "AbortError") {
      throw err;
    }
    throw new ApiClientError(
      "Unable to reach the Talent Market Scout backend. Confirm FastAPI is running.",
      { status: 0, code: "backend_unavailable" }
    );
  }

  let payload = null;
  const contentType = response.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    try {
      payload = await response.json();
    } catch {
      payload = null;
    }
  }

  if (!response.ok) {
    const message =
      (payload && (payload.detail || payload.message || payload.error)) ||
      `Backend request failed with HTTP ${response.status}.`;
    const code = (payload && payload.error) || `http_${response.status}`;
    throw new ApiClientError(String(message), {
      status: response.status,
      code,
      detail: String(message),
    });
  }

  return payload;
}

export async function fetchHealth(signal) {
  return requestJson("/api/health", { signal });
}

export async function startRun(requestText, signal) {
  return requestJson("/api/runs", {
    method: "POST",
    body: { request: requestText },
    signal,
  });
}

export async function getRunStatus(threadId, signal) {
  return requestJson(`/api/runs/${encodeURIComponent(threadId)}`, { signal });
}

export async function resumeRun(threadId, answers, signal) {
  return requestJson(`/api/runs/${encodeURIComponent(threadId)}/resume`, {
    method: "POST",
    body: { answers },
    signal,
  });
}

export async function getRunReport(threadId, signal) {
  return requestJson(`/api/runs/${encodeURIComponent(threadId)}/report`, { signal });
}

export async function listSamples(signal) {
  return requestJson("/api/samples", { signal });
}

export async function getSampleReport(sampleId, signal) {
  return requestJson(`/api/samples/${encodeURIComponent(sampleId)}`, { signal });
}

function extractFilenameFromDisposition(disposition, fallbackName) {
  if (!disposition) return fallbackName;
  const match = disposition.match(/filename\*?=(?:UTF-8''|")?([^";\n]+)"?/i);
  if (match && match[1]) {
    return match[1].trim();
  }
  return fallbackName;
}

async function downloadAttachment(url, fallbackName) {
  let response;
  try {
    response = await fetch(url);
  } catch {
    throw new ApiClientError(
      "Unable to download report because the backend server is unreachable.",
      { status: 0, code: "backend_unavailable" }
    );
  }

  if (!response.ok) {
    let detail = `Export failed with HTTP ${response.status}.`;
    try {
      const errJson = await response.json();
      detail = errJson.detail || errJson.error || detail;
    } catch {
      // keep fallback detail
    }
    throw new ApiClientError(detail, { status: response.status });
  }

  const blob = await response.blob();
  const filename = extractFilenameFromDisposition(
    response.headers.get("content-disposition"),
    fallbackName
  );
  const objectUrl = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = objectUrl;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(objectUrl);
  return filename;
}

export async function downloadRunExport(threadId, format) {
  const normalizedFormat = format === "markdown" ? "markdown" : "json";
  const ext = normalizedFormat === "markdown" ? "md" : "json";
  const fallbackName = `talent-market-report-${threadId}.${ext}`;
  const url = `${API_BASE_URL}/api/runs/${encodeURIComponent(
    threadId
  )}/export?format=${normalizedFormat}`;
  return downloadAttachment(url, fallbackName);
}

export async function downloadSampleExport(sampleId, format) {
  const normalizedFormat = format === "markdown" ? "markdown" : "json";
  const ext = normalizedFormat === "markdown" ? "md" : "json";
  const fallbackName = `talent-market-sample-${sampleId}.${ext}`;
  const url = `${API_BASE_URL}/api/samples/${encodeURIComponent(
    sampleId
  )}/export?format=${normalizedFormat}`;
  return downloadAttachment(url, fallbackName);
}

export function triggerClientFileDownload(content, filename, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const objectUrl = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = objectUrl;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(objectUrl);
}
