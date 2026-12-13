import { useCallback, useEffect, useRef, useState } from "react";
import {
  downloadRunExport,
  downloadSampleExport,
  fetchHealth,
  getRunReport,
  getRunStatus,
  getSampleReport,
  listSamples,
  resumeRun,
  startRun,
} from "../api/client";

const SESSION_THREAD_KEY = "tms_active_thread_id";
const POLL_INTERVAL_MS = 1500;

export function useScoutRun() {
  const [requestInput, setRequestInput] = useState("");
  const [activeThreadId, setActiveThreadId] = useState(() => {
    try {
      return sessionStorage.getItem(SESSION_THREAD_KEY) || null;
    } catch {
      return null;
    }
  });
  const [runStatus, setRunStatus] = useState(null);
  const [report, setReport] = useState(null);
  const [samples, setSamples] = useState([]);
  const [activeSample, setActiveSample] = useState(null);
  const [health, setHealth] = useState({
    state: "checking",
    version: null,
    environment: null,
  });
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [isResuming, setIsResuming] = useState(false);
  const [isLoadingReport, setIsLoadingReport] = useState(false);
  const [isExporting, setIsExporting] = useState(false);
  const [error, setError] = useState(null);
  const [sessionExpiredMessage, setSessionExpiredMessage] = useState(null);

  const pollTimerRef = useRef(null);
  const pollControllerRef = useRef(null);
  const runGenerationRef = useRef(0);
  const inFlightPollRef = useRef(false);
  const loadedReportThreadRef = useRef(null);

  const persistThreadId = useCallback((threadId) => {
    try {
      if (threadId) {
        sessionStorage.setItem(SESSION_THREAD_KEY, threadId);
      } else {
        sessionStorage.removeItem(SESSION_THREAD_KEY);
      }
    } catch {
      // sessionStorage may be blocked in strict environments
    }
  }, []);

  const stopPolling = useCallback(() => {
    if (pollTimerRef.current) {
      clearTimeout(pollTimerRef.current);
      pollTimerRef.current = null;
    }
    if (pollControllerRef.current) {
      pollControllerRef.current.abort();
      pollControllerRef.current = null;
    }
    inFlightPollRef.current = false;
  }, []);

  const checkBackendHealth = useCallback(async () => {
    const controller = new AbortController();
    try {
      const data = await fetchHealth(controller.signal);
      setHealth({
        state: "online",
        version: data.version || "0.5.0",
        environment: data.environment || "development",
      });
    } catch {
      setHealth((prev) => ({
        state: "offline",
        version: prev.version,
        environment: prev.environment,
      }));
    }
  }, []);

  const loadSamplesList = useCallback(async () => {
    try {
      const data = await listSamples();
      if (Array.isArray(data)) {
        setSamples(data);
      }
    } catch {
      // Optional feature; ignore silently if backend is temporarily offline
    }
  }, []);

  const loadReportForThread = useCallback(async (threadId, generation) => {
    if (!threadId || loadedReportThreadRef.current === threadId) {
      return;
    }
    setIsLoadingReport(true);
    try {
      const brief = await getRunReport(threadId);
      if (generation !== runGenerationRef.current) return;
      loadedReportThreadRef.current = threadId;
      setReport(brief);
      setActiveSample(null);
    } catch (err) {
      if (generation !== runGenerationRef.current) return;
      setError(err.message || "Failed to load validated market report.");
    } finally {
      if (generation === runGenerationRef.current) {
        setIsLoadingReport(false);
      }
    }
  }, []);

  const pollOnce = useCallback(
    async (threadId, generation) => {
      if (!threadId || generation !== runGenerationRef.current) return;
      if (inFlightPollRef.current) return;

      inFlightPollRef.current = true;
      const controller = new AbortController();
      pollControllerRef.current = controller;

      try {
        const statusData = await getRunStatus(threadId, controller.signal);
        if (generation !== runGenerationRef.current) return;

        setRunStatus(statusData);
        setSessionExpiredMessage(null);
        setHealth((prev) => ({ ...prev, state: "online" }));

        if (statusData.report_available) {
          loadReportForThread(threadId, generation);
        }

        const shouldContinue =
          statusData.status === "queued" || statusData.status === "running";

        if (shouldContinue && generation === runGenerationRef.current) {
          pollTimerRef.current = setTimeout(() => {
            pollOnce(threadId, generation);
          }, POLL_INTERVAL_MS);
        }
      } catch (err) {
        if (err.name === "AbortError") return;
        if (generation !== runGenerationRef.current) return;

        if (err.status === 404) {
          stopPolling();
          persistThreadId(null);
          setActiveThreadId(null);
          setRunStatus(null);
          setSessionExpiredMessage(
            "Previous session expired because the backend restarted or the thread is no longer in memory."
          );
        } else {
          setError(err.message || "Unable to fetch run status from backend.");
          if (err.status === 0) {
            setHealth((prev) => ({ ...prev, state: "offline" }));
          }
        }
      } finally {
        inFlightPollRef.current = false;
      }
    },
    [loadReportForThread, persistThreadId, stopPolling]
  );

  // Initial health check, sample list fetch, and sessionStorage thread recovery.
  useEffect(() => {
    checkBackendHealth();
    loadSamplesList();
    const healthInterval = setInterval(checkBackendHealth, 15000);

    const savedThread = activeThreadId;
    if (savedThread) {
      const generation = ++runGenerationRef.current;
      pollOnce(savedThread, generation);
    }

    return () => {
      clearInterval(healthInterval);
      stopPolling();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const submitAnalysis = useCallback(
    async (explicitPrompt) => {
      const prompt = (explicitPrompt !== undefined ? explicitPrompt : requestInput).trim();
      if (!prompt) {
        setError("Please enter a hiring request with at least a role and location.");
        return null;
      }
      if (isSubmitting) return null;

      stopPolling();
      const generation = ++runGenerationRef.current;
      loadedReportThreadRef.current = null;
      setIsSubmitting(true);
      setError(null);
      setSessionExpiredMessage(null);
      setActiveSample(null);
      setReport(null);
      setRunStatus(null);

      try {
        const started = await startRun(prompt);
        if (generation !== runGenerationRef.current) return null;

        setActiveThreadId(started.thread_id);
        persistThreadId(started.thread_id);
        setRunStatus({
          thread_id: started.thread_id,
          original_request: prompt,
          status: started.status,
          current_stage: started.current_stage,
          created_at: started.created_at,
          updated_at: started.created_at,
          clarification: null,
          clarification_round: 0,
          clarification_history: [],
          events: [],
          progress_counts: {},
          warnings: [],
          errors: [],
          report_available: false,
        });

        pollOnce(started.thread_id, generation);
        return started;
      } catch (err) {
        if (generation !== runGenerationRef.current) return null;
        setError(err.message || "Failed to start talent market analysis.");
        return null;
      } finally {
        if (generation === runGenerationRef.current) {
          setIsSubmitting(false);
        }
      }
    },
    [isSubmitting, persistThreadId, pollOnce, requestInput, stopPolling]
  );

  const submitClarification = useCallback(
    async (answersPayload) => {
      if (!activeThreadId || isResuming) return false;
      const isEmptyString =
        typeof answersPayload === "string" && !answersPayload.trim();
      const isEmptyObject =
        typeof answersPayload === "object" &&
        answersPayload !== null &&
        !Array.isArray(answersPayload) &&
        Object.values(answersPayload).every((v) => !String(v || "").trim());

      if (!answersPayload || isEmptyString || isEmptyObject) {
        setError("Please provide clarification details before resuming the workflow.");
        return false;
      }

      stopPolling();
      const generation = ++runGenerationRef.current;
      setIsResuming(true);
      setError(null);

      try {
        const resumed = await resumeRun(activeThreadId, answersPayload);
        if (generation !== runGenerationRef.current) return false;

        setRunStatus((prev) =>
          prev
            ? {
                ...prev,
                status: resumed.status || "running",
                current_stage: resumed.current_stage || "Intake",
                clarification: null,
              }
            : prev
        );
        pollOnce(activeThreadId, generation);
        return true;
      } catch (err) {
        if (generation !== runGenerationRef.current) return false;
        setError(err.message || "Failed to resume workflow with clarification answers.");
        return false;
      } finally {
        if (generation === runGenerationRef.current) {
          setIsResuming(false);
        }
      }
    },
    [activeThreadId, isResuming, pollOnce, stopPolling]
  );

  const openSavedSample = useCallback(
    async (sampleId) => {
      stopPolling();
      ++runGenerationRef.current;
      setError(null);
      setSessionExpiredMessage(null);
      setIsLoadingReport(true);
      try {
        const brief = await getSampleReport(sampleId);
        const meta = samples.find((item) => item.sample_id === sampleId) || {
          sample_id: sampleId,
          title: brief?.metadata?.validated_requirements?.role || sampleId,
        };
        setActiveThreadId(null);
        persistThreadId(null);
        setRunStatus(null);
        setReport(brief);
        setActiveSample(meta);
        return true;
      } catch (err) {
        setError(err.message || "Failed to load saved sample report.");
        return false;
      } finally {
        setIsLoadingReport(false);
      }
    },
    [persistThreadId, samples, stopPolling]
  );

  const resetWorkspace = useCallback(() => {
    stopPolling();
    ++runGenerationRef.current;
    loadedReportThreadRef.current = null;
    persistThreadId(null);
    setActiveThreadId(null);
    setRunStatus(null);
    setReport(null);
    setActiveSample(null);
    setError(null);
    setSessionExpiredMessage(null);
  }, [persistThreadId, stopPolling]);

  const exportReport = useCallback(
    async (format) => {
      if (!report || isExporting) return;
      if (!activeThreadId && !activeSample?.sample_id) return;
      setIsExporting(true);
      setError(null);
      try {
        if (activeSample?.sample_id) {
          await downloadSampleExport(activeSample.sample_id, format);
        } else {
          await downloadRunExport(activeThreadId, format);
        }
      } catch (err) {
        setError(err.message || `Failed to export ${format} report.`);
      } finally {
        setIsExporting(false);
      }
    },
    [activeSample, activeThreadId, isExporting, report]
  );

  return {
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
    checkBackendHealth,
  };
}
