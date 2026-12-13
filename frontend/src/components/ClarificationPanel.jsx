import React, { useEffect, useState } from "react";
import { HelpCircle, Loader2, PauseCircle, Send } from "lucide-react";

export default function ClarificationPanel({
  clarification,
  clarificationHistory,
  threadId,
  isResuming,
  onSubmitResume,
}) {
  const questions = clarification?.questions || [];
  const [usePerQuestion, setUsePerQuestion] = useState(questions.length > 1);
  const [perQuestionAnswers, setPerQuestionAnswers] = useState({});
  const [freeTextAnswer, setFreeTextAnswer] = useState("");

  useEffect(() => {
    setPerQuestionAnswers({});
    setFreeTextAnswer("");
    setUsePerQuestion(questions.length > 1);
  }, [clarification?.clarification_round, questions.length]);

  if (!clarification) return null;

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (isResuming) return;

    let payload;
    if (usePerQuestion && questions.length > 0) {
      const mapped = {};
      questions.forEach((question, index) => {
        const value = (perQuestionAnswers[index] || "").trim();
        if (value) {
          mapped[question] = value;
        }
      });
      payload = mapped;
    } else {
      payload = freeTextAnswer.trim();
    }

    await onSubmitResume(payload);
  };

  const hasValidInput =
    usePerQuestion && questions.length > 0
      ? questions.some((_, idx) => Boolean((perQuestionAnswers[idx] || "").trim()))
      : Boolean(freeTextAnswer.trim());

  return (
    <section className="rounded-xl bg-amber-950/20 border border-amber-500/40 p-5 sm:p-6 shadow-sm space-y-4">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
        <div className="flex items-start gap-3">
          <div className="h-9 w-9 rounded-lg bg-amber-500/15 border border-amber-500/30 flex items-center justify-center text-amber-300 shrink-0">
            <PauseCircle className="h-5 w-5" />
          </div>
          <div>
            <h2 className="text-base font-semibold text-amber-200">
              Agent Needs Clarification
            </h2>
            <p className="text-xs text-slate-300 mt-0.5">
              LangGraph execution is paused at native checkpoint{" "}
              <code className="font-mono text-amber-200">{threadId}</code> waiting for your input.
            </p>
          </div>
        </div>

        <span className="inline-flex items-center px-2.5 py-1 rounded-md text-xs font-medium bg-amber-500/15 text-amber-300 border border-amber-500/30 self-start">
          Round {clarification.clarification_round} of{" "}
          {clarification.maximum_clarification_rounds}
        </span>
      </div>

      {/* Questions list */}
      <div className="rounded-lg bg-navy-950/80 border border-slate-800 p-4 space-y-3">
        <div className="flex items-center justify-between gap-2">
          <span className="text-xs font-medium uppercase tracking-wider text-slate-400">
            Clarification Questions
          </span>
          {questions.length > 1 && (
            <button
              type="button"
              onClick={() => setUsePerQuestion((prev) => !prev)}
              className="text-xs text-indigo-300 hover:text-indigo-200 underline underline-offset-2"
            >
              {usePerQuestion ? "Switch to single free-text response" : "Answer per question"}
            </button>
          )}
        </div>

        <form onSubmit={handleSubmit} className="space-y-4">
          {usePerQuestion && questions.length > 0 ? (
            <div className="space-y-3">
              {questions.map((question, index) => (
                <div key={`${index}-${question}`} className="space-y-1.5">
                  <label
                    htmlFor={`clarification-q-${index}`}
                    className="flex items-start gap-2 text-sm text-slate-200"
                  >
                    <HelpCircle className="h-4 w-4 text-amber-400 shrink-0 mt-0.5" />
                    <span>{question}</span>
                  </label>
                  <input
                    id={`clarification-q-${index}`}
                    type="text"
                    maxLength={1000}
                    disabled={isResuming}
                    value={perQuestionAnswers[index] || ""}
                    onChange={(e) =>
                      setPerQuestionAnswers((prev) => ({
                        ...prev,
                        [index]: e.target.value,
                      }))
                    }
                    placeholder="Type your clarification..."
                    className="w-full rounded-lg bg-navy-900 border border-slate-700/90 px-3.5 py-2 text-sm text-slate-100 placeholder-slate-500 focus:outline-none focus:ring-2 focus:ring-amber-500/50 focus:border-amber-400"
                  />
                </div>
              ))}
            </div>
          ) : (
            <div className="space-y-2.5">
              <ul className="space-y-1.5">
                {questions.map((question, index) => (
                  <li
                    key={`${index}-${question}`}
                    className="flex items-start gap-2 text-sm text-slate-200"
                  >
                    <HelpCircle className="h-4 w-4 text-amber-400 shrink-0 mt-0.5" />
                    <span>{question}</span>
                  </li>
                ))}
              </ul>
              <textarea
                rows={3}
                maxLength={2000}
                disabled={isResuming}
                value={freeTextAnswer}
                onChange={(e) => setFreeTextAnswer(e.target.value)}
                placeholder="Provide clarification details here..."
                className="w-full rounded-lg bg-navy-900 border border-slate-700/90 px-3.5 py-2.5 text-sm text-slate-100 placeholder-slate-500 focus:outline-none focus:ring-2 focus:ring-amber-500/50 focus:border-amber-400"
              />
            </div>
          )}

          <div className="flex items-center justify-end gap-3 pt-1">
            <button
              type="submit"
              disabled={isResuming || !hasValidInput}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-amber-500 hover:bg-amber-400 disabled:bg-slate-800 disabled:text-slate-500 text-slate-950 font-semibold text-sm transition-colors"
            >
              {isResuming ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  <span>Resuming Thread...</span>
                </>
              ) : (
                <>
                  <Send className="h-4 w-4" />
                  <span>Submit &amp; Resume</span>
                </>
              )}
            </button>
          </div>
        </form>
      </div>

      {/* Previous clarification history inside paused run */}
      {clarificationHistory && clarificationHistory.length > 0 && (
        <div className="text-xs text-slate-400 border-t border-amber-500/20 pt-3 space-y-1.5">
          <div className="font-medium text-slate-300">Previous Clarification Rounds</div>
          {clarificationHistory.map((item, idx) => (
            <div key={idx} className="bg-navy-950/60 rounded p-2 border border-slate-800/80">
              <div className="text-slate-300">
                Q: {Array.isArray(item.questions) ? item.questions.join(" | ") : ""}
              </div>
              <div className="text-emerald-300 mt-0.5">
                A: {typeof item.answers === "object" ? JSON.stringify(item.answers) : item.answers}
              </div>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}
