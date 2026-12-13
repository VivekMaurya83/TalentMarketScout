import React from "react";
import { BookOpen, Database, Layers, ShieldAlert } from "lucide-react";

export default function MethodologyView() {
  return (
    <div className="space-y-6">
      <div className="rounded-xl bg-navy-900 border border-slate-800/90 p-6 space-y-2">
        <div className="flex items-center gap-2.5 text-indigo-300">
          <BookOpen className="h-5 w-5" />
          <h1 className="text-lg font-semibold text-slate-100">
            Methodology &amp; Evidence Policy
          </h1>
        </div>
        <p className="text-sm text-slate-300 leading-relaxed">
          Talent Market Scout converts hiring briefs into verifiable market intelligence without inventing job postings, employer identities, or salary distributions.
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
        <section className="rounded-xl bg-navy-900 border border-slate-800/90 p-5 space-y-3">
          <div className="flex items-center gap-2 text-emerald-300">
            <Database className="h-4 w-4" />
            <h2 className="text-sm font-semibold text-slate-100">
              Data Collection &amp; Deterministic Statistics
            </h2>
          </div>
          <ul className="text-xs text-slate-300 space-y-2 list-disc pl-4 leading-relaxed">
            <li>
              All job postings originate from live <strong>Adzuna Job Search API</strong> responses scoped to the validated country and location.
            </li>
            <li>
              Postings are deduplicated deterministically, filtered for role and constraint relevance, and counted without summing overlapping raw query totals.
            </li>
            <li>
              Compensation statistics (P25, Median, P75, Min, Max) use only employer-disclosed, non-predicted, positive annual-equivalent salaries in a compatible reporting currency.
            </li>
            <li>
              Recency metrics (7, 14, and 30 days) are cumulative windows computed in UTC rather than mutually exclusive shares.
            </li>
          </ul>
        </section>

        <section className="rounded-xl bg-navy-900 border border-slate-800/90 p-5 space-y-3">
          <div className="flex items-center gap-2 text-indigo-300">
            <Layers className="h-4 w-4" />
            <h2 className="text-sm font-semibold text-slate-100">
              Confidence Scoring &amp; Outlook Scope
            </h2>
          </div>
          <ul className="text-xs text-slate-300 space-y-2 list-disc pl-4 leading-relaxed">
            <li>
              <strong>High</strong> confidence requires at least 50 supporting postings and strong data coverage (70%+).
            </li>
            <li>
              <strong>Medium</strong> confidence requires 20–49 supporting postings (or partial coverage bands).
            </li>
            <li>
              <strong>Low</strong> confidence applies whenever supporting postings are below 20 or major analytical components are unavailable.
            </li>
            <li>
              Confidence scores measure reliability within the <em>observed Adzuna sample</em>, not total offline labour market volume.
            </li>
            <li>
              Hiring Outlook (Favourable, Competitive, Hard to fill) is directional and provisional because candidate supply and time-to-fill data are unavailable.
            </li>
          </ul>
        </section>

        <section className="rounded-xl bg-navy-900 border border-slate-800/90 p-5 space-y-3 md:col-span-2">
          <div className="flex items-center gap-2 text-amber-300">
            <ShieldAlert className="h-4 w-4" />
            <h2 className="text-sm font-semibold text-slate-100">
              Assessment Prototype Architecture &amp; Security Boundaries
            </h2>
          </div>
          <p className="text-xs text-slate-300 leading-relaxed">
            This application is a local technical assessment prototype without authentication or a persistent database. Gemini and Adzuna credentials remain strictly on the FastAPI backend. LangGraph thread checkpoints (via <code className="font-mono text-indigo-300">InMemorySaver</code>) and active run metadata exist only in process memory under a single Uvicorn worker; restarting the backend clears active sessions. Deploying an unauthenticated public endpoint would expose provider quota and thread reports to anyone with a thread ID.
          </p>
        </section>
      </div>
    </div>
  );
}
