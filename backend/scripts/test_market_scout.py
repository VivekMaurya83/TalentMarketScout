"""Complete Phase 4 Talent Market Scout CLI runner (intake -> retrieval -> analysis -> report).

Run from backend/ with:
    python -m scripts.test_market_scout --request "Data Analyst, Bangalore"
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Allow running directly as `python scripts/test_market_scout.py` as well as `python -m scripts.test_market_scout`.
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from langgraph.types import Command

from app.agent.graph import (
    build_scout_graph,
    get_interrupt_payload,
    make_thread_config,
    new_thread_id,
)
from app.agent.state import create_initial_state
from app.config import Settings, get_settings
from app.schemas.report import MarketBrief
from app.services.llm_manager import GeminiClientManager
from app.services.report_exporter import export_market_brief_json


def _print_mermaid(app: Any) -> None:
    print("=== Complete Scout Graph Mermaid Representation ===")
    try:
        print(app.get_graph().draw_mermaid())
    except Exception as exc:
        print(f"Mermaid representation unavailable: {exc}")


def _prompt_for_answers(payload: dict[str, Any]) -> str | list[str]:
    round_num = payload.get("clarification_round", "?")
    max_rounds = payload.get("maximum_clarification_rounds", "?")
    questions = payload.get("questions", [])

    print(f"\n--- Clarification Required (Round {round_num}/{max_rounds}) ---")
    for idx, question in enumerate(questions, start=1):
        print(f"  {idx}. {question}")

    if len(questions) <= 1:
        return input("Your answer: ").strip()

    print("\nEnter one combined answer below, or press Enter to answer each question individually.")
    combined = input("Combined answer (optional): ").strip()
    if combined:
        return combined

    return [input(f"  Answer {idx}: ").strip() for idx in range(1, len(questions) + 1)]


def _build_runtime_settings(base: Settings, args: argparse.Namespace) -> Settings:
    overrides: dict[str, Any] = {}
    mapping = {
        "min_postings": "search_min_postings",
        "target_postings": "search_target_postings",
        "max_unique_postings": "search_max_unique_postings",
        "results_per_page": "search_results_per_page",
        "max_http_attempts": "search_max_http_attempts",
        "max_tool_rounds": "search_max_tool_rounds",
        "max_broadening_attempts": "search_max_broadening_attempts",
        "batch_size": "analysis_batch_size",
        "max_analysis_calls": "analysis_max_llm_calls",
    }
    for cli_field, setting_field in mapping.items():
        val = getattr(args, cli_field, None)
        if val is not None:
            overrides[setting_field] = val

    if not overrides:
        return base
    return Settings(**{**base.model_dump(), **overrides})


def _print_final_summary(thread_id: str, state: dict[str, Any], settings: Settings) -> None:
    print("\n" + "=" * 70)
    print("=== Phase 4 Talent Market Scout Execution Summary ===")
    print("=" * 70)
    print(f"Thread ID:            {thread_id}")
    print(f"Final Status:         {state.get('status')}")
    print(f"Report Status:        {state.get('report_status')}")
    print(f"Original Request:     {state.get('original_request')}")
    print(f"Clarification Rounds: {state.get('clarification_rounds')}")

    plan = state.get("search_plan")
    if plan:
        print("\n--- Search Plan ---")
        print(
            f"Canonical Role: {plan.get('canonical_role')} | Variants: {plan.get('title_variants')} | "
            f"Location: {plan.get('location')} ({plan.get('country_code')}) | Window: {plan.get('search_window_days')}d"
        )

    tool_calls = state.get("tool_call_history") or []
    print(f"\n--- Tool Call Summary ({len(tool_calls)} calls) ---")
    for idx, tc in enumerate(tool_calls, start=1):
        print(
            f"  {idx}. stage={tc.get('stage')} origin={tc.get('origin')} "
            f"client={tc.get('client_label')} model={tc.get('model_used')} "
            f"args={tc.get('args')} status={tc.get('status')}"
        )

    retrieval = state.get("retrieval_summary") or {}
    if retrieval:
        print("\n--- Retrieval Counts ---")
        print(
            f"Raw={retrieval.get('raw_records_retrieved')} | Unique={retrieval.get('unique_normalized_postings')} | "
            f"Relevant={retrieval.get('relevant_postings_count')} | Irrelevant={retrieval.get('irrelevant_postings_count')} | "
            f"Uncertain={retrieval.get('uncertain_relevance_count')} | Duplicates={retrieval.get('duplicate_count')} | "
            f"Broadening={retrieval.get('search_broadening_attempts')} | HTTP={retrieval.get('http_attempt_count')}"
        )

    analysis_summary = state.get("analysis_summary") or {}
    if analysis_summary:
        print("\n--- Batch Analysis Progress & Coverage ---")
        print(
            f"Batches={analysis_summary.get('batch_count')} "
            f"(success={analysis_summary.get('successful_batches')}, failed={analysis_summary.get('failed_batches')}) | "
            f"LLM Calls={analysis_summary.get('analysis_call_count')} | "
            f"Analysed={analysis_summary.get('analysed_posting_count')}/{analysis_summary.get('total_relevant_postings')}"
        )

    demand = state.get("demand_metrics") or {}
    if demand:
        print("\n--- Demand Metrics ---")
        print(
            f"Relevant={demand.get('relevant_posting_count')} | Recent 7/14/30d={demand.get('recent_7_days_count')}/"
            f"{demand.get('recent_14_days_count')}/{demand.get('recent_30_days_count')} | "
            f"Employers={demand.get('distinct_identifiable_employers')} | Confidence={demand.get('confidence')}"
        )
        if demand.get("top_employers"):
            top_emp = ", ".join(f"{e['employer']} ({e['posting_count']})" for e in demand["top_employers"][:5])
            print(f"Top Employers: {top_emp}")

    comp = state.get("compensation_metrics") or {}
    if comp:
        print("\n--- Compensation Metrics ---")
        print(
            f"Disclosed={comp.get('disclosed_salary_count')} | Usable={comp.get('usable_disclosed_salary_count')} | "
            f"Median={comp.get('median')} | P25={comp.get('p25')} | P75={comp.get('p75')} | "
            f"Currency={comp.get('reporting_currency')} | Confidence={comp.get('confidence')}"
        )

    skills = state.get("skill_metrics") or {}
    if skills:
        print(
            f"\n--- Ranked Skills (coverage={skills.get('analysis_coverage', 0):.1%}, method={skills.get('extraction_method')}) ---"
        )
        for sk in (skills.get("ranked_skill_metrics") or [])[:10]:
            print(
                f"  - {sk['canonical_skill']}: {sk['supporting_posting_count']}/{sk['analysed_posting_denominator']} "
                f"({sk['frequency']:.1%}) [{sk['confidence']}]"
            )

    raw_brief = state.get("market_brief")
    if raw_brief:
        brief = MarketBrief.model_validate(raw_brief)
        print("\n--- Executive Summary ---")
        print(brief.executive_summary)

        print("\n--- Key Insights ---")
        for ins in brief.key_insights:
            print(
                f"  - [{ins.category} | {ins.confidence} | support={ins.supporting_posting_count}] {ins.insight_text}"
            )

        print("\n--- Hiring Recommendations & Outlook ---")
        recs = brief.hiring_recommendations
        print(f"Suggested Title: {recs.suggested_job_title}")
        print(
            f"Salary Band: status={recs.salary_band.status}, "
            f"min={recs.salary_band.recommended_min}, max={recs.salary_band.recommended_max} {recs.salary_band.currency or ''}"
        )
        print(f"Priority Skills: {recs.priority_skills}")
        out = brief.hiring_outlook
        print(
            f"Hiring Outlook: {out.classification} (provisional={out.is_provisional}, confidence={out.confidence}) — {out.rationale}"
        )

    for label in ("assumptions", "warnings", "errors"):
        items = state.get(label) or []
        if items:
            print(f"\n--- {label.capitalize()} ---")
            for item in items:
                print(f"  - {item}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Complete Phase 4 Talent Market Scout CLI runner."
    )
    parser.add_argument("--request", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--clarification-answer", type=str, default=None)
    parser.add_argument("--min-postings", type=int, default=None)
    parser.add_argument("--target-postings", type=int, default=None)
    parser.add_argument("--max-unique-postings", type=int, default=None)
    parser.add_argument("--results-per-page", type=int, default=None)
    parser.add_argument("--max-http-attempts", type=int, default=None)
    parser.add_argument("--max-tool-rounds", type=int, default=None)
    parser.add_argument("--max-broadening-attempts", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-analysis-calls", type=int, default=None)
    args = parser.parse_args()

    base_settings = get_settings()
    if not base_settings.has_gemini_credentials():
        print(f"Missing Gemini credentials: {', '.join(base_settings.missing_gemini_fields())}")
        sys.exit(1)
    if not base_settings.has_adzuna_credentials():
        print(f"Missing Adzuna credentials: {', '.join(base_settings.missing_adzuna_fields())}")
        sys.exit(1)

    run_settings = _build_runtime_settings(base_settings, args)
    manager = GeminiClientManager(settings=run_settings)
    print(f"Gemini credentials configured (labels={manager.credential_labels}, model={run_settings.gemini_model or 'auto-flash'})")
    print(
        "Active budgets: "
        f"min={run_settings.search_min_postings}, target={run_settings.search_target_postings}, "
        f"per_page={run_settings.search_results_per_page}, max_http={run_settings.search_max_http_attempts}, "
        f"batch_size={run_settings.analysis_batch_size}, max_analysis_calls={run_settings.analysis_max_llm_calls}"
    )

    app = build_scout_graph(settings=run_settings, llm_manager=manager)
    _print_mermaid(app)

    request_text = args.request
    if not request_text:
        print("\nExamples: 'Data Analyst, Bangalore' or 'Engineer, Texas'")
        request_text = input("Enter your hiring request: ").strip()
    if not request_text:
        print("No hiring request provided. Exiting.")
        sys.exit(1)

    thread_id = new_thread_id()
    config = make_thread_config(thread_id)
    initial_state = create_initial_state(request_text)

    print(f"\nStarting complete scout run (thread_id={thread_id})...")
    result = app.invoke(initial_state, config=config)

    guard = 0
    while guard < run_settings.max_clarification_rounds:
        interrupt_payload = get_interrupt_payload(app, config, result)
        if not interrupt_payload:
            break
        guard += 1
        snapshot = app.get_state(config)
        print(
            f"\n[Checkpoint] thread_id={thread_id}, next={snapshot.next}, "
            f"pending_interrupts={len(snapshot.interrupts)}"
        )
        if args.clarification_answer and guard == 1:
            answers: Any = args.clarification_answer
            print(f"Using provided clarification answer: {answers!r}")
        else:
            answers = _prompt_for_answers(interrupt_payload)
        print(f"Resuming thread_id={thread_id} with Command(resume=...)...")
        result = app.invoke(Command(resume=answers), config=config)

    _print_final_summary(thread_id, result, run_settings)

    if args.output_dir and result.get("market_brief"):
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        brief = MarketBrief.model_validate(result["market_brief"])
        json_text = export_market_brief_json(brief, settings=run_settings)
        md_text = result.get("markdown_report") or ""
        (out_dir / "report.json").write_text(json_text, encoding="utf-8")
        (out_dir / "report.md").write_text(md_text, encoding="utf-8")
        print(f"\nExported reports to:\n  - {out_dir / 'report.json'}\n  - {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
