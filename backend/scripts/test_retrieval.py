"""Interactive CLI runner for Phase 3 search planning, tool calling, and real Adzuna retrieval.

Run from backend/ or project root with:
    python -m scripts.test_retrieval --request "Data Analyst, Bangalore"
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Allow running directly as `python scripts/test_retrieval.py` as well as `python -m scripts.test_retrieval`.
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from langgraph.types import Command

from app.agent.graph import (
    build_retrieval_graph,
    get_interrupt_payload,
    make_thread_config,
    new_thread_id,
)
from app.agent.state import create_initial_state
from app.config import Settings, get_settings
from app.services.llm import get_gemini_llm


def _print_mermaid(app: Any) -> None:
    print("=== Scout Graph Mermaid Representation ===")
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

    per_question: list[str] = []
    for idx, _question in enumerate(questions, start=1):
        per_question.append(input(f"  Answer {idx}: ").strip())
    return per_question


def _print_retrieval_report(thread_id: str, final_state: dict[str, Any], sample_size: int) -> None:
    print("\n" + "=" * 60)
    print("=== Phase 3 Scout Retrieval Report ===")
    print("=" * 60)
    print(f"Thread ID:            {thread_id}")
    print(f"Final Status:         {final_state.get('status')}")
    print(f"Original Request:     {final_state.get('original_request')}")
    print(f"Clarification Rounds: {final_state.get('clarification_rounds')}")

    print("\n--- Validated Requirements ---")
    print(json.dumps(final_state.get("requirements", {}), indent=2))

    if final_state.get("clarification_history"):
        print("\n--- Clarification History ---")
        for item in final_state["clarification_history"]:
            print(f"  Round {item.get('round_number')}: Q={item.get('questions')} | A={item.get('answers')}")

    if final_state.get("search_plan"):
        print("\n--- Generated Search Plan ---")
        print(json.dumps(final_state["search_plan"], indent=2))

    tool_calls = final_state.get("tool_call_history") or []
    print(f"\n--- Tool Call History ({len(tool_calls)}) ---")
    for idx, tc in enumerate(tool_calls, start=1):
        print(
            f"  {idx}. stage={tc.get('stage')} origin={tc.get('origin')} "
            f"id={tc.get('tool_call_id')} tool={tc.get('tool_name')} "
            f"args={tc.get('args')} status={tc.get('status')}"
        )
        if tc.get("summary"):
            print(f"     summary={json.dumps(tc['summary'], ensure_ascii=True)}")

    search_history = final_state.get("search_history") or []
    print(f"\n--- Executed Search Queries & Broadening ({len(search_history)} executions) ---")
    for idx, rec in enumerate(search_history, start=1):
        q = rec.get("query") or {}
        print(
            f"  {idx}. stage={rec.get('stage')} keyword={q.get('keyword')!r} "
            f"where={q.get('location')!r} country={q.get('country_code')!r} "
            f"max_days_old={q.get('max_days_old')} ok={rec.get('ok')} "
            f"api_total={rec.get('api_total_count')} pages={rec.get('pages_requested')} "
            f"http_attempts={rec.get('http_attempts')} returned={rec.get('postings_returned')}"
        )
        if rec.get("error"):
            print(f"     error={rec['error']}")

    summary = final_state.get("retrieval_summary")
    if summary:
        print("\n--- Final Retrieval Statistics ---")
        stats_keys = (
            "raw_records_retrieved",
            "unique_normalized_postings",
            "relevant_postings_count",
            "irrelevant_postings_count",
            "uncertain_relevance_count",
            "duplicate_count",
            "invalid_record_count",
            "search_broadening_attempts",
            "http_attempt_count",
            "target_postings",
            "minimum_postings",
            "target_reached",
            "minimum_reached",
            "status",
        )
        print(json.dumps({k: summary.get(k) for k in stats_keys}, indent=2))

    relevant = final_state.get("relevant_postings") or []
    sample = relevant[: max(0, sample_size)]
    print(f"\n--- Sample Normalized Relevant Postings (showing {len(sample)} of {len(relevant)}) ---")
    for idx, p in enumerate(sample, start=1):
        compact = {
            "posting_id": p.get("posting_id"),
            "title": p.get("title"),
            "company": p.get("company"),
            "location": p.get("location"),
            "created_at": p.get("created_at"),
            "salary_min": p.get("salary_min"),
            "salary_max": p.get("salary_max"),
            "salary_is_predicted": p.get("salary_is_predicted"),
            "currency": p.get("currency"),
            "salary_period": p.get("salary_period"),
            "source_query": p.get("source_query"),
            "relevance_reason": p.get("relevance_reason"),
            "redirect_url": p.get("redirect_url"),
        }
        print(f"  [{idx}] {json.dumps(compact, ensure_ascii=True)}")

    assumptions = final_state.get("assumptions") or []
    print("\n--- Assumptions ---")
    for item in assumptions:
        print(f"  - {item}")
    if not assumptions:
        print("  (none)")

    warnings = final_state.get("warnings") or []
    print("\n--- Warnings ---")
    for item in warnings:
        print(f"  - {item}")
    if not warnings:
        print("  (none)")

    errors = final_state.get("errors") or []
    print("\n--- Errors ---")
    for item in errors:
        print(f"  - {item}")
    if not errors:
        print("  (none)")


def _build_runtime_settings(base: Settings, args: argparse.Namespace) -> Settings:
    overrides: dict[str, Any] = {}
    if args.min_postings is not None:
        overrides["search_min_postings"] = args.min_postings
    if args.target_postings is not None:
        overrides["search_target_postings"] = args.target_postings
    if args.max_unique_postings is not None:
        overrides["search_max_unique_postings"] = args.max_unique_postings
    if args.results_per_page is not None:
        overrides["search_results_per_page"] = args.results_per_page
    if args.max_http_attempts is not None:
        overrides["search_max_http_attempts"] = args.max_http_attempts
    if args.max_tool_rounds is not None:
        overrides["search_max_tool_rounds"] = args.max_tool_rounds
    if args.max_broadening_attempts is not None:
        overrides["search_max_broadening_attempts"] = args.max_broadening_attempts

    if not overrides:
        return base
    return Settings(**{**base.model_dump(), **overrides})


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactive Phase 3 Talent Market Scout retrieval CLI."
    )
    parser.add_argument("--request", type=str, default=None, help="Hiring request text.")
    parser.add_argument("--min-postings", type=int, default=None)
    parser.add_argument("--target-postings", type=int, default=None)
    parser.add_argument("--max-unique-postings", type=int, default=None)
    parser.add_argument("--results-per-page", type=int, default=None)
    parser.add_argument("--max-http-attempts", type=int, default=None)
    parser.add_argument("--max-tool-rounds", type=int, default=None)
    parser.add_argument("--max-broadening-attempts", type=int, default=None)
    parser.add_argument("--sample-size", type=int, default=5)
    args = parser.parse_args()

    base_settings = get_settings()
    if not base_settings.has_gemini_credentials():
        print(f"Missing Gemini credentials: {', '.join(base_settings.missing_gemini_fields())}")
        sys.exit(1)
    if not base_settings.has_adzuna_credentials():
        print(f"Missing Adzuna credentials: {', '.join(base_settings.missing_adzuna_fields())}")
        sys.exit(1)

    run_settings = _build_runtime_settings(base_settings, args)
    llm = get_gemini_llm()
    print(f"Using Gemini model: {llm.model}")
    print(
        "Active budgets: "
        f"min={run_settings.search_min_postings}, target={run_settings.search_target_postings}, "
        f"per_page={run_settings.search_results_per_page}, max_http={run_settings.search_max_http_attempts}, "
        f"max_broadening={run_settings.search_max_broadening_attempts}"
    )

    app = build_retrieval_graph(llm=llm, settings=run_settings)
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

    print(f"\nStarting scout run (thread_id={thread_id})...")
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
        answers = _prompt_for_answers(interrupt_payload)
        print(f"Resuming thread_id={thread_id} with Command(resume=...)...")
        result = app.invoke(Command(resume=answers), config=config)

    _print_retrieval_report(thread_id, result, sample_size=args.sample_size)


if __name__ == "__main__":
    main()
