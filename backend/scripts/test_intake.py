"""Interactive CLI smoke test for Phase 2 intake and human-in-the-loop clarification.

Run from backend/ with:
    python -m scripts.test_intake
"""

import argparse
import json
import sys
from pathlib import Path

# Allow running directly as `python scripts/test_intake.py` as well as `python -m scripts.test_intake`.
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from langgraph.types import Command

from app.agent.graph import (
    build_intake_graph,
    get_interrupt_payload,
    make_thread_config,
    new_thread_id,
)
from app.agent.state import create_initial_state
from app.config import get_settings


def _print_mermaid(app) -> None:
    print("=== Intake Graph Mermaid Representation ===")
    try:
        print(app.get_graph().draw_mermaid())
    except Exception as exc:
        print(f"Mermaid representation unavailable: {exc}")


def _prompt_for_answers(payload: dict) -> str | list[str]:
    round_num = payload.get("clarification_round", "?")
    max_rounds = payload.get("maximum_clarification_rounds", "?")
    questions = payload.get("questions", [])

    print(f"\n--- Clarification Required (Round {round_num}/{max_rounds}) ---")
    for idx, question in enumerate(questions, start=1):
        print(f"  {idx}. {question}")

    if len(questions) <= 1:
        return input("Your answer: ").strip()

    print(
        "\nEnter one combined answer below, or press Enter to answer each question individually."
    )
    combined = input("Combined answer (optional): ").strip()
    if combined:
        return combined

    per_question: list[str] = []
    for idx, question in enumerate(questions, start=1):
        ans = input(f"  Answer {idx}: ").strip()
        per_question.append(ans)
    return per_question


def _print_final_summary(thread_id: str, final_state: dict) -> None:
    print("\n=== Final Intake Result ===")
    print(f"Thread ID:            {thread_id}")
    print(f"Status:               {final_state.get('status')}")
    print(f"Clarification Rounds: {final_state.get('clarification_rounds')}")
    print(f"Original Request:     {final_state.get('original_request')}")

    print("\nValidated Requirements:")
    print(json.dumps(final_state.get("requirements", {}), indent=2))

    assumptions = final_state.get("assumptions") or []
    print("\nAssumptions:")
    if assumptions:
        for item in assumptions:
            print(f"  - {item}")
    else:
        print("  (none)")

    history = final_state.get("clarification_history") or []
    print("\nClarification History:")
    if history:
        for item in history:
            print(f"  - Round {item.get('round_number')}: questions={item.get('questions')} | answers={item.get('answers')}")
    else:
        print("  (none)")

    warnings = final_state.get("warnings") or []
    if warnings:
        print("\nWarnings:")
        for item in warnings:
            print(f"  - {item}")

    errors = final_state.get("errors") or []
    if errors:
        print("\nErrors:")
        for item in errors:
            print(f"  - {item}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactive Phase 2 Talent Market Scout intake CLI."
    )
    parser.add_argument(
        "--request",
        type=str,
        default=None,
        help="Optional hiring request text (if omitted, prompts interactively).",
    )
    args = parser.parse_args()

    settings = get_settings()
    if not settings.has_gemini_credentials():
        missing = ", ".join(settings.missing_gemini_fields())
        print(f"Cannot run live intake CLI: missing {missing} in backend/.env")
        sys.exit(1)

    from app.services.llm import get_gemini_llm

    llm = get_gemini_llm()
    print(f"Using Gemini model: {llm.model}")
    app = build_intake_graph(llm=llm)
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

    print(f"\nStarting intake run (thread_id={thread_id})...")
    result = app.invoke(initial_state, config=config)

    guard = 0
    max_rounds = settings.max_clarification_rounds
    while guard < max_rounds:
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

    _print_final_summary(thread_id, result)


if __name__ == "__main__":
    main()
