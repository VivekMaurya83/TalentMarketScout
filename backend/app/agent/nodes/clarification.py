"""Human-in-the-loop clarification node using LangGraph's native interrupt()."""

from typing import Any, Optional

from langgraph.types import interrupt
from pydantic import ValidationError

from app.agent.routing import build_missing_field_questions, has_usable_questions, validate_requirements_dict
from app.agent.state import ScoutState, merge_unique_items
from app.config import get_settings
from app.schemas.hiring import ClarificationRecord


def _normalize_user_answers(
    raw_response: Any,
    questions: list[str],
) -> Optional[str | list[str] | dict[str, str]]:
    """Validate and normalize free-text or structured answers from Command(resume=...)."""
    if isinstance(raw_response, ClarificationRecord):
        return raw_response.answers
    if isinstance(raw_response, str):
        cleaned = raw_response.strip()
        return cleaned or None
    if isinstance(raw_response, list):
        cleaned_list = [str(item).strip() for item in raw_response if str(item).strip()]
        if not cleaned_list:
            return None
        if len(questions) > 1 and len(cleaned_list) not in (1, len(questions)):
            return "; ".join(cleaned_list)
        return cleaned_list
    if isinstance(raw_response, dict):
        if "answers" in raw_response and len(raw_response) == 1:
            return _normalize_user_answers(raw_response["answers"], questions)
        cleaned_dict = {
            str(k).strip(): str(v).strip()
            for k, v in raw_response.items()
            if str(k).strip() and str(v).strip()
        }
        return cleaned_dict or None
    return None


def clarify_request(
    state: ScoutState,
    max_clarification_rounds: Optional[int] = None,
) -> dict[str, Any]:
    """Pause the graph to collect user clarification, then record Q&A on resume.

    IMPORTANT LangGraph behavior:
    When resumed via Command(resume=...), LangGraph re-executes this node from
    the beginning. Therefore, no counters are incremented and no external calls
    or list mutations are performed before interrupt().
    """
    max_rounds = (
        max_clarification_rounds
        if max_clarification_rounds is not None
        else get_settings().max_clarification_rounds
    )
    current_rounds = int(state.get("clarification_rounds", 0))
    next_round = current_rounds + 1

    questions = [q.strip() for q in state.get("questions", []) if isinstance(q, str) and q.strip()]
    if not has_usable_questions(questions):
        _, missing_fields = validate_requirements_dict(state.get("requirements"))
        questions = build_missing_field_questions(missing_fields or ["role", "location"])
    questions = questions[:3]

    interrupt_payload = {
        "type": "clarification",
        "questions": questions,
        "clarification_round": next_round,
        "maximum_clarification_rounds": max_rounds,
    }

    # Never wrap interrupt() in a broad try/except: LangGraph uses GraphInterrupt internally.
    raw_response = interrupt(interrupt_payload)

    normalized_answers = _normalize_user_answers(raw_response, questions)
    existing_history = list(state.get("clarification_history", []))
    existing_warnings = list(state.get("warnings", []))

    if normalized_answers is None:
        record = ClarificationRecord(
            round_number=next_round,
            questions=questions,
            answers="(no valid answer provided)",
        )
        existing_history.append(record.model_dump(mode="json"))
        return {
            "clarification_history": existing_history,
            "clarification_rounds": next_round,
            "needs_clarification": False,
            "questions": [],
            "warnings": merge_unique_items(
                existing_warnings,
                [f"Clarification round {next_round} received an empty or invalid response."],
            ),
            "status": "running",
        }

    try:
        record = ClarificationRecord(
            round_number=next_round,
            questions=questions,
            answers=normalized_answers,
        )
    except ValidationError:
        record = ClarificationRecord(
            round_number=next_round,
            questions=questions,
            answers=str(normalized_answers),
        )

    existing_history.append(record.model_dump(mode="json"))
    return {
        "clarification_history": existing_history,
        "clarification_rounds": next_round,
        "needs_clarification": False,
        "questions": [],
        "status": "running",
    }
