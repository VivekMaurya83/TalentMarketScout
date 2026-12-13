"""Unit tests for Phase 2 Pydantic hiring schemas and deterministic routing."""

import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agent.routing import route_after_intake, validate_requirements_dict
from app.agent.state import create_initial_state
from app.schemas.hiring import (
    ClarificationRecord,
    HiringRequirements,
    IntakeResult,
    WorkMode,
)


def test_valid_clear_requirements_normalization():
    req = HiringRequirements(
        role="  Data Analyst ",
        location=" Bangalore ",
        country_code="IN",
        seniority="Mid-level",
        work_mode="on-site",
        currency="inr",
    )
    assert req.role == "Data Analyst"
    assert req.location == "Bangalore"
    assert req.country_code == "in"
    assert req.seniority == "Mid-level"
    assert req.work_mode == WorkMode.ONSITE
    assert req.currency == "INR"


def test_optional_fields_missing_is_valid():
    req = HiringRequirements(
        role="Data Analyst",
        location="Bangalore",
        country_code="in",
    )
    assert req.seniority is None
    assert req.work_mode is None
    assert req.currency is None

    validated, missing = validate_requirements_dict(req.model_dump())
    assert validated is not None
    assert missing == []


def test_missing_role_and_location_detected():
    req_no_role = HiringRequirements(location="Austin", country_code="us")
    _, missing_role = validate_requirements_dict(req_no_role.model_dump())
    assert missing_role == ["role"]

    req_no_loc = HiringRequirements(role="Data Analyst")
    _, missing_loc = validate_requirements_dict(req_no_loc.model_dump())
    assert missing_loc == ["location", "country_code"]


def test_invalid_country_code_rejected():
    with pytest.raises(ValidationError):
        HiringRequirements(role="Data Analyst", location="India", country_code="india")

    with pytest.raises(ValidationError):
        HiringRequirements(role="Data Analyst", location="India", country_code="12")


def test_invalid_currency_and_work_mode_rejected():
    with pytest.raises(ValidationError):
        HiringRequirements(role="Data Analyst", currency="RUPEES")

    with pytest.raises(ValidationError):
        HiringRequirements(role="Data Analyst", work_mode="teleport")


def test_intake_result_enforces_max_three_questions():
    req = HiringRequirements(role="Engineer", location="Texas", country_code="us")
    valid = IntakeResult(
        requirements=req,
        needs_clarification=True,
        questions=["Q1?", "Q2?", "Q3?"],
    )
    assert len(valid.questions) == 3

    with pytest.raises(ValidationError):
        IntakeResult(
            requirements=req,
            needs_clarification=True,
            questions=["Q1?", "Q2?", "Q3?", "Q4?"],
        )


def test_clarification_record_preserves_questions_and_answers():
    record = ClarificationRecord(
        round_number=1,
        questions=["What type of engineer?", "Which city in Texas?"],
        answers=["Software Engineer", "Austin"],
    )
    prompt_text = record.format_for_prompt()
    assert "Q1: What type of engineer?" in prompt_text
    assert "A1: Software Engineer" in prompt_text
    assert "Q2: Which city in Texas?" in prompt_text
    assert "A2: Austin" in prompt_text

    with pytest.raises(ValidationError):
        ClarificationRecord(round_number=1, questions=["Q1?"], answers="   ")


def test_routing_to_clarification_when_needed():
    state = create_initial_state("Engineer, Texas")
    state["requirements"] = HiringRequirements(
        role="Engineer", location="Texas", country_code="us"
    ).model_dump()
    state["needs_clarification"] = True
    state["questions"] = ["What type of engineer?"]
    state["clarification_rounds"] = 0

    assert route_after_intake(state, max_clarification_rounds=2) == "clarify_request"


def test_routing_to_clarification_when_essential_field_missing_even_if_flag_false():
    state = create_initial_state("Looking for someone in Austin")
    state["requirements"] = HiringRequirements(
        role=None, location="Austin", country_code="us"
    ).model_dump()
    state["needs_clarification"] = False
    state["questions"] = []
    state["clarification_rounds"] = 0

    assert route_after_intake(state, max_clarification_rounds=2) == "clarify_request"


def test_routing_to_finalization_when_clear():
    state = create_initial_state("Data Analyst, Bangalore")
    state["requirements"] = HiringRequirements(
        role="Data Analyst", location="Bangalore", country_code="in", currency="INR"
    ).model_dump()
    state["needs_clarification"] = False

    assert route_after_intake(state, max_clarification_rounds=2) == "finalize_intake"


def test_routing_after_clarification_limit():
    state = create_initial_state("Engineer, Texas")
    state["requirements"] = HiringRequirements(
        role="Engineer", location="Texas", country_code="us"
    ).model_dump()
    state["needs_clarification"] = True
    state["questions"] = ["Which city?"]
    state["clarification_rounds"] = 2

    assert route_after_intake(state, max_clarification_rounds=2) == "finalize_intake"


def test_routing_after_llm_failure():
    state = create_initial_state("Data Analyst, Bangalore")
    state["status"] = "failed"
    state["errors"] = ["RuntimeError: upstream failure"]

    assert route_after_intake(state, max_clarification_rounds=2) == "finalize_intake"


def test_routing_blocks_generic_role_and_unsupported_country():
    generic_state = create_initial_state("Engineer, Austin")
    generic_state["requirements"] = HiringRequirements(
        role="Engineer", location="Austin", country_code="us"
    ).model_dump()
    generic_state["needs_clarification"] = False
    assert route_after_intake(generic_state, max_clarification_rounds=2) == "clarify_request"

    unsupported_state = create_initial_state("Data Analyst, Tokyo")
    unsupported_state["requirements"] = HiringRequirements(
        role="Data Analyst", location="Tokyo", country_code="jp"
    ).model_dump()
    unsupported_state["needs_clarification"] = False
    assert route_after_intake(unsupported_state, max_clarification_rounds=2) == "clarify_request"


def test_routing_proceeds_when_clear_even_if_empty_questions_flagged():
    state = create_initial_state("Data Analyst, Bangalore")
    state["requirements"] = HiringRequirements(
        role="Data Analyst", location="Bangalore", country_code="in"
    ).model_dump()
    state["needs_clarification"] = True
    state["questions"] = []
    assert route_after_intake(state, max_clarification_rounds=2) == "finalize_intake"
