"""End-to-end LangGraph intake & HITL tests using deterministic fake LLM responses."""

import sys
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agent.graph import (
    build_intake_graph,
    get_interrupt_payload,
    make_thread_config,
    resume_intake,
    start_intake,
)
from app.schemas.hiring import HiringRequirements, IntakeResult


class ScriptedStructuredRunnable:
    """Mimics llm.with_structured_output(...) by returning scripted responses or errors."""

    def __init__(self, steps: list[Any]):
        self._steps = list(steps)
        self.calls: int = 0

    def invoke(self, _messages: Any) -> Any:
        self.calls += 1
        if not self._steps:
            raise RuntimeError("No scripted steps remaining.")
        step = self._steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


class FakeLLM:
    """Minimal fake chat model supporting with_structured_output()."""

    def __init__(self, steps: list[Any]):
        self.runnable = ScriptedStructuredRunnable(steps)

    def with_structured_output(self, _schema: Any) -> ScriptedStructuredRunnable:
        return self.runnable


def test_clear_request_completes_without_interruption():
    fake_llm = FakeLLM(
        [
            IntakeResult(
                requirements=HiringRequirements(
                    role="Data Analyst",
                    location="Bangalore",
                    country_code="in",
                    currency="INR",
                ),
                needs_clarification=False,
                questions=[],
                assumptions=[
                    "Inferred country 'in' (India) and currency 'INR' from location 'Bangalore'."
                ],
            )
        ]
    )
    graph = build_intake_graph(llm=fake_llm, max_clarification_rounds=2)

    thread_id, result = start_intake(graph, "Data Analyst, Bangalore")
    config = make_thread_config(thread_id)

    assert get_interrupt_payload(graph, config, result) is None
    assert result["status"] == "requirements_ready"
    assert result["original_request"] == "Data Analyst, Bangalore"
    assert result["clarification_rounds"] == 0
    assert result["clarification_history"] == []
    assert result["requirements"]["role"] == "Data Analyst"
    assert result["requirements"]["country_code"] == "in"
    assert result["requirements"]["currency"] == "INR"


def test_ambiguous_request_interrupts_and_resumes_with_same_thread():
    fake_llm = FakeLLM(
        [
            IntakeResult(
                requirements=HiringRequirements(
                    role="Engineer",
                    location="Texas",
                    country_code="us",
                    currency="USD",
                ),
                needs_clarification=True,
                questions=[
                    "What specific type of engineer are you hiring for?",
                    "Do you want to target a specific city in Texas or statewide?",
                ],
                assumptions=["Inferred country 'us' and currency 'USD' from Texas."],
            ),
            IntakeResult(
                requirements=HiringRequirements(
                    role="Software Engineer",
                    location="Austin, Texas",
                    country_code="us",
                    currency="USD",
                ),
                needs_clarification=False,
                questions=[],
                assumptions=["Updated scope to Software Engineer in Austin, Texas."],
            ),
        ]
    )
    graph = build_intake_graph(llm=fake_llm, max_clarification_rounds=2)

    original = "Engineer, Texas"
    thread_id, first_result = start_intake(graph, original)
    config = make_thread_config(thread_id)

    payload = get_interrupt_payload(graph, config, first_result)
    assert payload is not None
    assert payload["type"] == "clarification"
    assert payload["clarification_round"] == 1
    assert payload["maximum_clarification_rounds"] == 2
    assert len(payload["questions"]) == 2

    # Confirm checkpoint actually exists in LangGraph state snapshot.
    snapshot = graph.get_state(config)
    assert len(snapshot.interrupts) == 1

    resumed_result = resume_intake(graph, thread_id, "Software Engineer, Austin")

    assert get_interrupt_payload(graph, config, resumed_result) is None
    assert resumed_result["status"] == "requirements_ready"
    assert resumed_result["original_request"] == original
    assert resumed_result["clarification_rounds"] == 1
    assert len(resumed_result["clarification_history"]) == 1
    assert resumed_result["clarification_history"][0]["answers"] == "Software Engineer, Austin"
    assert resumed_result["requirements"]["role"] == "Software Engineer"
    assert resumed_result["requirements"]["location"] == "Austin, Texas"


def test_vague_answer_triggers_second_round_and_respects_max_limit():
    fake_llm = FakeLLM(
        [
            # Initial intake -> needs clarification (round 1)
            IntakeResult(
                requirements=HiringRequirements(
                    role="Engineer", location="Texas", country_code="us"
                ),
                needs_clarification=True,
                questions=["What type of engineer?"],
            ),
            # After vague answer -> still needs clarification (round 2)
            IntakeResult(
                requirements=HiringRequirements(
                    role="Engineer", location="Texas", country_code="us"
                ),
                needs_clarification=True,
                questions=["Please specify software, data, or mechanical engineer."],
            ),
            # After round 2 -> non-critical location ambiguity remains, max limit stops loop
            IntakeResult(
                requirements=HiringRequirements(
                    role="Software Engineer", location="Texas", country_code="us"
                ),
                needs_clarification=True,
                ambiguity_level="non_critical",
                questions=["Which city in Texas?"],
            ),
        ]
    )
    graph = build_intake_graph(llm=fake_llm, max_clarification_rounds=2)

    tid, res1 = start_intake(graph, "Engineer, Texas")
    cfg = make_thread_config(tid)
    p1 = get_interrupt_payload(graph, cfg, res1)
    assert p1 is not None and p1["clarification_round"] == 1

    # Round 1 vague answer -> triggers Round 2 interrupt
    res2 = resume_intake(graph, tid, "Tech engineer")
    p2 = get_interrupt_payload(graph, cfg, res2)
    assert p2 is not None and p2["clarification_round"] == 2
    assert res2["clarification_rounds"] == 1

    # Round 2 still vague -> max rounds reached -> finalizes without a 3rd interrupt
    res3 = resume_intake(graph, tid, "Any tech engineer across Texas")
    assert get_interrupt_payload(graph, cfg, res3) is None
    assert res3["clarification_rounds"] == 2
    assert len(res3["clarification_history"]) == 2
    assert res3["status"] == "requirements_ready"
    assert any("Maximum clarification rounds" in w for w in res3["warnings"])


def test_missing_essential_info_after_limit_returns_needs_input():
    fake_llm = FakeLLM(
        [
            IntakeResult(
                requirements=HiringRequirements(role=None, location=None, country_code=None),
                needs_clarification=True,
                questions=["What role and location are you hiring for?"],
            ),
            IntakeResult(
                requirements=HiringRequirements(role=None, location=None, country_code=None),
                needs_clarification=True,
                questions=["Please provide a job title and location."],
            ),
        ]
    )
    graph = build_intake_graph(llm=fake_llm, max_clarification_rounds=1)

    tid, res1 = start_intake(graph, "Hire someone soon")
    cfg = make_thread_config(tid)
    assert get_interrupt_payload(graph, cfg, res1) is not None

    res2 = resume_intake(graph, tid, "Not sure yet")
    assert get_interrupt_payload(graph, cfg, res2) is None
    assert res2["status"] == "needs_input"
    assert res2["requirements"]["role"] is None
    assert res2["requirements"]["location"] is None


def test_separate_thread_ids_keep_isolated_execution_state():
    fake_llm = FakeLLM(
        [
            # Thread A starts and pauses
            IntakeResult(
                requirements=HiringRequirements(
                    role="Engineer", location="Texas", country_code="us"
                ),
                needs_clarification=True,
                questions=["What kind of engineer?"],
            ),
            # Thread B runs independently to completion
            IntakeResult(
                requirements=HiringRequirements(
                    role="Data Analyst", location="Bangalore", country_code="in", currency="INR"
                ),
                needs_clarification=False,
                questions=[],
            ),
            # Thread A resumes and completes
            IntakeResult(
                requirements=HiringRequirements(
                    role="Backend Engineer", location="Austin, Texas", country_code="us", currency="USD"
                ),
                needs_clarification=False,
                questions=[],
            ),
        ]
    )
    graph = build_intake_graph(llm=fake_llm, max_clarification_rounds=2)

    tid_a, res_a1 = start_intake(graph, "Engineer, Texas", thread_id="thread-a")
    tid_b, res_b = start_intake(graph, "Data Analyst, Bangalore", thread_id="thread-b")

    assert get_interrupt_payload(graph, make_thread_config(tid_a), res_a1) is not None
    assert get_interrupt_payload(graph, make_thread_config(tid_b), res_b) is None
    assert res_b["status"] == "requirements_ready"
    assert res_b["original_request"] == "Data Analyst, Bangalore"

    res_a2 = resume_intake(graph, tid_a, "Backend Engineer in Austin")
    assert res_a2["status"] == "requirements_ready"
    assert res_a2["original_request"] == "Engineer, Texas"
    assert res_a2["requirements"]["role"] == "Backend Engineer"


def test_malformed_structured_output_retries_once_and_recovers():
    fake_llm = FakeLLM(
        [
            ValueError("Malformed structured JSON output"),
            IntakeResult(
                requirements=HiringRequirements(
                    role="Data Analyst", location="Bangalore", country_code="in", currency="INR"
                ),
                needs_clarification=False,
                questions=[],
            ),
        ]
    )
    graph = build_intake_graph(llm=fake_llm, max_clarification_rounds=2)

    _, result = start_intake(graph, "Data Analyst, Bangalore")
    assert fake_llm.runnable.calls == 2
    assert result["status"] == "requirements_ready"
    assert result["errors"] == []


def test_llm_failure_returns_failed_status_without_exposing_secrets():
    fake_llm = FakeLLM(
        [
            RuntimeError("Request failed with AIzaFakeSecretKey1234567890abcdef and ?key=secret123"),
            RuntimeError("Request failed again with AIzaFakeSecretKey1234567890abcdef"),
        ]
    )
    graph = build_intake_graph(llm=fake_llm, max_clarification_rounds=2)

    _, result = start_intake(graph, "Data Analyst, Bangalore")
    assert fake_llm.runnable.calls == 2
    assert result["status"] == "failed"
    assert len(result["errors"]) == 1
    err_text = result["errors"][0]
    assert "AIzaFakeSecretKey1234567890abcdef" not in err_text
    assert "secret123" not in err_text
    assert "[REDACTED]" in err_text


def test_generic_role_triggers_clarification_even_if_llm_flag_false():
    fake_llm = FakeLLM(
        [
            IntakeResult(
                requirements=HiringRequirements(
                    role="Engineer", location="Texas", country_code="us"
                ),
                needs_clarification=False,
                questions=[],
            ),
            IntakeResult(
                requirements=HiringRequirements(
                    role="Software Engineer", location="Austin, Texas", country_code="us"
                ),
                needs_clarification=False,
                questions=[],
            ),
        ]
    )
    graph = build_intake_graph(llm=fake_llm, max_clarification_rounds=2)

    tid, res1 = start_intake(graph, "Engineer, Texas")
    payload = get_interrupt_payload(graph, make_thread_config(tid), res1)
    assert payload is not None
    assert payload["type"] == "clarification"
    assert len(payload["questions"]) >= 1

    res2 = resume_intake(graph, tid, "Software Engineer, Austin")
    assert res2["status"] == "requirements_ready"
    assert res2["requirements"]["role"] == "Software Engineer"


def test_unresolved_generic_role_after_limit_returns_needs_input():
    fake_llm = FakeLLM(
        [
            IntakeResult(
                requirements=HiringRequirements(
                    role="Engineer", location="Texas", country_code="us"
                ),
                needs_clarification=True,
                ambiguity_level="material",
                questions=["What type of engineer?"],
            ),
            IntakeResult(
                requirements=HiringRequirements(
                    role="Engineer", location="Texas", country_code="us"
                ),
                needs_clarification=True,
                ambiguity_level="material",
                questions=[],
            ),
        ]
    )
    graph = build_intake_graph(llm=fake_llm, max_clarification_rounds=1)

    tid, res1 = start_intake(graph, "Engineer, Texas")
    assert get_interrupt_payload(graph, make_thread_config(tid), res1) is not None

    res2 = resume_intake(graph, tid, "Still deciding")
    assert res2["status"] == "needs_input"
    assert any("material ambiguity" in w.lower() or "generic_role" in w for w in res2["warnings"])


def test_confirmed_broad_scope_is_preserved_and_assumptions_consolidated():
    fake_llm = FakeLLM(
        [
            IntakeResult(
                requirements=HiringRequirements(
                    role="Engineer", location="Texas", country_code="us", currency="USD"
                ),
                needs_clarification=True,
                ambiguity_level="material",
                questions=["What type of engineer and city in Texas?"],
                assumptions=["Inferred country 'us' from Texas."],
            ),
            IntakeResult(
                requirements=HiringRequirements(
                    role="Engineer",
                    location="Texas",
                    country_code="us",
                    currency="USD",
                    broad_scope_confirmed=True,
                ),
                needs_clarification=False,
                broad_scope_confirmed=True,
                questions=[],
                assumptions=["Inferred country 'us' (United States) and currency 'USD' from location 'Texas'."],
            ),
        ]
    )
    graph = build_intake_graph(llm=fake_llm, max_clarification_rounds=2)

    tid, res1 = start_intake(graph, "Engineer, Texas")
    assert get_interrupt_payload(graph, make_thread_config(tid), res1) is not None

    res2 = resume_intake(graph, tid, "All engineers across entire Texas")
    assert res2["status"] == "requirements_ready"
    assert res2["broad_scope_confirmed"] is True
    assert len(res2["clarification_history"]) == 1
    # Shorter redundant assumption was consolidated into fuller one.
    assert "Inferred country 'us' from Texas." not in res2["assumptions"]

