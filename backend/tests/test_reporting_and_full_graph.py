"""Tests for MarketBrief validation, JSON/Markdown export, and full Phase 4 Scout graph."""

import json
import sys
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agent.graph import (
    build_scout_graph,
    get_interrupt_payload,
    make_thread_config,
    resume_scout,
    start_scout,
)
from app.agent.nodes.validation import validate_report
from app.agent.state import create_initial_state
from app.config import Settings
from app.schemas.analysis import BatchAnalysisLLMOutput, PostingAnalysis
from app.schemas.hiring import HiringRequirements, IntakeResult
from app.schemas.report import (
    HiringOutlook,
    HiringRecommendations,
    MarketBrief,
    MarketInsight,
    ReportNarrativeLLMOutput,
    SalaryBandRecommendation,
)
from app.schemas.search import SearchPlanLLMOutput
from app.services.adzuna import AdzunaPaginatedResponse
from app.services.report_exporter import (
    export_market_brief_json,
    render_market_brief_markdown,
)


class FullPhase4FakeLLM:
    """Routes scripted structured/tool calls by schema or call sequence."""

    def __init__(
        self,
        intake_steps: list[IntakeResult],
        plan_steps: list[SearchPlanLLMOutput],
        tool_messages: list[AIMessage],
        batch_handler,
        report_steps: list[Any],
    ):
        self.intake_steps = list(intake_steps)
        self.plan_steps = list(plan_steps)
        self.tool_messages = list(tool_messages)
        self.batch_handler = batch_handler
        self.report_steps = list(report_steps)
        self.batch_calls = 0

    def with_structured_output(self, schema: Any):
        parent = self

        class _Structured:
            def invoke(self, messages: Any) -> Any:
                name = getattr(schema, "__name__", "")
                if name == "IntakeResult":
                    item = parent.intake_steps.pop(0)
                elif name == "SearchPlanLLMOutput":
                    item = parent.plan_steps.pop(0)
                elif name == "BatchAnalysisLLMOutput":
                    parent.batch_calls += 1
                    item = parent.batch_handler(parent.batch_calls, messages)
                elif name == "ReportNarrativeLLMOutput":
                    item = parent.report_steps.pop(0)
                else:
                    raise ValueError(f"Unexpected schema: {name}")

                if isinstance(item, Exception):
                    raise item
                return item

        return _Structured()

    def bind_tools(self, _tools: list[Any]):
        parent = self

        class _Tools:
            def invoke(self, _messages: Any) -> AIMessage:
                if not parent.tool_messages:
                    return AIMessage(content="Done.")
                item = parent.tool_messages.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item

        return _Tools()


def _cfg(**overrides: Any) -> Settings:
    defaults = {
        "google_api_key": "AIzaFakeSecretKeyForTests1234567",
        "adzuna_app_id": "fake-adzuna-id-999",
        "adzuna_app_key": "fake-adzuna-key-888",
        "search_results_per_page": 50,
        "search_min_postings": 2,
        "search_target_postings": 4,
        "search_max_unique_postings": 300,
        "search_max_title_variants": 4,
        "search_max_broadening_attempts": 2,
        "search_max_http_attempts": 15,
        "search_max_tool_rounds": 3,
        "analysis_batch_size": 30,
        "analysis_max_llm_calls": 20,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _make_posting(pid: str, title: str = "Data Analyst", loc: str = "Bangalore", sal_min=800000, sal_max=1200000) -> dict[str, Any]:
    return {
        "id": pid,
        "title": title,
        "company": {"display_name": f"Employer {int(pid) % 5 if pid.isdigit() else 1}"},
        "location": {"display_name": loc},
        "description": f"Hiring {title} in {loc} with SQL, Python, and Power BI skills.",
        "created": "2026-12-10T10:00:00Z",
        "salary_min": sal_min,
        "salary_max": sal_max,
        "salary_is_predicted": "0" if sal_min else None,
        "redirect_url": f"https://www.adzuna.in/details/{pid}",
    }


def _valid_narrative(posting_ids: list[str], support_count: int, with_salary: bool = True) -> ReportNarrativeLLMOutput:
    return ReportNarrativeLLMOutput(
        executive_summary="Observed active hiring for the requested role based on real Adzuna job advertisements.",
        key_insights=[
            MarketInsight(
                insight_text="Strong recurring demand for SQL and Python across analysed postings.",
                category="skills",
                confidence="Medium",
                supporting_posting_count=min(support_count, len(posting_ids)),
                supporting_posting_ids=posting_ids[:2],
                metric_references=["skills.ranked_skill_metrics"],
            )
        ],
        hiring_recommendations=HiringRecommendations(
            suggested_job_title="Data Analyst",
            suggested_title_rationale="Matches observed relevant postings.",
            salary_band=(
                SalaryBandRecommendation(
                    status="supported",
                    currency="INR",
                    period="annual",
                    recommended_min=800000.0,
                    recommended_max=1200000.0,
                    rationale="Matches observed disclosed salary range.",
                )
                if with_salary
                else SalaryBandRecommendation(
                    status="unavailable",
                    rationale="Insufficient disclosed salary evidence.",
                )
            ),
            priority_skills=["SQL", "Python"],
            priority_skills_rationale="Top recurring skills in analysed postings.",
        ),
        hiring_outlook=HiringOutlook(
            classification="Competitive",
            is_provisional=True,
            rationale="Directional signal only; candidate supply is not measured.",
            confidence="Medium",
            supporting_posting_count=support_count,
        ),
    )


def test_complete_scout_graph_clear_request_to_validated_json_and_markdown():
    cfg = _cfg(search_min_postings=2, search_target_postings=3)
    fake_llm = FullPhase4FakeLLM(
        intake_steps=[
            IntakeResult(
                requirements=HiringRequirements(
                    role="Data Analyst", location="Bangalore", country_code="in", currency="INR"
                ),
                needs_clarification=False,
            )
        ],
        plan_steps=[
            SearchPlanLLMOutput(
                canonical_role="Data Analyst",
                alternative_titles=["BI Analyst"],
                search_keywords=["SQL", "Python"],
                planning_rationale="Analytics roles",
            )
        ],
        tool_messages=[
            AIMessage(
                content="",
                tool_calls=[{"id": "c1", "name": "search_job_postings", "args": {"title_query": "Data Analyst"}}],
            )
        ],
        batch_handler=lambda _n, _m: BatchAnalysisLLMOutput(
            posting_analyses=[
                PostingAnalysis(posting_id="1", extracted_skills=["SQL", "Python", "PowerBI"]),
                PostingAnalysis(posting_id="2", extracted_skills=["SQL", "Python"]),
                PostingAnalysis(posting_id="3", extracted_skills=["SQL"]),
            ]
        ),
        report_steps=[_valid_narrative(["1", "2", "3"], 3, with_salary=True)],
    )

    def fake_adzuna(**kwargs: Any) -> AdzunaPaginatedResponse:
        return AdzunaPaginatedResponse(
            ok=True,
            country="in",
            job_title=kwargs["job_title"],
            location=kwargs["location"],
            max_days_old=kwargs["max_days_old"],
            results_per_page=kwargs["results_per_page"],
            api_total_count=3,
            pages_requested=1,
            http_attempts=1,
            results=[_make_posting("1"), _make_posting("2"), _make_posting("3")],
        )

    graph = build_scout_graph(llm=fake_llm, settings=cfg, adzuna_paginated_fn=fake_adzuna)
    _, res = start_scout(graph, "Data Analyst, Bangalore")

    assert res["status"] == "report_ready"
    assert res["report_validation"]["valid"] is True
    brief = MarketBrief.model_validate(res["market_brief"])
    assert brief.hiring_demand.relevant_posting_count == 3
    assert brief.compensation.median == 1000000.0
    assert brief.in_demand_skills.ranked_skill_metrics[0].canonical_skill == "SQL"

    json_str = export_market_brief_json(brief, cfg)
    md_str = res["markdown_report"]
    parsed_json = json.loads(json_str)
    assert parsed_json["hiring_demand"]["relevant_posting_count"] == 3
    assert "# Talent Market Intelligence Report" in md_str
    assert "## Run Notes and Limitations" in md_str
    assert "AIzaFakeSecretKeyForTests1234567" not in json_str
    assert "AIzaFakeSecretKeyForTests1234567" not in md_str


def test_complete_scout_graph_ambiguous_interrupt_resume_and_more_than_200_postings():
    cfg = _cfg(
        search_min_postings=50,
        search_target_postings=210,
        search_max_unique_postings=250,
        analysis_batch_size=30,
        analysis_max_llm_calls=15,
    )

    def batch_handler(_n: int, messages: list[Any]) -> BatchAnalysisLLMOutput:
        human = messages[1].content
        start = human.index("<job_descriptions>") + len("<job_descriptions>")
        end = human.index("</job_descriptions>")
        items = json.loads(human[start:end])
        return BatchAnalysisLLMOutput(
            posting_analyses=[
                PostingAnalysis(posting_id=item["posting_id"], extracted_skills=["Python", "SQL"])
                for item in items
            ]
        )

    fake_llm = FullPhase4FakeLLM(
        intake_steps=[
            IntakeResult(
                requirements=HiringRequirements(role="Engineer", location="Texas", country_code="us", currency="USD"),
                needs_clarification=True,
                ambiguity_level="material",
                questions=["What type of engineer and which city?"],
            ),
            IntakeResult(
                requirements=HiringRequirements(role="Software Engineer", location="Austin, Texas", country_code="us", currency="USD"),
                needs_clarification=False,
            ),
        ],
        plan_steps=[
            SearchPlanLLMOutput(
                canonical_role="Software Engineer",
                alternative_titles=["Software Developer"],
                search_keywords=["Python"],
                planning_rationale="Software roles in Austin",
            )
        ],
        tool_messages=[
            AIMessage(
                content="",
                tool_calls=[{"id": "c_us", "name": "search_job_postings", "args": {"title_query": "Software Engineer"}}],
            )
        ],
        batch_handler=batch_handler,
        report_steps=[_valid_narrative(["1", "2"], 212, with_salary=True)],
    )

    def large_adzuna(**kwargs: Any) -> AdzunaPaginatedResponse:
        items = [
            _make_posting(str(i), "Software Engineer", "Austin, TX", sal_min=120000, sal_max=160000)
            for i in range(1, 213)  # 212 relevant postings (> 200!)
        ]
        return AdzunaPaginatedResponse(
            ok=True,
            country="us",
            job_title=kwargs["job_title"],
            location=kwargs["location"],
            max_days_old=kwargs["max_days_old"],
            results_per_page=kwargs["results_per_page"],
            api_total_count=212,
            pages_requested=5,
            http_attempts=5,
            results=items,
        )

    graph = build_scout_graph(llm=fake_llm, settings=cfg, adzuna_paginated_fn=large_adzuna)
    tid, res1 = start_scout(graph, "Engineer, Texas")
    assert get_interrupt_payload(graph, make_thread_config(tid), res1) is not None

    res2 = resume_scout(graph, tid, "Software Engineer, Austin")
    assert res2["status"] == "report_ready"
    assert fake_llm.batch_calls == 8  # 212 / 30 -> 8 batches!
    assert len(res2["analysed_posting_ids"]) == 212
    brief = MarketBrief.model_validate(res2["market_brief"])
    assert len(brief.run_notes.clarification_history) == 1
    assert brief.in_demand_skills.successfully_analysed_postings == 212


def test_no_postings_skips_llm_analysis_and_returns_provisional_report():
    cfg = _cfg(search_max_broadening_attempts=0)
    fake_llm = FullPhase4FakeLLM(
        intake_steps=[
            IntakeResult(
                requirements=HiringRequirements(role="Data Analyst", location="Bangalore", country_code="in"),
                needs_clarification=False,
            )
        ],
        plan_steps=[
            SearchPlanLLMOutput(
                canonical_role="Data Analyst",
                alternative_titles=[],
                search_keywords=["SQL"],
                planning_rationale="Test",
            )
        ],
        tool_messages=[
            AIMessage(content="", tool_calls=[{"id": "c1", "name": "search_job_postings", "args": {"title_query": "Data Analyst"}}]),
        ],
        batch_handler=lambda _n, _m: (_ for _ in ()).throw(AssertionError("Batch analysis must be skipped when 0 postings.")),
        report_steps=[],
    )

    def empty_adzuna(**kwargs: Any) -> AdzunaPaginatedResponse:
        return AdzunaPaginatedResponse(
            ok=True,
            country="in",
            job_title=kwargs["job_title"],
            location=kwargs["location"],
            max_days_old=kwargs["max_days_old"],
            results_per_page=kwargs["results_per_page"],
            api_total_count=0,
            pages_requested=1,
            http_attempts=1,
            results=[],
        )

    graph = build_scout_graph(llm=fake_llm, settings=cfg, adzuna_paginated_fn=empty_adzuna)
    _, res = start_scout(graph, "Data Analyst, Bangalore")
    assert res["status"] == "report_ready_with_limitations"
    assert res["analysis_call_count"] == 0
    brief = MarketBrief.model_validate(res["market_brief"])
    assert brief.hiring_outlook.is_provisional is True
    assert brief.hiring_outlook.confidence == "Low"
    assert "Insufficient disclosed salary evidence." in res["markdown_report"]


def test_validation_strips_fabricated_ids_and_rejects_invented_salary_band():
    cfg = _cfg()
    state = create_initial_state("Data Analyst, Bangalore")
    state["requirements"] = HiringRequirements(
        role="Data Analyst", location="Bangalore", country_code="in", currency="INR"
    ).model_dump(mode="json")
    state["relevant_postings"] = [_make_posting("1", sal_min=None, sal_max=None)]
    state["relevant_count"] = 1

    # Aggregate deterministic metrics (0 usable salaries)
    from app.agent.nodes.aggregation import aggregate_market_metrics

    agg = aggregate_market_metrics(state, settings=cfg)
    state.update(agg)

    # Inject a flawed MarketBrief citing unknown ID '999' and inventing a salary band!
    bad_narrative = ReportNarrativeLLMOutput(
        executive_summary="Test summary.",
        key_insights=[
            MarketInsight(
                insight_text="Fake insight citing bad ID",
                category="skills",
                confidence="Low",
                supporting_posting_count=5,  # > relevant_count 1 and bad ID!
                supporting_posting_ids=["999"],
            )
        ],
        hiring_recommendations=HiringRecommendations(
            suggested_job_title="Data Analyst",
            suggested_title_rationale="Test",
            salary_band=SalaryBandRecommendation(
                status="supported",
                currency="INR",
                period="annual",
                recommended_min=500000.0,
                recommended_max=900000.0,
                rationale="Invented range",
            ),
            priority_skills=[],
            priority_skills_rationale="None",
        ),
        hiring_outlook=HiringOutlook(
            classification="Favourable",
            is_provisional=False,
            rationale="Looks good",
            confidence="High",  # Invalid High confidence for outlook!
            supporting_posting_count=1,
        ),
    )

    from app.agent.nodes.reporting import assemble_market_brief
    from app.schemas.analysis import MarketMetrics

    brief = assemble_market_brief(
        state=state,
        metrics=MarketMetrics.model_validate(state["market_metrics"]),
        narrative=bad_narrative,
        representative=[],
        report_status="report_ready",
    )
    state["market_brief"] = brief.model_dump(mode="json")

    # Corrective LLM also fails -> deterministic repair fixes/strips unsupported claims!
    failing_llm = FullPhase4FakeLLM([], [], [], lambda *_: None, [RuntimeError("429 quota exhausted")])
    val_out = validate_report(state, llm=failing_llm, settings=cfg)
    fixed_brief = MarketBrief.model_validate(val_out["market_brief"])
    assert val_out["report_validation"]["valid"] is True
    assert fixed_brief.key_insights == []  # Fabricated insight stripped
    assert fixed_brief.hiring_recommendations.salary_band.status == "unavailable"
    assert fixed_brief.hiring_recommendations.salary_band.recommended_min is None
    assert fixed_brief.hiring_outlook.confidence == "Low"


def test_outlook_confidence_capped_at_low_when_skills_unavailable():
    from app.schemas.analysis import CompensationMetrics, DemandMetrics, SkillMetrics
    from app.services.confidence import score_outlook_confidence

    cfg = _cfg()
    demand = DemandMetrics(
        relevant_posting_count=63,
        raw_retrieved_count=63,
        unique_retrieved_count=63,
        distinct_identifiable_employers=55,
        unknown_employer_count=0,
        actual_search_window_days=30,
        observation_timestamp="2026-12-13T10:00:00Z",
        target_postings=250,
        minimum_postings=50,
        target_reached=False,
        minimum_reached=True,
        confidence="High",
        confidence_rationale="Observed sample only.",
    )
    comp = CompensationMetrics(
        reporting_currency="INR",
        salary_period="annual",
        total_relevant_postings=63,
        disclosed_salary_count=5,
        usable_disclosed_salary_count=5,
        predicted_salary_count=0,
        unknown_prediction_flag_count=0,
        missing_salary_count=58,
        invalid_or_incompatible_salary_count=0,
        disclosure_coverage=0.08,
        usable_salary_coverage=0.08,
        confidence="Low",
        confidence_rationale="Low salary support.",
    )
    skills = SkillMetrics(
        total_relevant_postings=63,
        eligible_descriptions=63,
        successfully_analysed_postings=0,
        analysis_coverage=0.0,
        failed_or_unanalysed_posting_count=63,
        extraction_method="unavailable",
    )
    conf, rationale = score_outlook_confidence(demand, comp, skills, settings=cfg)
    assert conf == "Low"
    assert "unavailable" in rationale.lower()
