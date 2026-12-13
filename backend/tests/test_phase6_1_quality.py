"""Phase 6.1 regression tests for skill/employer normalization, recency, sample exports & limited wording."""

import json
import sys
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agent.nodes.reporting import build_deterministic_fallback_narrative, build_run_notes  # noqa: E402
from app.agent.state import create_initial_state  # noqa: E402
from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.schemas.analysis import CompensationMetrics, DemandMetrics, MarketMetrics, SkillMetrics  # noqa: E402
from app.services.demand_analyzer import _normalize_employer_name, analyze_demand  # noqa: E402
from app.services.report_exporter import render_market_brief_markdown  # noqa: E402
from app.services.skill_analyzer import aggregate_skill_metrics, normalize_skill_name  # noqa: E402


def test_skill_normalization_merges_case_and_aliases_while_preserving_distinct_tech():
    """Verify union-based ID deduplication, frequency recalculation, and distinct technology separation."""
    batch_results = [
        {
            "per_posting_results": [
                {
                    "posting_id": "p1",
                    "extracted_skills": ["Artificial Intelligence", "AI agents", "API", "Backend"],
                    "required_skills": ["Java", "SQL", "C", "React", "AWS"],
                },
                {
                    "posting_id": "p2",
                    "extracted_skills": ["Artificial intelligence", "AI Agents", "APIs", "Backend development"],
                    "required_skills": ["JavaScript", "MySQL", "C++", "React Native", "Azure"],
                },
                {
                    "posting_id": "p3",
                    "extracted_skills": ["artificial intelligence", "api"],
                    "preferred_skills": ["C#"],
                },
            ]
        }
    ]

    metrics = aggregate_skill_metrics(
        total_relevant_postings=3,
        eligible_descriptions=3,
        batch_results=batch_results,
        failed_or_unanalysed_count=0,
    )
    by_name = {m.canonical_skill: m for m in metrics.ranked_skill_metrics}

    # Case & explicit aliases merged via union of unique posting IDs
    assert "Artificial intelligence" not in by_name
    assert by_name["Artificial Intelligence"].supporting_posting_count == 3
    assert by_name["Artificial Intelligence"].supporting_posting_ids == ["p1", "p2", "p3"]
    assert by_name["Artificial Intelligence"].frequency == 1.0

    assert "AI agents" not in by_name
    assert by_name["AI Agents"].supporting_posting_count == 2
    assert by_name["APIs"].supporting_posting_count == 3
    assert by_name["Backend Development"].supporting_posting_count == 2
    assert round(by_name["Backend Development"].frequency, 4) == round(2 / 3, 4)

    # Distinct technologies preserved separately
    for distinct in (
        "Java",
        "JavaScript",
        "SQL",
        "MySQL",
        "C",
        "C++",
        "C#",
        "React",
        "React Native",
        "Artificial Intelligence",
        "AI Agents",
        "AWS",
        "Microsoft Azure",
    ):
        assert distinct in by_name, f"Expected distinct skill '{distinct}' to be preserved."

    assert normalize_skill_name("Artificial\u00a0intelligence") == "Artificial Intelligence"


def test_employer_normalization_and_recency_boundary_discrepancy():
    """Verify verified employer aliases merge cleanly, unverified stay separate, and recency notes explain boundaries."""
    assert _normalize_employer_name("CDK") == "CDK Global"
    assert _normalize_employer_name("cdk global.") == "CDK Global"
    assert _normalize_employer_name("J&amp;J Family of Companies") == "Johnson & Johnson"
    assert _normalize_employer_name("Johnson and Johnson") == "Johnson & Johnson"
    # Unverified subsidiaries remain distinct
    assert _normalize_employer_name("Oracle") == "Oracle"
    assert _normalize_employer_name("Oracle India") == "Oracle India"

    obs_ts = "2026-12-13T18:00:00Z"
    postings = [
        {"posting_id": "1", "company": "CDK", "created_at": "2026-12-10T18:00:00Z"},  # 3d (inside 7, 14, 30)
        {"posting_id": "2", "company": "CDK Global", "created_at": "2026-12-01T18:00:00Z"},  # 12d (inside 14, 30)
        {"posting_id": "3", "company": "J&J Family of Companies", "created_at": "2026-11-20T18:00:00Z"},  # 23d (inside 30)
        {"posting_id": "4", "company": "Johnson & Johnson", "created_at": "2026-11-13T12:00:00Z"},  # 30.25d (outside rolling 30d!)
    ]
    demand = analyze_demand(
        relevant_postings=postings,
        raw_retrieved_count=4,
        unique_retrieved_count=4,
        search_plan={"search_window_days": 30, "target_postings": 30, "minimum_postings": 15},
        observation_timestamp=obs_ts,
    )
    assert demand.distinct_identifiable_employers == 2
    top_map = {e.employer: e for e in demand.top_employers}
    assert top_map["CDK Global"].supporting_posting_ids == ["1", "2"]
    assert top_map["Johnson & Johnson"].supporting_posting_ids == ["3", "4"]

    # Monotonic cumulative recency and valid discrepancy explanation
    assert demand.recent_7_days_count == 1
    assert demand.recent_14_days_count == 2
    assert demand.recent_30_days_count == 3
    assert demand.recent_7_days_count <= demand.recent_14_days_count <= demand.recent_30_days_count <= demand.relevant_posting_count
    assert any("outside the exact rolling 30x24h utc cutoff" in lim.lower() for lim in demand.evidence_limitations)


def test_saved_sample_exports_security_and_missing_files(tmp_path: Path, monkeypatch: Any):
    """Verify saved sample JSON/Markdown exports, path traversal blocking, and missing file 404s."""
    from app.api import routes as api_routes

    samples_dir = tmp_path / "samples"
    good_dir = samples_dir / "demo_sample"
    good_dir.mkdir(parents=True)

    # Create valid minimal MarketBrief JSON & Markdown on disk
    state = create_initial_state("Data Analyst, Bangalore")
    state["requirements"] = {"role": "Data Analyst", "location": "Bangalore", "country_code": "in", "currency": "INR"}
    state["llm_usage"] = {
        "logical_operations": 5,
        "provider_attempts": 6,
        "successful_attempts": 5,
        "failed_attempts": 1,
        "retry_attempts": 1,
        "credential_failovers": 0,
        "model_fallbacks": 0,
        "skipped_budget_exhausted": 0,
        "model_discovery_requests": 1,
    }
    demand = analyze_demand([], 0, 0, {"search_window_days": 30, "target_postings": 30, "minimum_postings": 15}, "2026-12-13T18:00:00Z")
    comp = CompensationMetrics(
        reporting_currency="INR",
        salary_period="annual",
        total_relevant_postings=0,
        disclosed_salary_count=0,
        usable_disclosed_salary_count=0,
        predicted_salary_count=0,
        unknown_prediction_flag_count=0,
        missing_salary_count=0,
        invalid_or_incompatible_salary_count=0,
        disclosure_coverage=0.0,
        usable_salary_coverage=0.0,
        confidence="Low",
        confidence_rationale="Low",
    )
    skills = SkillMetrics(
        total_relevant_postings=0,
        eligible_descriptions=0,
        successfully_analysed_postings=0,
        analysis_coverage=0.0,
        failed_or_unanalysed_posting_count=0,
        extraction_method="unavailable",
    )
    metrics = MarketMetrics(demand=demand, compensation=comp, skills=skills, observation_timestamp="2026-12-13T18:00:00Z", batch_count=0, successful_batches=0, failed_batches=0)
    from app.agent.nodes.reporting import assemble_market_brief

    brief = assemble_market_brief(
        state=state,
        metrics=metrics,
        narrative=build_deterministic_fallback_narrative(state, metrics),
        representative=[],
        report_status="report_ready_with_limitations",
        report_id="brief-sampletest",
    )
    (good_dir / "report.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    (good_dir / "report.md").write_text(render_market_brief_markdown(brief), encoding="utf-8")

    # Also create a folder missing report.md to test graceful 404
    partial_files_dir = samples_dir / "only_json"
    partial_files_dir.mkdir(parents=True)
    (partial_files_dir / "report.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")

    monkeypatch.setattr(api_routes, "SAMPLES_DIR", samples_dir)
    monkeypatch.setattr(api_routes, "SAMPLE_LABELS", {"demo_sample": "Demo Sample"})

    cfg = Settings(_env_file=None, google_api_key="fake")
    app = create_app(settings=cfg)
    with TestClient(app) as client:
        # 1. Valid JSON & Markdown downloads
        res_json = client.get("/api/samples/demo_sample/export?format=json")
        assert res_json.status_code == 200
        assert "application/json" in res_json.headers["content-type"]
        assert "talent-market-sample-demo_sample.json" in res_json.headers["content-disposition"]
        assert json.loads(res_json.text)["run_notes"]["llm_usage"]["provider_attempts"] == 6

        res_md = client.get("/api/samples/demo_sample/export?format=markdown")
        assert res_md.status_code == 200
        assert "text/markdown" in res_md.headers["content-type"]
        assert "talent-market-sample-demo_sample.md" in res_md.headers["content-disposition"]
        assert "Gemini Usage and Budget Summary" in res_md.text

        # 2. Traversal and invalid identifiers blocked
        for bad_id in ("..%2Fbackend", "bad..id", "bad.dot"):
            assert client.get(f"/api/samples/{bad_id}/export?format=json").status_code in (400, 404)

        # 3. Missing sample / missing Markdown file handled cleanly with 404
        assert client.get("/api/samples/does_not_exist/export?format=json").status_code == 404
        assert client.get("/api/samples/only_json/export?format=markdown").status_code == 404


def test_constrained_zero_confirmed_limited_wording_preserves_broader_context():
    """Verify constrained limited reports never claim '0 retrieved' when unverified matches exist."""
    state = create_initial_state("Senior Data Analyst, Bangalore, Hybrid")
    state["requirements"] = {
        "role": "Data Analyst",
        "location": "Bangalore",
        "country_code": "in",
        "seniority": "senior",
        "work_mode": "hybrid",
        "currency": "INR",
    }
    state["unverified_constraint_count"] = 26
    state["unverified_postings"] = [{"posting_id": "u1", "title": "Data Analyst", "location": "Bangalore"}]

    demand = analyze_demand([], 28, 28, {"search_window_days": 30, "target_postings": 30, "minimum_postings": 15}, "2026-12-13T18:00:00Z")
    comp = CompensationMetrics(
        reporting_currency="INR",
        salary_period="annual",
        total_relevant_postings=0,
        disclosed_salary_count=0,
        usable_disclosed_salary_count=0,
        predicted_salary_count=0,
        unknown_prediction_flag_count=0,
        missing_salary_count=0,
        invalid_or_incompatible_salary_count=0,
        disclosure_coverage=0.0,
        usable_salary_coverage=0.0,
        confidence="Low",
        confidence_rationale="Low",
    )
    skills = SkillMetrics(
        total_relevant_postings=0,
        eligible_descriptions=0,
        successfully_analysed_postings=0,
        analysis_coverage=0.0,
        failed_or_unanalysed_posting_count=0,
        extraction_method="unavailable",
    )
    metrics = MarketMetrics(demand=demand, compensation=comp, skills=skills, observation_timestamp="2026-12-13T18:00:00Z", batch_count=0, successful_batches=0, failed_batches=0)

    narrative = build_deterministic_fallback_narrative(state, metrics)
    assert "no postings explicitly confirmed" in narrative.executive_summary.lower()
    assert "26 role- and location-matching" in narrative.executive_summary
    assert "does not imply zero vacancies" in narrative.executive_summary.lower()
    assert "0 relevant postings retrieved" not in narrative.hiring_recommendations.salary_band.rationale.lower()
    assert "no job-posting evidence was retrieved" not in narrative.hiring_outlook.rationale.lower()
    assert narrative.hiring_outlook.is_provisional is True
    assert narrative.hiring_outlook.confidence == "Low"
