"""Tests for posting normalization, deduplication, and deterministic relevance filtering."""

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.schemas.hiring import WorkMode
from app.schemas.search import SearchPlan
from app.services.posting_processor import (
    classify_posting_relevance,
    deduplicate_postings,
    normalize_raw_posting,
    parse_salary_is_predicted,
    process_raw_postings,
)


def _sample_plan(**overrides) -> SearchPlan:
    defaults = {
        "canonical_role": "Data Analyst",
        "title_variants": ["Data Analyst", "Business Intelligence Analyst"],
        "search_keywords": ["sql", "analytics"],
        "location": "Bangalore",
        "country_code": "in",
        "search_window_days": 30,
        "target_postings": 50,
        "minimum_postings": 10,
        "max_unique_postings": 100,
        "planning_rationale": "Test plan",
    }
    defaults.update(overrides)
    return SearchPlan(**defaults)


def test_salary_is_predicted_parsing_handles_strings_and_unknowns():
    assert parse_salary_is_predicted("0") is False
    assert parse_salary_is_predicted(0) is False
    assert parse_salary_is_predicted(False) is False
    assert parse_salary_is_predicted("false") is False

    assert parse_salary_is_predicted("1") is True
    assert parse_salary_is_predicted(1) is True
    assert parse_salary_is_predicted(True) is True
    assert parse_salary_is_predicted("true") is True

    assert parse_salary_is_predicted(None) is None
    assert parse_salary_is_predicted("") is None
    assert parse_salary_is_predicted("unknown") is None


def test_normalization_nested_fields_malformed_numbers_and_timestamps():
    raw = {
        "id": 987654,
        "title": "  Senior Data Analyst  ",
        "company": {"display_name": "Acme Corp"},
        "location": {"display_name": "Bengaluru, Karnataka"},
        "category": {"label": "IT Jobs"},
        "description": "SQL and Python analytics.",
        "created": "2026-12-01T10:30:00Z",
        "salary_min": "not-a-number",
        "salary_max": 1200000,
        "salary_is_predicted": "0",
        "redirect_url": "https://example.com/job/987654",
    }
    norm = normalize_raw_posting(raw, country_code="in", source_query="q1")
    assert norm is not None
    assert norm.posting_id == "987654"
    assert norm.company == "Acme Corp"
    assert norm.location == "Bengaluru, Karnataka"
    assert norm.category == "IT Jobs"
    assert norm.created_at == "2026-12-01T10:30:00Z"
    assert norm.salary_min is None
    assert norm.salary_max == 1200000.0
    assert norm.salary_is_predicted is False
    assert norm.currency == "INR"
    assert norm.currency_source == "adzuna_country_convention"
    assert norm.salary_period == "annual"

    # Invalid timestamp & missing optional fields must stay None, not crash.
    raw_minimal = {"title": "Data Analyst", "created": "bad-date"}
    norm_min = normalize_raw_posting(raw_minimal, country_code="in")
    assert norm_min is not None
    assert norm_min.created_at is None
    assert norm_min.company is None
    assert norm_min.salary_is_predicted is None
    assert norm_min.currency is None


def test_deduplication_across_queries_and_distinct_ids_not_merged():
    p1 = normalize_raw_posting(
        {"id": "101", "title": "Data Analyst", "company": {"display_name": "X"}, "location": {"display_name": "Bangalore"}},
        country_code="in",
        source_query="query_1",
    )
    p1_dup = normalize_raw_posting(
        {"id": "101", "title": "Data Analyst", "company": {"display_name": "X"}, "location": {"display_name": "Bangalore"}},
        country_code="in",
        source_query="query_2",
    )
    # Same title/company/location, DIFFERENT id -> legitimate separate posting!
    p2_distinct = normalize_raw_posting(
        {"id": "102", "title": "Data Analyst", "company": {"display_name": "X"}, "location": {"display_name": "Bangalore"}},
        country_code="in",
        source_query="query_2",
    )
    assert p1 and p1_dup and p2_distinct

    unique, dup_count = deduplicate_postings([p1, p1_dup, p2_distinct])
    assert dup_count == 1
    assert len(unique) == 2
    assert unique[0].source_queries == ["query_1", "query_2"]


def test_relevance_filtering_rejects_unrelated_and_respects_constraints():
    plan = _sample_plan()

    good = normalize_raw_posting(
        {"id": "1", "title": "Data Analyst", "location": {"display_name": "Bengaluru"}, "description": "SQL analytics"},
        country_code="in",
    )
    unrelated = normalize_raw_posting(
        {"id": "2", "title": "Data Entry Operator", "location": {"display_name": "Bangalore"}, "description": "Typing"},
        country_code="in",
    )
    wrong_city = normalize_raw_posting(
        {"id": "3", "title": "Data Analyst", "location": {"display_name": "Mumbai"}, "description": "SQL"},
        country_code="in",
    )
    assert good and unrelated and wrong_city

    assert classify_posting_relevance(good, plan)[0] == "relevant"
    assert classify_posting_relevance(unrelated, plan)[0] == "irrelevant"
    assert classify_posting_relevance(wrong_city, plan)[0] == "irrelevant"

    # Remote work_mode constraint: missing work-mode info is uncertain, NOT relevant!
    remote_plan = _sample_plan(work_mode=WorkMode.REMOTE)
    assert classify_posting_relevance(good, remote_plan)[0] == "uncertain"

    onsite_job = normalize_raw_posting(
        {"id": "4", "title": "Data Analyst", "location": {"display_name": "Bangalore"}, "description": "100% onsite office role"},
        country_code="in",
    )
    remote_job = normalize_raw_posting(
        {"id": "5", "title": "Remote Data Analyst", "location": {"display_name": "Bangalore"}, "description": "Work from home"},
        country_code="in",
    )
    assert onsite_job and remote_job
    assert classify_posting_relevance(onsite_job, remote_plan)[0] == "irrelevant"
    assert classify_posting_relevance(remote_job, remote_plan)[0] == "relevant"

    # Seniority constraint
    senior_plan = _sample_plan(seniority="Senior")
    junior_job = normalize_raw_posting(
        {"id": "6", "title": "Junior Data Analyst", "location": {"display_name": "Bangalore"}, "description": "Entry level"},
        country_code="in",
    )
    assert junior_job
    assert classify_posting_relevance(junior_job, senior_plan)[0] == "irrelevant"


def test_reprocessing_across_broadening_does_not_double_count_duplicates():
    plan = _sample_plan()
    raw = [
        {"id": "1", "title": "Data Analyst", "location": {"display_name": "Bangalore"}, "description": "SQL"},
        {"id": "1", "title": "Data Analyst", "location": {"display_name": "Bangalore"}, "description": "SQL"},
        {"title": ""},  # invalid record
    ]
    res1 = process_raw_postings(raw, plan)
    res2 = process_raw_postings(raw, plan)
    assert res1["duplicate_count"] == 1
    assert res2["duplicate_count"] == 1
    assert res2["invalid_posting_count"] == 1
    assert res2["relevant_count"] == 1
