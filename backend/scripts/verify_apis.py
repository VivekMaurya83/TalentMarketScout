"""Verify Gemini and Adzuna API connectivity and capabilities for Phase 1.

Run from backend/ with:
    python -m scripts.verify_apis
"""

import sys
from pathlib import Path

# Allow running directly as `python scripts/verify_apis.py` as well as `python -m scripts.verify_apis`.
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.config import ENV_FILE_PATH, Settings, get_settings
from app.services.adzuna import AdzunaSearchResponse, search_jobs
from app.services.llm import create_gemini_llm


class RoleSummaryCheck(BaseModel):
    """Minimal schema for verifying Gemini Pydantic structured output."""

    role: str = Field(description="Normalized job title")
    country_code: str = Field(description="Two-letter lowercase ISO country code")


@tool
def get_market_currency(country_code: str) -> str:
    """Return the local currency code for a 2-letter country code."""
    currencies = {"in": "INR", "us": "USD"}
    return currencies.get(country_code.lower(), "UNKNOWN")


def verify_gemini(settings: Settings) -> dict[str, str]:
    """Run minimal Gemini capability checks and return status per check."""
    results = {
        "model_discovery": "SKIPPED",
        "text_generation": "SKIPPED",
        "structured_output": "SKIPPED",
        "tool_calling": "SKIPPED",
    }

    if not settings.has_gemini_credentials():
        missing = ", ".join(settings.missing_gemini_fields())
        print(f"[Gemini] SKIPPED - Missing {missing} in {ENV_FILE_PATH}")
        for key, status in results.items():
            print(f"  - {key}: {status}")
        return results

    try:
        llm = create_gemini_llm(settings=settings, temperature=0.0, verify_model=True)
        results["model_discovery"] = "PASS"
        print(f"[Gemini] Model verified: {llm.model}")
    except Exception as exc:
        results["model_discovery"] = "FAIL"
        for key in ("text_generation", "structured_output", "tool_calling"):
            results[key] = "FAIL"
        print(f"[Gemini] model_discovery: FAIL ({exc})")
        return results

    # 1. Basic text generation
    try:
        msg = llm.invoke("Reply with the single word: OK")
        content = getattr(msg, "content", "")
        if content:
            results["text_generation"] = "PASS"
            print(f"  - text_generation: PASS (reply={str(content).strip()[:60]!r})")
        else:
            results["text_generation"] = "FAIL"
            print("  - text_generation: FAIL (empty response)")
    except Exception as exc:
        results["text_generation"] = "FAIL"
        print(f"  - text_generation: FAIL ({type(exc).__name__}: {exc})")

    # 2. Pydantic structured output
    try:
        structured_llm = llm.with_structured_output(RoleSummaryCheck)
        parsed = structured_llm.invoke(
            "Extract role and 2-letter country code for: Data Analyst in India"
        )
        if isinstance(parsed, RoleSummaryCheck) and parsed.role and parsed.country_code:
            results["structured_output"] = "PASS"
            print(
                f"  - structured_output: PASS (role={parsed.role!r}, country_code={parsed.country_code!r})"
            )
        else:
            results["structured_output"] = "FAIL"
            print("  - structured_output: FAIL (unexpected schema output)")
    except Exception as exc:
        results["structured_output"] = "FAIL"
        print(f"  - structured_output: FAIL ({type(exc).__name__}: {exc})")

    # 3. Model-bound tool calling
    try:
        tool_llm = llm.bind_tools([get_market_currency])
        tool_response = tool_llm.invoke(
            "Use get_market_currency to find the currency for country_code 'in'."
        )
        tool_calls = getattr(tool_response, "tool_calls", None) or []
        called_names = [call.get("name") for call in tool_calls]
        if "get_market_currency" in called_names:
            results["tool_calling"] = "PASS"
            print(f"  - tool_calling: PASS (tool_calls={tool_calls})")
        else:
            results["tool_calling"] = "FAIL"
            print(f"  - tool_calling: FAIL (expected get_market_currency, got {called_names})")
    except Exception as exc:
        results["tool_calling"] = "FAIL"
        print(f"  - tool_calling: FAIL ({type(exc).__name__}: {exc})")

    return results


def _inspect_adzuna_response(label: str, res: AdzunaSearchResponse) -> str:
    """Print diagnostic details for a single Adzuna search without exposing secrets."""
    print(f"\n[Adzuna: {label}]")
    print(f"  Query: title={res.job_title!r}, location={res.location!r}, country={res.country!r}")

    if not res.ok:
        print(f"  HTTP status: {res.status_code if res.status_code is not None else 'N/A'}")
        print(f"  Status: FAIL - {res.error}")
        return "FAIL"

    print(f"  HTTP status: {res.status_code} (SUCCESS)")
    print(f"  API-reported total results: {res.total_count}")
    print(f"  Postings returned in page: {len(res.results)}")

    if len(res.results) == 0:
        print(
            "  Connectivity note: API call succeeded, but returned 0 postings for this query/location."
        )
        return "PASS"

    all_fields = sorted({key for item in res.results for key in item.keys()})
    print(f"  Available posting fields ({len(all_fields)}): {all_fields}")

    def _has_field(field_name: str) -> bool:
        return any(item.get(field_name) is not None for item in res.results)

    print("  Key field presence:")
    print(f"    - title: {_has_field('title')}")
    print(f"    - company: {_has_field('company')}")
    print(f"    - location: {_has_field('location')}")
    print(f"    - description: {_has_field('description')}")
    print(f"    - created (creation date): {_has_field('created')}")
    print(
        f"    - salary (salary_min / salary_max): "
        f"salary_min={_has_field('salary_min')}, salary_max={_has_field('salary_max')}"
    )
    print(f"    - salary_is_predicted: {_has_field('salary_is_predicted')}")

    return "PASS"


def verify_adzuna(settings: Settings) -> dict[str, str]:
    """Run the Phase 1 Adzuna searches for India and the US."""
    searches = [
        ("India (in)", "in", "Data Analyst", "Bangalore, India"),
        ("United States (us)", "us", "Software Engineer", "Austin, Texas, United States"),
    ]
    statuses: dict[str, str] = {}

    if not settings.has_adzuna_credentials():
        missing = ", ".join(settings.missing_adzuna_fields())
        print(f"\n[Adzuna] SKIPPED - Missing {missing} in {ENV_FILE_PATH}")
        for label, _, _, _ in searches:
            statuses[label] = "SKIPPED"
            print(f"  - {label}: SKIPPED")
        return statuses

    for label, country, title, location in searches:
        response = search_jobs(
            country=country,
            job_title=title,
            location=location,
            page=1,
            results_per_page=3,
            settings=settings,
        )
        statuses[label] = _inspect_adzuna_response(label, response)

    return statuses


def main() -> None:
    print("=== Phase 1 API Verification ===")
    print(f"Config path: {ENV_FILE_PATH} (exists={ENV_FILE_PATH.exists()})")

    settings = get_settings()
    gemini_status = verify_gemini(settings)
    adzuna_status = verify_adzuna(settings)

    print("\n=== Summary ===")
    for name, status in gemini_status.items():
        print(f"Gemini.{name}: {status}")
    for name, status in adzuna_status.items():
        print(f"Adzuna.{name}: {status}")


if __name__ == "__main__":
    main()
