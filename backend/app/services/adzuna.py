"""Minimal reusable HTTPX client for the Adzuna Jobs Search API."""

from dataclasses import dataclass, field
from typing import Any, Optional

import httpx

from app.config import Settings, get_settings


@dataclass
class AdzunaSearchResponse:
    """Structured result from a single Adzuna job search request."""

    ok: bool
    country: str
    job_title: str
    location: str
    page: int
    results_per_page: int
    status_code: Optional[int] = None
    total_count: Optional[int] = None
    results: list[dict[str, Any]] = field(default_factory=list)
    mean_salary: Optional[float] = None
    error: Optional[str] = None


def search_jobs(
    country: str,
    job_title: str,
    location: str = "",
    page: int = 1,
    results_per_page: int = 5,
    settings: Optional[Settings] = None,
    timeout: float = 15.0,
) -> AdzunaSearchResponse:
    """Query the Adzuna job search endpoint and return a safe, structured response.

    Never includes ADZUNA_APP_ID or ADZUNA_APP_KEY in returned fields, logs, or
    error messages.
    """
    country_code = country.strip().lower()
    clean_title = job_title.strip()
    clean_location = location.strip()

    if not country_code or len(country_code) != 2 or not country_code.isalpha():
        return AdzunaSearchResponse(
            ok=False,
            country=country_code,
            job_title=clean_title,
            location=clean_location,
            page=page,
            results_per_page=results_per_page,
            error=f"Invalid Adzuna country code '{country}'. Expected a 2-letter ISO code (e.g., 'in', 'us').",
        )

    if page < 1:
        return AdzunaSearchResponse(
            ok=False,
            country=country_code,
            job_title=clean_title,
            location=clean_location,
            page=page,
            results_per_page=results_per_page,
            error="Page number must be >= 1.",
        )

    if not (1 <= results_per_page <= 50):
        return AdzunaSearchResponse(
            ok=False,
            country=country_code,
            job_title=clean_title,
            location=clean_location,
            page=page,
            results_per_page=results_per_page,
            error="results_per_page must be between 1 and 50.",
        )

    cfg = settings or get_settings()
    try:
        app_id, app_key = cfg.require_adzuna_credentials()
    except ValueError as exc:
        return AdzunaSearchResponse(
            ok=False,
            country=country_code,
            job_title=clean_title,
            location=clean_location,
            page=page,
            results_per_page=results_per_page,
            error=str(exc),
        )

    # Endpoint path has no secrets; credentials are passed only in query params at request time.
    endpoint = f"{cfg.adzuna_base_url}/{country_code}/search/{page}"
    params: dict[str, Any] = {
        "app_id": app_id,
        "app_key": app_key,
        "results_per_page": results_per_page,
    }
    if clean_title:
        params["what"] = clean_title
    if clean_location:
        params["where"] = clean_location

    try:
        with httpx.Client(timeout=httpx.Timeout(timeout)) as client:
            response = client.get(
                endpoint,
                params=params,
                headers={"Accept": "application/json"},
            )
            response.raise_for_status()
            payload = response.json()
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        if status in (401, 403):
            message = (
                f"Adzuna authentication failed (HTTP {status}). "
                "Verify ADZUNA_APP_ID and ADZUNA_APP_KEY."
            )
        elif status == 429:
            message = "Adzuna API rate limit exceeded (HTTP 429)."
        elif status in (400, 404):
            message = (
                f"Adzuna rejected the search request (HTTP {status}) for country='{country_code}'. "
                "The country code or query parameters may be unsupported."
            )
        else:
            message = f"Adzuna API request failed with HTTP {status}."

        return AdzunaSearchResponse(
            ok=False,
            country=country_code,
            job_title=clean_title,
            location=clean_location,
            page=page,
            results_per_page=results_per_page,
            status_code=status,
            error=message,
        )
    except httpx.TimeoutException:
        return AdzunaSearchResponse(
            ok=False,
            country=country_code,
            job_title=clean_title,
            location=clean_location,
            page=page,
            results_per_page=results_per_page,
            error=f"Adzuna API request timed out after {timeout:.1f}s.",
        )
    except httpx.RequestError as exc:
        # Never format str(exc) because httpx request errors can include query URLs.
        return AdzunaSearchResponse(
            ok=False,
            country=country_code,
            job_title=clean_title,
            location=clean_location,
            page=page,
            results_per_page=results_per_page,
            error=f"Network error contacting Adzuna API ({type(exc).__name__}).",
        )
    except ValueError:
        return AdzunaSearchResponse(
            ok=False,
            country=country_code,
            job_title=clean_title,
            location=clean_location,
            page=page,
            results_per_page=results_per_page,
            error="Adzuna API returned an invalid JSON payload.",
        )

    raw_results = payload.get("results")
    results_list = raw_results if isinstance(raw_results, list) else []

    return AdzunaSearchResponse(
        ok=True,
        country=country_code,
        job_title=clean_title,
        location=clean_location,
        page=page,
        results_per_page=results_per_page,
        status_code=response.status_code,
        total_count=payload.get("count"),
        results=results_list,
        mean_salary=payload.get("mean"),
    )
