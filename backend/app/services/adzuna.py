"""Reusable HTTPX client for the Adzuna Jobs Search API with bounded retries and pagination."""

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import httpx

from app.config import Settings, get_settings
from app.schemas.search import is_supported_adzuna_country

MAX_RETRY_AFTER_SECONDS = 10.0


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
    http_attempts: int = 0
    error: Optional[str] = None


@dataclass
class AdzunaPaginatedResponse:
    """Aggregated result across bounded page fetches for one Adzuna query."""

    ok: bool
    country: str
    job_title: str
    location: str
    max_days_old: Optional[int]
    results_per_page: int
    api_total_count: Optional[int] = None
    pages_requested: int = 0
    http_attempts: int = 0
    results: list[dict[str, Any]] = field(default_factory=list)
    partial: bool = False
    error: Optional[str] = None


def _parse_retry_after(headers: httpx.Headers, default_delay: float) -> float:
    """Parse numeric Retry-After header safely, clamped to a reasonable cap."""
    raw = headers.get("retry-after")
    if raw is None:
        return min(default_delay, MAX_RETRY_AFTER_SECONDS)
    try:
        parsed = float(raw.strip())
        if parsed < 0:
            return 0.0
        return min(parsed, MAX_RETRY_AFTER_SECONDS)
    except ValueError:
        return min(default_delay, MAX_RETRY_AFTER_SECONDS)


def search_jobs(
    country: str,
    job_title: str,
    location: str = "",
    page: int = 1,
    results_per_page: int = 5,
    max_days_old: Optional[int] = None,
    sort_by: Optional[str] = None,
    title_only: Optional[str] = None,
    full_time: Optional[bool] = None,
    part_time: Optional[bool] = None,
    permanent: Optional[bool] = None,
    contract: Optional[bool] = None,
    settings: Optional[Settings] = None,
    timeout: Optional[float] = None,
    max_retries: Optional[int] = None,
    remaining_http_budget: Optional[int] = None,
    transport: Optional[httpx.BaseTransport] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> AdzunaSearchResponse:
    """Query the Adzuna job search endpoint with bounded transient retries.

    Never includes ADZUNA_APP_ID or ADZUNA_APP_KEY in returned fields, logs, or
    error messages.
    """
    cfg = settings or get_settings()
    country_code = country.strip().lower()
    clean_title_only = title_only.strip() if isinstance(title_only, str) else ""
    clean_title = job_title.strip() or clean_title_only
    clean_location = location.strip()
    effective_timeout = timeout if timeout is not None else cfg.adzuna_timeout_seconds
    effective_retries = max_retries if max_retries is not None else cfg.adzuna_max_retries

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

    if not is_supported_adzuna_country(country_code):
        return AdzunaSearchResponse(
            ok=False,
            country=country_code,
            job_title=clean_title,
            location=clean_location,
            page=page,
            results_per_page=results_per_page,
            error=f"Country code '{country_code}' is not supported by Adzuna.",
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

    if max_days_old is not None and max_days_old < 1:
        return AdzunaSearchResponse(
            ok=False,
            country=country_code,
            job_title=clean_title,
            location=clean_location,
            page=page,
            results_per_page=results_per_page,
            error="max_days_old must be >= 1.",
        )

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

    if remaining_http_budget is not None and remaining_http_budget <= 0:
        return AdzunaSearchResponse(
            ok=False,
            country=country_code,
            job_title=clean_title,
            location=clean_location,
            page=page,
            results_per_page=results_per_page,
            http_attempts=0,
            error="HTTP attempt budget exhausted before sending request.",
        )

    # Endpoint path has no secrets; credentials are passed only in query params at request time.
    endpoint = f"{cfg.adzuna_base_url}/{country_code}/search/{page}"
    params: dict[str, Any] = {
        "app_id": app_id,
        "app_key": app_key,
        "results_per_page": results_per_page,
    }
    if clean_title_only:
        params["title_only"] = clean_title_only
    elif clean_title:
        params["what"] = clean_title
    if clean_location:
        params["where"] = clean_location
    if max_days_old is not None:
        params["max_days_old"] = int(max_days_old)
    if sort_by in ("relevance", "date", "salary"):
        params["sort_by"] = sort_by
    if full_time:
        params["full_time"] = 1
    if part_time:
        params["part_time"] = 1
    if permanent:
        params["permanent"] = 1
    if contract:
        params["contract"] = 1

    max_attempts = 1 + max(0, effective_retries)
    if remaining_http_budget is not None:
        max_attempts = min(max_attempts, remaining_http_budget)

    attempts = 0
    last_status: Optional[int] = None
    last_error = "Adzuna API request failed."

    client_kwargs: dict[str, Any] = {"timeout": httpx.Timeout(effective_timeout)}
    if transport is not None:
        client_kwargs["transport"] = transport

    with httpx.Client(**client_kwargs) as client:
        for attempt_idx in range(max_attempts):
            attempts += 1
            try:
                response = client.get(
                    endpoint,
                    params=params,
                    headers={"Accept": "application/json"},
                )
                last_status = response.status_code

                if response.status_code == 429:
                    last_error = "Adzuna API rate limit exceeded (HTTP 429)."
                    if attempt_idx + 1 < max_attempts:
                        delay = _parse_retry_after(
                            response.headers, default_delay=float(attempt_idx + 1)
                        )
                        if delay > 0:
                            sleep_fn(delay)
                        continue
                    break

                if 500 <= response.status_code < 600:
                    last_error = f"Adzuna API server error (HTTP {response.status_code})."
                    if attempt_idx + 1 < max_attempts:
                        sleep_fn(min(float(attempt_idx + 1), MAX_RETRY_AFTER_SECONDS))
                        continue
                    break

                response.raise_for_status()
                payload = response.json()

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
                    http_attempts=attempts,
                )

            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                last_status = status
                if status in (401, 403):
                    last_error = (
                        f"Adzuna authentication failed (HTTP {status}). "
                        "Verify ADZUNA_APP_ID and ADZUNA_APP_KEY."
                    )
                elif status in (400, 404):
                    last_error = (
                        f"Adzuna rejected the search request (HTTP {status}) for country='{country_code}'. "
                        "The country code or query parameters may be unsupported."
                    )
                else:
                    last_error = f"Adzuna API request failed with HTTP {status}."
                # Do not retry non-transient 4xx errors.
                break

            except httpx.TimeoutException:
                last_error = f"Adzuna API request timed out after {effective_timeout:.1f}s."
                if attempt_idx + 1 < max_attempts:
                    sleep_fn(min(float(attempt_idx + 1), MAX_RETRY_AFTER_SECONDS))
                    continue
                break

            except httpx.RequestError as exc:
                # Never format str(exc) because httpx request errors can include query URLs.
                last_error = f"Network error contacting Adzuna API ({type(exc).__name__})."
                if attempt_idx + 1 < max_attempts:
                    sleep_fn(min(float(attempt_idx + 1), MAX_RETRY_AFTER_SECONDS))
                    continue
                break

            except ValueError:
                last_error = "Adzuna API returned an invalid JSON payload."
                break

    return AdzunaSearchResponse(
        ok=False,
        country=country_code,
        job_title=clean_title,
        location=clean_location,
        page=page,
        results_per_page=results_per_page,
        status_code=last_status,
        http_attempts=attempts,
        error=last_error,
    )


def search_jobs_paginated(
    country: str,
    job_title: str,
    location: str = "",
    max_pages: int = 2,
    results_per_page: int = 50,
    max_days_old: Optional[int] = None,
    sort_by: Optional[str] = None,
    title_only: Optional[str] = None,
    full_time: Optional[bool] = None,
    part_time: Optional[bool] = None,
    permanent: Optional[bool] = None,
    contract: Optional[bool] = None,
    settings: Optional[Settings] = None,
    remaining_http_budget: Optional[int] = None,
    max_total_results: Optional[int] = None,
    search_fn: Callable[..., AdzunaSearchResponse] = search_jobs,
    transport: Optional[httpx.BaseTransport] = None,
) -> AdzunaPaginatedResponse:
    """Fetch up to max_pages of results while tracking HTTP budget and retaining partial hits."""
    cfg = settings or get_settings()
    budget_left = (
        remaining_http_budget
        if remaining_http_budget is not None
        else cfg.search_max_http_attempts
    )

    all_results: list[dict[str, Any]] = []
    api_total_count: Optional[int] = None
    pages_requested = 0
    total_http_attempts = 0
    last_error: Optional[str] = None
    any_success = False

    for page in range(1, max(1, max_pages) + 1):
        if budget_left <= 0:
            last_error = "HTTP attempt budget exhausted."
            break
        if max_total_results is not None and len(all_results) >= max_total_results:
            break

        kwargs: dict[str, Any] = {
            "country": country,
            "job_title": job_title,
            "location": location,
            "page": page,
            "results_per_page": results_per_page,
            "max_days_old": max_days_old,
            "sort_by": sort_by,
            "full_time": full_time,
            "part_time": part_time,
            "permanent": permanent,
            "contract": contract,
            "settings": cfg,
            "remaining_http_budget": budget_left,
        }
        if title_only is not None:
            kwargs["title_only"] = title_only
        if transport is not None:
            kwargs["transport"] = transport

        res = search_fn(**kwargs)
        pages_requested += 1
        total_http_attempts += res.http_attempts
        budget_left = max(0, budget_left - res.http_attempts)

        if not res.ok:
            last_error = res.error or "Adzuna request failed."
            break

        any_success = True
        if api_total_count is None and res.total_count is not None:
            api_total_count = res.total_count

        all_results.extend(res.results)

        # Stop early when Adzuna returns fewer items than requested or all available results are fetched.
        if len(res.results) < results_per_page:
            break
        if api_total_count is not None and len(all_results) >= api_total_count:
            break

    return AdzunaPaginatedResponse(
        ok=any_success,
        country=country.strip().lower(),
        job_title=job_title.strip(),
        location=location.strip(),
        max_days_old=max_days_old,
        results_per_page=results_per_page,
        api_total_count=api_total_count,
        pages_requested=pages_requested,
        http_attempts=total_http_attempts,
        results=all_results,
        partial=any_success and bool(last_error),
        error=last_error,
    )
