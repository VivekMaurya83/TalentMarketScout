"""Deterministic normalization, deduplication, and relevance filtering for job postings."""

import math
import re
from datetime import datetime, timezone
from typing import Any, Optional

from app.schemas.hiring import WorkMode
from app.schemas.posting import NormalizedJobPosting, RelevanceClassification
from app.schemas.search import SearchPlan

# Standard Adzuna country-to-currency conventions for explicit provider markets.
ADZUNA_COUNTRY_CURRENCY: dict[str, str] = {
    "at": "EUR",
    "au": "AUD",
    "be": "EUR",
    "br": "BRL",
    "ca": "CAD",
    "ch": "CHF",
    "de": "EUR",
    "es": "EUR",
    "fr": "EUR",
    "gb": "GBP",
    "in": "INR",
    "it": "EUR",
    "mx": "MXN",
    "nl": "EUR",
    "nz": "NZD",
    "pl": "PLN",
    "sg": "SGD",
    "us": "USD",
    "za": "ZAR",
}

LOCATION_ALIASES: dict[str, tuple[str, ...]] = {
    "bangalore": ("bangalore", "bengaluru"),
    "bengaluru": ("bangalore", "bengaluru"),
    "mumbai": ("mumbai", "bombay"),
    "chennai": ("chennai", "madras"),
    "kolkata": ("kolkata", "calcutta"),
    "delhi": ("delhi", "new delhi", "ncr"),
    "texas": ("texas", "tx"),
    "california": ("california", "ca"),
    "new york": ("new york", "ny", "nyc"),
}

STOPWORDS: frozenset[str] = frozenset(
    {"and", "or", "the", "a", "an", "in", "of", "for", "with", "to", "at", "on", "by"}
)


def parse_salary_is_predicted(value: Any) -> Optional[bool]:
    """Safely parse Adzuna salary_is_predicted without misusing bool('0')."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value == 1:
            return True
        if value == 0:
            return False
        return None
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in ("1", "true", "yes"):
            return True
        if cleaned in ("0", "false", "no"):
            return False
        return None
    return None


def safe_float(value: Any) -> Optional[float]:
    """Convert numeric values safely to finite float, returning None if malformed."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return num


def normalize_timestamp(value: Any) -> Optional[str]:
    """Normalize ISO-8601 timestamps to UTC ISO strings, or return None if invalid."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    try:
        iso_candidate = cleaned[:-1] + "+00:00" if cleaned.endswith("Z") else cleaned
        dt = datetime.fromisoformat(iso_candidate)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
        return dt.isoformat().replace("+00:00", "Z")
    except ValueError:
        return None


def _extract_nested_display(raw: dict[str, Any], field: str, nested_key: str) -> Optional[str]:
    val = raw.get(field)
    if isinstance(val, dict):
        inner = val.get(nested_key)
        return str(inner).strip() or None if inner is not None else None
    if isinstance(val, str):
        return val.strip() or None
    return None


def _clean_text(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    cleaned = " ".join(value.strip().split())
    return cleaned or None


def normalize_raw_posting(
    raw: Any,
    country_code: str,
    source_query: Optional[str] = None,
) -> Optional[NormalizedJobPosting]:
    """Convert one raw Adzuna dict into a NormalizedJobPosting without fabricating fields."""
    if not isinstance(raw, dict):
        return None

    title = _clean_text(raw.get("title"))
    description = _clean_text(raw.get("description"))
    if not title and not description:
        return None

    raw_id = raw.get("id")
    posting_id = str(raw_id).strip() if raw_id is not None and str(raw_id).strip() else None

    salary_min = safe_float(raw.get("salary_min"))
    salary_max = safe_float(raw.get("salary_max"))
    if salary_min is not None and salary_min < 0:
        salary_min = None
    if salary_max is not None and salary_max < 0:
        salary_max = None

    cc = country_code.strip().lower()
    currency: Optional[str] = None
    currency_source: Optional[str] = None
    salary_period: Optional[str] = None
    salary_period_source: Optional[str] = None

    if (salary_min is not None or salary_max is not None) and cc in ADZUNA_COUNTRY_CURRENCY:
        currency = ADZUNA_COUNTRY_CURRENCY[cc]
        currency_source = "adzuna_country_convention"
        salary_period = "annual"
        salary_period_source = "adzuna_country_convention"

    query_tag = source_query or _clean_text(raw.get("_source_query"))
    source_queries = [query_tag] if query_tag else []

    return NormalizedJobPosting(
        posting_id=posting_id,
        source="adzuna",
        title=title,
        company=_extract_nested_display(raw, "company", "display_name"),
        location=_extract_nested_display(raw, "location", "display_name"),
        country_code=cc or None,
        description=description,
        created_at=normalize_timestamp(raw.get("created")),
        salary_min=salary_min,
        salary_max=salary_max,
        salary_is_predicted=parse_salary_is_predicted(raw.get("salary_is_predicted")),
        currency=currency,
        currency_source=currency_source,
        salary_period=salary_period,
        salary_period_source=salary_period_source,
        contract_type=_clean_text(raw.get("contract_type")),
        contract_time=_clean_text(raw.get("contract_time")),
        category=_extract_nested_display(raw, "category", "label"),
        redirect_url=_clean_text(raw.get("redirect_url")),
        latitude=safe_float(raw.get("latitude")),
        longitude=safe_float(raw.get("longitude")),
        source_query=query_tag,
        source_queries=source_queries,
    )


def deduplicate_postings(
    postings: list[NormalizedJobPosting],
) -> tuple[list[NormalizedJobPosting], int]:
    """Deduplicate normalized postings by (source, posting_id) and conservative fallback key.

    Postings with distinct non-empty posting_ids are NEVER merged even if their
    title, company, and location match.
    """
    unique: list[NormalizedJobPosting] = []
    index_by_key: dict[tuple[str, ...], int] = {}
    duplicate_count = 0

    for posting in postings:
        if posting.posting_id:
            dedup_key = ("id", posting.source.lower(), posting.posting_id)
        else:
            norm_title = (posting.title or "").lower()
            norm_company = (posting.company or "").lower()
            norm_loc = (posting.location or "").lower()
            date_prefix = (posting.created_at or "")[:10]
            desc_prefix = (posting.description or "").lower()[:120]
            dedup_key = (
                "fallback",
                posting.source.lower(),
                norm_title,
                norm_company,
                norm_loc,
                date_prefix,
                desc_prefix,
            )

        if dedup_key in index_by_key:
            duplicate_count += 1
            kept = unique[index_by_key[dedup_key]]
            for q in posting.source_queries:
                if q and q not in kept.source_queries:
                    kept.source_queries.append(q)
            continue

        index_by_key[dedup_key] = len(unique)
        unique.append(posting.model_copy(deep=True))

    return unique, duplicate_count


def _tokenize(text: str) -> list[str]:
    return [tok for tok in re.findall(r"[a-z0-9]+", text.lower()) if tok not in STOPWORDS]


def _role_relevance(posting: NormalizedJobPosting, plan: SearchPlan) -> tuple[RelevanceClassification, str]:
    title_lower = (posting.title or "").lower()
    desc_lower = (posting.description or "").lower()
    if not title_lower:
        return "uncertain", "Posting title is missing."

    canonical_lower = plan.canonical_role.lower()

    # Guard against common unrelated false positives.
    if "analyst" in canonical_lower and any(
        bad in title_lower for bad in ("data entry", "entry operator", "telecaller", "typist")
    ):
        return "irrelevant", "Title matches clerical/data-entry role rather than analyst."

    if any(tok in canonical_lower for tok in ("software", "backend", "frontend", "full stack", "web", "devops", "cloud", "data engineer")):
        if any(
            bad in title_lower
            for bad in (
                "civil engineer",
                "mechanical engineer",
                "electrical engineer",
                "chemical engineer",
                "structural engineer",
                "stationary engineer",
                "hvac engineer",
            )
        ):
            return "irrelevant", "Title belongs to a non-software engineering discipline."

    title_tokens = set(_tokenize(title_lower))
    for variant in plan.title_variants:
        var_lower = variant.lower()
        if var_lower in title_lower:
            return "relevant", f"Title matches approved role variant '{variant}'."

        var_tokens = set(_tokenize(var_lower))
        if var_tokens and var_tokens.issubset(title_tokens):
            return "relevant", f"Title contains all core tokens for '{variant}'."

    # Check whether the description supports the role when the title itself didn't match cleanly.
    if any(variant.lower() in desc_lower for variant in plan.title_variants):
        return "uncertain", "Title does not directly match target variants, though description mentions them."

    return "irrelevant", "Title does not match canonical role or approved variants."


def _location_matches(posting: NormalizedJobPosting, plan: SearchPlan) -> tuple[bool, bool, str]:
    """Return (is_match, is_uncertain, reason) for geographical scope."""
    if not plan.location:
        return True, False, ""

    loc_parts = [part.strip().lower() for part in plan.location.split(",") if part.strip()]
    # Ignore pure country suffix when checking city/state inside that country endpoint.
    country_words = {"india", "united states", "usa", "us", "uk", "united kingdom", "canada", "australia", "germany"}
    specific_parts = [p for p in loc_parts if p not in country_words]
    if not specific_parts:
        return True, False, ""

    posting_loc = (posting.location or "").lower()
    posting_desc = (posting.description or "").lower()

    if not posting_loc:
        # Check description before marking uncertain.
        for part in specific_parts:
            aliases = LOCATION_ALIASES.get(part, (part,))
            if any(alias in posting_desc for alias in aliases):
                return True, False, "Description mentions target location."
        return False, True, "Posting location field is missing."

    for part in specific_parts:
        aliases = LOCATION_ALIASES.get(part, (part,))
        if any(alias in posting_loc for alias in aliases):
            return True, False, ""

    # Allow if posting_loc is country-level (e.g. 'India' or 'US') and description names city/state.
    if any(alias in posting_desc for part in specific_parts for alias in LOCATION_ALIASES.get(part, (part,))):
        return True, False, "Description mentions target location."

    if posting_loc in country_words:
        return False, True, f"Posting location '{posting.location}' is broader than '{plan.location}'."

    return False, False, f"Posting location '{posting.location}' does not match '{plan.location}'."


def _seniority_matches(posting: NormalizedJobPosting, requested: str) -> tuple[bool, bool, str]:
    req = requested.strip().lower()
    text = f"{posting.title or ''} {posting.description or ''}".lower()

    tier_keywords = {
        "intern": ("intern", "internship"),
        "junior": ("junior", "jr.", "jr ", "entry level", "entry-level", "fresher", "graduate"),
        "mid": ("mid-level", "mid level", "intermediate"),
        "senior": ("senior", "sr.", "sr ", "staff", "principal", "lead"),
    }

    target_tier = None
    for tier, kws in tier_keywords.items():
        if tier in req or any(kw in req for kw in kws):
            target_tier = tier
            break

    if target_tier is None:
        return (True, False, "") if req in text else (False, True, f"No explicit '{requested}' seniority evidence.")

    if any(kw in text for kw in tier_keywords[target_tier]):
        return True, False, ""

    # Explicit conflict check.
    for other_tier, kws in tier_keywords.items():
        if other_tier != target_tier and any(kw in (posting.title or "").lower() for kw in kws):
            return False, False, f"Posting title indicates '{other_tier}' rather than '{requested}'."

    return False, True, f"Missing explicit seniority evidence for '{requested}'."


def _work_mode_matches(posting: NormalizedJobPosting, requested: WorkMode) -> tuple[bool, bool, str]:
    text = f"{posting.title or ''} {posting.location or ''} {posting.description or ''}".lower()
    has_remote = any(tok in text for tok in ("remote", "work from home", "wfh", "telecommute"))
    has_hybrid = "hybrid" in text
    has_onsite = any(tok in text for tok in ("onsite", "on-site", "on site", "in-office", "in office"))

    if requested == WorkMode.REMOTE:
        if has_remote:
            return True, False, ""
        if has_onsite or has_hybrid:
            return False, False, "Posting specifies onsite/hybrid rather than remote."
        return False, True, "Missing work-mode evidence for remote requirement."

    if requested == WorkMode.HYBRID:
        if has_hybrid:
            return True, False, ""
        if has_onsite and not has_remote:
            return False, False, "Posting specifies onsite rather than hybrid."
        return False, True, "Missing work-mode evidence for hybrid requirement."

    if requested == WorkMode.ONSITE:
        if has_onsite:
            return True, False, ""
        if has_remote and not has_onsite:
            return False, False, "Posting specifies remote rather than onsite."
        return False, True, "Missing work-mode evidence for onsite requirement."

    return True, False, ""


def classify_posting_relevance(
    posting: NormalizedJobPosting,
    plan: SearchPlan,
) -> tuple[RelevanceClassification, str]:
    """Classify a single normalized posting deterministically against the SearchPlan."""
    role_class, role_reason = _role_relevance(posting, plan)
    if role_class == "irrelevant":
        return "irrelevant", role_reason

    loc_ok, loc_uncertain, loc_reason = _location_matches(posting, plan)
    if not loc_ok and not loc_uncertain:
        return "irrelevant", loc_reason

    if plan.seniority:
        sen_ok, sen_uncertain, sen_reason = _seniority_matches(posting, plan.seniority)
        if not sen_ok and not sen_uncertain:
            return "irrelevant", sen_reason
        if sen_uncertain:
            return "uncertain", sen_reason

    if plan.work_mode is not None:
        wm_ok, wm_uncertain, wm_reason = _work_mode_matches(posting, plan.work_mode)
        if not wm_ok and not wm_uncertain:
            return "irrelevant", wm_reason
        if wm_uncertain:
            return "uncertain", wm_reason

    if role_class == "uncertain":
        return "uncertain", role_reason
    if loc_uncertain:
        return "uncertain", loc_reason

    return "relevant", role_reason


def process_raw_postings(
    raw_postings: list[dict[str, Any]],
    plan: SearchPlan,
) -> dict[str, Any]:
    """Normalize, deduplicate, and classify raw postings with exact denominator counts."""
    normalized_list: list[NormalizedJobPosting] = []
    invalid_count = 0

    for raw in raw_postings:
        norm = normalize_raw_posting(raw, country_code=plan.country_code)
        if norm is None:
            invalid_count += 1
        else:
            normalized_list.append(norm)

    unique_postings, duplicate_count = deduplicate_postings(normalized_list)

    relevant_postings: list[NormalizedJobPosting] = []
    irrelevant_count = 0
    uncertain_count = 0

    for posting in unique_postings:
        rel_class, reason = classify_posting_relevance(posting, plan)
        posting.relevance = rel_class
        posting.relevance_reason = reason
        if rel_class == "relevant":
            relevant_postings.append(posting)
        elif rel_class == "irrelevant":
            irrelevant_count += 1
        else:
            uncertain_count += 1

    return {
        "raw_count": len(raw_postings),
        "invalid_posting_count": invalid_count,
        "duplicate_count": duplicate_count,
        "unique_count": len(unique_postings),
        "normalized_postings": [p.model_dump(mode="json") for p in unique_postings],
        "relevant_postings": [p.model_dump(mode="json") for p in relevant_postings],
        "relevant_count": len(relevant_postings),
        "irrelevant_count": irrelevant_count,
        "uncertain_relevance_count": uncertain_count,
    }
