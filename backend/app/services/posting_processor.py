"""Deterministic normalization, deduplication, reconciliation, and relevance filtering."""

from dataclasses import dataclass
import math
import re
from datetime import datetime, timezone
from typing import Any, Optional

from app.schemas.hiring import WorkMode
from app.schemas.posting import (
    ConstraintMatchStatus,
    CoreMatchStatus,
    DetectedWorkMode,
    EvidenceTier,
    NormalizedJobPosting,
    RelevanceClassification,
)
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

NON_WORK_HYBRID_PHRASES: tuple[str, ...] = (
    "hybrid cloud",
    "hybrid infrastructure",
    "hybrid architecture",
    "hybrid platform",
    "hybrid database",
    "hybrid ai",
    "hybrid deployment",
    "hybrid app",
    "hybrid mobile",
    "hybrid car",
    "hybrid vehicle",
)

WORK_CONTEXT_SENIORITY_NOISE: tuple[str, ...] = (
    "senior leadership",
    "senior management",
    "senior executive",
    "senior executives",
    "senior stakeholder",
    "senior stakeholders",
    "senior partner",
    "senior partners",
    "report to senior",
    "reports to senior",
    "reporting to senior",
    "work with senior",
    "working with senior",
)


@dataclass
class RelevanceEvaluation:
    """Structured relevance breakdown separating core match from constraint evidence."""

    relevance: RelevanceClassification
    evidence_tier: EvidenceTier
    role_status: CoreMatchStatus
    location_status: CoreMatchStatus
    seniority_status: ConstraintMatchStatus
    work_mode_status: ConstraintMatchStatus
    detected_work_mode: Optional[DetectedWorkMode]
    reason: str


def _contains_phrase(text_lower: str, phrase: str) -> bool:
    """Match phrase using word boundaries so 'ca' never matches 'can' or 'local'."""
    cleaned = phrase.strip().lower()
    if not cleaned:
        return False
    pattern = rf"(?<![a-z0-9]){re.escape(cleaned)}(?![a-z0-9])"
    return bool(re.search(pattern, text_lower))


def _contains_any_phrase(text_lower: str, phrases: tuple[str, ...] | list[str]) -> bool:
    return any(_contains_phrase(text_lower, p) for p in phrases)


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


def _role_relevance(posting: NormalizedJobPosting, plan: SearchPlan) -> tuple[CoreMatchStatus, str]:
    title_lower = (posting.title or "").lower()
    desc_lower = (posting.description or "").lower()
    if not title_lower:
        return "uncertain", "Posting title is missing."

    canonical_lower = plan.canonical_role.lower()

    # Guard against common unrelated false positives.
    if "analyst" in canonical_lower and _contains_any_phrase(
        title_lower, ("data entry", "entry operator", "telecaller", "typist")
    ):
        return "mismatch", "Title matches clerical/data-entry role rather than analyst."

    if "data analyst" in canonical_lower and _contains_phrase(title_lower, "business analyst"):
        # Business Analyst should not automatically match Data Analyst without data-analytics evidence.
        if _contains_any_phrase(desc_lower, ("sql", "power bi", "tableau", "data analysis", "data analytics")):
            return "uncertain", "Title is Business Analyst with data-analytics keywords in description."
        return "mismatch", "Title is Business Analyst without supporting Data Analyst evidence."

    if any(
        tok in canonical_lower
        for tok in ("software", "backend", "frontend", "full stack", "web", "devops", "cloud", "data engineer")
    ):
        if _contains_any_phrase(
            title_lower,
            (
                "sales engineer",
                "pre-sales engineer",
                "presales engineer",
                "field service engineer",
                "customer engineer",
                "civil engineer",
                "mechanical engineer",
                "electrical engineer",
                "chemical engineer",
                "structural engineer",
                "stationary engineer",
                "hvac engineer",
            ),
        ):
            return "mismatch", "Title belongs to a non-software/commercial engineering discipline."

    title_tokens = set(_tokenize(title_lower))
    for variant in plan.title_variants:
        var_lower = variant.lower()
        if _contains_phrase(title_lower, var_lower):
            return "matched", f"Title matches approved role variant '{variant}'."

        var_tokens = set(_tokenize(var_lower))
        if var_tokens and var_tokens.issubset(title_tokens):
            return "matched", f"Title contains all core tokens for '{variant}'."

    if any(_contains_phrase(desc_lower, variant.lower()) for variant in plan.title_variants):
        return "uncertain", "Title does not directly match target variants, though description mentions them."

    return "mismatch", "Title does not match canonical role or approved variants."


def _location_matches(posting: NormalizedJobPosting, plan: SearchPlan) -> tuple[CoreMatchStatus, str]:
    """Return ('matched' | 'uncertain' | 'mismatch', reason) for geographical scope."""
    if not plan.location:
        return "matched", ""

    loc_parts = [part.strip().lower() for part in plan.location.split(",") if part.strip()]
    country_words = {
        "india",
        "united states",
        "usa",
        "us",
        "uk",
        "united kingdom",
        "canada",
        "australia",
        "germany",
    }
    specific_parts = [p for p in loc_parts if p not in country_words]
    if not specific_parts:
        return "matched", ""

    posting_loc = (posting.location or "").lower()
    posting_desc = (posting.description or "").lower()

    if not posting_loc:
        for part in specific_parts:
            aliases = LOCATION_ALIASES.get(part, (part,))
            if _contains_any_phrase(posting_desc, aliases):
                return "matched", "Description confirms target location."
        return "uncertain", "Posting location field is missing."

    for part in specific_parts:
        aliases = LOCATION_ALIASES.get(part, (part,))
        if _contains_any_phrase(posting_loc, aliases):
            return "matched", f"Location matches '{plan.location}'."

    # Only fall back to description if posting_loc itself is broader country-level (never accept unrelated city!).
    if posting_loc in country_words:
        if any(_contains_any_phrase(posting_desc, LOCATION_ALIASES.get(part, (part,))) for part in specific_parts):
            return "matched", "Description specifies target city inside country-level listing."
        return "uncertain", f"Posting location '{posting.location}' is country-level, broader than '{plan.location}'."

    return "mismatch", f"Posting location '{posting.location}' does not match '{plan.location}'."


def _strip_contextual_phrases(text_lower: str, phrases: tuple[str, ...]) -> str:
    cleaned = text_lower
    for phrase in phrases:
        cleaned = re.sub(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", " ", cleaned)
    return cleaned


def _seniority_matches(
    posting: NormalizedJobPosting,
    requested: Optional[str],
) -> tuple[ConstraintMatchStatus, str]:
    if not requested or not requested.strip():
        return "not_requested", ""

    req = requested.strip().lower()
    title_lower = (posting.title or "").lower()
    desc_clean = _strip_contextual_phrases(
        (posting.description or "").lower(),
        WORK_CONTEXT_SENIORITY_NOISE,
    )

    tier_keywords: dict[str, tuple[str, ...]] = {
        "intern": ("intern", "internship"),
        "junior": ("junior", "jr", "entry level", "entry-level", "fresher", "graduate", "trainee"),
        "mid": ("mid-level", "mid level", "intermediate"),
        "senior": ("senior", "sr", "staff", "principal", "lead"),
    }

    target_tier = None
    for tier, kws in tier_keywords.items():
        if tier == req or _contains_any_phrase(req, kws):
            target_tier = tier
            break

    if target_tier is None:
        if _contains_phrase(title_lower, req) or _contains_phrase(desc_clean, req):
            return "confirmed", f"Explicitly matches requested seniority '{requested}'."
        return "unknown", f"No explicit '{requested}' seniority evidence."

    # Check title first for both confirmation and explicit conflict.
    if _contains_any_phrase(title_lower, tier_keywords[target_tier]):
        return "confirmed", f"Posting title confirms '{requested}' seniority."

    for other_tier, kws in tier_keywords.items():
        if other_tier != target_tier and _contains_any_phrase(title_lower, kws):
            return "conflict", f"Posting title indicates '{other_tier}' rather than '{requested}'."

    # Check cleaned description for explicit role-level seniority phrases.
    if target_tier == "senior":
        desc_senior_phrases = (
            "senior role",
            "senior position",
            "senior-level",
            "senior level",
            "senior analyst",
            "senior engineer",
            "senior developer",
            "senior specialist",
            "lead role",
            "principal role",
        )
        if _contains_any_phrase(desc_clean, desc_senior_phrases):
            return "confirmed", f"Description confirms '{requested}' role level."
    elif _contains_any_phrase(desc_clean, tier_keywords[target_tier]):
        return "confirmed", f"Description confirms '{requested}' seniority."

    return "unknown", f"Undisclosed seniority (missing explicit '{requested}' evidence)."


def _detect_work_mode(posting: NormalizedJobPosting) -> Optional[DetectedWorkMode]:
    raw_text = f"{posting.title or ''} {posting.location or ''} {posting.description or ''}".lower()
    cleaned_for_hybrid = _strip_contextual_phrases(raw_text, NON_WORK_HYBRID_PHRASES)
    cleaned_for_remote = _strip_contextual_phrases(
        cleaned_for_hybrid,
        ("not remote", "no remote", "non-remote", "non remote"),
    )

    has_hybrid = bool(
        _contains_any_phrase(
            cleaned_for_hybrid,
            (
                "hybrid",
                "hybrid work",
                "hybrid working",
                "hybrid schedule",
                "hybrid workplace",
                "hybrid environment",
                "days in office",
            ),
        )
    )
    has_remote = _contains_any_phrase(
        cleaned_for_remote,
        ("remote", "fully remote", "100% remote", "work from home", "wfh", "telecommute"),
    )
    has_onsite = _contains_any_phrase(
        cleaned_for_hybrid,
        ("onsite", "on-site", "on site", "in-office", "in office", "work from office", "wfo"),
    )

    if has_hybrid:
        return "hybrid"
    # Only classify remote if explicitly remote and NOT explicitly strictly onsite.
    if has_remote and has_onsite:
        # Both 'remote' and 'onsite' together without 'hybrid' is ambiguous unless clarified; avoid guessing hybrid.
        return None
    if has_remote:
        return "remote"
    if has_onsite:
        return "onsite"
    return None


def _work_mode_matches(
    posting: NormalizedJobPosting,
    requested: Optional[WorkMode],
) -> tuple[ConstraintMatchStatus, Optional[DetectedWorkMode], str]:
    detected = _detect_work_mode(posting)
    if requested is None:
        return "not_requested", detected, ""

    if detected is None:
        return "unknown", None, f"Work mode is undisclosed (requested '{requested.value}')."

    if detected == requested.value:
        return "confirmed", detected, f"Explicitly confirms '{requested.value}' work mode."

    return (
        "conflict",
        detected,
        f"Posting specifies '{detected}' work mode rather than requested '{requested.value}'.",
    )


def evaluate_posting_relevance(
    posting: NormalizedJobPosting,
    plan: SearchPlan,
) -> RelevanceEvaluation:
    """Evaluate core role, location, seniority, and work-mode evidence separately."""
    role_status, role_reason = _role_relevance(posting, plan)
    if role_status == "mismatch":
        return RelevanceEvaluation(
            relevance="irrelevant",
            evidence_tier="irrelevant",
            role_status=role_status,
            location_status="uncertain",
            seniority_status="not_requested",
            work_mode_status="not_requested",
            detected_work_mode=None,
            reason=role_reason,
        )

    loc_status, loc_reason = _location_matches(posting, plan)
    if loc_status == "mismatch":
        return RelevanceEvaluation(
            relevance="irrelevant",
            evidence_tier="irrelevant",
            role_status=role_status,
            location_status=loc_status,
            seniority_status="not_requested",
            work_mode_status="not_requested",
            detected_work_mode=None,
            reason=loc_reason,
        )

    sen_status, sen_reason = _seniority_matches(posting, plan.seniority)
    wm_status, detected_wm, wm_reason = _work_mode_matches(posting, plan.work_mode)

    if sen_status == "conflict":
        return RelevanceEvaluation(
            relevance="irrelevant",
            evidence_tier="explicit_constraint_conflict",
            role_status=role_status,
            location_status=loc_status,
            seniority_status=sen_status,
            work_mode_status=wm_status,
            detected_work_mode=detected_wm,
            reason=sen_reason,
        )

    if wm_status == "conflict":
        return RelevanceEvaluation(
            relevance="irrelevant",
            evidence_tier="explicit_constraint_conflict",
            role_status=role_status,
            location_status=loc_status,
            seniority_status=sen_status,
            work_mode_status=wm_status,
            detected_work_mode=detected_wm,
            reason=wm_reason,
        )

    unverified_reasons: list[str] = []
    if role_status == "uncertain":
        unverified_reasons.append(role_reason)
    if loc_status == "uncertain":
        unverified_reasons.append(loc_reason)
    if sen_status == "unknown":
        unverified_reasons.append(sen_reason)
    if wm_status == "unknown":
        unverified_reasons.append(wm_reason)

    if unverified_reasons:
        return RelevanceEvaluation(
            relevance="uncertain",
            evidence_tier="unverified_constraint_match",
            role_status=role_status,
            location_status=loc_status,
            seniority_status=sen_status,
            work_mode_status=wm_status,
            detected_work_mode=detected_wm,
            reason="; ".join(unverified_reasons),
        )

    confirmed_parts = [role_reason]
    if sen_reason:
        confirmed_parts.append(sen_reason)
    if wm_reason:
        confirmed_parts.append(wm_reason)
    return RelevanceEvaluation(
        relevance="relevant",
        evidence_tier="confirmed_match",
        role_status=role_status,
        location_status=loc_status,
        seniority_status=sen_status,
        work_mode_status=wm_status,
        detected_work_mode=detected_wm,
        reason="; ".join(p for p in confirmed_parts if p),
    )


def classify_posting_relevance(
    posting: NormalizedJobPosting,
    plan: SearchPlan,
) -> tuple[RelevanceClassification, str]:
    """Backward-compatible tuple interface returning (relevance, reason)."""
    ev = evaluate_posting_relevance(posting, plan)
    return ev.relevance, ev.reason


def process_raw_postings(
    raw_postings: list[dict[str, Any]],
    plan: SearchPlan,
    max_unique_postings: Optional[int] = None,
) -> dict[str, Any]:
    """Normalize, deduplicate, cap, and classify raw postings with exact invariants.

    Invariant:
      raw_count == invalid_posting_count + duplicate_count + unique_count + omitted_unique_count
      unique_count == relevant_count + uncertain_relevance_count + irrelevant_count
    """
    normalized_list: list[NormalizedJobPosting] = []
    invalid_count = 0

    for raw in raw_postings:
        norm = normalize_raw_posting(raw, country_code=plan.country_code)
        if norm is None:
            invalid_count += 1
        else:
            normalized_list.append(norm)

    unique_postings, duplicate_count = deduplicate_postings(normalized_list)
    cap = max_unique_postings if max_unique_postings is not None else plan.max_unique_postings
    omitted_unique_count = 0
    if cap is not None and cap >= 0 and len(unique_postings) > cap:
        omitted_unique_count = len(unique_postings) - cap
        unique_postings = unique_postings[:cap]

    confirmed_postings: list[NormalizedJobPosting] = []
    unverified_constraint_postings: list[NormalizedJobPosting] = []
    irrelevant_count = 0
    uncertain_count = 0
    explicit_conflict_count = 0
    unverified_constraint_count = 0

    for posting in unique_postings:
        ev = evaluate_posting_relevance(posting, plan)
        posting.relevance = ev.relevance
        posting.evidence_tier = ev.evidence_tier
        posting.role_match_status = ev.role_status
        posting.location_match_status = ev.location_status
        posting.seniority_match_status = ev.seniority_status
        posting.work_mode_match_status = ev.work_mode_status
        posting.detected_work_mode = ev.detected_work_mode
        posting.relevance_reason = ev.reason

        if ev.evidence_tier == "confirmed_match":
            confirmed_postings.append(posting)
        elif ev.evidence_tier == "unverified_constraint_match":
            uncertain_count += 1
            if ev.role_status == "matched" and ev.location_status == "matched":
                unverified_constraint_count += 1
                unverified_constraint_postings.append(posting)
        elif ev.evidence_tier == "explicit_constraint_conflict":
            irrelevant_count += 1
            explicit_conflict_count += 1
        else:
            irrelevant_count += 1

    return {
        "raw_count": len(raw_postings),
        "invalid_posting_count": invalid_count,
        "duplicate_count": duplicate_count,
        "omitted_unique_count": omitted_unique_count,
        "unique_count": len(unique_postings),
        "normalized_postings": [p.model_dump(mode="json") for p in unique_postings],
        "relevant_postings": [p.model_dump(mode="json") for p in confirmed_postings],
        "unverified_postings": [p.model_dump(mode="json") for p in unverified_constraint_postings],
        "relevant_count": len(confirmed_postings),
        "unverified_constraint_count": unverified_constraint_count,
        "explicit_conflict_count": explicit_conflict_count,
        "irrelevant_count": irrelevant_count,
        "uncertain_relevance_count": uncertain_count,
    }
