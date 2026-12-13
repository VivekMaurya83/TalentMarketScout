"""Deterministic compensation analysis over valid employer-disclosed salaries."""

import math
from collections import Counter
from typing import Any, Optional

from app.config import Settings, get_settings
from app.schemas.analysis import CompensationMetrics
from app.services.confidence import score_evidence_confidence

FULL_TIME_HOURS_PER_YEAR = 2080.0


def _linear_percentile(sorted_values: list[float], percentile: float) -> float:
    """Compute linear-interpolated percentile (R-7 / numpy default) over sorted floats."""
    n = len(sorted_values)
    if n == 1:
        return sorted_values[0]
    rank = (percentile / 100.0) * (n - 1)
    low_idx = int(math.floor(rank))
    high_idx = int(math.ceil(rank))
    if low_idx == high_idx:
        return sorted_values[low_idx]
    fraction = rank - low_idx
    return sorted_values[low_idx] + fraction * (sorted_values[high_idx] - sorted_values[low_idx])


def _is_valid_positive_number(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num) or num <= 0:
        return None
    return num


def analyze_compensation(
    relevant_postings: list[dict[str, Any]],
    preferred_currency: Optional[str] = None,
    settings: Optional[Settings] = None,
) -> CompensationMetrics:
    """Compute compensation percentiles over valid, comparable disclosed salaries."""
    cfg = settings or get_settings()
    total_relevant = len(relevant_postings)

    disclosed_count = 0
    predicted_count = 0
    unknown_flag_count = 0
    missing_salary_count = 0
    invalid_or_incompatible_count = 0
    one_sided_bound_count = 0
    hourly_full_time_converted = 0

    # First pass: validate disclosure, prediction flags, numeric validity, and period.
    candidate_records: list[tuple[str, float, str, bool]] = []

    for idx, posting in enumerate(relevant_postings):
        pid = str(posting.get("posting_id") or f"unknown_{idx}")
        raw_min = posting.get("salary_min")
        raw_max = posting.get("salary_max")

        if raw_min is None and raw_max is None:
            missing_salary_count += 1
            continue

        pred_flag = posting.get("salary_is_predicted")
        if pred_flag is True:
            predicted_count += 1
            continue
        if pred_flag is None:
            unknown_flag_count += 1
            continue

        # pred_flag is strictly False -> employer-disclosed salary
        disclosed_count += 1

        s_min = _is_valid_positive_number(raw_min) if raw_min is not None else None
        s_max = _is_valid_positive_number(raw_max) if raw_max is not None else None

        if (raw_min is not None and s_min is None) or (raw_max is not None and s_max is None):
            invalid_or_incompatible_count += 1
            continue

        if s_min is not None and s_max is not None and s_min > s_max:
            invalid_or_incompatible_count += 1
            continue

        currency = posting.get("currency")
        if not isinstance(currency, str) or len(currency.strip()) != 3:
            invalid_or_incompatible_count += 1
            continue
        norm_currency = currency.strip().upper()

        period = posting.get("salary_period")
        period_norm = period.strip().lower() if isinstance(period, str) else ""
        if period_norm in ("annual", "yearly", "year", "yr"):
            factor = 1.0
        elif period_norm == "hourly":
            contract_time = str(posting.get("contract_time") or "").strip().lower()
            if contract_time == "full_time":
                factor = FULL_TIME_HOURS_PER_YEAR
                hourly_full_time_converted += 1
            else:
                invalid_or_incompatible_count += 1
                continue
        else:
            invalid_or_incompatible_count += 1
            continue

        is_one_sided = False
        if s_min is not None and s_max is not None:
            midpoint = ((s_min + s_max) / 2.0) * factor
        elif s_min is not None:
            midpoint = s_min * factor
            is_one_sided = True
        elif s_max is not None:
            midpoint = s_max * factor
            is_one_sided = True
        else:
            invalid_or_incompatible_count += 1
            continue

        candidate_records.append((pid, midpoint, norm_currency, is_one_sided))

    # Determine single comparable currency group (never mixing currencies with arbitrary FX rates).
    reporting_currency: Optional[str] = (
        preferred_currency.strip().upper()
        if isinstance(preferred_currency, str) and len(preferred_currency.strip()) == 3
        else None
    )
    if reporting_currency is None and candidate_records:
        reporting_currency = Counter(rec[2] for rec in candidate_records).most_common(1)[0][0]

    usable_values: list[float] = []
    supporting_ids: list[str] = []
    incompatible_currency_count = 0

    for pid, val, curr, is_one_sided in candidate_records:
        if reporting_currency and curr != reporting_currency:
            incompatible_currency_count += 1
            invalid_or_incompatible_count += 1
            continue
        usable_values.append(val)
        supporting_ids.append(pid)
        if is_one_sided:
            one_sided_bound_count += 1

    usable_count = len(usable_values)
    disclosure_coverage = (disclosed_count / total_relevant) if total_relevant > 0 else 0.0
    usable_coverage = (usable_count / total_relevant) if total_relevant > 0 else 0.0

    norm_assumptions: list[str] = [
        "Adzuna job search objects omit an explicit pay-period field; annual figures are inferred from verified Adzuna country-endpoint conventions when salary_period is marked 'adzuna_country_convention'."
    ]
    if hourly_full_time_converted > 0:
        norm_assumptions.append(
            f"Converted {hourly_full_time_converted} explicit full-time hourly salary posting(s) to annual using 2080 hours/year."
        )
    if one_sided_bound_count > 0:
        norm_assumptions.append(
            f"Included {one_sided_bound_count} one-sided disclosed salary bound(s) directly as point estimates."
        )

    limitations: list[str] = []
    if predicted_count > 0:
        limitations.append(
            f"Excluded {predicted_count} Adzuna-predicted salary posting(s) (salary_is_predicted=True)."
        )
    if unknown_flag_count > 0:
        limitations.append(
            f"Excluded {unknown_flag_count} salary posting(s) with unknown prediction flags."
        )
    if incompatible_currency_count > 0:
        limitations.append(
            f"Excluded {incompatible_currency_count} posting(s) with incompatible currencies instead of applying arbitrary exchange rates."
        )
    if invalid_or_incompatible_count > incompatible_currency_count:
        other_inv = invalid_or_incompatible_count - incompatible_currency_count
        limitations.append(
            f"Excluded {other_inv} salary posting(s) due to invalid bounds, missing period, or non-full-time hourly rates."
        )
    if one_sided_bound_count > 0:
        limitations.append(
            f"{one_sided_bound_count} usable observation(s) provided only a minimum or maximum bound rather than a full range."
        )

    if usable_count == 0:
        limitations.append(
            "Insufficient disclosed salary evidence: 0 comparable employer-disclosed salaries available."
        )
        return CompensationMetrics(
            reporting_currency=reporting_currency,
            salary_period="annual" if reporting_currency else None,
            total_relevant_postings=total_relevant,
            disclosed_salary_count=disclosed_count,
            usable_disclosed_salary_count=0,
            one_sided_bound_count=0,
            predicted_salary_count=predicted_count,
            unknown_prediction_flag_count=unknown_flag_count,
            missing_salary_count=missing_salary_count,
            invalid_or_incompatible_salary_count=invalid_or_incompatible_count,
            disclosure_coverage=round(disclosure_coverage, 4),
            usable_salary_coverage=0.0,
            median=None,
            p25=None,
            p75=None,
            minimum_observation=None,
            maximum_observation=None,
            confidence="Low",
            confidence_rationale="Low compensation confidence: 0 usable employer-disclosed salaries available.",
            normalization_assumptions=norm_assumptions,
            supporting_posting_ids=[],
            limitations=limitations,
        )

    sorted_vals = sorted(usable_values)
    p25 = round(_linear_percentile(sorted_vals, 25.0), 2)
    median = round(_linear_percentile(sorted_vals, 50.0), 2)
    p75 = round(_linear_percentile(sorted_vals, 75.0), 2)
    min_obs = round(sorted_vals[0], 2)
    max_obs = round(sorted_vals[-1], 2)

    has_quality_issues = usable_count < cfg.confidence_medium_min_support or one_sided_bound_count > (usable_count / 2)
    confidence, conf_rationale = score_evidence_confidence(
        support_count=usable_count,
        coverage=usable_coverage,
        has_quality_issues=has_quality_issues,
        settings=cfg,
        context_label="compensation",
    )
    if usable_count < 10:
        limitations.append(
            f"Small disclosed salary sample ({usable_count} observation(s)); avoid treating percentile estimates as market-wide benchmarks."
        )

    return CompensationMetrics(
        reporting_currency=reporting_currency,
        salary_period="annual",
        total_relevant_postings=total_relevant,
        disclosed_salary_count=disclosed_count,
        usable_disclosed_salary_count=usable_count,
        one_sided_bound_count=one_sided_bound_count,
        predicted_salary_count=predicted_count,
        unknown_prediction_flag_count=unknown_flag_count,
        missing_salary_count=missing_salary_count,
        invalid_or_incompatible_salary_count=invalid_or_incompatible_count,
        disclosure_coverage=round(disclosure_coverage, 4),
        usable_salary_coverage=round(usable_coverage, 4),
        median=median,
        p25=p25,
        p75=p75,
        minimum_observation=min_obs,
        maximum_observation=max_obs,
        confidence=confidence,
        confidence_rationale=conf_rationale,
        normalization_assumptions=norm_assumptions,
        supporting_posting_ids=supporting_ids,
        limitations=limitations,
    )
