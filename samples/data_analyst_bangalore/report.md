# Talent Market Intelligence Report

- **Report ID**: `brief-0f9e224d0b`
- **Generated At (UTC)**: `2026-12-13T15:44:13.296667Z`
- **Schema Version**: `1.0.0`
- **Report Status**: `report_ready_with_limitations`
- **Data Source**: [Adzuna](https://www.adzuna.in) (Adzuna Jobs API)
- **Observation Window**: `30` days

## Executive Summary

[Deterministic Fallback] Observed 63 unique relevant Adzuna postings for 'Data Analyst' in 'Bangalore' across 55 identifiable employers over 30 days. Top hiring employer in the observed sample is Eurofins GSC IT DC (3 postings). Based on 5 employer-disclosed posting(s), observed annual median pay is INR 1,450,000 (P25 1,100,000 to P75 1,600,000).

## Hiring Requirements

- **Original Request**: Data Analyst, Bangalore
- **Role**: Data Analyst
- **Location**: Bangalore (`in`)
- **Seniority**: Unspecified
- **Work Mode**: Unspecified
- **Currency**: INR

## Hiring Demand

- **Unique Relevant Postings**: 63 (from 63 raw / 63 unique retrieved)
- **Recent 7 / 14 / 30 Days**: 22 / 43 / 63
- **Distinct Identifiable Employers**: 55 (Unknown employer postings: 0)
- **Target Coverage**: Minimum 50 (Reached) | Target 250 (Not reached)
- **Demand Sample Confidence**: **High** — High observed demand sample confidence: 63 supporting postings (>= 50) with 100% coverage (>= 70%) and no major quality gaps.

| Rank | Employer | Supporting Postings |
| ---: | --- | ---: |
| 1 | Eurofins GSC IT DC | 3 |
| 2 | BlackRock | 2 |
| 3 | Cisco | 2 |
| 4 | Euromonitor | 2 |
| 5 | JPMorganChase | 2 |
| 6 | Smiths Detection | 2 |
| 7 | Target | 2 |
| 8 | 3M | 1 |
| 9 | 7-Eleven Global Solution Center – India | 1 |
| 10 | Acme Services Private Limited | 1 |

## Compensation Analysis

- **Compensation Confidence**: **Low** — Low compensation confidence: 5 supporting postings and 8% coverage (requires >= 20 support and >= 30% coverage for Medium).
- **Disclosed vs. Usable Coverage**: 5/63 disclosed (7.9%), 5/63 usable (7.9%)
- **Excluded Postings**: 0 predicted, 0 unknown prediction flag, 58 missing, 0 invalid/incompatible

| Metric | Value |
| --- | ---: |
| Reporting Currency / Period | INR / annual |
| Minimum Observation | INR 600,000 |
| 25th Percentile (P25) | INR 1,100,000 |
| Median (P50) | INR 1,450,000 |
| 75th Percentile (P75) | INR 1,600,000 |
| Maximum Observation | INR 1,950,000 |

## In-Demand Skills

- **Extraction Method**: `unavailable`
- **Analysis Coverage**: 0/63 relevant postings (0.0%); eligible descriptions: 63

Skill extraction unavailable for this run.

## Key Market Insights

- **[DEMAND | Confidence: High | Support: 63 postings]** Observed 63 unique relevant postings across 55 identifiable employers (30-day count: 63).
- **[COMPENSATION | Confidence: Low | Support: 5 postings]** Employer-disclosed salary median is INR 1,450,000 (P25 1,100,000, P75 1,600,000) across 5 postings (8% usable coverage).

## Hiring Recommendations

- **Suggested Job Title**: Data Analyst — Matches validated target role 'Data Analyst' observed in 63 relevant postings.
- **Salary Band**: INR 1,100,000 – INR 1,600,000 (annual, status: `provisional`) — Anchored to observed P25-P75 (INR 1,100,000-1,600,000) from 5 employer-disclosed posting(s).
- **Priority Skills**: Unavailable — No LLM-extracted skills available.

## Hiring Outlook

- **Classification**: **Competitive** (Directional)
- **Confidence**: **Medium** (Support: 63 postings)
- **Rationale**: Directional signal based on 63 active postings across 55 employers; candidate supply and time-to-fill are not observable. (Medium outlook confidence (capped): 63 relevant postings observed, but job ads alone cannot measure candidate supply or hiring competition.)

## Evidence and Methodology

- Market statistics are calculated deterministically in Python over unique relevant [Adzuna](https://www.adzuna.in) postings.
- Predicted salaries (`salary_is_predicted=True`) and unknown prediction flags are excluded from compensation percentiles.
- Confidence tags reflect sample size, coverage, and data quality rather than calibrated statistical probabilities.

### Representative Posting Evidence

- `5969568911`: Data Analyst — Eurofins GSC IT DC (Bangalore, Karnataka, 2026-11-18T06:48:50Z) ([View on Adzuna](https://www.adzuna.in/details/5969568911?utm_medium=api&utm_source=ea27221a))
- `5983734064`: Data Analyst — Smiths Detection (Bangalore, Karnataka, 2026-12-01T07:05:49Z) ([View on Adzuna](https://www.adzuna.in/details/5983734064?utm_medium=api&utm_source=ea27221a))
- `5987233012`: Sr. Data Analyst — Time Hack Consulting (Bangalore, Karnataka, 2026-12-03T09:40:21Z) ([View on Adzuna](https://www.adzuna.in/details/5987233012?utm_medium=api&utm_source=ea27221a))
- `5988869393`: Senior Data Analyst — Eurofins GSC IT DC (Bangalore, Karnataka, 2026-12-04T07:24:41Z) ([View on Adzuna](https://www.adzuna.in/details/5988869393?utm_medium=api&utm_source=ea27221a))
- `5996767200`: Senior Data Analyst — Smiths Detection (Bangalore, Karnataka, 2026-12-10T07:20:23Z) ([View on Adzuna](https://www.adzuna.in/details/5996767200?utm_medium=api&utm_source=ea27221a))

## Run Notes and Limitations

- **Clarification Rounds**: 0
- **Broadening Attempts**: 0
- **HTTP Attempts**: 2

### Assumptions

- Inferred country 'in' (India) and currency 'INR' from location 'Bangalore'.
- No seniority specified; default to standard mid-level industry scope.
- Bangalore market reflects high interchangeability between BI and Data Analyst titles.

### Warnings

- Quota exhausted on model 'gemini-3.8-flash' (primary); halting further calls to this model.
- Minimum relevant posting threshold (50) reached (63), below target (250).
- Gemini quota exhausted; skipped remaining 3 analysis batch(es).

### Limitations

- Observed postings reflect active Adzuna job advertisements only, not total market vacancies or candidate supply.
- Small disclosed salary sample (5 observation(s)); avoid treating percentile estimates as market-wide benchmarks.
- Skill analysis unavailable: 0 relevant postings were successfully analysed by the LLM.
- 3 of 3 LLM skill-analysis batch(es) failed or were skipped.
- LLM batch calls used: 0
