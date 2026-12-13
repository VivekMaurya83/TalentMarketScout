# Talent Market Intelligence Report

- **Report ID**: `brief-9bc2c8f6a8`
- **Generated At (UTC)**: `2026-12-13T15:40:06.338995Z`
- **Schema Version**: `1.0.0`
- **Report Status**: `report_ready`
- **Data Source**: [Adzuna](https://www.adzuna.com) (Adzuna Jobs API)
- **Observation Window**: `30` days

## Executive Summary

Analysis of 17 active software engineering job postings in Austin, Texas reveals steady hiring demand across 14 distinct employers, led by organizations including IBM, Jobot, and Oracle. Demand highlights requirements in Artificial Intelligence and C++ (each in 23.5% of listings), alongside wireless communications, Linux, and Python. Based on a provisional sample of 6 disclosed compensation figures, advertised annual salaries reflect a median of $161,500 (IQR $130,462.50–$197,000), though limited sample volume requires metrics to be interpreted directionally.

## Hiring Requirements

- **Original Request**: Engineer, Texas
- **Role**: Software Engineer
- **Location**: Austin, Texas (`us`)
- **Seniority**: Unspecified
- **Work Mode**: Unspecified
- **Currency**: USD

## Hiring Demand

- **Unique Relevant Postings**: 17 (from 40 raw / 40 unique retrieved)
- **Recent 7 / 14 / 30 Days**: 9 / 11 / 17
- **Distinct Identifiable Employers**: 14 (Unknown employer postings: 0)
- **Target Coverage**: Minimum 10 (Reached) | Target 20 (Not reached)
- **Demand Sample Confidence**: **Low** — Low observed demand sample confidence: 17 supporting postings and 100% coverage (requires >= 20 support and >= 30% coverage for Medium).

| Rank | Employer | Supporting Postings |
| ---: | --- | ---: |
| 1 | IBM | 2 |
| 2 | Jobot | 2 |
| 3 | Oracle | 2 |
| 4 | Cinntra Inc | 1 |
| 5 | Congensys Corp. | 1 |
| 6 | Craftbridge Digital | 1 |
| 7 | DataAnnotation | 1 |
| 8 | Experis | 1 |
| 9 | Goodwill Industries of Central Texas | 1 |
| 10 | Judge Group, Inc. | 1 |

## Compensation Analysis

- **Compensation Confidence**: **Low** — Low compensation confidence: 6 supporting postings and 35% coverage (requires >= 20 support and >= 30% coverage for Medium).
- **Disclosed vs. Usable Coverage**: 6/17 disclosed (35.3%), 6/17 usable (35.3%)
- **Excluded Postings**: 11 predicted, 0 unknown prediction flag, 0 missing, 0 invalid/incompatible

| Metric | Value |
| --- | ---: |
| Reporting Currency / Period | USD / annual |
| Minimum Observation | USD 124,550 |
| 25th Percentile (P25) | USD 130,462 |
| Median (P50) | USD 161,500 |
| 75th Percentile (P75) | USD 197,000 |
| Maximum Observation | USD 230,000 |

## In-Demand Skills

- **Extraction Method**: `llm_batch`
- **Analysis Coverage**: 17/17 relevant postings (100.0%); eligible descriptions: 17

| Rank | Skill | Supporting Postings | Frequency (Analysed) | Confidence |
| ---: | --- | ---: | ---: | --- |
| 1 | Artificial Intelligence | 4/17 | 23.5% | Low |
| 2 | C++ | 4/17 | 23.5% | Low |
| 3 | C | 3/17 | 17.6% | Low |
| 4 | Linux | 3/17 | 17.6% | Low |
| 5 | Python | 3/17 | 17.6% | Low |
| 6 | Wireless Communication Systems | 3/17 | 17.6% | Low |
| 7 | 4G LTE | 2/17 | 11.8% | Low |
| 8 | 5G NR | 2/17 | 11.8% | Low |
| 9 | Cloud-native | 2/17 | 11.8% | Low |
| 10 | Debugging | 2/17 | 11.8% | Low |
| 11 | Distributed Systems | 2/17 | 11.8% | Low |
| 12 | 3GPP Protocol Stack | 1/17 | 5.9% | Low |
| 13 | Algorithms | 1/17 | 5.9% | Low |
| 14 | API Development | 1/17 | 5.9% | Low |
| 15 | API Integrations | 1/17 | 5.9% | Low |

## Key Market Insights

- **[DEMAND | Confidence: Low | Support: 17 postings]** Observed hiring demand is distributed across 14 distinct employers with no single company dominating volume; top employers include IBM, Jobot, and Oracle with 2 active postings each.
- **[COMPENSATION | Confidence: Low | Support: 6 postings]** Disclosed annual salaries range between $124,550 and $230,000, yielding a median of $161,500 with the middle 50% falling between $130,462.50 and $197,000.00.
- **[SKILLS | Confidence: Low | Support: 4 postings]** Artificial Intelligence and C++ represent the top observed technical skills, each appearing in 23.5% (4 postings) of analysed descriptions, followed by Python, Linux, and Wireless Communication Systems (17.6% / 3 postings each).
- **[EVIDENCE_QUALITY | Confidence: Low | Support: 17 postings]** Salary disclosure transparency in the Austin area is low; only 35.3% (6 of 17) of postings contain verifiable compensation data, while 64.7% rely on portal predictions that were filtered out.

## Hiring Recommendations

- **Suggested Job Title**: Software Engineer — Aligns with baseline market demand across tech firms in Austin, capturing both infrastructure and systems engineering variants observed in active postings.
- **Salary Band**: USD 130,462 – USD 197,000 (annual, status: `provisional`) — Recommended range corresponds to the 25th percentile ($130,462.50) and 75th percentile ($197,000.00) of usable employer-disclosed salaries, with a midpoint median of $161,500.00. This band is provisional due to the limited sample of 6 disclosed postings.
- **Priority Skills**: Artificial Intelligence, C++, Python, Linux, Wireless Communication Systems — Artificial Intelligence and C++ lead skill demand with 23.5% frequency (4 postings each), supported by Python, Linux, and Wireless Communication Systems at 17.6% (3 postings each), highlighting a focus on systems programming and modern intelligent platforms.

## Hiring Outlook

- **Classification**: **Competitive** (Provisional)
- **Confidence**: **Low** (Support: 17 postings)
- **Rationale**: Observed hiring demand is actively distributed among 14 distinct employers competing for specialized technical skillsets like Artificial Intelligence, wireless protocol engineering, and cloud infrastructure. However, because job board postings do not measure candidate supply or talent availability, this classification reflects directional employer competition rather than definitive talent shortages.

## Evidence and Methodology

- Market statistics are calculated deterministically in Python over unique relevant [Adzuna](https://www.adzuna.com) postings.
- Predicted salaries (`salary_is_predicted=True`) and unknown prediction flags are excluded from compensation percentiles.
- Confidence tags reflect sample size, coverage, and data quality rather than calibrated statistical probabilities.

### Representative Posting Evidence

- `5996272974`: Confluent - Staff Software Engineer - Infrastructure — IBM (Austin, Travis County, 2026-12-09T12:05:45Z) ([View on Adzuna](https://www.adzuna.com/land/ad/5996272974?se=upSezAr38RGPivxwtai1VA&utm_medium=api&utm_source=ea27221a&v=96E9191A544DCEB7979027C4FDFF5A0AE27FFAC3))
- `5996272946`: Confluent Senior Software Engineer II, Secure Compute — IBM (Austin, Travis County, 2026-12-09T12:05:44Z) ([View on Adzuna](https://www.adzuna.com/land/ad/5996272946?se=upSezAr38RGPivxwtai1VA&utm_medium=api&utm_source=ea27221a&v=94B383DE8325A9C39CCF333A8B7EE119C0489865))
- `5975947797`: Software Engineer — Jobot (Austin, Travis County, 2026-11-23T03:56:45Z) ([View on Adzuna](https://www.adzuna.com/land/ad/5975947797?se=upSezAr38RGPivxwtai1VA&utm_medium=api&utm_source=ea27221a&v=552896D87FD9D60CFF2150A35E2C623E5F495EBB))
- `5994422570`: Principal Software Engineer — Jobot (Austin, Travis County, 2026-12-08T05:28:05Z) ([View on Adzuna](https://www.adzuna.com/land/ad/5994422570?se=upSezAr38RGPivxwtai1VA&utm_medium=api&utm_source=ea27221a&v=63B44792F286656440A774E891C2791392ECF23C))
- `5989975507`: Wireless Software Engineer — Congensys Corp. (Bee Cave, Travis County, 2026-12-04T15:16:59Z) ([View on Adzuna](https://www.adzuna.com/land/ad/5989975507?se=upSezAr38RGPivxwtai1VA&utm_medium=api&utm_source=ea27221a&v=91BA12CB8BF56908C76BBE14509DDDABC0A4688E))

## Run Notes and Limitations

- **Clarification Rounds**: 1
- **Broadening Attempts**: 1
- **HTTP Attempts**: 2

### Clarification History

- Round 1: Questions=['What specific type of engineer are you hiring for (e.g., Software Engineer, Data Engineer, Mechanical Engineer)?', 'Are you targeting a specific city in Texas (such as Austin, Dallas, or Houston), or statewide across Texas?'] | Answers=Software Engineer, Austin

### Assumptions

- Inferred country 'us' (United States) and currency 'USD' from location 'Texas'.
- Inferred country 'us' and currency 'USD' from location 'Austin, Texas'.
- Updated role to 'Software Engineer' and location to 'Austin, Texas' based on clarification answer.
- Assumes generalist or standard core software development focus since no specific tech stack or domain was mandated.
- Broadening stage 1: targeting additional role-compatible title variants (['Software Developer', 'Full Stack Engineer', 'Backend Engineer']) without changing location or constraints.

### Warnings

- Relevant postings (6) below minimum (10); executing broadening stage 1 (title variants).
- Minimum relevant posting threshold (10) reached (17), below target (20).

### Limitations

- Observed postings reflect active Adzuna job advertisements only, not total market vacancies or candidate supply.
- Excluded 11 Adzuna-predicted salary posting(s) (salary_is_predicted=True).
- Small disclosed salary sample (6 observation(s)); avoid treating percentile estimates as market-wide benchmarks.
- LLM batch calls used: 1
