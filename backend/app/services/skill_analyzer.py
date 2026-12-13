"""Conservative skill alias normalization and deterministic batch aggregation."""

from collections import Counter, defaultdict
import unicodedata
from typing import Any, Optional

from app.config import Settings, get_settings
from app.schemas.analysis import SkillMetric, SkillMetrics
from app.services.confidence import score_evidence_confidence

# Conservative alias mapping (strictly preserves Java != JavaScript, SQL != MySQL,
# C != C++ != C#, React != React Native, Artificial Intelligence != AI Agents, AWS != Azure).
SKILL_ALIASES: dict[str, str] = {
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "py": "Python",
    "python": "Python",
    "python programming": "Python",
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "mssql": "Microsoft SQL Server",
    "sql server": "Microsoft SQL Server",
    "ms sql": "Microsoft SQL Server",
    "mysql": "MySQL",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "microsoft power bi": "Power BI",
    "ms excel": "Microsoft Excel",
    "microsoft excel": "Microsoft Excel",
    "excel": "Microsoft Excel",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "Google Cloud",
    "google cloud platform": "Google Cloud",
    "google cloud": "Google Cloud",
    "azure": "Microsoft Azure",
    "microsoft azure": "Microsoft Azure",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "reactjs": "React",
    "react.js": "React",
    "react": "React",
    "react native": "React Native",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "ai": "Artificial Intelligence",
    "artificial intelligence": "Artificial Intelligence",
    "ai agent": "AI Agents",
    "ai agents": "AI Agents",
    "api": "APIs",
    "apis": "APIs",
    "rest api": "REST APIs",
    "rest apis": "REST APIs",
    "restful api": "REST APIs",
    "restful apis": "REST APIs",
    "backend": "Backend Development",
    "backend development": "Backend Development",
    "back-end": "Backend Development",
    "back end": "Backend Development",
    "back-end development": "Backend Development",
    "frontend": "Frontend Development",
    "frontend development": "Frontend Development",
    "front-end": "Frontend Development",
    "front end": "Frontend Development",
    "front-end development": "Frontend Development",
    "full stack": "Full-Stack Development",
    "full-stack": "Full-Stack Development",
    "fullstack": "Full-Stack Development",
    "full-stack development": "Full-Stack Development",
    "full stack development": "Full-Stack Development",
    "bi": "Business Intelligence",
    "business intelligence": "Business Intelligence",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "devops": "DevOps",
    "microservice": "Microservices",
    "microservices": "Microservices",
    "sql": "SQL",
    "tableau": "Tableau",
    "docker": "Docker",
    "git": "Git",
    "java": "Java",
    "c": "C",
    "c++": "C++",
    "c#": "C#",
    "go": "Go",
    "golang": "Go",
    ".net": ".NET",
    "dotnet": ".NET",
    "software design": "Software Design",
    "software architecture": "Software Architecture",
    "system design": "System Design",
    "debugging": "Debugging",
    "testing": "Testing",
    "unit testing": "Unit Testing",
    "automated testing": "Automated Testing",
    "data analytics": "Data Analytics",
    "data analysis": "Data Analysis",
    "data visualization": "Data Visualization",
    "data visualisation": "Data Visualization",
}


def normalize_skill_name(raw_skill: str) -> Optional[str]:
    """Normalize Unicode, whitespace, casing, and explicit conservative skill aliases."""
    normalized_unicode = unicodedata.normalize("NFKC", str(raw_skill))
    cleaned = " ".join(normalized_unicode.strip().split())
    if not cleaned:
        return None
    alias_hit = SKILL_ALIASES.get(cleaned.casefold())
    if alias_hit:
        return alias_hit
    if cleaned.islower() and len(cleaned) > 3:
        return cleaned.title()
    return cleaned


def _pick_canonical_display(variants: Counter[str]) -> str:
    """Choose deterministic canonical display casing across case-equivalent variants."""

    def _score(label: str) -> tuple[int, int, str]:
        # Prefer explicit alias casing, then mixed/title casing over lowercase-heavy variants.
        is_alias_exact = 1 if label in SKILL_ALIASES.values() else 0
        upper_words = sum(1 for w in label.split() if w and w[0].isupper())
        freq = variants[label]
        return (is_alias_exact, upper_words, freq)

    return max(variants.keys(), key=_score)


def aggregate_skill_metrics(
    total_relevant_postings: int,
    eligible_descriptions: int,
    batch_results: list[dict[str, Any]],
    failed_or_unanalysed_count: int,
    settings: Optional[Settings] = None,
) -> SkillMetrics:
    """Merge per-posting batch analysis results using unique posting IDs and analysed denominator."""
    cfg = settings or get_settings()

    analysed_by_id: dict[str, set[str]] = {}
    display_variants_by_key: dict[str, Counter[str]] = defaultdict(Counter)

    for batch in batch_results:
        for item in batch.get("per_posting_results", []):
            pid = str(item.get("posting_id") or "").strip()
            if not pid:
                continue
            skills_in_posting = analysed_by_id.setdefault(pid, set())
            raw_skills = [
                *(item.get("extracted_skills") or []),
                *(item.get("required_skills") or []),
                *(item.get("preferred_skills") or []),
            ]
            for raw in raw_skills:
                if isinstance(raw, str):
                    norm = normalize_skill_name(raw)
                    if norm:
                        key = norm.casefold()
                        skills_in_posting.add(key)
                        display_variants_by_key[key][norm] += 1

    analysed_count = len(analysed_by_id)
    analysis_coverage = (
        round(analysed_count / total_relevant_postings, 4)
        if total_relevant_postings > 0
        else 0.0
    )

    limitations: list[str] = []
    if eligible_descriptions < total_relevant_postings:
        missing_desc = total_relevant_postings - eligible_descriptions
        limitations.append(
            f"{missing_desc} relevant posting(s) lacked usable descriptions for skill extraction."
        )

    if analysed_count == 0:
        limitations.append(
            "Skill analysis unavailable: 0 relevant postings were successfully analysed by the LLM."
        )
        return SkillMetrics(
            total_relevant_postings=total_relevant_postings,
            eligible_descriptions=eligible_descriptions,
            successfully_analysed_postings=0,
            analysis_coverage=0.0,
            failed_or_unanalysed_posting_count=max(
                failed_or_unanalysed_count, total_relevant_postings
            ),
            ranked_skill_metrics=[],
            extraction_method="unavailable",
            limitations=limitations,
        )

    if analysed_count < total_relevant_postings:
        limitations.append(
            f"Partial skill analysis coverage ({analysed_count}/{total_relevant_postings}, {analysis_coverage:.0%}); "
            "frequencies reflect the analysed subset only."
        )

    limitations.append(
        "Analysis coverage measures processed postings; Adzuna search descriptions are often truncated summaries, so omitted skills in source snippets are not inferred."
    )

    # Compute supporting posting sets by union of unique posting IDs per case-folded key.
    posting_ids_by_key: dict[str, set[str]] = defaultdict(set)
    for pid, skill_keys in analysed_by_id.items():
        for key in skill_keys:
            posting_ids_by_key[key].add(pid)

    canonical_by_key = {
        key: _pick_canonical_display(counter)
        for key, counter in display_variants_by_key.items()
    }

    ranked: list[SkillMetric] = []
    for key, pid_set in sorted(
        posting_ids_by_key.items(),
        key=lambda item: (-len(item[1]), canonical_by_key[item[0]].casefold()),
    ):
        skill_name = canonical_by_key[key]
        sorted_pids = sorted(pid_set)
        support = len(sorted_pids)
        freq = round(support / analysed_count, 4)
        has_quality_issues = analysis_coverage < cfg.confidence_medium_min_coverage
        conf, conf_rationale = score_evidence_confidence(
            support_count=support,
            coverage=analysis_coverage,
            has_quality_issues=has_quality_issues,
            settings=cfg,
            context_label=f"skill '{skill_name}'",
        )
        ranked.append(
            SkillMetric(
                canonical_skill=skill_name,
                supporting_posting_count=support,
                frequency=freq,
                analysed_posting_denominator=analysed_count,
                supporting_posting_ids=sorted_pids,
                confidence=conf,
                confidence_rationale=conf_rationale,
            )
        )

    return SkillMetrics(
        total_relevant_postings=total_relevant_postings,
        eligible_descriptions=eligible_descriptions,
        successfully_analysed_postings=analysed_count,
        analysis_coverage=analysis_coverage,
        failed_or_unanalysed_posting_count=max(0, total_relevant_postings - analysed_count),
        ranked_skill_metrics=ranked,
        extraction_method="llm_batch",
        limitations=limitations,
    )
