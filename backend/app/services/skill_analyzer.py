"""Conservative skill alias normalization and deterministic batch aggregation."""

from collections import defaultdict
from typing import Any, Optional

from app.config import Settings, get_settings
from app.schemas.analysis import SkillMetric, SkillMetrics
from app.services.confidence import score_evidence_confidence

# Conservative alias mapping (never merges distinct technologies like Java & JavaScript).
SKILL_ALIASES: dict[str, str] = {
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "py": "Python",
    "python": "Python",
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "mssql": "Microsoft SQL Server",
    "sql server": "Microsoft SQL Server",
    "ms sql": "Microsoft SQL Server",
    "mysql": "MySQL",
    "powerbi": "Power BI",
    "power bi": "Power BI",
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
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "ai": "Artificial Intelligence",
    "bi": "Business Intelligence",
    "business intelligence": "Business Intelligence",
    "sql": "SQL",
    "tableau": "Tableau",
    "docker": "Docker",
    "git": "Git",
    "java": "Java",
    "c++": "C++",
    "c#": "C#",
    "go": "Go",
    "golang": "Go",
}


def normalize_skill_name(raw_skill: str) -> Optional[str]:
    """Normalize whitespace, casing, and conservative aliases for a skill label."""
    cleaned = " ".join(raw_skill.strip().split())
    if not cleaned:
        return None
    alias_hit = SKILL_ALIASES.get(cleaned.lower())
    if alias_hit:
        return alias_hit
    if cleaned.islower() and len(cleaned) > 3:
        return cleaned.title()
    return cleaned


def aggregate_skill_metrics(
    total_relevant_postings: int,
    eligible_descriptions: int,
    batch_results: list[dict[str, Any]],
    failed_or_unanalysed_count: int,
    settings: Optional[Settings] = None,
) -> SkillMetrics:
    """Merge per-posting batch analysis results using analysed postings as denominator."""
    cfg = settings or get_settings()

    analysed_by_id: dict[str, set[str]] = {}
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
                        skills_in_posting.add(norm)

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

    posting_ids_by_skill: dict[str, list[str]] = defaultdict(list)
    for pid, skills in analysed_by_id.items():
        for skill in skills:
            posting_ids_by_skill[skill].append(pid)

    ranked: list[SkillMetric] = []
    for skill_name, pids in sorted(
        posting_ids_by_skill.items(),
        key=lambda item: (-len(item[1]), item[0].lower()),
    ):
        support = len(pids)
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
                supporting_posting_ids=sorted(pids),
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
