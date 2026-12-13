"""Analysis preparation and batch LLM execution nodes."""

from datetime import datetime, timezone
from typing import Any, Optional

from app.agent.state import ScoutState, merge_unique_items
from app.config import Settings, get_settings
from app.prompts.analysis import build_batch_analysis_messages
from app.schemas.analysis import (
    BatchAnalysisLLMOutput,
    BatchAnalysisResult,
    PostingAnalysis,
)
from app.services.llm_manager import (
    GeminiClientManager,
    accumulate_llm_usage,
    get_llm_manager,
)

MIN_USABLE_DESCRIPTION_CHARS = 20


def prepare_analysis(
    state: ScoutState,
    settings: Optional[Settings] = None,
) -> dict[str, Any]:
    """Package unique relevant postings into deterministic, length-bounded batches."""
    cfg = settings or get_settings()
    relevant = list(state.get("relevant_postings", []))
    existing_warnings = list(state.get("warnings", []))

    observation_timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    max_batch_size = cfg.analysis_batch_size
    max_desc_chars = cfg.analysis_max_description_chars
    max_batch_chars = cfg.analysis_max_batch_input_chars

    seen_ids: set[str] = set()
    eligible_items: list[dict[str, Any]] = []
    missing_desc_ids: list[str] = []
    invalid_id_count = 0
    truncated_count = 0

    for posting in relevant:
        pid = str(posting.get("posting_id") or "").strip()
        if not pid:
            invalid_id_count += 1
            continue
        if pid in seen_ids:
            continue
        seen_ids.add(pid)

        raw_desc = posting.get("description")
        desc = raw_desc.strip() if isinstance(raw_desc, str) else ""
        if len(desc) < MIN_USABLE_DESCRIPTION_CHARS:
            missing_desc_ids.append(pid)
            continue

        was_truncated = False
        if len(desc) > max_desc_chars:
            desc = desc[:max_desc_chars]
            was_truncated = True
            truncated_count += 1

        eligible_items.append(
            {
                "posting_id": pid,
                "title": posting.get("title"),
                "company": posting.get("company"),
                "description": desc,
                "truncated": was_truncated,
            }
        )

    # Pack into batches bounded by BOTH posting count and total character budget.
    batches: list[dict[str, Any]] = []
    current_items: list[dict[str, Any]] = []
    current_chars = 0

    for item in eligible_items:
        item_chars = len(item["description"]) + len(str(item.get("title") or "")) + 80
        would_exceed_count = len(current_items) >= max_batch_size
        would_exceed_chars = bool(current_items) and (current_chars + item_chars > max_batch_chars)

        if would_exceed_count or would_exceed_chars:
            batches.append(
                {
                    "batch_id": f"batch_{len(batches) + 1:03d}",
                    "submitted_posting_ids": [x["posting_id"] for x in current_items],
                    "items": current_items,
                    "input_chars": current_chars,
                }
            )
            current_items = []
            current_chars = 0

        current_items.append(item)
        current_chars += item_chars

    if current_items:
        batches.append(
            {
                "batch_id": f"batch_{len(batches) + 1:03d}",
                "submitted_posting_ids": [x["posting_id"] for x in current_items],
                "items": current_items,
                "input_chars": current_chars,
            }
        )

    new_warnings: list[str] = []
    if truncated_count > 0:
        new_warnings.append(
            f"Truncated {truncated_count} job description(s) to {max_desc_chars} characters for batch analysis."
        )
    if missing_desc_ids:
        new_warnings.append(
            f"{len(missing_desc_ids)} relevant posting(s) lacked usable descriptions for LLM skill extraction."
        )
    if invalid_id_count > 0:
        new_warnings.append(
            f"Skipped {invalid_id_count} relevant posting(s) missing a valid posting_id."
        )

    analysis_summary = {
        "observation_timestamp": observation_timestamp,
        "total_relevant_postings": len(relevant),
        "eligible_descriptions": len(eligible_items),
        "missing_description_ids": missing_desc_ids,
        "invalid_id_count": invalid_id_count,
        "truncated_description_count": truncated_count,
        "batch_count": len(batches),
        "successful_batches": 0,
        "failed_batches": 0,
    }

    return {
        "analysis_batches": batches,
        "batch_results": [],
        "analysis_call_count": 0,
        "analysed_posting_ids": [],
        "failed_analysis_posting_ids": list(missing_desc_ids),
        "analysis_summary": analysis_summary,
        "warnings": merge_unique_items(existing_warnings, new_warnings),
        "status": "preparing_analysis",
    }


def analyse_postings(
    state: ScoutState,
    llm: Optional[Any] = None,
    llm_manager: Optional[GeminiClientManager] = None,
    settings: Optional[Settings] = None,
) -> dict[str, Any]:
    """Run sequential batch LLM skill extraction within call budgets and quota limits."""
    cfg = settings or get_settings()
    batches = list(state.get("analysis_batches", []))
    existing_warnings = list(state.get("warnings", []))
    summary = dict(state.get("analysis_summary") or {})
    missing_desc_ids = list(summary.get("missing_description_ids") or [])

    if not batches:
        summary.update({"successful_batches": 0, "failed_batches": 0})
        return {
            "batch_results": [],
            "analysis_call_count": 0,
            "analysed_posting_ids": [],
            "failed_analysis_posting_ids": missing_desc_ids,
            "analysis_summary": summary,
            "status": "analysing_postings",
        }

    req = state.get("requirements") or {}
    role = str(req.get("role") or "Target Role")
    location = str(req.get("location") or "Target Location")

    manager = (
        llm_manager
        if llm_manager is not None
        else (
            GeminiClientManager(settings=cfg, injected_llm=llm)
            if llm is not None
            else get_llm_manager(cfg)
        )
    )

    max_calls = cfg.analysis_max_llm_calls
    calls_used = 0
    llm_usage = dict(state.get("llm_usage") or {})
    run_attempts = int(llm_usage.get("provider_attempts", 0))
    batch_results: list[dict[str, Any]] = []
    analysed_ids: list[str] = []
    seen_analysed: set[str] = set()
    failed_ids: list[str] = list(missing_desc_ids)
    new_warnings: list[str] = []
    successful_batches = 0
    failed_batches = 0

    for idx, batch in enumerate(batches):
        batch_id = batch.get("batch_id", f"batch_{idx + 1:03d}")
        submitted_ids = [str(pid) for pid in batch.get("submitted_posting_ids", [])]
        submitted_set = set(submitted_ids)

        remaining_analysis_budget = max(0, max_calls - calls_used)
        remaining_run_budget = max(0, cfg.llm_run_max_calls - run_attempts)
        effective_budget = min(remaining_analysis_budget, remaining_run_budget)
        avail_status = manager.get_availability_status(run_attempts_used=run_attempts)
        if effective_budget <= 0 or avail_status != "eligible":
            if remaining_run_budget <= 0 or avail_status == "budget_exhausted":
                reason = f"LLM run request budget ({cfg.llm_run_max_calls}) exhausted"
            elif remaining_analysis_budget <= 0:
                reason = f"Analysis LLM call budget ({max_calls}) exhausted"
            elif avail_status == "quota_exhausted":
                reason = "Gemini quota exhausted across all eligible credentials/models"
            else:
                reason = f"Gemini execution unavailable ({avail_status})"
            new_warnings.append(
                f"{reason}; skipped remaining {len(batches) - idx} analysis batch(es)."
            )
            for rem_batch in batches[idx:]:
                rem_ids = [str(pid) for pid in rem_batch.get("submitted_posting_ids", [])]
                failed_batches += 1
                failed_ids.extend(rem_ids)
                batch_results.append(
                    BatchAnalysisResult(
                        batch_id=rem_batch.get("batch_id", "batch_skipped"),
                        submitted_posting_ids=rem_ids,
                        failed_or_missing_posting_ids=rem_ids,
                        warnings=[f"Batch skipped: {reason}."],
                    ).model_dump(mode="json")
                )
            break

        messages = build_batch_analysis_messages(batch, role=role, location=location)
        outcome = manager.invoke_structured(
            messages,
            BatchAnalysisLLMOutput,
            max_schema_retries=1,
            max_attempts_budget=effective_budget,
            prior_run_attempts=run_attempts,
        )
        calls_used += outcome.attempts
        llm_usage = accumulate_llm_usage(llm_usage, outcome)
        run_attempts = int(llm_usage.get("provider_attempts", run_attempts))
        new_warnings.extend(outcome.warnings)

        if not outcome.ok or not isinstance(outcome.value, BatchAnalysisLLMOutput):
            failed_batches += 1
            failed_ids.extend(submitted_ids)
            err_note = outcome.error or "batch analysis failed"
            new_warnings.append(f"Batch '{batch_id}' failed ({err_note}).")
            batch_results.append(
                BatchAnalysisResult(
                    batch_id=batch_id,
                    submitted_posting_ids=submitted_ids,
                    failed_or_missing_posting_ids=submitted_ids,
                    warnings=[err_note],
                ).model_dump(mode="json")
            )
            continue

        llm_out: BatchAnalysisLLMOutput = outcome.value
        valid_results: list[PostingAnalysis] = []
        batch_seen: set[str] = set()
        rejected_count = 0

        for item in llm_out.posting_analyses:
            pid = str(item.posting_id).strip()
            if pid not in submitted_set:
                rejected_count += 1
                continue
            if pid in batch_seen or pid in seen_analysed:
                continue
            batch_seen.add(pid)
            seen_analysed.add(pid)
            valid_results.append(item)
            analysed_ids.append(pid)

        missing_in_batch = [pid for pid in submitted_ids if pid not in batch_seen]
        failed_ids.extend(missing_in_batch)

        batch_warnings: list[str] = []
        if rejected_count > 0:
            msg = f"Rejected {rejected_count} unknown/fabricated posting_id(s) in '{batch_id}'."
            batch_warnings.append(msg)
            new_warnings.append(msg)
        if missing_in_batch:
            msg = f"Batch '{batch_id}' omitted {len(missing_in_batch)} submitted posting_id(s)."
            batch_warnings.append(msg)
            new_warnings.append(msg)

        if valid_results:
            successful_batches += 1
        else:
            failed_batches += 1

        batch_results.append(
            BatchAnalysisResult(
                batch_id=batch_id,
                submitted_posting_ids=submitted_ids,
                successfully_analysed_posting_ids=[r.posting_id for r in valid_results],
                per_posting_results=valid_results,
                failed_or_missing_posting_ids=missing_in_batch,
                batch_observations=llm_out.batch_observations,
                warnings=batch_warnings,
            ).model_dump(mode="json")
        )

    summary.update(
        {
            "successful_batches": successful_batches,
            "failed_batches": failed_batches,
            "analysis_call_count": calls_used,
            "analysed_posting_count": len(analysed_ids),
            "failed_or_unanalysed_count": len(set(failed_ids)),
            "llm_usage": llm_usage,
        }
    )

    return {
        "batch_results": batch_results,
        "analysis_call_count": calls_used,
        "analysed_posting_ids": analysed_ids,
        "failed_analysis_posting_ids": list(dict.fromkeys(failed_ids)),
        "analysis_summary": summary,
        "warnings": merge_unique_items(existing_warnings, new_warnings),
        "llm_usage": llm_usage,
        "status": "analysing_postings",
    }
