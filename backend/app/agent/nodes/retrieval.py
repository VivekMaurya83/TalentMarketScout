"""Retrieval node: model-driven LangChain tool calling against Adzuna."""

import json
from typing import Any, Callable, Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import ValidationError

from app.agent.nodes.intake import _sanitize_error_message
from app.agent.state import ScoutState, merge_unique_items
from app.config import Settings, get_settings
from app.schemas.search import SearchPlan
from app.services.adzuna import AdzunaPaginatedResponse, search_jobs_paginated
from app.services.llm_manager import (
    GeminiClientManager,
    accumulate_llm_usage,
    get_llm_manager,
)
from app.tools.job_search import JobSearchToolArgs, build_search_job_postings_tool

RETRIEVAL_SYSTEM_PROMPT = """You are orchestrating real job-posting retrieval using the `search_job_postings` tool.

RULES:
1. Choose appropriate queries from the stage-approved `title_variants` in the SearchPlan.
2. Call `search_job_postings` with structured tool arguments (`title_query`, optional `max_days_old`, and `sort_by="relevance"` unless another sort is strictly needed).
3. Prefer `sort_by="relevance"` so title-focused matches are prioritized.
4. Do NOT repeat an already-executed `(title_query, max_days_old)` pair unless `max_days_old` increased during broadening.
5. Respect the remaining HTTP attempt budget. Once you have executed the stage-approved queries or retrieved sufficient postings, stop calling tools.
6. Never invent job postings or statistics.
"""


def _query_signature(
    title_query: str,
    max_days_old: Optional[int],
    sort_by: Optional[str],
) -> tuple[str, Optional[int], str]:
    return (
        " ".join(title_query.strip().lower().split()),
        max_days_old,
        sort_by or "relevance",
    )


def _existing_signatures(
    search_history: list[dict[str, Any]],
) -> set[tuple[str, Optional[int], str]]:
    sigs: set[tuple[str, Optional[int], str]] = set()
    for record in search_history:
        q = record.get("query") or {}
        keyword = str(q.get("keyword", "")).strip()
        if keyword:
            sigs.add(_query_signature(keyword, q.get("max_days_old"), q.get("sort_by")))
    return sigs


def _build_retrieval_messages(
    plan: SearchPlan,
    stage_variants: list[str],
    search_history: list[dict[str, Any]],
    budget_remaining: int,
    stage: str,
) -> list[BaseMessage]:
    executed_brief = [
        {
            "keyword": (rec.get("query") or {}).get("keyword"),
            "max_days_old": (rec.get("query") or {}).get("max_days_old"),
            "sort_by": (rec.get("query") or {}).get("sort_by"),
            "postings_returned": rec.get("postings_returned"),
            "ok": rec.get("ok"),
        }
        for rec in search_history
    ]
    plan_payload = {
        "canonical_role": plan.canonical_role,
        "stage_approved_title_variants": stage_variants,
        "location": plan.location,
        "country_code": plan.country_code,
        "search_window_days": plan.search_window_days,
        "target_postings": plan.target_postings,
        "minimum_postings": plan.minimum_postings,
    }
    human_text = (
        f"Stage: {stage}\n"
        f"Remaining HTTP attempt budget: {budget_remaining}\n\n"
        f"Approved SearchPlan for this stage:\n{json.dumps(plan_payload, indent=2)}\n\n"
        f"Already executed queries (do not repeat identical ones):\n"
        f"{json.dumps(executed_brief, indent=2)}\n\n"
        "Invoke `search_job_postings` (with sort_by='relevance') for the unexecuted stage-approved title variant(s)."
    )
    return [
        SystemMessage(content=RETRIEVAL_SYSTEM_PROMPT),
        HumanMessage(content=human_text),
    ]


def fetch_postings(
    state: ScoutState,
    llm: Optional[Any] = None,
    llm_manager: Optional[GeminiClientManager] = None,
    settings: Optional[Settings] = None,
    adzuna_paginated_fn: Callable[..., AdzunaPaginatedResponse] = search_jobs_paginated,
) -> dict[str, Any]:
    """Execute model-driven LangChain tool calls against Adzuna within strict budgets."""
    cfg = settings or get_settings()
    existing_warnings = list(state.get("warnings", []))
    existing_errors = list(state.get("errors", []))
    prior_raw = list(state.get("raw_postings", []))
    prior_history = list(state.get("search_history", []))
    prior_tool_calls = list(state.get("tool_call_history", []))
    prior_http_attempts = int(state.get("http_attempt_count", 0))
    broadening_attempts = int(state.get("search_broadening_attempts", 0))

    raw_plan = state.get("search_plan")
    if not raw_plan:
        return {
            "errors": merge_unique_items(existing_errors, ["Missing search_plan in fetch_postings."]),
            "status": "failed",
        }

    try:
        plan = SearchPlan.model_validate(raw_plan)
    except ValidationError as exc:
        return {
            "errors": merge_unique_items(existing_errors, [f"Invalid search_plan: {exc}"]),
            "status": "failed",
        }

    budget_remaining = max(0, cfg.search_max_http_attempts - prior_http_attempts)
    if budget_remaining <= 0:
        return {
            "warnings": merge_unique_items(
                existing_warnings,
                ["HTTP attempt budget exhausted before retrieval stage."],
            ),
            "status": "retrieving_postings",
        }

    stage = "initial" if broadening_attempts == 0 else f"broadening_{broadening_attempts}"
    # Reserve alternative title variants for broadening stage 1 so initial search
    # focuses on the canonical role and broadening stays meaningful.
    stage_variants = plan.title_variants[:1] if broadening_attempts == 0 else list(plan.title_variants)

    runtime: dict[str, Any] = {
        "raw_postings": [],
        "search_history": [],
        "http_budget_remaining": budget_remaining,
        "http_attempts_used": 0,
    }
    search_tool = build_search_job_postings_tool(
        plan=plan,
        runtime=runtime,
        settings=cfg,
        stage=stage,
        adzuna_paginated_fn=adzuna_paginated_fn,
    )

    executed_sigs = _existing_signatures(prior_history)
    new_tool_history: list[dict[str, Any]] = []
    new_warnings: list[str] = []
    searches_run_this_stage = 0

    manager = (
        llm_manager
        if llm_manager is not None
        else (
            GeminiClientManager(settings=cfg, injected_llm=llm)
            if llm is not None
            else get_llm_manager(cfg)
        )
    )

    llm_usage = dict(state.get("llm_usage") or {})
    run_attempts = int(llm_usage.get("provider_attempts", 0))
    avail_status = manager.get_availability_status(run_attempts_used=run_attempts)

    if avail_status == "eligible":
        conversation: list[BaseMessage] = _build_retrieval_messages(
            plan=plan,
            stage_variants=stage_variants,
            search_history=prior_history,
            budget_remaining=budget_remaining,
            stage=stage,
        )
        corrective_used = False

        for round_idx in range(1, cfg.search_max_tool_rounds + 1):
            if runtime["http_budget_remaining"] <= 0:
                new_warnings.append("HTTP attempt budget exhausted during tool loop.")
                break

            avail_now = manager.get_availability_status(run_attempts_used=run_attempts)
            if avail_now != "eligible":
                new_warnings.append(
                    f"LLM unavailable during tool round {round_idx} ({avail_now}); falling back if needed."
                )
                break

            outcome = manager.invoke_with_tools(
                conversation,
                [search_tool],
                prior_run_attempts=run_attempts,
            )
            llm_usage = accumulate_llm_usage(llm_usage, outcome)
            run_attempts = int(llm_usage.get("provider_attempts", run_attempts))
            new_warnings.extend(outcome.warnings)

            if not outcome.ok or outcome.value is None:
                new_warnings.append(
                    f"Model tool-calling turn {round_idx} failed ({outcome.error or 'unknown error'})."
                )
                break

            ai_msg = outcome.value
            if not isinstance(ai_msg, AIMessage):
                ai_msg = AIMessage(content=str(getattr(ai_msg, "content", "")))
            conversation.append(ai_msg)

            tool_calls = getattr(ai_msg, "tool_calls", None) or []
            if not tool_calls:
                if searches_run_this_stage > 0 or corrective_used:
                    break
                corrective_used = True
                conversation.append(
                    HumanMessage(
                        content=(
                            "No tool call was returned. Please invoke `search_job_postings` "
                            f"with one of the stage-approved title variants: {stage_variants}."
                        )
                    )
                )
                continue

            for idx, call in enumerate(tool_calls, start=1):
                call_id = str(call.get("id") or f"call_{stage}_{round_idx}_{idx}")
                tool_name = str(call.get("name") or "")
                raw_args = call.get("args") if isinstance(call.get("args"), dict) else {}

                if tool_name != "search_job_postings":
                    err_payload = json.dumps(
                        {"ok": False, "error": f"Unknown tool '{tool_name}'. Only 'search_job_postings' is allowed."}
                    )
                    conversation.append(ToolMessage(content=err_payload, tool_call_id=call_id))
                    new_tool_history.append(
                        {
                            "stage": stage,
                            "round": round_idx,
                            "origin": "model_tool_call",
                            "client_label": outcome.client_label,
                            "model_used": outcome.model_used,
                            "tool_call_id": call_id,
                            "tool_name": tool_name,
                            "args": raw_args,
                            "status": "rejected_unknown_tool",
                        }
                    )
                    continue

                try:
                    validated_args = JobSearchToolArgs.model_validate(raw_args)
                except ValidationError as exc:
                    err_payload = json.dumps(
                        {"ok": False, "error": f"Invalid tool arguments: {exc.errors()}"}
                    )
                    conversation.append(ToolMessage(content=err_payload, tool_call_id=call_id))
                    new_tool_history.append(
                        {
                            "stage": stage,
                            "round": round_idx,
                            "origin": "model_tool_call",
                            "client_label": outcome.client_label,
                            "model_used": outcome.model_used,
                            "tool_call_id": call_id,
                            "tool_name": tool_name,
                            "args": raw_args,
                            "status": "rejected_invalid_args",
                        }
                    )
                    continue

                effective_days = (
                    min(validated_args.max_days_old, plan.search_window_days)
                    if validated_args.max_days_old is not None
                    else plan.search_window_days
                )
                effective_sort = validated_args.sort_by or "relevance"
                sig = _query_signature(validated_args.title_query, effective_days, effective_sort)
                if sig in executed_sigs:
                    dup_payload = json.dumps(
                        {
                            "ok": False,
                            "skipped": True,
                            "error": "Query already executed; choose a different title variant or stop.",
                            "remaining_http_budget": runtime["http_budget_remaining"],
                        }
                    )
                    conversation.append(ToolMessage(content=dup_payload, tool_call_id=call_id))
                    new_tool_history.append(
                        {
                            "stage": stage,
                            "round": round_idx,
                            "origin": "model_tool_call",
                            "client_label": outcome.client_label,
                            "model_used": outcome.model_used,
                            "tool_call_id": call_id,
                            "tool_name": tool_name,
                            "args": validated_args.model_dump(mode="json"),
                            "status": "skipped_duplicate_call",
                        }
                    )
                    continue

                if runtime["http_budget_remaining"] <= 0:
                    budget_payload = json.dumps(
                        {"ok": False, "error": "HTTP attempt budget exhausted.", "remaining_http_budget": 0}
                    )
                    conversation.append(ToolMessage(content=budget_payload, tool_call_id=call_id))
                    new_tool_history.append(
                        {
                            "stage": stage,
                            "round": round_idx,
                            "origin": "model_tool_call",
                            "client_label": outcome.client_label,
                            "model_used": outcome.model_used,
                            "tool_call_id": call_id,
                            "tool_name": tool_name,
                            "args": validated_args.model_dump(mode="json"),
                            "status": "skipped_budget_exhausted",
                        }
                    )
                    break

                try:
                    call_payload = validated_args.model_dump()
                    call_payload["sort_by"] = effective_sort
                    tool_result_str = search_tool.invoke(call_payload)
                    executed_sigs.add(sig)
                    searches_run_this_stage += 1
                    parsed_summary = json.loads(tool_result_str)
                    status_label = "executed" if parsed_summary.get("ok") else "tool_reported_failure"
                except Exception as exc:
                    tool_result_str = json.dumps(
                        {"ok": False, "error": f"Tool execution error ({_sanitize_error_message(exc)})"}
                    )
                    parsed_summary = json.loads(tool_result_str)
                    status_label = "execution_error"

                conversation.append(ToolMessage(content=tool_result_str, tool_call_id=call_id))
                new_tool_history.append(
                    {
                        "stage": stage,
                        "round": round_idx,
                        "origin": "model_tool_call",
                        "client_label": outcome.client_label,
                        "model_used": outcome.model_used,
                        "tool_call_id": call_id,
                        "tool_name": tool_name,
                        "args": validated_args.model_dump(mode="json"),
                        "summary": parsed_summary,
                        "status": status_label,
                    }
                )

            # Avoid extra LLM turns once all stage-approved variants are executed or target met.
            unexecuted_stage_variants = [
                v
                for v in stage_variants
                if not any(
                    sig_kw == " ".join(v.lower().split()) and sig_days == plan.search_window_days
                    for sig_kw, sig_days, _ in executed_sigs
                )
            ]
            if searches_run_this_stage > 0 and (
                len(runtime["raw_postings"]) >= plan.target_postings
                or (not unexecuted_stage_variants and len(runtime["raw_postings"]) >= plan.minimum_postings)
            ):
                break
    else:
        reason_label = (
            "LLM run request budget exhausted"
            if avail_status == "budget_exhausted"
            else f"Gemini unavailable before retrieval tool-calling ({avail_status})"
        )
        new_warnings.append(
            f"{reason_label}; using deterministic query execution."
        )

    # Bounded deterministic fallback ONLY if no new search ran via model tool calls.
    if searches_run_this_stage == 0 and runtime["http_budget_remaining"] > 0:
        fallback_title = next(
            (
                title
                for title in stage_variants
                if _query_signature(title, plan.search_window_days, "relevance") not in executed_sigs
            ),
            plan.canonical_role,
        )
        fallback_sig = _query_signature(fallback_title, plan.search_window_days, "relevance")
        if fallback_sig not in executed_sigs:
            fallback_args = {
                "title_query": fallback_title,
                "max_days_old": plan.search_window_days,
                "sort_by": "relevance",
            }
            tool_result_str = search_tool.invoke(fallback_args)
            parsed_summary = json.loads(tool_result_str)
            new_warnings.append(
                f"Model produced no executable tool call in stage '{stage}'; "
                f"executed deterministic fallback search for '{fallback_title}'."
            )
            new_tool_history.append(
                {
                    "stage": stage,
                    "round": 0,
                    "origin": "deterministic_fallback",
                    "tool_call_id": None,
                    "tool_name": "search_job_postings",
                    "args": fallback_args,
                    "summary": parsed_summary,
                    "status": "fallback_executed",
                }
            )

    return {
        "raw_postings": [*prior_raw, *runtime["raw_postings"]],
        "search_history": [*prior_history, *runtime["search_history"]],
        "tool_call_history": [*prior_tool_calls, *new_tool_history],
        "http_attempt_count": prior_http_attempts + int(runtime["http_attempts_used"]),
        "warnings": merge_unique_items(existing_warnings, new_warnings),
        "llm_usage": llm_usage,
        "status": "retrieving_postings",
    }
