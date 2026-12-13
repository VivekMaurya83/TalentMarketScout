"""Independent Gemini credential, model, and quota diagnostic tool.

Supports two safe modes without credential failover and without ever printing
actual API keys (even partially):
  1) keys   — Tests each configured key independently across GEMINI_MODEL and
              GEMINI_FALLBACK_MODEL without overwriting per-model status.
  2) models — Runs Staged Verification (Stages A-D: Availability, Minimal
              Inference, Structured Skill Extraction, Tool Calling) for
              prioritized active Gemini model candidates under a strict budget.

Run from project root:
    .\\backend\\venv\\Scripts\\python.exe .\\backend\\scripts\\verify_gemini_keys.py
    .\\backend\\venv\\Scripts\\python.exe .\\backend\\scripts\\verify_gemini_keys.py --mode models --key-index 2
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

import httpx
from dotenv import dotenv_values
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import ENV_FILE_PATH, Settings  # noqa: E402
from app.services.llm import (  # noqa: E402
    GEMINI_MODELS_ENDPOINT,
    _normalize_model_name,
    extract_text_content,
    is_deprecated_gemini_model,
)
from app.services.llm_manager import classify_provider_error, sanitize_secret_text  # noqa: E402

PRIORITIZED_CANDIDATE_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-4-hydrogen",
    "gemini-3.1-flash-lite",
]

SECONDARY_CANDIDATE_MODELS = [
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-3.8-flash",
    "gemini-decision-1",
    "gemini-3.1-pro-preview",
    "gemini-3-flash-preview",
]


class DiagnosticPing(BaseModel):
    """Minimal schema for verifying structured output."""

    status: Literal["ok"] = Field(description="Must be 'ok'.")


class SyntheticPostingSkills(BaseModel):
    """Extracted grounded skills for one synthetic posting."""

    posting_id: str
    skills: list[str] = Field(default_factory=list)


class SyntheticExtractionCheck(BaseModel):
    """Minimal batch skill extraction schema for Stage C verification."""

    posting_analyses: list[SyntheticPostingSkills] = Field(default_factory=list)


@tool
def echo_ping(code: str) -> str:
    """Echo a short diagnostic code to verify Gemini tool-calling."""
    return f"ack:{code}"


@dataclass
class EnvironmentAudit:
    env_file_path: str
    env_file_exists: bool
    root_cwd_loads_same_env: bool
    backend_cwd_loads_same_env: bool
    source_var: str
    raw_entry_count: int
    empty_entry_count: int
    duplicate_entry_count: int
    unique_credential_count: int
    single_key_backward_compatible: bool
    comma_only_falls_back: bool
    gemini_model: Optional[str]
    gemini_fallback_model: Optional[str]
    llm_enable_failover: bool
    llm_max_retries: int
    llm_run_max_calls: int


@dataclass
class CredentialModelRecord:
    """Isolated diagnostic record for exactly ONE (credential, model) pair."""

    credential_label: str
    auth_status: str
    model_identifier: str
    model_availability: str
    inference_status: str
    structured_output_status: str
    tool_calling_status: str
    skill_extraction_status: str
    extraction_accuracy_notes: Optional[str]
    quota_status: str
    cooldown_info: Optional[str]
    latency_ms: Optional[int]
    sanitized_error_category: Optional[str]
    sanitized_failure_reason: Optional[str]
    overall_suitability: str


@dataclass
class CredentialSummaryRecord:
    """Aggregate authentication & model discovery status per credential."""

    credential_label: str
    auth_status: str
    configured_primary_usable: bool
    configured_fallback_usable: bool
    quota_limited_models: list[str] = field(default_factory=list)
    available_active_models: list[str] = field(default_factory=list)
    notes: Optional[str] = None


def _credential_display_label(index: int) -> str:
    if index == 0:
        return "Key 1 — Primary"
    return f"Key {index + 1} — Backup {index}"


def audit_environment() -> tuple[EnvironmentAudit, Settings]:
    """Verify .env parsing from both project root and backend/ without leaking keys."""
    env_values = dotenv_values(ENV_FILE_PATH) if ENV_FILE_PATH.exists() else {}
    raw_multi = (env_values.get("GOOGLE_API_KEYS") or "").strip()
    raw_single = (env_values.get("GOOGLE_API_KEY") or "").strip()

    if raw_multi:
        non_empty = [item.strip() for item in raw_multi.split(",") if item.strip()]
        source_var = "GOOGLE_API_KEYS" if non_empty else ("GOOGLE_API_KEY" if raw_single else "NONE")
        parts = raw_multi.split(",")
    elif raw_single:
        source_var = "GOOGLE_API_KEY"
        parts = [raw_single]
    else:
        source_var = "NONE"
        parts = []

    empty_count = sum(1 for item in parts if not item.strip())
    non_empty_entries = [item.strip() for item in parts if item.strip()]
    duplicate_count = len(non_empty_entries) - len(dict.fromkeys(non_empty_entries))

    original_cwd = Path.cwd()
    try:
        os.chdir(PROJECT_ROOT)
        root_settings = Settings()
        os.chdir(BACKEND_DIR)
        backend_settings = Settings()
    finally:
        os.chdir(original_cwd)

    root_keys = [s.get_secret_value() for s in root_settings.get_google_api_keys()]
    backend_keys = [s.get_secret_value() for s in backend_settings.get_google_api_keys()]

    compat_settings = Settings(_env_file=None, google_api_key="dummy-legacy", google_api_keys=None)
    comma_settings = Settings(_env_file=None, google_api_key="dummy-legacy", google_api_keys=" , , ")

    audit = EnvironmentAudit(
        env_file_path=str(ENV_FILE_PATH),
        env_file_exists=ENV_FILE_PATH.exists(),
        root_cwd_loads_same_env=(
            len(root_keys) == len(backend_keys)
            and root_settings.gemini_model == backend_settings.gemini_model
            and root_settings.gemini_fallback_model == backend_settings.gemini_fallback_model
        ),
        backend_cwd_loads_same_env=True,
        source_var=source_var,
        raw_entry_count=len(parts),
        empty_entry_count=empty_count,
        duplicate_entry_count=duplicate_count,
        unique_credential_count=len(backend_keys),
        single_key_backward_compatible=(
            [s.get_secret_value() for s in compat_settings.get_google_api_keys()] == ["dummy-legacy"]
        ),
        comma_only_falls_back=(
            [s.get_secret_value() for s in comma_settings.get_google_api_keys()] == ["dummy-legacy"]
        ),
        gemini_model=backend_settings.gemini_model,
        gemini_fallback_model=backend_settings.gemini_fallback_model,
        llm_enable_failover=backend_settings.llm_enable_failover,
        llm_max_retries=backend_settings.llm_max_retries,
        llm_run_max_calls=backend_settings.llm_run_max_calls,
    )
    return audit, backend_settings


def _fetch_models_un_cached(
    api_key: str,
    settings: Settings,
    timeout: float = 15.0,
) -> tuple[bool, list[str], Optional[str], Optional[str]]:
    """Query v1beta/models directly without failover or cache."""
    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.get(
                GEMINI_MODELS_ENDPOINT,
                params={"pageSize": 100},
                headers={"x-goog-api-key": api_key},
            )
    except httpx.TimeoutException as exc:
        return False, [], "network_timeout", sanitize_secret_text(f"Timeout: {exc}", settings)
    except httpx.RequestError as exc:
        return False, [], "connection_failure", sanitize_secret_text(f"Network error: {exc}", settings)

    if response.status_code != 200:
        snippet = response.text[:500]
        classified = classify_provider_error(RuntimeError(f"HTTP {response.status_code}: {snippet}"))
        return False, [], classified.category, sanitize_secret_text(
            f"HTTP {response.status_code}: {snippet}", settings
        )

    payload = response.json()
    available: list[str] = []
    for item in payload.get("models", []):
        methods = item.get("supportedGenerationMethods", [])
        name = item.get("name", "")
        if "generateContent" in methods and name:
            normalized = _normalize_model_name(name)
            if not is_deprecated_gemini_model(normalized):
                available.append(normalized)
    return True, available, None, None


def _build_single_attempt_client(api_key: str, model_name: str, timeout: float = 20.0) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        max_retries=1,
        timeout=timeout,
    )


def _status_from_category(category: str) -> tuple[str, str]:
    """Map ClassifiedLLMError.category into (display_status, quota_status)."""
    if category == "daily_quota_exhausted":
        return "Quota-limited", "Quota-limited (daily limit)"
    if category == "rate_limit":
        return "Temporarily unavailable", "Rate-limited (HTTP 429 RPM)"
    if category in ("http_500", "http_503", "http_504", "network_timeout", "connection_failure"):
        return "Temporarily unavailable", "Not exhausted (transient provider/network issue)"
    if category in ("model_unavailable", "deprecated_model"):
        return "Unsupported", "Not checked (model unavailable)"
    return "Failed", "Unknown"


def _evaluate_synthetic_extraction(parsed: SyntheticExtractionCheck) -> tuple[str, str]:
    by_id: dict[str, set[str]] = {}
    for item in parsed.posting_analyses:
        pid = item.posting_id.strip()
        if pid:
            by_id[pid] = {s.strip().lower() for s in item.skills if s.strip()}

    if set(by_id.keys()) != {"posting_a", "posting_b"}:
        return "Failed", f"Expected IDs {{'posting_a', 'posting_b'}}, got {sorted(by_id.keys())}."

    a_skills = by_id["posting_a"]
    b_skills = by_id["posting_b"]

    checks = {
        "python_in_a": any("python" in s for s in a_skills),
        "sql_in_a": any(s == "sql" or "sql" in s for s in a_skills),
        "power_bi_in_a": any("power bi" in s or "powerbi" in s for s in a_skills),
        "sql_in_b": any(s == "sql" or "sql" in s for s in b_skills),
        "excel_in_b": any("excel" in s for s in b_skills),
        "tableau_in_b": any("tableau" in s for s in b_skills),
        "no_cross_leak": (
            not any("tableau" in s for s in a_skills)
            and not any("python" in s for s in b_skills)
        ),
    }
    passed_count = sum(1 for v in checks.values() if v)
    detail = f"{passed_count}/{len(checks)} grounding checks passed (A={sorted(a_skills)}, B={sorted(b_skills)})"
    if all(checks.values()):
        return "Passed", detail
    if passed_count >= 5:
        return "Passed", f"Minor variance: {detail}"
    return "Failed", detail


def diagnose_credential_model_pair(
    credential_label: str,
    api_key: str,
    model_name: str,
    available_models: list[str],
    settings: Settings,
    run_extraction_check: bool = False,
    step_delay: float = 0.8,
    remaining_budget: Optional[int] = None,
) -> CredentialModelRecord:
    """Test a single (credential, model) combination independently without failover."""
    if not model_name:
        return CredentialModelRecord(
            credential_label=credential_label,
            auth_status="Passed",
            model_identifier="(unset)",
            model_availability="Unsupported",
            inference_status="Skipped",
            structured_output_status="Not tested",
            tool_calling_status="Not tested",
            skill_extraction_status="Not tested",
            extraction_accuracy_notes=None,
            quota_status="Not tested",
            cooldown_info=None,
            latency_ms=None,
            sanitized_error_category=None,
            sanitized_failure_reason="Model name not configured.",
            overall_suitability="Unsupported",
        )

    if is_deprecated_gemini_model(model_name):
        return CredentialModelRecord(
            credential_label=credential_label,
            auth_status="Passed",
            model_identifier=model_name,
            model_availability="Unsupported",
            inference_status="Skipped",
            structured_output_status="Not tested",
            tool_calling_status="Not tested",
            skill_extraction_status="Not tested",
            extraction_accuracy_notes=None,
            quota_status="Not tested",
            cooldown_info=None,
            latency_ms=None,
            sanitized_error_category="deprecated_model",
            sanitized_failure_reason=f"Model '{model_name}' is explicitly deprecated.",
            overall_suitability="Unsupported",
        )

    if model_name not in available_models:
        return CredentialModelRecord(
            credential_label=credential_label,
            auth_status="Passed",
            model_identifier=model_name,
            model_availability="Unsupported",
            inference_status="Skipped",
            structured_output_status="Not tested",
            tool_calling_status="Not tested",
            skill_extraction_status="Not tested",
            extraction_accuracy_notes=None,
            quota_status="Not tested",
            cooldown_info=None,
            latency_ms=None,
            sanitized_error_category="model_unavailable",
            sanitized_failure_reason=f"Model '{model_name}' not returned in credential's generateContent models.",
            overall_suitability="Unsupported",
        )

    attempts_left = remaining_budget

    # Stage B: Minimal inference
    if attempts_left is not None and attempts_left <= 0:
        return CredentialModelRecord(
            credential_label=credential_label,
            auth_status="Passed",
            model_identifier=model_name,
            model_availability="Passed",
            inference_status="Skipped",
            structured_output_status="Not tested",
            tool_calling_status="Not tested",
            skill_extraction_status="Not tested",
            extraction_accuracy_notes=None,
            quota_status="Not tested",
            cooldown_info=None,
            latency_ms=None,
            sanitized_error_category="budget_exhausted",
            sanitized_failure_reason="Diagnostic inference request budget reached.",
            overall_suitability="Skipped",
        )
    if attempts_left is not None:
        attempts_left -= 1
    time.sleep(step_delay)
    started = time.perf_counter()
    try:
        llm = _build_single_attempt_client(api_key, model_name)
        msg = llm.invoke([HumanMessage(content="Reply with the single word: OK")])
        latency_ms = int((time.perf_counter() - started) * 1000)
        text = extract_text_content(getattr(msg, "content", ""))
        if not text:
            return CredentialModelRecord(
                credential_label=credential_label,
                auth_status="Passed",
                model_identifier=model_name,
                model_availability="Passed",
                inference_status="Failed",
                structured_output_status="Skipped",
                tool_calling_status="Skipped",
                skill_extraction_status="Skipped",
                extraction_accuracy_notes=None,
                quota_status="Unknown",
                cooldown_info=None,
                latency_ms=latency_ms,
                sanitized_error_category="empty_response",
                sanitized_failure_reason="Model returned empty content.",
                overall_suitability="Unusable",
            )
    except Exception as exc:
        latency_ms = int((time.perf_counter() - started) * 1000)
        classified = classify_provider_error(exc)
        inf_status, quota_status = _status_from_category(classified.category)
        safe_reason = sanitize_secret_text(f"{type(exc).__name__}: {exc}", settings)
        cooldown = (
            f"retryDelay={classified.retry_delay_seconds}s"
            if classified.retry_delay_seconds is not None
            else None
        )
        return CredentialModelRecord(
            credential_label=credential_label,
            auth_status="Passed",
            model_identifier=model_name,
            model_availability="Passed",
            inference_status=inf_status,
            structured_output_status="Skipped",
            tool_calling_status="Skipped",
            skill_extraction_status="Skipped",
            extraction_accuracy_notes=None,
            quota_status=quota_status,
            cooldown_info=cooldown,
            latency_ms=latency_ms,
            sanitized_error_category=classified.category,
            sanitized_failure_reason=safe_reason,
            overall_suitability=inf_status,
        )

    # Stage C1: Structured output
    structured_status = "Not tested"
    extraction_status = "Not tested"
    extraction_notes: Optional[str] = None
    tool_status = "Not tested"
    last_cat: Optional[str] = None
    failure_notes: list[str] = []
    cooldown_info: Optional[str] = None
    quota_status = "Available"

    if attempts_left is None or attempts_left > 0:
        if attempts_left is not None:
            attempts_left -= 1
        time.sleep(step_delay)
        try:
            ping = llm.with_structured_output(DiagnosticPing).invoke(
                [HumanMessage(content="Set status to 'ok'.")]
            )
            parsed_ping = ping if isinstance(ping, DiagnosticPing) else DiagnosticPing.model_validate(ping)
            structured_status = "Passed" if parsed_ping.status == "ok" else "Failed"
        except Exception as exc:
            classified = classify_provider_error(exc)
            structured_status, q_hint = _status_from_category(classified.category)
            if classified.category == "daily_quota_exhausted":
                quota_status = q_hint
            last_cat = classified.category
            if classified.retry_delay_seconds is not None:
                cooldown_info = f"retryDelay={classified.retry_delay_seconds}s"
            failure_notes.append(sanitize_secret_text(f"[structured] {type(exc).__name__}: {exc}", settings))
    else:
        structured_status = "Skipped"

    if quota_status.startswith("Quota-limited"):
        return CredentialModelRecord(
            credential_label=credential_label,
            auth_status="Passed",
            model_identifier=model_name,
            model_availability="Passed",
            inference_status="Passed",
            structured_output_status=structured_status,
            tool_calling_status="Skipped",
            skill_extraction_status="Skipped",
            extraction_accuracy_notes=None,
            quota_status=quota_status,
            cooldown_info=cooldown_info,
            latency_ms=latency_ms,
            sanitized_error_category=last_cat,
            sanitized_failure_reason=" | ".join(failure_notes),
            overall_suitability="Quota-limited",
        )

    # Stage C2: Synthetic skill extraction verification (optional / Stage C)
    if run_extraction_check:
        if attempts_left is not None and attempts_left <= 0:
            extraction_status = "Skipped"
        else:
            if attempts_left is not None:
                attempts_left -= 1
            time.sleep(step_delay)
            try:
                prompt = (
                    "Extract explicit skills per posting_id using ONLY the descriptions below. "
                    "Do not invent skills or move skills between postings.\n"
                    "<posting id='posting_a'>Experience with Python, SQL, Power BI and data visualization is required.</posting>\n"
                    "<posting id='posting_b'>Strong SQL skills, Microsoft Excel and Tableau experience are preferred.</posting>"
                )
                ext = llm.with_structured_output(SyntheticExtractionCheck).invoke(
                    [HumanMessage(content=prompt)]
                )
                parsed_ext = (
                    ext
                    if isinstance(ext, SyntheticExtractionCheck)
                    else SyntheticExtractionCheck.model_validate(ext)
                )
                extraction_status, extraction_notes = _evaluate_synthetic_extraction(parsed_ext)
            except Exception as exc:
                classified = classify_provider_error(exc)
                extraction_status, q_hint = _status_from_category(classified.category)
                if classified.category == "daily_quota_exhausted":
                    quota_status = q_hint
                last_cat = classified.category
                failure_notes.append(sanitize_secret_text(f"[extraction] {type(exc).__name__}: {exc}", settings))

    # Stage D: Tool calling + ToolMessage check
    if not quota_status.startswith("Quota-limited"):
        if attempts_left is not None and attempts_left <= 0:
            tool_status = "Skipped"
        else:
            if attempts_left is not None:
                attempts_left -= 1
            time.sleep(step_delay)
            try:
                bound = llm.bind_tools([echo_ping])
                ai_msg = bound.invoke(
                    [HumanMessage(content="Call the echo_ping tool with code='ping'.")]
                )
                tool_calls = getattr(ai_msg, "tool_calls", None) or []
                matching = [
                    tc for tc in tool_calls if isinstance(tc, dict) and tc.get("name") == "echo_ping"
                ]
                if matching and matching[0].get("args", {}).get("code"):
                    call_id = str(matching[0].get("id") or "diag_call_1")
                    tool_out = echo_ping.invoke(matching[0]["args"])
                    _ = ToolMessage(content=str(tool_out), tool_call_id=call_id)
                    tool_status = "Passed"
                else:
                    tool_status = "Failed"
                    failure_notes.append(f"[tools] Expected echo_ping tool call, got {tool_calls!r}")
            except Exception as exc:
                classified = classify_provider_error(exc)
                tool_status, q_hint = _status_from_category(classified.category)
                if classified.category == "daily_quota_exhausted":
                    quota_status = q_hint
                last_cat = classified.category
                if classified.retry_delay_seconds is not None:
                    cooldown_info = f"retryDelay={classified.retry_delay_seconds}s"
                failure_notes.append(sanitize_secret_text(f"[tools] {type(exc).__name__}: {exc}", settings))

    core_ok = (structured_status == "Passed" and tool_status == "Passed")
    if core_ok and (not run_extraction_check or extraction_status == "Passed"):
        suitability = "Suitable"
    elif quota_status.startswith("Quota-limited"):
        suitability = "Quota-limited"
    elif structured_status == "Passed" or tool_status == "Passed":
        suitability = "Partial"
    else:
        suitability = "Degraded"

    return CredentialModelRecord(
        credential_label=credential_label,
        auth_status="Passed",
        model_identifier=model_name,
        model_availability="Passed",
        inference_status="Passed",
        structured_output_status=structured_status,
        tool_calling_status=tool_status,
        skill_extraction_status=extraction_status,
        extraction_accuracy_notes=extraction_notes,
        quota_status=quota_status,
        cooldown_info=cooldown_info,
        latency_ms=latency_ms,
        sanitized_error_category=last_cat,
        sanitized_failure_reason=" | ".join(failure_notes) if failure_notes else None,
        overall_suitability=suitability,
    )


def run_keys_mode(settings: Settings, delay: float) -> dict[str, Any]:
    """Test every configured key independently across configured primary & fallback models."""
    keys = [s.get_secret_value() for s in settings.get_google_api_keys()]
    primary_model = _normalize_model_name(settings.gemini_model or "")
    fallback_model = _normalize_model_name(settings.gemini_fallback_model or "")

    cred_summaries: list[CredentialSummaryRecord] = []
    model_records: list[CredentialModelRecord] = []

    for idx, raw_key in enumerate(keys):
        if idx > 0:
            time.sleep(max(0.0, delay))
        label = _credential_display_label(idx)
        auth_ok, available_models, err_cat, err_msg = _fetch_models_un_cached(raw_key, settings)
        if not auth_ok:
            cred_summaries.append(
                CredentialSummaryRecord(
                    credential_label=label,
                    auth_status=f"Failed ({err_cat})",
                    configured_primary_usable=False,
                    configured_fallback_usable=False,
                    notes=err_msg,
                )
            )
            for model_id in dict.fromkeys(m for m in (primary_model, fallback_model) if m):
                model_records.append(
                    CredentialModelRecord(
                        credential_label=label,
                        auth_status=f"Failed ({err_cat})",
                        model_identifier=model_id,
                        model_availability="Not tested",
                        inference_status="Skipped",
                        structured_output_status="Not tested",
                        tool_calling_status="Not tested",
                        skill_extraction_status="Not tested",
                        extraction_accuracy_notes=None,
                        quota_status="Not tested",
                        cooldown_info=None,
                        latency_ms=None,
                        sanitized_error_category=err_cat,
                        sanitized_failure_reason=err_msg,
                        overall_suitability="Unusable",
                    )
                )
            continue

        quota_limited_models: list[str] = []
        primary_usable = False
        fallback_usable = False

        target_models: list[str] = []
        if primary_model:
            target_models.append(primary_model)
        if fallback_model and fallback_model != primary_model:
            target_models.append(fallback_model)

        for model_id in target_models:
            rec = diagnose_credential_model_pair(
                credential_label=label,
                api_key=raw_key,
                model_name=model_id,
                available_models=available_models,
                settings=settings,
                run_extraction_check=False,
            )
            model_records.append(rec)
            if rec.quota_status.startswith("Quota-limited"):
                quota_limited_models.append(model_id)
            if model_id == primary_model and rec.overall_suitability == "Suitable":
                primary_usable = True
            if model_id == fallback_model and rec.overall_suitability == "Suitable":
                fallback_usable = True

        cred_summaries.append(
            CredentialSummaryRecord(
                credential_label=label,
                auth_status="Passed",
                configured_primary_usable=primary_usable,
                configured_fallback_usable=fallback_usable,
                quota_limited_models=quota_limited_models,
                available_active_models=available_models[:20],
            )
        )

    return {
        "mode": "keys",
        "credential_summaries": [asdict(c) for c in cred_summaries],
        "model_records": [asdict(r) for r in model_records],
    }


def run_models_mode(
    settings: Settings,
    key_index: int = 2,
    candidates: Optional[list[str]] = None,
    stop_after_suitable: int = 2,
    max_requests: int = 20,
    delay: float = 0.8,
) -> dict[str, Any]:
    """Run Staged Verification (Stages A-D) on candidate models using one target credential."""
    keys = [s.get_secret_value() for s in settings.get_google_api_keys()]
    if key_index < 0 or key_index >= len(keys):
        raise IndexError(
            f"Requested key_index={key_index} out of range (configured keys={len(keys)})."
        )

    raw_key = keys[key_index]
    label = _credential_display_label(key_index)
    auth_ok, available_models, err_cat, err_msg = _fetch_models_un_cached(raw_key, settings)
    if not auth_ok:
        return {
            "mode": "models",
            "credential_label": label,
            "auth_status": f"Failed ({err_cat})",
            "error": err_msg,
            "model_records": [],
        }

    to_test = candidates or list(PRIORITIZED_CANDIDATE_MODELS)
    records: list[CredentialModelRecord] = []
    requests_used = 0  # Counts actual inference attempts (discovery tracked separately)
    suitable_count = 0

    for model_id in to_test:
        if requests_used >= max_requests:
            break
        if suitable_count >= stop_after_suitable and candidates is None:
            break

        rec = diagnose_credential_model_pair(
            credential_label=label,
            api_key=raw_key,
            model_name=model_id,
            available_models=available_models,
            settings=settings,
            run_extraction_check=True,
            step_delay=delay,
            remaining_budget=max(0, max_requests - requests_used),
        )
        # Estimate request calls consumed cleanly (inference + structured + extraction + tool)
        requests_used += sum(
            1
            for status_val in (
                rec.inference_status,
                rec.structured_output_status,
                rec.skill_extraction_status,
                rec.tool_calling_status,
            )
            if status_val not in ("Skipped", "Not tested")
        )
        records.append(rec)
        if rec.overall_suitability == "Suitable":
            suitable_count += 1

    # Check secondary candidates ONLY if fewer than 2 suitable models were found
    if candidates is None and suitable_count < stop_after_suitable:
        for model_id in SECONDARY_CANDIDATE_MODELS:
            if requests_used >= max_requests or suitable_count >= stop_after_suitable:
                break
            if model_id in to_test:
                continue
            rec = diagnose_credential_model_pair(
                credential_label=label,
                api_key=raw_key,
                model_name=model_id,
                available_models=available_models,
                settings=settings,
                run_extraction_check=True,
                step_delay=delay,
                remaining_budget=max(0, max_requests - requests_used),
            )
            requests_used += sum(
                1
                for status_val in (
                    rec.inference_status,
                    rec.structured_output_status,
                    rec.skill_extraction_status,
                    rec.tool_calling_status,
                )
                if status_val not in ("Skipped", "Not tested")
            )
            records.append(rec)
            if rec.overall_suitability == "Suitable":
                suitable_count += 1

    return {
        "mode": "models",
        "credential_label": label,
        "auth_status": "Passed",
        "requests_used": requests_used,
        "suitable_models_found": suitable_count,
        "available_active_models": available_models,
        "model_records": [asdict(r) for r in records],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent Gemini credential & model diagnostics.")
    parser.add_argument("--mode", choices=["keys", "models"], default="keys")
    parser.add_argument("--key-index", type=int, default=2, help="0-based credential index for --mode models (default: 2 = Key 3).")
    parser.add_argument("--models", nargs="*", default=None, help="Explicit model list for --mode models.")
    parser.add_argument("--stop-after-suitable", type=int, default=2)
    parser.add_argument("--max-requests", type=int, default=24)
    parser.add_argument("--delay", type=float, default=1.0)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    env_audit, settings = audit_environment()
    if args.mode == "keys":
        result = run_keys_mode(settings=settings, delay=args.delay)
    else:
        result = run_models_mode(
            settings=settings,
            key_index=args.key_index,
            candidates=args.models,
            stop_after_suitable=args.stop_after_suitable,
            max_requests=args.max_requests,
            delay=args.delay,
        )

    payload = {"environment": asdict(env_audit), "diagnostic": result}
    if args.json:
        print(json.dumps(payload, indent=2))
        return

    print("=== Environment Verification (Credentials Redacted) ===")
    print(f"ENV Path:             {env_audit.env_file_path} (exists={env_audit.env_file_exists})")
    print(f"Root/Backend Parity:  {env_audit.root_cwd_loads_same_env}")
    print(f"Source Variable:      {env_audit.source_var} (unique={env_audit.unique_credential_count}, raw={env_audit.raw_entry_count}, empty={env_audit.empty_entry_count}, dup={env_audit.duplicate_entry_count})")
    print(f"Legacy Fallback OK:   single={env_audit.single_key_backward_compatible}, comma_only={env_audit.comma_only_falls_back}")
    print(f"Configured Models:    primary={env_audit.gemini_model}, fallback={env_audit.gemini_fallback_model}")
    print(f"Failover / Budget:    enabled={env_audit.llm_enable_failover}, max_retries={env_audit.llm_max_retries}, run_max_calls={env_audit.llm_run_max_calls}")

    print(f"\n=== Diagnostic Results (mode={args.mode}) ===")
    if args.mode == "keys":
        for cred in result["credential_summaries"]:
            print(
                f"Credential: {cred['credential_label']} | Auth={cred['auth_status']} | "
                f"PrimaryOK={cred['configured_primary_usable']} | FallbackOK={cred['configured_fallback_usable']} | "
                f"QuotaLimited={cred['quota_limited_models']}"
            )
    else:
        print(
            f"Credential: {result['credential_label']} | Auth={result['auth_status']} | "
            f"Requests={result.get('requests_used')} | Suitable={result.get('suitable_models_found')}"
        )

    print("\n--- Per-Model Records ---")
    for rec in result["model_records"]:
        print(
            f"[{rec['credential_label']} | {rec['model_identifier']}] "
            f"Avail={rec['model_availability']} | Inf={rec['inference_status']} | "
            f"Struct={rec['structured_output_status']} | Tools={rec['tool_calling_status']} | "
            f"Extract={rec['skill_extraction_status']} | Quota={rec['quota_status']} | "
            f"Latency={rec['latency_ms']}ms | Suitability={rec['overall_suitability']}"
        )
        if rec.get("extraction_accuracy_notes"):
            print(f"  Extraction Detail: {rec['extraction_accuracy_notes']}")
        if rec.get("cooldown_info"):
            print(f"  Cooldown:          {rec['cooldown_info']}")
        if rec.get("sanitized_failure_reason"):
            print(f"  Failure Reason:    {rec['sanitized_failure_reason']}")


if __name__ == "__main__":
    main()
