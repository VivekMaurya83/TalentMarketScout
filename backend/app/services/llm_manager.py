"""Centralized Gemini credential, scoped availability, retry, and failover manager."""

from dataclasses import dataclass, field
import random
import re
import threading
import time
from typing import Any, Callable, Optional, Type

from pydantic import BaseModel, SecretStr, ValidationError

from app.config import Settings, get_settings
from app.services.llm import (
    GeminiAuthenticationError,
    GeminiDeprecatedModelError,
    GeminiModelUnavailableError,
    GeminiPermissionDeniedError,
    GeminiRateLimitError,
    create_gemini_llm,
    get_model_discovery_count,
    is_deprecated_gemini_model,
    resolve_gemini_model,
)


@dataclass
class ClassifiedLLMError:
    """Structured classification of a provider or schema exception."""

    category: str
    retry_delay_seconds: Optional[float] = None
    is_transient_retryable: bool = False
    is_malformed_retryable: bool = False
    disable_credential: bool = False
    disable_credential_model: bool = False
    disable_model_globally: bool = False
    trigger_daily_cooldown: bool = False
    trigger_transient_cooldown: bool = False


@dataclass
class CredentialModelStatus:
    """Thread-safe availability record for one (credential, model) or quota scope."""

    label: str
    quota_scope: str
    model: str
    status: str = "available"  # available | temporarily_unavailable | quota_exhausted | auth_failed | permission_denied | model_unavailable | deprecated_model
    failure_category: Optional[str] = None
    last_failure_at: Optional[float] = None
    retry_eligible: bool = True
    cooldown_until: Optional[float] = None
    provider_retry_delay_seconds: Optional[float] = None


@dataclass
class LLMBudgetCounters:
    """Execution accounting metrics across logical calls, retries, failovers, and budgets."""

    logical_operations: int = 0
    provider_attempts: int = 0
    successful_attempts: int = 0
    failed_attempts: int = 0
    retry_attempts: int = 0
    credential_failovers: int = 0
    model_fallbacks: int = 0
    skipped_budget_exhausted: int = 0
    model_discovery_requests_baseline: int = 0

    def to_dict(self) -> dict[str, int]:
        discovery_calls = max(
            0, get_model_discovery_count() - self.model_discovery_requests_baseline
        )
        return {
            "logical_operations": self.logical_operations,
            "provider_attempts": self.provider_attempts,
            "successful_attempts": self.successful_attempts,
            "failed_attempts": self.failed_attempts,
            "retry_attempts": self.retry_attempts,
            "credential_failovers": self.credential_failovers,
            "model_fallbacks": self.model_fallbacks,
            "skipped_budget_exhausted": self.skipped_budget_exhausted,
            "model_discovery_requests": discovery_calls,
        }


@dataclass
class LLMCallOutcome:
    """Sanitized result of an LLM invocation (plain, structured, or tool-bound)."""

    ok: bool
    value: Any = None
    client_label: str = "injected"
    model_used: Optional[str] = None
    attempts: int = 0
    retry_attempts: int = 0
    credential_failovers: int = 0
    model_fallbacks: int = 0
    error_category: Optional[str] = None
    quota_exhausted: bool = False
    error: Optional[str] = None
    warnings: list[str] = field(default_factory=list)


def sanitize_secret_text(text: str, settings: Optional[Settings] = None) -> str:
    """Redact configured Gemini/Adzuna secrets, auth headers, and key patterns."""
    cleaned = text
    cfg = settings
    if cfg is None:
        try:
            cfg = get_settings()
        except Exception:
            cfg = None

    if cfg is not None:
        for secret in cfg.get_google_api_keys():
            val = secret.get_secret_value()
            if val:
                cleaned = cleaned.replace(val, "[REDACTED]")
        for secret in (cfg.google_api_key, cfg.google_api_keys, cfg.adzuna_app_key):
            if secret and secret.get_secret_value():
                cleaned = cleaned.replace(secret.get_secret_value(), "[REDACTED]")
        if cfg.adzuna_app_id and cfg.adzuna_app_id.get_secret_value():
            app_id_val = re.escape(cfg.adzuna_app_id.get_secret_value())
            cleaned = re.sub(
                rf"(?<!utm_source=){app_id_val}",
                "[REDACTED]",
                cleaned,
            )

    cleaned = re.sub(r"AIza[0-9A-Za-z_\-]{12,}", "[REDACTED]", cleaned)
    cleaned = re.sub(r"(x-goog-api-key['\":=\s]+)[^\s,'\"\}]+", r"\1[REDACTED]", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"(authorization['\":=\s]+bearer\s+)[^\s,'\"\}]+", r"\1[REDACTED]", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"([?&](?:key|app_id|app_key)=)[^&\s]+", r"\1[REDACTED]", cleaned)
    return cleaned


def _extract_retry_delay_seconds(msg_lower: str) -> Optional[float]:
    match = re.search(r"retry\s+(?:in|after)\s+([0-9]+(?:\.[0-9]+)?)\s*s", msg_lower)
    if not match:
        match = re.search(r"retrydelay['\":\s]+([0-9]+(?:\.[0-9]+)?)s", msg_lower)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return None
    return None


def classify_provider_error(exc: Exception) -> ClassifiedLLMError:
    """Classify provider, network, model, auth, quota, and schema exceptions."""
    if isinstance(exc, GeminiDeprecatedModelError):
        return ClassifiedLLMError(
            category="deprecated_model",
            disable_model_globally=True,
        )
    if isinstance(exc, GeminiModelUnavailableError):
        return ClassifiedLLMError(
            category="model_unavailable",
            disable_credential_model=True,
        )
    if isinstance(exc, GeminiAuthenticationError):
        return ClassifiedLLMError(
            category="auth_failure",
            disable_credential=True,
        )
    if isinstance(exc, GeminiPermissionDeniedError):
        return ClassifiedLLMError(
            category="permission_denied",
            disable_credential_model=True,
        )
    if isinstance(exc, GeminiRateLimitError):
        delay = _extract_retry_delay_seconds(str(exc).lower())
        return ClassifiedLLMError(
            category="rate_limit",
            retry_delay_seconds=delay,
            is_transient_retryable=True,
            trigger_transient_cooldown=True,
        )

    msg_lower = str(exc).lower()
    retry_delay = _extract_retry_delay_seconds(msg_lower)

    # Check auth / API key / permission signals before ValueError schema fallback.
    if any(
        tok in msg_lower
        for tok in ("api_key_invalid", "api key not valid", "invalid api key")
    ):
        return ClassifiedLLMError(category="invalid_api_key", disable_credential=True)

    if any(
        tok in msg_lower
        for tok in ("http 401", "401 unauthorized", "unauthenticated", "authentication failed")
    ):
        return ClassifiedLLMError(category="auth_failure", disable_credential=True)

    if any(
        tok in msg_lower
        for tok in ("permission_denied", "permission denied", "http 403", "403 forbidden")
    ):
        # Scope to credential+model unless message indicates credential-wide refusal.
        cred_wide = "api key" in msg_lower or "project" in msg_lower and "model" not in msg_lower
        return ClassifiedLLMError(
            category="permission_denied",
            disable_credential=cred_wide,
            disable_credential_model=not cred_wide,
        )

    if any(
        tok in msg_lower
        for tok in ("deprecated", "retired", "model is no longer supported")
    ):
        return ClassifiedLLMError(category="deprecated_model", disable_model_globally=True)

    if any(
        tok in msg_lower
        for tok in (
            "not found",
            "http 404",
            "404 not_found",
            "is not supported for generatecontent",
            "not available for this",
        )
    ):
        return ClassifiedLLMError(category="model_unavailable", disable_credential_model=True)

    if "resource_exhausted" in msg_lower or "429" in msg_lower or "rate limit" in msg_lower or "quota" in msg_lower:
        if any(
            tok in msg_lower
            for tok in (
                "exceeded your current quota",
                "daily",
                "perday",
                "per_day",
                "limit: 0",
                "quota_exceeded",
                "billing",
            )
        ):
            return ClassifiedLLMError(
                category="daily_quota_exhausted",
                retry_delay_seconds=retry_delay,
                trigger_daily_cooldown=True,
            )
        return ClassifiedLLMError(
            category="rate_limit",
            retry_delay_seconds=retry_delay,
            is_transient_retryable=True,
            trigger_transient_cooldown=True,
        )

    if any(tok in msg_lower for tok in ("504", "deadline_exceeded", "deadline expired")):
        return ClassifiedLLMError(
            category="http_504",
            retry_delay_seconds=retry_delay,
            is_transient_retryable=True,
            trigger_transient_cooldown=True,
        )

    if any(tok in msg_lower for tok in ("503", "high demand", "overloaded", "service unavailable")):
        return ClassifiedLLMError(
            category="http_503",
            retry_delay_seconds=retry_delay,
            is_transient_retryable=True,
            trigger_transient_cooldown=True,
        )

    if any(tok in msg_lower for tok in ("500", "502", "internal error", "internal server error")):
        return ClassifiedLLMError(
            category="http_500",
            retry_delay_seconds=retry_delay,
            is_transient_retryable=True,
            trigger_transient_cooldown=True,
        )

    if isinstance(exc, TimeoutError) or any(
        tok in msg_lower for tok in ("timed out", "timeout", "readtimeout", "connecttimeout")
    ):
        return ClassifiedLLMError(
            category="network_timeout",
            retry_delay_seconds=retry_delay,
            is_transient_retryable=True,
            trigger_transient_cooldown=True,
        )

    if isinstance(exc, ConnectionError) or any(
        tok in msg_lower
        for tok in ("connection", "connecterror", "network error", "getaddrinfo", "dns")
    ):
        return ClassifiedLLMError(
            category="connection_failure",
            retry_delay_seconds=retry_delay,
            is_transient_retryable=True,
            trigger_transient_cooldown=True,
        )

    if any(tok in msg_lower for tok in ("400", "invalid_argument", "bad request")):
        return ClassifiedLLMError(category="invalid_request")

    if isinstance(exc, (ValidationError, ValueError, TypeError)):
        return ClassifiedLLMError(
            category="malformed_output",
            is_malformed_retryable=True,
        )

    return ClassifiedLLMError(category="other", retry_delay_seconds=retry_delay)


def classify_llm_error(exc: Exception) -> tuple[str, Optional[float]]:
    """Backward-compatible wrapper returning (category, retry_delay_seconds)."""
    classified = classify_provider_error(exc)
    legacy_aliases = {
        "invalid_api_key": "auth_error",
        "auth_failure": "auth_error",
        "permission_denied": "auth_error",
        "daily_quota_exhausted": "quota_exhausted",
        "http_500": "transient",
        "http_503": "transient",
        "http_504": "transient",
        "network_timeout": "transient",
        "connection_failure": "transient",
    }
    mapped = legacy_aliases.get(classified.category, classified.category)
    return mapped, classified.retry_delay_seconds


class GeminiClientManager:
    """Thread-safe Gemini credential, scoped quota/cooldown, retry, and failover manager."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        injected_llm: Optional[Any] = None,
        client_factory: Optional[Callable[..., Any]] = None,
        model_resolver: Optional[Callable[..., str]] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        jitter_fn: Optional[Callable[[float], float]] = None,
    ):
        self.settings = settings or get_settings()
        self.injected_llm = injected_llm
        self._client_factory = client_factory or create_gemini_llm
        self._model_resolver = model_resolver or resolve_gemini_model
        self._sleep_fn = sleep_fn
        self._clock_fn = clock_fn
        self._jitter_fn = (
            jitter_fn
            if jitter_fn is not None
            else (lambda base: random.uniform(0.0, min(1.0, base * 0.2)))
        )

        self._lock = threading.RLock()
        self._credentials: list[tuple[str, SecretStr, str]] = []
        group_map = self.settings.get_google_key_project_groups()
        for idx, secret in enumerate(self.settings.get_google_api_keys()):
            label = "primary" if idx == 0 else f"backup_{idx}"
            # Default each key to an isolated scope unless explicit project grouping is configured.
            quota_scope = group_map.get(label, f"scope_{label}")
            self._credentials.append((label, secret, quota_scope))

        self._clients: dict[tuple[str, str], Any] = {}
        self._resolved_models: dict[tuple[str, str], str] = {}
        self._invalid_labels: set[str] = set()
        self._deprecated_models: set[str] = set()
        self._availability: dict[tuple[str, str], CredentialModelStatus] = {}
        self._last_successful_target: Optional[tuple[str, str]] = None
        self._budget = LLMBudgetCounters(
            model_discovery_requests_baseline=get_model_discovery_count()
        )

    @property
    def credential_labels(self) -> list[str]:
        """Return non-sensitive credential labels in priority order."""
        if self.injected_llm is not None:
            return ["injected"]
        return [label for label, _, _ in self._credentials]

    def reset_run_counters(self) -> None:
        """Reset per-run attempt counters while preserving cached clients and cooldowns."""
        with self._lock:
            self._budget = LLMBudgetCounters(
                model_discovery_requests_baseline=get_model_discovery_count()
            )

    def get_usage_summary(self) -> dict[str, int]:
        """Return thread-safe LLM request and discovery budget counters."""
        with self._lock:
            return self._budget.to_dict()

    def remaining_run_budget(self, state_attempts_used: Optional[int] = None) -> int:
        """Return remaining provider attempts allowed under LLM_RUN_MAX_CALLS.

        When `state_attempts_used` is supplied by a LangGraph node from checkpointed
        ScoutState['llm_usage'], budget enforcement uses strictly that thread's count
        so interleaved or paused sessions never bleed into one another.
        """
        with self._lock:
            used = (
                int(state_attempts_used)
                if state_attempts_used is not None
                else self._budget.provider_attempts
            )
            return max(0, int(self.settings.llm_run_max_calls) - used)

    def _scope_for_label(self, label: str) -> str:
        for cred_label, _, scope in self._credentials:
            if cred_label == label:
                return scope
        return f"scope_{label}"

    def _effective_models(self, model: Optional[str] = None) -> list[str]:
        if model:
            return [model] if not is_deprecated_gemini_model(model) else []
        models: list[str] = []
        primary = self.settings.gemini_model or "__auto__"
        if not is_deprecated_gemini_model(primary):
            models.append(primary)
        fallback = self.settings.gemini_fallback_model
        if (
            self.settings.llm_enable_failover
            and fallback
            and fallback != primary
            and not is_deprecated_gemini_model(fallback)
        ):
            models.append(fallback)
        return models

    def _expire_if_elapsed(self, record: CredentialModelStatus, now: float) -> None:
        if (
            record.status in ("temporarily_unavailable", "quota_exhausted")
            and record.cooldown_until is not None
            and now >= record.cooldown_until
        ):
            record.status = "available"
            record.retry_eligible = True
            record.cooldown_until = None

    def _is_target_eligible(self, label: str, model_key: str, now: float) -> tuple[bool, Optional[str]]:
        if label in self._invalid_labels:
            return False, "auth_failed"
        if model_key in self._deprecated_models or is_deprecated_gemini_model(model_key):
            return False, "deprecated_model"

        resolved = self._resolved_models.get((label, model_key), model_key)
        if resolved in self._deprecated_models or is_deprecated_gemini_model(resolved):
            return False, "deprecated_model"

        for check_model in dict.fromkeys((model_key, resolved)):
            rec = self._availability.get((label, check_model))
            if rec is not None:
                self._expire_if_elapsed(rec, now)
                if rec.status != "available":
                    return False, rec.status
        return True, None

    def get_availability_status(
        self,
        model: Optional[str] = None,
        run_attempts_used: Optional[int] = None,
    ) -> str:
        """Return overall execution readiness across all eligible credential-model pairs."""
        with self._lock:
            if self.injected_llm is not None:
                if run_attempts_used is not None and run_attempts_used >= self.settings.llm_run_max_calls:
                    return "budget_exhausted"
                return "eligible"

            if not self._credentials:
                return "auth_failed"

            if run_attempts_used is not None:
                used = int(run_attempts_used)
            else:
                used = self._budget.provider_attempts
            if used >= self.settings.llm_run_max_calls:
                return "budget_exhausted"

            now = self._clock_fn()
            models = self._effective_models(model=model)
            if not models:
                return "model_unavailable"

            observed_states: list[str] = []
            creds = (
                self._credentials
                if self.settings.llm_enable_failover
                else self._credentials[:1]
            )
            for model_key in models:
                for label, _, _ in creds:
                    eligible, reason = self._is_target_eligible(label, model_key, now)
                    if eligible:
                        return "eligible"
                    if reason:
                        observed_states.append(reason)

            if not observed_states:
                return "auth_failed"
            if any(st == "temporarily_unavailable" for st in observed_states):
                return "temporarily_unavailable"
            if all(st == "quota_exhausted" for st in observed_states) or (
                "quota_exhausted" in observed_states
                and all(st in ("quota_exhausted", "model_unavailable", "deprecated_model", "permission_denied", "auth_failed") for st in observed_states)
            ):
                return "quota_exhausted"
            if all(st in ("model_unavailable", "deprecated_model") for st in observed_states):
                return "model_unavailable"
            if all(st == "permission_denied" for st in observed_states):
                return "permission_denied"
            if all(st == "auth_failed" for st in observed_states):
                return "auth_failed"
            return observed_states[0]

    def is_quota_exhausted(
        self,
        model: Optional[str] = None,
        run_attempts_used: Optional[int] = None,
    ) -> bool:
        """Return True only when all eligible credential-model targets are quota-exhausted or unavailable."""
        status = self.get_availability_status(
            model=model,
            run_attempts_used=run_attempts_used,
        )
        return status in ("quota_exhausted", "auth_failed", "model_unavailable", "permission_denied")

    def get_availability_snapshot(self) -> list[dict[str, Any]]:
        """Return safe non-secret diagnostic records of tracked (credential, model) states."""
        with self._lock:
            now = self._clock_fn()
            snapshot: list[dict[str, Any]] = []
            for (_label, _model), rec in sorted(self._availability.items()):
                self._expire_if_elapsed(rec, now)
                remaining_cooldown = (
                    max(0.0, round(rec.cooldown_until - now, 2))
                    if rec.cooldown_until is not None
                    else None
                )
                snapshot.append(
                    {
                        "label": rec.label,
                        "quota_scope": rec.quota_scope,
                        "model": rec.model,
                        "status": rec.status,
                        "failure_category": rec.failure_category,
                        "retry_eligible": rec.retry_eligible,
                        "cooldown_remaining_seconds": remaining_cooldown,
                        "provider_retry_delay_seconds": rec.provider_retry_delay_seconds,
                    }
                )
            return snapshot

    def _record_failure_state(
        self,
        label: str,
        model_name: str,
        classified: ClassifiedLLMError,
    ) -> None:
        now = self._clock_fn()
        scope = self._scope_for_label(label)

        if classified.disable_credential:
            self._invalid_labels.add(label)
            for cred_label, _, cred_scope in self._credentials:
                if cred_label == label:
                    self._availability[(cred_label, model_name)] = CredentialModelStatus(
                        label=cred_label,
                        quota_scope=cred_scope,
                        model=model_name,
                        status="auth_failed",
                        failure_category=classified.category,
                        last_failure_at=now,
                        retry_eligible=False,
                    )
            return

        if classified.disable_model_globally:
            self._deprecated_models.add(model_name)
            self._availability[(label, model_name)] = CredentialModelStatus(
                label=label,
                quota_scope=scope,
                model=model_name,
                status="deprecated_model",
                failure_category=classified.category,
                last_failure_at=now,
                retry_eligible=False,
            )
            return

        if classified.disable_credential_model:
            status_val = (
                "permission_denied"
                if classified.category == "permission_denied"
                else "model_unavailable"
            )
            self._availability[(label, model_name)] = CredentialModelStatus(
                label=label,
                quota_scope=scope,
                model=model_name,
                status=status_val,
                failure_category=classified.category,
                last_failure_at=now,
                retry_eligible=False,
            )
            return

        if classified.trigger_daily_cooldown:
            delay = classified.retry_delay_seconds
            default_daily = float(self.settings.llm_daily_quota_cooldown_seconds)
            cooldown_secs = max(default_daily, delay) if delay is not None else default_daily
            cooldown_until = now + cooldown_secs
            # Apply daily quota exhaustion ONLY to credentials sharing the same quota_scope.
            for cred_label, _, cred_scope in self._credentials:
                if cred_scope == scope:
                    self._availability[(cred_label, model_name)] = CredentialModelStatus(
                        label=cred_label,
                        quota_scope=cred_scope,
                        model=model_name,
                        status="quota_exhausted",
                        failure_category=classified.category,
                        last_failure_at=now,
                        retry_eligible=False,
                        cooldown_until=cooldown_until,
                        provider_retry_delay_seconds=delay,
                    )
            return

        if classified.trigger_transient_cooldown:
            delay = classified.retry_delay_seconds
            base_cd = float(self.settings.llm_transient_cooldown_seconds)
            cooldown_secs = max(base_cd, min(300.0, delay)) if delay is not None else base_cd
            self._availability[(label, model_name)] = CredentialModelStatus(
                label=label,
                quota_scope=scope,
                model=model_name,
                status="temporarily_unavailable",
                failure_category=classified.category,
                last_failure_at=now,
                retry_eligible=True,
                cooldown_until=now + cooldown_secs if cooldown_secs > 0 else None,
                provider_retry_delay_seconds=delay,
            )

    def _get_or_create_client(
        self,
        label: str,
        secret: SecretStr,
        requested_model: Optional[str] = None,
    ) -> tuple[Any, str]:
        model_key = requested_model or self.settings.gemini_model or "__auto__"
        cache_key = (label, model_key)
        with self._lock:
            if cache_key in self._clients:
                return self._clients[cache_key], self._resolved_models[cache_key]

        raw_key = secret.get_secret_value()
        resolved = self._model_resolver(
            settings=self.settings,
            requested_model=requested_model,
            verify_availability=True,
            api_key=raw_key,
        )
        client = self._client_factory(
            settings=self.settings,
            model=resolved,
            verify_model=False,
            api_key=raw_key,
        )
        with self._lock:
            self._clients[cache_key] = client
            self._resolved_models[cache_key] = resolved
        return client, resolved

    def _backoff_delay(self, attempt_idx: int, provider_delay: Optional[float]) -> float:
        base = float(self.settings.llm_retry_base_delay)
        max_delay = float(self.settings.llm_retry_max_delay)
        if provider_delay is not None:
            return min(max_delay, max(0.0, provider_delay))
        exp_delay = min(max_delay, base * (2 ** attempt_idx))
        if exp_delay <= 0.0:
            return 0.0
        jitter = max(0.0, float(self._jitter_fn(exp_delay)))
        return min(max_delay, exp_delay + jitter)

    def _candidate_targets(self) -> list[tuple[str, Optional[SecretStr], str]]:
        """Build deduplicated, ordered list of eligible (label, secret, model_key) targets."""
        if self.injected_llm is not None:
            return [("injected", None, "__injected__")]

        if not self._credentials:
            return []

        now = self._clock_fn()
        primary_model = self.settings.gemini_model or "__auto__"
        fallback_model = self.settings.gemini_fallback_model

        models_in_priority: list[str] = []
        if not is_deprecated_gemini_model(primary_model):
            models_in_priority.append(primary_model)
        if (
            self.settings.llm_enable_failover
            and fallback_model
            and fallback_model != primary_model
            and not is_deprecated_gemini_model(fallback_model)
        ):
            models_in_priority.append(fallback_model)

        creds = (
            list(self._credentials)
            if self.settings.llm_enable_failover
            else list(self._credentials[:1])
        )

        ordered: list[tuple[str, Optional[SecretStr], str]] = []
        seen: set[tuple[str, str]] = set()
        for model_key in models_in_priority:
            for label, secret, _scope in creds:
                pair = (label, model_key)
                if pair in seen:
                    continue
                eligible, _ = self._is_target_eligible(label, model_key, now)
                if not eligible:
                    continue
                seen.add(pair)
                ordered.append((label, secret, model_key))

        # Prefer the most recently successful target first if still eligible, while keeping
        # primary-model tier preferred over fallback-model tier unless primary tier has none.
        if self._last_successful_target and len(ordered) > 1:
            last_label, last_model = self._last_successful_target
            for idx, (label, secret, model_key) in enumerate(ordered):
                resolved_match = self._resolved_models.get((label, model_key), model_key)
                if label == last_label and (model_key == last_model or resolved_match == last_model):
                    # Move within the front if it's already in the same model tier or no primary candidate remains
                    if idx > 0:
                        chosen = ordered.pop(idx)
                        ordered.insert(0, chosen)
                    break

        return ordered

    def _execute_with_reliability(
        self,
        invoke_fn: Callable[[Any], Any],
        max_malformed_retries: int = 1,
        max_attempts_budget: Optional[int] = None,
        prior_run_attempts: Optional[int] = None,
    ) -> LLMCallOutcome:
        """Execute an LLM call with bounded retries, scoped failover, and budget enforcement."""
        with self._lock:
            self._budget.logical_operations += 1
            remaining_run = self.remaining_run_budget(state_attempts_used=prior_run_attempts)
            if max_attempts_budget is not None:
                effective_budget = min(max(0, max_attempts_budget), remaining_run)
            else:
                effective_budget = remaining_run

            if effective_budget <= 0:
                self._budget.skipped_budget_exhausted += 1
                return LLMCallOutcome(
                    ok=False,
                    attempts=0,
                    error_category="budget_exhausted",
                    error=f"LLM run request budget ({self.settings.llm_run_max_calls}) exhausted.",
                )

        if self.injected_llm is not None:
            attempts = 0
            retry_attempts = 0
            max_tries = min(1 + max(0, max_malformed_retries), effective_budget)
            last_err = ""
            last_cat = "other"
            for attempt in range(max_tries):
                attempts += 1
                with self._lock:
                    self._budget.provider_attempts += 1
                try:
                    val = invoke_fn(self.injected_llm)
                    with self._lock:
                        self._budget.successful_attempts += 1
                    return LLMCallOutcome(
                        ok=True,
                        value=val,
                        client_label="injected",
                        model_used=getattr(self.injected_llm, "model", "injected"),
                        attempts=attempts,
                        retry_attempts=retry_attempts,
                    )
                except Exception as exc:
                    with self._lock:
                        self._budget.failed_attempts += 1
                    classified = classify_provider_error(exc)
                    last_cat, _ = classify_llm_error(exc)
                    last_err = sanitize_secret_text(f"{type(exc).__name__}: {exc}", self.settings)
                    if classified.category == "daily_quota_exhausted":
                        return LLMCallOutcome(
                            ok=False,
                            attempts=attempts,
                            retry_attempts=retry_attempts,
                            error_category=classified.category,
                            quota_exhausted=True,
                            error=last_err,
                        )
                    can_retry = (
                        classified.is_malformed_retryable
                        or classified.is_transient_retryable
                        or classified.category == "other"
                    )
                    if can_retry and attempt + 1 < max_tries:
                        retry_attempts += 1
                        with self._lock:
                            self._budget.retry_attempts += 1
                        continue
                    break
            return LLMCallOutcome(
                ok=False,
                attempts=attempts,
                retry_attempts=retry_attempts,
                error_category=last_cat,
                error=last_err,
            )

        with self._lock:
            targets = self._candidate_targets()

        if not targets:
            availability = self.get_availability_status(run_attempts_used=prior_run_attempts)
            return LLMCallOutcome(
                ok=False,
                attempts=0,
                error_category=availability,
                quota_exhausted=(availability == "quota_exhausted"),
                error=(
                    "All eligible Gemini credentials/models are currently exhausted or unavailable."
                ),
            )

        total_attempts = 0
        retry_attempts = 0
        credential_failovers = 0
        model_fallbacks = 0
        warnings: list[str] = []
        last_error = "Gemini invocation failed."
        last_category = "other"
        prev_label: Optional[str] = None
        prev_model: Optional[str] = None
        primary_model_marker = self.settings.gemini_model or "__auto__"

        for label, secret, model_key in targets:
            assert secret is not None
            if total_attempts >= effective_budget:
                break

            req_model = None if model_key == "__auto__" else model_key

            if prev_label is not None and label != prev_label:
                credential_failovers += 1
                with self._lock:
                    self._budget.credential_failovers += 1
            if prev_model is not None and model_key != prev_model and model_key != primary_model_marker:
                model_fallbacks += 1
                with self._lock:
                    self._budget.model_fallbacks += 1
            elif prev_model is None and self.settings.gemini_fallback_model and model_key == self.settings.gemini_fallback_model:
                model_fallbacks += 1
                with self._lock:
                    self._budget.model_fallbacks += 1
            prev_label = label
            prev_model = model_key

            with self._lock:
                eligible, skip_reason = self._is_target_eligible(label, model_key, self._clock_fn())
            if not eligible:
                if skip_reason:
                    last_category = skip_reason
                continue

            try:
                client, resolved_model = self._get_or_create_client(label, secret, req_model)
            except Exception as exc:
                classified = classify_provider_error(exc)
                last_category = classified.category
                last_error = sanitize_secret_text(f"{type(exc).__name__}: {exc}", self.settings)
                with self._lock:
                    self._record_failure_state(label, model_key, classified)
                warnings.append(
                    f"Skipping '{label}' for model '{model_key}' ({classified.category}: {last_error})."
                )
                continue

            max_transient_tries = 1 + max(0, self.settings.llm_max_retries)
            malformed_used = 0
            transient_used = 0

            while total_attempts < effective_budget:
                total_attempts += 1
                with self._lock:
                    self._budget.provider_attempts += 1
                try:
                    value = invoke_fn(client)
                    with self._lock:
                        self._budget.successful_attempts += 1
                        self._last_successful_target = (label, resolved_model)
                        self._availability[(label, resolved_model)] = CredentialModelStatus(
                            label=label,
                            quota_scope=self._scope_for_label(label),
                            model=resolved_model,
                            status="available",
                            retry_eligible=True,
                        )
                    return LLMCallOutcome(
                        ok=True,
                        value=value,
                        client_label=label,
                        model_used=resolved_model,
                        attempts=total_attempts,
                        retry_attempts=retry_attempts,
                        credential_failovers=credential_failovers,
                        model_fallbacks=model_fallbacks,
                        warnings=warnings,
                    )
                except Exception as exc:
                    with self._lock:
                        self._budget.failed_attempts += 1
                    classified = classify_provider_error(exc)
                    last_category = classified.category
                    last_error = sanitize_secret_text(f"{type(exc).__name__}: {exc}", self.settings)

                    if classified.disable_credential or classified.disable_credential_model or classified.disable_model_globally:
                        with self._lock:
                            self._record_failure_state(label, resolved_model, classified)
                        warnings.append(
                            f"Credential '{label}' with '{resolved_model}' disabled ({classified.category}); trying next eligible option if any."
                        )
                        break

                    if classified.trigger_daily_cooldown:
                        with self._lock:
                            self._record_failure_state(label, resolved_model, classified)
                        warnings.append(
                            f"Daily quota exhausted on '{label}' ({resolved_model}); respecting cooldown and checking remaining eligible targets."
                        )
                        break

                    if classified.is_malformed_retryable:
                        malformed_used += 1
                        if malformed_used <= max_malformed_retries and total_attempts < effective_budget:
                            retry_attempts += 1
                            with self._lock:
                                self._budget.retry_attempts += 1
                            continue
                        return LLMCallOutcome(
                            ok=False,
                            client_label=label,
                            model_used=resolved_model,
                            attempts=total_attempts,
                            retry_attempts=retry_attempts,
                            credential_failovers=credential_failovers,
                            model_fallbacks=model_fallbacks,
                            error_category=classified.category,
                            error=last_error,
                            warnings=warnings,
                        )

                    if classified.is_transient_retryable:
                        transient_used += 1
                        if transient_used < max_transient_tries and total_attempts < effective_budget:
                            delay = self._backoff_delay(
                                transient_used - 1, classified.retry_delay_seconds
                            )
                            retry_attempts += 1
                            with self._lock:
                                self._budget.retry_attempts += 1
                            if delay > 0:
                                self._sleep_fn(delay)
                            continue
                        with self._lock:
                            self._record_failure_state(label, resolved_model, classified)
                        warnings.append(
                            f"Transient failure ({classified.category}) persisted on '{label}' ({resolved_model}); entering cooldown."
                        )
                        break

                    # Invalid request or non-retryable failure -> fail immediately without blind retries.
                    return LLMCallOutcome(
                        ok=False,
                        client_label=label,
                        model_used=resolved_model,
                        attempts=total_attempts,
                        retry_attempts=retry_attempts,
                        credential_failovers=credential_failovers,
                        model_fallbacks=model_fallbacks,
                        error_category=classified.category,
                        error=last_error,
                        warnings=warnings,
                    )

        base_used = 0 if prior_run_attempts is None else int(prior_run_attempts)
        post_status = self.get_availability_status(run_attempts_used=base_used + total_attempts)
        return LLMCallOutcome(
            ok=False,
            attempts=total_attempts,
            retry_attempts=retry_attempts,
            credential_failovers=credential_failovers,
            model_fallbacks=model_fallbacks,
            error_category=last_category,
            quota_exhausted=(post_status == "quota_exhausted"),
            error=last_error,
            warnings=warnings,
        )

    def invoke_plain(
        self,
        messages: list[Any],
        max_attempts_budget: Optional[int] = None,
        prior_run_attempts: Optional[int] = None,
    ) -> LLMCallOutcome:
        return self._execute_with_reliability(
            lambda client: client.invoke(messages),
            max_malformed_retries=0,
            max_attempts_budget=max_attempts_budget,
            prior_run_attempts=prior_run_attempts,
        )

    def invoke_structured(
        self,
        messages: list[Any],
        schema: Type[BaseModel],
        max_schema_retries: int = 1,
        max_attempts_budget: Optional[int] = None,
        prior_run_attempts: Optional[int] = None,
    ) -> LLMCallOutcome:
        def _call(client: Any) -> BaseModel:
            runnable = client.with_structured_output(schema)
            raw = runnable.invoke(messages)
            if raw is None:
                raise ValueError(f"Structured output returned None for {schema.__name__}.")
            return raw if isinstance(raw, schema) else schema.model_validate(raw)

        return self._execute_with_reliability(
            _call,
            max_malformed_retries=max_schema_retries,
            max_attempts_budget=max_attempts_budget,
            prior_run_attempts=prior_run_attempts,
        )

    def invoke_with_tools(
        self,
        messages: list[Any],
        tools: list[Any],
        max_attempts_budget: Optional[int] = None,
        prior_run_attempts: Optional[int] = None,
    ) -> LLMCallOutcome:
        def _call(client: Any) -> Any:
            runnable = client.bind_tools(tools)
            return runnable.invoke(messages)

        return self._execute_with_reliability(
            _call,
            max_malformed_retries=0,
            max_attempts_budget=max_attempts_budget,
            prior_run_attempts=prior_run_attempts,
        )


def accumulate_llm_usage(
    existing: Optional[dict[str, int]],
    outcome: Optional[LLMCallOutcome],
) -> dict[str, int]:
    """Merge an LLMCallOutcome's attempt counts into ScoutState['llm_usage']."""
    base = dict(existing or {})
    counts = {
        "logical_operations": int(base.get("logical_operations", 0)),
        "provider_attempts": int(base.get("provider_attempts", 0)),
        "successful_attempts": int(base.get("successful_attempts", 0)),
        "failed_attempts": int(base.get("failed_attempts", 0)),
        "retry_attempts": int(base.get("retry_attempts", 0)),
        "credential_failovers": int(base.get("credential_failovers", 0)),
        "model_fallbacks": int(base.get("model_fallbacks", 0)),
        "skipped_budget_exhausted": int(base.get("skipped_budget_exhausted", 0)),
        "model_discovery_requests": get_model_discovery_count(),
    }
    if outcome is None:
        return counts

    counts["logical_operations"] += 1
    attempts = int(outcome.attempts)
    counts["provider_attempts"] += attempts
    if outcome.ok:
        counts["successful_attempts"] += 1
        counts["failed_attempts"] += max(0, attempts - 1)
    else:
        counts["failed_attempts"] += attempts
        if outcome.error_category == "budget_exhausted":
            counts["skipped_budget_exhausted"] += 1
    counts["retry_attempts"] += int(outcome.retry_attempts)
    counts["credential_failovers"] += int(outcome.credential_failovers)
    counts["model_fallbacks"] += int(outcome.model_fallbacks)
    counts["model_discovery_requests"] = get_model_discovery_count()
    return counts


_DEFAULT_MANAGER_LOCK = threading.Lock()
_DEFAULT_MANAGER_CACHE: dict[int, GeminiClientManager] = {}


def get_llm_manager(settings: Optional[Settings] = None) -> GeminiClientManager:
    """Return a cached GeminiClientManager for the active Settings instance."""
    cfg = settings or get_settings()
    key = id(cfg)
    with _DEFAULT_MANAGER_LOCK:
        if key not in _DEFAULT_MANAGER_CACHE:
            _DEFAULT_MANAGER_CACHE[key] = GeminiClientManager(settings=cfg)
        return _DEFAULT_MANAGER_CACHE[key]
