"""Centralized Gemini credential, client caching, retry, and failover manager."""

import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Type

from pydantic import BaseModel, SecretStr, ValidationError

from app.config import Settings, get_settings
from app.services.llm import create_gemini_llm, resolve_gemini_model


@dataclass
class LLMCallOutcome:
    """Sanitized result of an LLM invocation (plain, structured, or tool-bound)."""

    ok: bool
    value: Any = None
    client_label: str = "injected"
    model_used: Optional[str] = None
    attempts: int = 0
    error_category: Optional[str] = None
    quota_exhausted: bool = False
    error: Optional[str] = None
    warnings: list[str] = field(default_factory=list)


def sanitize_secret_text(text: str, settings: Optional[Settings] = None) -> str:
    """Redact configured Gemini/Adzuna secrets and key patterns from any string.

    Preserves Adzuna's public click-through `utm_source=<app_id>` parameter in
    `redirect_url` while strictly redacting all API keys and `app_id=`/`app_key=`
    credential query parameters.
    """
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
    cleaned = re.sub(r"([?&](?:key|app_id|app_key)=)[^&\s]+", r"\1[REDACTED]", cleaned)
    return cleaned


def classify_llm_error(exc: Exception) -> tuple[str, Optional[float]]:
    """Classify an LLM exception and extract provider-suggested retry delay if present."""
    if isinstance(exc, (ValidationError, ValueError, TypeError)):
        msg_lower = str(exc).lower()
        if "api key" in msg_lower or "authentication" in msg_lower:
            return "auth_error", None
        return "malformed_output", None

    msg = str(exc)
    msg_lower = msg.lower()

    if any(
        tok in msg_lower
        for tok in (
            "api_key_invalid",
            "api key not valid",
            "invalid api key",
            "permission_denied",
            "permission denied",
            "http 401",
            "http 403",
            "401 unauthorized",
            "403 forbidden",
        )
    ):
        return "auth_error", None

    # Parse provider retry hint if available (e.g. "Please retry in 12.5s" or "retryDelay: '10s'").
    retry_delay: Optional[float] = None
    match = re.search(r"retry\s+(?:in|after)\s+([0-9]+(?:\.[0-9]+)?)\s*s", msg_lower)
    if not match:
        match = re.search(r"retrydelay['\":\s]+([0-9]+(?:\.[0-9]+)?)s", msg_lower)
    if match:
        try:
            retry_delay = float(match.group(1))
        except ValueError:
            retry_delay = None

    if "resource_exhausted" in msg_lower or "429" in msg_lower or "rate limit" in msg_lower:
        # Distinguish hard/daily quota exhaustion from brief per-minute throttling.
        if any(
            tok in msg_lower
            for tok in (
                "exceeded your current quota",
                "daily",
                "perday",
                "limit: 0",
                "quota_exceeded",
                "billing",
            )
        ):
            return "quota_exhausted", retry_delay
        return "rate_limit", retry_delay

    if any(
        tok in msg_lower
        for tok in (
            "500",
            "502",
            "503",
            "504",
            "unavailable",
            "timeout",
            "timed out",
            "connection",
            "connecterror",
            "network error",
            "internal error",
        )
    ):
        return "transient", retry_delay

    return "other", retry_delay


class GeminiClientManager:
    """Manages ordered Gemini credentials, per-credential client caching, retries, and failover."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        injected_llm: Optional[Any] = None,
        client_factory: Optional[Callable[..., Any]] = None,
        model_resolver: Optional[Callable[..., str]] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self.settings = settings or get_settings()
        self.injected_llm = injected_llm
        self._client_factory = client_factory or create_gemini_llm
        self._model_resolver = model_resolver or resolve_gemini_model
        self._sleep_fn = sleep_fn

        self._credentials: list[tuple[str, SecretStr]] = []
        for idx, secret in enumerate(self.settings.get_google_api_keys()):
            label = "primary" if idx == 0 else f"backup_{idx}"
            self._credentials.append((label, secret))

        self._clients: dict[tuple[str, str], Any] = {}
        self._resolved_models: dict[tuple[str, str], str] = {}
        self._invalid_labels: set[str] = set()
        self._quota_exhausted_models: set[str] = set()

    @property
    def credential_labels(self) -> list[str]:
        """Return non-sensitive credential labels in priority order."""
        if self.injected_llm is not None:
            return ["injected"]
        return [label for label, _ in self._credentials]

    def is_quota_exhausted(self, model: Optional[str] = None) -> bool:
        target = model or self.settings.gemini_model or "__default__"
        if target in self._quota_exhausted_models:
            return True
        fallback = self.settings.gemini_fallback_model
        if fallback and fallback not in self._quota_exhausted_models:
            return False
        return bool(self._quota_exhausted_models) and not fallback

    def _get_or_create_client(
        self,
        label: str,
        secret: SecretStr,
        requested_model: Optional[str] = None,
    ) -> tuple[Any, str]:
        model_key = requested_model or self.settings.gemini_model or "__auto__"
        cache_key = (label, model_key)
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
        self._clients[cache_key] = client
        self._resolved_models[cache_key] = resolved
        return client, resolved

    def _backoff_delay(self, attempt_idx: int, provider_delay: Optional[float]) -> float:
        base = float(self.settings.llm_retry_base_delay)
        max_delay = float(self.settings.llm_retry_max_delay)
        exp_delay = min(max_delay, base * (2 ** attempt_idx))
        if provider_delay is not None:
            return min(max_delay, max(0.0, provider_delay))
        return max(0.0, exp_delay)

    def _candidate_targets(self) -> list[tuple[str, Optional[SecretStr], Optional[str]]]:
        """Build ordered list of (label, secret, requested_model) execution targets."""
        if self.injected_llm is not None:
            return [("injected", None, None)]

        if not self._credentials:
            return []

        targets: list[tuple[str, Optional[SecretStr], Optional[str]]] = []
        primary_model = self.settings.gemini_model
        fallback_model = self.settings.gemini_fallback_model

        for label, secret in self._credentials:
            if label in self._invalid_labels:
                continue
            targets.append((label, secret, primary_model))
            if not self.settings.llm_enable_failover:
                break

        if (
            self.settings.llm_enable_failover
            and fallback_model
            and fallback_model != primary_model
        ):
            for label, secret in self._credentials:
                if label in self._invalid_labels:
                    continue
                targets.append((label, secret, fallback_model))
                break

        return targets

    def _execute_with_reliability(
        self,
        invoke_fn: Callable[[Any], Any],
        max_malformed_retries: int = 1,
        max_attempts_budget: Optional[int] = None,
    ) -> LLMCallOutcome:
        """Execute an LLM call with bounded retries, safe failover, and secret redaction."""
        if self.injected_llm is not None:
            attempts = 0
            max_tries = 1 + max(0, max_malformed_retries)
            if max_attempts_budget is not None:
                max_tries = min(max_tries, max(0, max_attempts_budget))
            if max_tries <= 0:
                return LLMCallOutcome(
                    ok=False,
                    attempts=0,
                    error_category="budget_exhausted",
                    error="LLM call budget exhausted.",
                )

            last_err = ""
            last_cat = "other"
            for attempt in range(max_tries):
                attempts += 1
                try:
                    val = invoke_fn(self.injected_llm)
                    return LLMCallOutcome(
                        ok=True,
                        value=val,
                        client_label="injected",
                        model_used=getattr(self.injected_llm, "model", "injected"),
                        attempts=attempts,
                    )
                except Exception as exc:
                    cat, _ = classify_llm_error(exc)
                    last_cat = cat
                    last_err = sanitize_secret_text(f"{type(exc).__name__}: {exc}", self.settings)
                    if cat == "quota_exhausted":
                        return LLMCallOutcome(
                            ok=False,
                            attempts=attempts,
                            error_category=cat,
                            quota_exhausted=True,
                            error=last_err,
                        )
                    if cat in ("malformed_output", "transient", "rate_limit", "other") and attempt + 1 < max_tries:
                        continue
                    break
            return LLMCallOutcome(
                ok=False,
                attempts=attempts,
                error_category=last_cat,
                error=last_err,
            )

        targets = self._candidate_targets()
        if not targets:
            return LLMCallOutcome(
                ok=False,
                attempts=0,
                error_category="auth_error",
                error="No eligible Gemini API credentials are configured or available.",
            )

        total_attempts = 0
        warnings: list[str] = []
        last_error = "Gemini invocation failed."
        last_category = "other"
        saw_quota_exhaustion = False

        for label, secret, req_model in targets:
            assert secret is not None
            model_marker = req_model or self.settings.gemini_model or "__default__"
            if model_marker in self._quota_exhausted_models:
                continue

            if max_attempts_budget is not None and total_attempts >= max_attempts_budget:
                break

            try:
                client, resolved_model = self._get_or_create_client(label, secret, req_model)
            except Exception as exc:
                cat, _ = classify_llm_error(exc)
                last_category = cat
                last_error = sanitize_secret_text(f"{type(exc).__name__}: {exc}", self.settings)
                if cat == "auth_error":
                    self._invalid_labels.add(label)
                    warnings.append(f"Gemini credential '{label}' failed authentication; skipping.")
                    continue
                if cat == "quota_exhausted":
                    self._quota_exhausted_models.add(model_marker)
                    saw_quota_exhaustion = True
                    continue
                warnings.append(f"Failed initializing Gemini client '{label}' ({last_error}).")
                continue

            max_transient_tries = 1 + max(0, self.settings.llm_max_retries)
            malformed_used = 0
            transient_used = 0

            while True:
                if max_attempts_budget is not None and total_attempts >= max_attempts_budget:
                    break

                total_attempts += 1
                try:
                    value = invoke_fn(client)
                    return LLMCallOutcome(
                        ok=True,
                        value=value,
                        client_label=label,
                        model_used=resolved_model,
                        attempts=total_attempts,
                        warnings=warnings,
                    )
                except Exception as exc:
                    cat, provider_delay = classify_llm_error(exc)
                    last_category = cat
                    last_error = sanitize_secret_text(f"{type(exc).__name__}: {exc}", self.settings)

                    if cat == "auth_error":
                        self._invalid_labels.add(label)
                        warnings.append(f"Credential '{label}' rejected by Gemini; failing over if backup exists.")
                        break

                    if cat == "quota_exhausted":
                        # Do NOT rotate keys blindly on shared project quota exhaustion.
                        self._quota_exhausted_models.add(resolved_model)
                        self._quota_exhausted_models.add(model_marker)
                        saw_quota_exhaustion = True
                        warnings.append(
                            f"Quota exhausted on model '{resolved_model}' ({label}); halting further calls to this model."
                        )
                        break

                    if cat == "malformed_output":
                        malformed_used += 1
                        if malformed_used <= max_malformed_retries:
                            continue
                        return LLMCallOutcome(
                            ok=False,
                            client_label=label,
                            model_used=resolved_model,
                            attempts=total_attempts,
                            error_category=cat,
                            error=last_error,
                            warnings=warnings,
                        )

                    if cat in ("rate_limit", "transient"):
                        transient_used += 1
                        if transient_used < max_transient_tries:
                            delay = self._backoff_delay(transient_used - 1, provider_delay)
                            if delay > 0:
                                self._sleep_fn(delay)
                            continue
                        warnings.append(
                            f"Transient/rate-limit failure persisted on '{label}' ({resolved_model})."
                        )
                        break

                    # Other non-retryable error
                    return LLMCallOutcome(
                        ok=False,
                        client_label=label,
                        model_used=resolved_model,
                        attempts=total_attempts,
                        error_category=cat,
                        error=last_error,
                        warnings=warnings,
                    )

        return LLMCallOutcome(
            ok=False,
            attempts=total_attempts,
            error_category=last_category,
            quota_exhausted=saw_quota_exhaustion,
            error=last_error,
            warnings=warnings,
        )

    def invoke_plain(
        self,
        messages: list[Any],
        max_attempts_budget: Optional[int] = None,
    ) -> LLMCallOutcome:
        return self._execute_with_reliability(
            lambda client: client.invoke(messages),
            max_malformed_retries=0,
            max_attempts_budget=max_attempts_budget,
        )

    def invoke_structured(
        self,
        messages: list[Any],
        schema: Type[BaseModel],
        max_schema_retries: int = 1,
        max_attempts_budget: Optional[int] = None,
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
        )

    def invoke_with_tools(
        self,
        messages: list[Any],
        tools: list[Any],
        max_attempts_budget: Optional[int] = None,
    ) -> LLMCallOutcome:
        def _call(client: Any) -> Any:
            runnable = client.bind_tools(tools)
            return runnable.invoke(messages)

        return self._execute_with_reliability(
            _call,
            max_malformed_retries=0,
            max_attempts_budget=max_attempts_budget,
        )


_DEFAULT_MANAGER_CACHE: dict[int, GeminiClientManager] = {}


def get_llm_manager(settings: Optional[Settings] = None) -> GeminiClientManager:
    """Return a cached GeminiClientManager for the active Settings instance."""
    cfg = settings or get_settings()
    key = id(cfg)
    if key not in _DEFAULT_MANAGER_CACHE:
        _DEFAULT_MANAGER_CACHE[key] = GeminiClientManager(settings=cfg)
    return _DEFAULT_MANAGER_CACHE[key]
