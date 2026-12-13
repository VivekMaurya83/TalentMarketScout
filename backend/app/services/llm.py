"""Reusable Gemini LLM client factory using LangChain and Google Gemini."""

import hashlib
import threading
from functools import lru_cache
from typing import Any, Optional

import httpx
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import Settings, get_settings

GEMINI_MODELS_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models"

# Deprecated / unavailable models excluded from discovery and selection.
DEPRECATED_GEMINI_MODELS = frozenset(
    {
        "gemini-4-argon",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
        "gemini-1.5-flash",
    }
)

# Ordered preference for active, non-preview Flash/efficient models.
# Selection always verifies against the account's live Gemini API model list.
PREFERRED_FLASH_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-4-hydrogen",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-decision-1",
)


class GeminiAuthenticationError(RuntimeError):
    """Raised when Gemini rejects an API key or authentication credentials."""


class GeminiPermissionDeniedError(RuntimeError):
    """Raised when Gemini returns HTTP 403 permission denied."""


class GeminiRateLimitError(RuntimeError):
    """Raised when Gemini returns HTTP 429 during model discovery."""


class GeminiModelUnavailableError(ValueError):
    """Raised when a configured Gemini model is unavailable for this credential."""


class GeminiDeprecatedModelError(GeminiModelUnavailableError):
    """Raised when a configured Gemini model is deprecated or retired."""


# Thread-safe process-local cache keyed by non-reversible SHA-256 prefix of the API key.
_DISCOVERY_LOCK = threading.Lock()
_MODEL_LIST_CACHE: dict[str, list[str]] = {}
_MODEL_DISCOVERY_COUNT = 0


def _normalize_model_name(model_name: str) -> str:
    """Strip the optional 'models/' prefix returned by the Gemini API."""
    return model_name.removeprefix("models/").strip()


def _key_fingerprint(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]


def is_deprecated_gemini_model(model_name: Optional[str]) -> bool:
    """Return True if the model name is explicitly marked deprecated/unavailable."""
    if not model_name:
        return False
    return _normalize_model_name(model_name).lower() in DEPRECATED_GEMINI_MODELS


def clear_model_discovery_cache() -> None:
    """Clear cached Gemini model discovery responses (useful in unit tests)."""
    with _DISCOVERY_LOCK:
        _MODEL_LIST_CACHE.clear()


def get_model_discovery_count() -> int:
    """Return the count of non-cached HTTP model discovery requests in this process."""
    with _DISCOVERY_LOCK:
        return _MODEL_DISCOVERY_COUNT


def reset_model_discovery_count() -> None:
    """Reset the HTTP model discovery counter (useful in unit tests)."""
    global _MODEL_DISCOVERY_COUNT
    with _DISCOVERY_LOCK:
        _MODEL_DISCOVERY_COUNT = 0


def extract_text_content(content: Any) -> str:
    """Safely extract plain text from AIMessage.content.

    Newer Gemini models may return structured content blocks (list of dicts)
    instead of a single plain string.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                if item.strip():
                    parts.append(item.strip())
            elif isinstance(item, dict) and item.get("type") == "text":
                text = str(item.get("text", "")).strip()
                if text:
                    parts.append(text)
        return "\n".join(parts).strip()
    return str(content).strip()


def list_available_gemini_models(
    api_key: str,
    timeout: float = 15.0,
    use_cache: bool = True,
) -> list[str]:
    """Fetch active Gemini model IDs that support generateContent.

    Uses the x-goog-api-key header so the secret is never placed in a URL.
    Deprecated models are filtered out automatically.
    """
    global _MODEL_DISCOVERY_COUNT
    fp = _key_fingerprint(api_key)
    if use_cache:
        with _DISCOVERY_LOCK:
            if fp in _MODEL_LIST_CACHE:
                return list(_MODEL_LIST_CACHE[fp])

    with _DISCOVERY_LOCK:
        _MODEL_DISCOVERY_COUNT += 1

    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.get(
                GEMINI_MODELS_ENDPOINT,
                params={"pageSize": 100},
                headers={"x-goog-api-key": api_key},
            )
            response.raise_for_status()
            payload = response.json()
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        body_lower = exc.response.text.lower() if exc.response is not None else ""
        if status == 401 or "api_key_invalid" in body_lower or "api key not valid" in body_lower:
            raise GeminiAuthenticationError(
                f"Gemini authentication failed (HTTP {status}). Invalid or unauthorized API key."
            ) from None
        if status == 403 or "permission_denied" in body_lower:
            raise GeminiPermissionDeniedError(
                f"Gemini permission denied (HTTP {status}). Check API permissions for this key."
            ) from None
        if status == 429:
            raise GeminiRateLimitError(
                "Gemini API rate limit exceeded (HTTP 429) while listing models."
            ) from None
        raise RuntimeError(
            f"Gemini model discovery failed with HTTP {status}."
        ) from None
    except httpx.TimeoutException:
        raise TimeoutError(
            f"Gemini model discovery timed out after {timeout:.1f}s."
        ) from None
    except httpx.RequestError:
        raise ConnectionError(
            "Network error while contacting the Gemini models endpoint."
        ) from None

    available: list[str] = []
    for model_info in payload.get("models", []):
        methods = model_info.get("supportedGenerationMethods", [])
        name = model_info.get("name", "")
        if "generateContent" in methods and name:
            normalized = _normalize_model_name(name)
            if not is_deprecated_gemini_model(normalized):
                available.append(normalized)

    if use_cache and available:
        with _DISCOVERY_LOCK:
            _MODEL_LIST_CACHE[fp] = list(available)
    return available


def _select_flash_model(available_models: list[str]) -> str:
    """Pick the best available stable, low-cost model excluding deprecated ones."""
    active_models = [m for m in available_models if not is_deprecated_gemini_model(m)]
    for preferred in PREFERRED_FLASH_MODELS:
        if preferred in active_models:
            return preferred

    # Fallback: pick any stable text model (excluding preview/exp/media variants).
    excluded_tokens = ("preview", "exp", "thinking", "image", "audio", "tts", "live")
    stable_flash = [
        m
        for m in active_models
        if "flash" in m.lower() and not any(tok in m.lower() for tok in excluded_tokens)
    ]
    if stable_flash:
        return stable_flash[0]

    any_flash = [m for m in active_models if "flash" in m.lower()]
    if any_flash:
        return any_flash[0]

    if active_models:
        return active_models[0]

    raise GeminiModelUnavailableError(
        "No active Gemini models supporting generateContent were found for this credential."
    )


def resolve_gemini_model(
    settings: Optional[Settings] = None,
    requested_model: Optional[str] = None,
    verify_availability: bool = True,
    api_key: Optional[str] = None,
) -> str:
    """Resolve and optionally verify the Gemini model ID to use."""
    cfg = settings or get_settings()
    resolved_key = api_key or cfg.require_gemini_api_key()
    target_model = _normalize_model_name(requested_model or cfg.gemini_model or "")

    if target_model and is_deprecated_gemini_model(target_model):
        raise GeminiDeprecatedModelError(
            f"Configured Gemini model '{target_model}' is deprecated and excluded from selection."
        )

    if not verify_availability:
        if not target_model:
            raise GeminiModelUnavailableError(
                "GEMINI_MODEL is not set and verify_availability=False prevents auto-discovery."
            )
        return target_model

    available = list_available_gemini_models(
        api_key=resolved_key,
        timeout=min(15.0, float(cfg.llm_request_timeout_seconds)),
    )
    if not available:
        raise GeminiModelUnavailableError(
            "Gemini API returned zero active models supporting generateContent."
        )

    if target_model:
        if target_model in available:
            return target_model
        suggestions = [m for m in available if "flash" in m.lower() or "hydrogen" in m.lower()][:6]
        raise GeminiModelUnavailableError(
            f"Configured Gemini model '{target_model}' is not available for this credential. "
            f"Available active models: {suggestions}"
        )

    return _select_flash_model(available)


def create_gemini_llm(
    settings: Optional[Settings] = None,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    verify_model: bool = True,
    api_key: Optional[str] = None,
) -> ChatGoogleGenerativeAI:
    """Create a configured ChatGoogleGenerativeAI instance with single-attempt SDK bounds."""
    cfg = settings or get_settings()
    resolved_key = api_key or cfg.require_gemini_api_key()
    resolved_model = resolve_gemini_model(
        settings=cfg,
        requested_model=model,
        verify_availability=verify_model,
        api_key=resolved_key,
    )

    # Set max_retries=1 so SDK performs exactly 1 attempt per GeminiClientManager invocation,
    # avoiding compounded SDK + application retries on 429/5xx.
    kwargs: dict[str, Any] = {
        "model": resolved_model,
        "google_api_key": resolved_key,
        "timeout": float(cfg.llm_request_timeout_seconds),
        "max_retries": 1,
    }
    if temperature is not None:
        kwargs["temperature"] = temperature

    return ChatGoogleGenerativeAI(**kwargs)


@lru_cache(maxsize=4)
def get_gemini_llm(
    model: Optional[str] = None,
    temperature: Optional[float] = None,
) -> ChatGoogleGenerativeAI:
    """Return a process-cached Gemini client to avoid repeating model discovery."""
    return create_gemini_llm(
        settings=get_settings(),
        model=model,
        temperature=temperature,
        verify_model=True,
    )
