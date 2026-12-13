"""Reusable Gemini LLM client factory using LangChain and Google Gemini."""

import hashlib
from functools import lru_cache
from typing import Any, Optional

import httpx
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import Settings, get_settings

GEMINI_MODELS_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models"

# Ordered preference for stable, low-cost Flash-family models.
# Selection always verifies against the account's live Gemini API model list.
PREFERRED_FLASH_MODELS = (
    "gemini-3.8-flash",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash-lite",
    "gemini-1.5-flash",
)

# Process-local cache of discovered models keyed by non-reversible SHA-256 prefix of the API key.
_MODEL_LIST_CACHE: dict[str, list[str]] = {}


def _normalize_model_name(model_name: str) -> str:
    """Strip the optional 'models/' prefix returned by the Gemini API."""
    return model_name.removeprefix("models/").strip()


def _key_fingerprint(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]


def clear_model_discovery_cache() -> None:
    """Clear cached Gemini model discovery responses (useful in unit tests)."""
    _MODEL_LIST_CACHE.clear()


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
    """Fetch available Gemini model IDs that support generateContent.

    Uses the x-goog-api-key header so the secret is never placed in a URL.
    """
    fp = _key_fingerprint(api_key)
    if use_cache and fp in _MODEL_LIST_CACHE:
        return list(_MODEL_LIST_CACHE[fp])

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
        if status in (401, 403):
            raise RuntimeError(
                f"Gemini authentication failed (HTTP {status}). Check GOOGLE_API_KEY."
            ) from None
        if status == 429:
            raise RuntimeError(
                "Gemini API rate limit exceeded (HTTP 429) while listing models."
            ) from None
        raise RuntimeError(
            f"Gemini model discovery failed with HTTP {status}."
        ) from None
    except httpx.TimeoutException:
        raise RuntimeError(
            f"Gemini model discovery timed out after {timeout:.1f}s."
        ) from None
    except httpx.RequestError:
        raise RuntimeError(
            "Network error while contacting the Gemini models endpoint."
        ) from None

    available: list[str] = []
    for model_info in payload.get("models", []):
        methods = model_info.get("supportedGenerationMethods", [])
        name = model_info.get("name", "")
        if "generateContent" in methods and name:
            available.append(_normalize_model_name(name))

    if use_cache and available:
        _MODEL_LIST_CACHE[fp] = list(available)
    return available


def _select_flash_model(available_models: list[str]) -> str:
    """Pick the best available stable, low-cost Flash-family model."""
    for preferred in PREFERRED_FLASH_MODELS:
        if preferred in available_models:
            return preferred

    # Fallback: pick any stable text Flash model (excluding preview/exp/media variants).
    excluded_tokens = ("preview", "exp", "thinking", "image", "audio", "tts", "live")
    stable_flash = [
        m
        for m in available_models
        if "flash" in m.lower() and not any(tok in m.lower() for tok in excluded_tokens)
    ]
    if stable_flash:
        return stable_flash[0]

    any_flash = [m for m in available_models if "flash" in m.lower()]
    if any_flash:
        return any_flash[0]

    raise ValueError(
        "No Gemini Flash-family models supporting generateContent were found for this account."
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

    if not verify_availability:
        if not target_model:
            raise ValueError(
                "GEMINI_MODEL is not set and verify_availability=False prevents auto-discovery."
            )
        return target_model

    available = list_available_gemini_models(api_key=resolved_key)
    if not available:
        raise RuntimeError(
            "Gemini API returned zero models supporting generateContent."
        )

    if target_model:
        if target_model in available:
            return target_model
        flash_suggestions = [m for m in available if "flash" in m.lower()][:5]
        raise ValueError(
            f"Configured Gemini model '{target_model}' is not available for this account. "
            f"Available Flash models: {flash_suggestions}"
        )

    return _select_flash_model(available)


def create_gemini_llm(
    settings: Optional[Settings] = None,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    verify_model: bool = True,
    api_key: Optional[str] = None,
) -> ChatGoogleGenerativeAI:
    """Create a configured ChatGoogleGenerativeAI instance for LangChain/LangGraph."""
    cfg = settings or get_settings()
    resolved_key = api_key or cfg.require_gemini_api_key()
    resolved_model = resolve_gemini_model(
        settings=cfg,
        requested_model=model,
        verify_availability=verify_model,
        api_key=resolved_key,
    )

    kwargs: dict[str, Any] = {
        "model": resolved_model,
        "google_api_key": resolved_key,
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
