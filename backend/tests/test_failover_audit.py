"""Mocked audit tests verifying GeminiClientManager credential loading, caching, and failover."""

import os
from pathlib import Path
from typing import Any
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from pydantic import BaseModel

from app.config import BACKEND_DIR, ENV_FILE_PATH, Settings
from app.services.llm_manager import GeminiClientManager, sanitize_secret_text


class _DummyOutput(BaseModel):
    answer: str


@tool
def _dummy_tool(city: str) -> str:
    """Dummy audit tool."""
    return city


class _SpyLLM:
    """Fake LLM recording which credential initialized it and supporting structured/tool wrappers."""

    def __init__(self, key_tag: str, model: str, behavior_fn):
        self.key_tag = key_tag
        self.model = model
        self._behavior_fn = behavior_fn

    def invoke(self, messages: Any):
        return self._behavior_fn("plain", self.key_tag, self.model, messages)

    def with_structured_output(self, schema: Any):
        parent = self

        class _Structured:
            def invoke(self, messages: Any):
                return parent._behavior_fn("structured", parent.key_tag, parent.model, schema)

        return _Structured()

    def bind_tools(self, tools: list[Any]):
        parent = self

        class _ToolBound:
            def invoke(self, messages: Any):
                return parent._behavior_fn("tools", parent.key_tag, parent.model, tools)

        return _ToolBound()


def test_env_parsing_dedup_backward_compat_and_cwd_independence() -> None:
    """Verify key parsing, empty/duplicate removal, legacy key compatibility, and CWD invariance."""
    multi_cfg = Settings(
        _env_file=None,
        google_api_keys="  key-a , , key-b , key-a ,   ",
        google_api_key="legacy-ignored",
    )
    assert [s.get_secret_value() for s in multi_cfg.get_google_api_keys()] == [
        "key-a",
        "key-b",
    ]

    # Empty/None GOOGLE_API_KEYS falls back to GOOGLE_API_KEY
    legacy_empty_cfg = Settings(
        _env_file=None,
        google_api_keys="",
        google_api_key="legacy-only",
    )
    assert [s.get_secret_value() for s in legacy_empty_cfg.get_google_api_keys()] == ["legacy-only"]

    # Comma-only GOOGLE_API_KEYS="   ,  " must cleanly fall back to legacy GOOGLE_API_KEY
    comma_only_cfg = Settings(
        _env_file=None,
        google_api_keys="   ,  ",
        google_api_key="legacy-only",
    )
    assert [s.get_secret_value() for s in comma_only_cfg.get_google_api_keys()] == ["legacy-only"]

    if ENV_FILE_PATH.exists():
        original_cwd = Path.cwd()
        try:
            os.chdir(BACKEND_DIR.parent)
            root_cfg = Settings()
            os.chdir(BACKEND_DIR)
            backend_cfg = Settings()
        finally:
            os.chdir(original_cwd)
        assert len(root_cfg.get_google_api_keys()) == len(backend_cfg.get_google_api_keys())
        assert root_cfg.gemini_model == backend_cfg.gemini_model


def test_per_credential_clients_cache_isolation_and_wrapper_preservation() -> None:
    """Verify client factory receives individual keys and structured/tool calls preserve backup credential."""
    settings = Settings(
        _env_file=None,
        google_api_keys="AIzaFakePrimaryKey11111111, AIzaFakeBackupKey22222222",
        gemini_model="gemini-3.8-flash",
        llm_enable_failover=True,
        llm_max_retries=1,
        llm_retry_base_delay=0.0,
    )
    factory_calls: list[tuple[str, str]] = []

    def _behavior(mode: str, key_tag: str, model: str, _arg: Any):
        if key_tag == "AIzaFakePrimaryKey11111111":
            raise RuntimeError("HTTP 401 unauthorized: API_KEY_INVALID AIzaFakePrimaryKey11111111")
        if mode == "structured":
            return _DummyOutput(answer="from-backup")
        if mode == "tools":
            return AIMessage(
                content="",
                tool_calls=[{"name": "_dummy_tool", "args": {"city": "Austin"}, "id": "call_1"}],
            )
        return AIMessage(content="ok")

    def _client_factory(**kwargs):
        factory_calls.append((kwargs["api_key"], kwargs["model"]))
        return _SpyLLM(kwargs["api_key"], kwargs["model"], _behavior)

    manager = GeminiClientManager(
        settings=settings,
        client_factory=_client_factory,
        model_resolver=lambda **kwargs: kwargs.get("requested_model") or "gemini-3.8-flash",
        sleep_fn=lambda _s: None,
    )

    structured_outcome = manager.invoke_structured([], _DummyOutput)
    assert structured_outcome.ok is True
    assert structured_outcome.client_label == "backup_1"
    assert structured_outcome.value == _DummyOutput(answer="from-backup")
    assert "AIzaFakePrimaryKey11111111" not in " ".join(structured_outcome.warnings)

    tool_outcome = manager.invoke_with_tools([], [_dummy_tool])
    assert tool_outcome.ok is True
    assert tool_outcome.client_label == "backup_1"
    assert tool_outcome.value.tool_calls[0]["args"] == {"city": "Austin"}

    # Primary was skipped after invalidation and backup_1 client was reused from cache (not recreated).
    assert factory_calls == [
        ("AIzaFakePrimaryKey11111111", "gemini-3.8-flash"),
        ("AIzaFakeBackupKey22222222", "gemini-3.8-flash"),
    ]


def test_corrected_scoped_quota_failover_and_fallback_availability() -> None:
    """Verify fixed GeminiClientManager tries independent keys before fallback and exposes fallback eligibility."""
    settings = Settings(
        _env_file=None,
        google_api_keys="AIzaFakeKeyOne1111111111, AIzaFakeKeyTwo2222222222",
        gemini_model="gemini-3.8-flash",
        gemini_fallback_model="gemini-4-hydrogen",
        llm_enable_failover=True,
        llm_max_retries=0,
        llm_retry_base_delay=0.0,
    )
    attempted_targets: list[tuple[str, str]] = []

    def _behavior(_mode: str, key_tag: str, model: str, _arg: Any):
        attempted_targets.append((key_tag, model))
        if model == "gemini-3.8-flash":
            raise RuntimeError("429 RESOURCE_EXHAUSTED: You exceeded your current quota.")
        return AIMessage(content="ok-from-fallback")

    manager = GeminiClientManager(
        settings=settings,
        client_factory=lambda **kwargs: _SpyLLM(kwargs["api_key"], kwargs["model"], _behavior),
        model_resolver=lambda **kwargs: kwargs.get("requested_model") or "gemini-3.8-flash",
        sleep_fn=lambda _s: None,
        jitter_fn=lambda _b: 0.0,
    )

    outcome = manager.invoke_plain([])
    assert outcome.ok is True
    assert outcome.model_used == "gemini-4-hydrogen"
    # Independent Key 1 and Key 2 both attempted gemini-3.8-flash before failing over to gemini-4-hydrogen
    assert attempted_targets == [
        ("AIzaFakeKeyOne1111111111", "gemini-3.8-flash"),
        ("AIzaFakeKeyTwo2222222222", "gemini-3.8-flash"),
        ("AIzaFakeKeyOne1111111111", "gemini-4-hydrogen"),
    ]
    assert manager.is_quota_exhausted() is False
    assert manager.get_availability_status() == "eligible"


def test_secret_redaction_strips_all_keys_from_errors() -> None:
    """Verify sanitize_secret_text redacts multi-key and pattern secrets."""
    cfg = Settings(
        _env_file=None,
        google_api_keys="secret-one-xyz, secret-two-abc",
    )
    raw = "Failed call with key=secret-one-xyz and AIzaFakePatternSecret12345"
    redacted = sanitize_secret_text(raw, cfg)
    assert "secret-one-xyz" not in redacted
    assert "AIzaFakePatternSecret12345" not in redacted
    assert "[REDACTED]" in redacted
