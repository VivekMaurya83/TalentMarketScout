"""Tests for centralized Gemini credential management, retries, and failover."""

import sys
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage
from pydantic import BaseModel

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings
from app.services.llm_manager import GeminiClientManager, classify_llm_error


class DummyOutput(BaseModel):
    answer: str


class ScriptedClient:
    def __init__(self, label: str, model: str, actions: list[Any]):
        self.label = label
        self.model = model
        self._actions = list(actions)

    def invoke(self, _messages: Any) -> Any:
        item = self._actions.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def with_structured_output(self, _schema: Any):
        parent = self

        class _Structured:
            def invoke(self, messages: Any) -> Any:
                return parent.invoke(messages)

        return _Structured()

    def bind_tools(self, _tools: list[Any]):
        parent = self

        class _Tools:
            def invoke(self, messages: Any) -> Any:
                return parent.invoke(messages)

        return _Tools()


def test_comma_separated_keys_dedup_and_single_key_compat():
    cfg_multi = Settings(
        _env_file=None,
        google_api_keys=" keyA , keyB,keyA , , keyC ",
        google_api_key="ignored_when_multi_present",
    )
    keys = [s.get_secret_value() for s in cfg_multi.get_google_api_keys()]
    assert keys == ["keyA", "keyB", "keyC"]
    mgr = GeminiClientManager(settings=cfg_multi)
    assert mgr.credential_labels == ["primary", "backup_1", "backup_2"]

    cfg_single = Settings(_env_file=None, google_api_key=" singleKey123 ")
    assert [s.get_secret_value() for s in cfg_single.get_google_api_keys()] == ["singleKey123"]
    mgr_single = GeminiClientManager(settings=cfg_single)
    assert mgr_single.credential_labels == ["primary"]

    cfg_empty = Settings(_env_file=None, google_api_key="   ", google_api_keys=" , , ")
    assert cfg_empty.has_gemini_credentials() is False
    assert cfg_empty.get_google_api_keys() == []


def test_client_caching_and_auth_failover_with_secret_redaction():
    cfg = Settings(
        _env_file=None,
        google_api_keys="AIzaPrimarySecret111111111111, AIzaBackupSecret222222222222",
        gemini_model="gemini-3.8-flash",
        llm_enable_failover=True,
        llm_max_retries=1,
    )
    created_clients: list[tuple[str, str]] = []
    client_map = {
        "AIzaPrimarySecret111111111111": ScriptedClient(
            "primary",
            "gemini-3.8-flash",
            [RuntimeError("HTTP 401 API_KEY_INVALID for AIzaPrimarySecret111111111111")],
        ),
        "AIzaBackupSecret222222222222": ScriptedClient(
            "backup_1",
            "gemini-3.8-flash",
            [DummyOutput(answer="ok1"), DummyOutput(answer="ok2")],
        ),
    }

    def factory(**kwargs: Any) -> ScriptedClient:
        key = kwargs["api_key"]
        model = kwargs["model"]
        created_clients.append((key, model))
        return client_map[key]

    mgr = GeminiClientManager(
        settings=cfg,
        client_factory=factory,
        model_resolver=lambda **kw: kw.get("requested_model") or "gemini-3.8-flash",
        sleep_fn=lambda _d: None,
    )

    out1 = mgr.invoke_structured(["hi"], DummyOutput)
    assert out1.ok is True
    assert out1.client_label == "backup_1"
    assert out1.value.answer == "ok1"
    # Second call reuses cached backup_1 client and skips invalidated primary
    out2 = mgr.invoke_structured(["hi again"], DummyOutput)
    assert out2.ok is True
    assert out2.client_label == "backup_1"
    assert len(created_clients) == 2  # 1 primary + 1 backup_1, not recreated!

    # Ensure raw keys never appear in warnings
    joined_warnings = " ".join(out1.warnings)
    assert "AIzaPrimarySecret111111111111" not in joined_warnings
    assert "AIzaBackupSecret222222222222" not in joined_warnings


def test_transient_retry_with_provider_delay_and_tool_calling():
    cfg = Settings(
        _env_file=None,
        google_api_key="AIzaTestKey11111111111111111",
        gemini_model="gemini-3.8-flash",
        llm_max_retries=2,
        llm_retry_base_delay=2.0,
        llm_retry_max_delay=15.0,
    )
    delays: list[float] = []
    client = ScriptedClient(
        "primary",
        "gemini-3.8-flash",
        [
            RuntimeError("429 rate limit exceeded, please retry in 3.5s"),
            AIMessage(content="", tool_calls=[{"id": "c1", "name": "t", "args": {}}]),
        ],
    )
    mgr = GeminiClientManager(
        settings=cfg,
        client_factory=lambda **_kw: client,
        model_resolver=lambda **_kw: "gemini-3.8-flash",
        sleep_fn=lambda d: delays.append(d),
    )

    out = mgr.invoke_with_tools(["msg"], [])
    assert out.ok is True
    assert delays == [3.5]
    assert out.value.tool_calls[0]["id"] == "c1"


def test_quota_exhaustion_respects_shared_project_scope_and_uses_fallback_model():
    cfg = Settings(
        _env_file=None,
        google_api_keys="key1,key2,key3",
        google_key_project_groups="primary:shared_proj,backup_1:shared_proj,backup_2:shared_proj",
        gemini_model="gemini-3.8-flash",
        gemini_fallback_model="gemini-4-hydrogen",
        llm_enable_failover=True,
        llm_max_retries=2,
    )
    invoked_targets: list[tuple[str, str]] = []

    def factory(**kwargs: Any) -> ScriptedClient:
        key = kwargs["api_key"]
        model = kwargs["model"]
        invoked_targets.append((key, model))
        if model == "gemini-3.8-flash":
            return ScriptedClient(
                "primary",
                model,
                [RuntimeError("429 RESOURCE_EXHAUSTED: You exceeded your current quota")],
            )
        return ScriptedClient("primary", model, [DummyOutput(answer="fallback_ok")])

    mgr = GeminiClientManager(
        settings=cfg,
        client_factory=factory,
        model_resolver=lambda **kw: kw.get("requested_model") or "gemini-3.8-flash",
        sleep_fn=lambda _d: None,
        jitter_fn=lambda _b: 0.0,
    )

    out = mgr.invoke_structured(["hi"], DummyOutput)
    assert out.ok is True
    assert out.model_used == "gemini-4-hydrogen"
    # Shared project keys (key2, key3) were skipped cleanly for gemini-3.8-flash
    # and execution moved to gemini-4-hydrogen!
    assert invoked_targets == [("key1", "gemini-3.8-flash"), ("key1", "gemini-4-hydrogen")]


def test_all_clients_unavailable_reports_sanitized_error():
    cfg = Settings(
        _env_file=None,
        google_api_key="AIzaSuperSecret999999999999",
        gemini_model="gemini-3.8-flash",
        llm_max_retries=0,
    )

    def failing_factory(**_kw: Any) -> ScriptedClient:
        return ScriptedClient(
            "primary",
            "gemini-3.8-flash",
            [RuntimeError("429 RESOURCE_EXHAUSTED: You exceeded your current quota for AIzaSuperSecret999999999999")],
        )

    mgr = GeminiClientManager(
        settings=cfg,
        client_factory=failing_factory,
        model_resolver=lambda **_kw: "gemini-3.8-flash",
        sleep_fn=lambda _d: None,
    )
    out = mgr.invoke_plain(["hello"])
    assert out.ok is False
    assert out.quota_exhausted is True
    assert mgr.is_quota_exhausted() is True
    assert "AIzaSuperSecret999999999999" not in (out.error or "")
    assert classify_llm_error(RuntimeError("403 PERMISSION_DENIED"))[0] == "auth_error"
