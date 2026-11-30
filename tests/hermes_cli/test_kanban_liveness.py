"""Tests for hermes_cli.kanban_liveness — the local-model liveness gate for reclaims."""

from __future__ import annotations

import pytest

from hermes_cli import kanban_liveness as kl


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """Isolate the module's process-global cache and the two knobs it reads."""
    monkeypatch.setattr(kl, "_cache", (0.0, None))
    monkeypatch.delenv("HERMES_KANBAN_LLM_IDLE_GATE", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_LLM_BASE_URLS", raising=False)
    yield
    monkeypatch.setattr(kl, "_cache", (0.0, None))


def _route_get_json(monkeypatch, routes):
    """Stub ``_get_json`` by URL substring; an unrouted URL raises like a dead port."""

    def fake(url, headers, timeout):
        for key, value in routes.items():
            if key in url:
                if isinstance(value, BaseException):
                    raise value
                return value
        raise OSError(f"unrouted url: {url}")

    monkeypatch.setattr(kl, "_get_json", fake)


def test_normalise_base_strips_v1_suffix():
    """``/slots`` is a sibling of ``/v1``, so the suffix must not survive into the probe URL."""
    assert kl._normalise_base("http://127.0.0.1:8025/v1") == "http://127.0.0.1:8025"
    assert kl._normalise_base("http://127.0.0.1:8025/v1/") == "http://127.0.0.1:8025"
    assert kl._normalise_base("http://127.0.0.1:8025") == "http://127.0.0.1:8025"


def test_candidate_bases_includes_local_excludes_cloud(monkeypatch):
    """Only host-local providers are probed; a cloud provider has no ``/slots`` to ask."""
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly",
        lambda: {
            "providers": {
                "local-llama": {"api": "http://172.30.121.130:8025/v1"},
                "openrouter": {"api": "https://openrouter.ai/api/v1"},
                "nvidia-nim": {"api": "https://integrate.api.nvidia.com/v1"},
            }
        },
    )
    assert kl._candidate_bases() == ["http://172.30.121.130:8025"]


def test_candidate_bases_env_override_wins(monkeypatch):
    """``HERMES_KANBAN_LLM_BASE_URLS`` probes first and de-duplicates against config."""
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: {"providers": {}})
    monkeypatch.setenv("HERMES_KANBAN_LLM_BASE_URLS", "http://127.0.0.1:9/v1, http://127.0.0.1:9")
    assert kl._candidate_bases() == ["http://127.0.0.1:9"]


def test_local_llm_busy_true_when_loaded_model_is_processing(monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_LLM_BASE_URLS", "http://127.0.0.1:8025/v1")
    _route_get_json(monkeypatch, {
        "/v1/models": {"data": [{"id": "Qwen3.8-27B-Q4-Layer", "status": {"value": "loaded"}}]},
        "/slots": [{"id": 0, "is_processing": True}],
    })
    assert kl.local_llm_busy(use_cache=False) is True
    assert kl.llm_processing_veto() is True


def test_local_llm_busy_false_when_loaded_model_is_idle(monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_LLM_BASE_URLS", "http://127.0.0.1:8025/v1")
    _route_get_json(monkeypatch, {
        "/v1/models": {"data": [{"id": "Qwen3.8-27B-Q4-Layer", "status": {"value": "loaded"}}]},
        "/slots": [{"id": 0, "is_processing": False}],
    })
    assert kl.local_llm_busy(use_cache=False) is False
    assert kl.llm_processing_veto() is False


def test_local_llm_busy_false_when_nothing_loaded(monkeypatch):
    """A reachable router with no loaded model cannot be generating for anyone."""
    monkeypatch.setenv("HERMES_KANBAN_LLM_BASE_URLS", "http://127.0.0.1:8025/v1")
    _route_get_json(monkeypatch, {
        "/v1/models": {"data": [{"id": "Qwen3.8-27B-Q4-Layer", "status": {"value": "unloaded"}}]},
    })
    assert kl.local_llm_busy(use_cache=False) is False


def test_local_llm_busy_none_when_slots_unreadable(monkeypatch):
    """An unreadable ``/slots`` must not be mistaken for an idle model — that would mis-kill."""
    monkeypatch.setenv("HERMES_KANBAN_LLM_BASE_URLS", "http://127.0.0.1:8025/v1")
    _route_get_json(monkeypatch, {
        "/v1/models": {"data": [{"id": "Qwen3.8-27B-Q4-Layer", "status": {"value": "loaded"}}]},
        "/slots": OSError("connection refused"),
    })
    assert kl.local_llm_busy(use_cache=False) is None
    assert kl.llm_processing_veto() is False


def test_local_llm_busy_none_without_local_provider(monkeypatch):
    """No local provider configured means "nothing to ask", so callers keep the old rule."""
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: {"providers": {}})
    assert kl.local_llm_busy(use_cache=False) is None
    assert kl.llm_processing_veto() is False


def test_gate_enabled_env_overrides_config(monkeypatch):
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly", lambda: {"kanban": {"llm_idle_gate": True}}
    )
    assert kl.gate_enabled() is True
    monkeypatch.setenv("HERMES_KANBAN_LLM_IDLE_GATE", "0")
    assert kl.gate_enabled() is False
    monkeypatch.setenv("HERMES_KANBAN_LLM_IDLE_GATE", "1")
    assert kl.gate_enabled() is True


def test_gate_enabled_config_false_disables(monkeypatch):
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly", lambda: {"kanban": {"llm_idle_gate": False}}
    )
    assert kl.gate_enabled() is False


def test_veto_off_while_gate_disabled_even_if_model_busy(monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_LLM_BASE_URLS", "http://127.0.0.1:8025/v1")
    _route_get_json(monkeypatch, {
        "/v1/models": {"data": [{"id": "m", "status": {"value": "loaded"}}]},
        "/slots": [{"id": 0, "is_processing": True}],
    })
    monkeypatch.setenv("HERMES_KANBAN_LLM_IDLE_GATE", "0")
    assert kl.llm_processing_veto() is False


def test_local_llm_busy_caches_within_ttl(monkeypatch):
    """One tick evaluates several stale rows; the probe must not run per row."""
    monkeypatch.setenv("HERMES_KANBAN_LLM_BASE_URLS", "http://127.0.0.1:8025/v1")
    calls = {"n": 0}

    def fake(url, headers, timeout):
        calls["n"] += 1
        if "/v1/models" in url:
            return {"data": [{"id": "m", "status": {"value": "loaded"}}]}
        return [{"id": 0, "is_processing": False}]

    monkeypatch.setattr(kl, "_get_json", fake)
    assert kl.local_llm_busy() is False
    first = calls["n"]
    assert kl.local_llm_busy() is False
    assert calls["n"] == first
