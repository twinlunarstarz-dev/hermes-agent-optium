"""Unit tests for ``agent.turn_context_compaction`` (turn-start compaction extracted
from ``build_turn_context``)."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agent.turn_context_compaction import (
    CompactionOutcome,
    _codex_native_auto_compaction,
    idle_compaction_admission,
    run_turn_start_compaction,
)

def _agent(**kw):
    compressor = SimpleNamespace(
        protect_first_n=3, protect_last_n=3, threshold_tokens=1_000, context_length=8_000,
        summary_target_ratio=0.5,
    )
    base = dict(
        compression_enabled=False, context_compressor=compressor, session_id="s1",
        model="m", _clear_context_overflow_warn=MagicMock(),
    )
    base.update(kw)
    return SimpleNamespace(**base)

def test_codex_native_auto_compaction_gate():
    assert _codex_native_auto_compaction(
        SimpleNamespace(api_mode="codex_app_server", codex_app_server_auto_compaction="native")
    )
    assert _codex_native_auto_compaction(
        SimpleNamespace(api_mode="codex_app_server", codex_app_server_auto_compaction="OFF")
    )
    assert not _codex_native_auto_compaction(
        SimpleNamespace(api_mode="codex_app_server", codex_app_server_auto_compaction="hermes")
    )
    assert not _codex_native_auto_compaction(SimpleNamespace(api_mode="chat_completions"))

def test_disabled_compression_rearms_overflow_warn_when_under_window():
    agent = _agent()
    msgs = [{"role": "user", "content": "hi"}]
    out = run_turn_start_compaction(
        agent, messages=msgs, system_message=None, active_system_prompt="sys",
        conversation_history=None, current_turn_user_idx=0, user_message="hi",
        effective_task_id="t",
    )
    assert isinstance(out, CompactionOutcome)
    assert out.messages is msgs and out.current_turn_user_idx == 0
    assert out.compressed is False and out.blocked is False
    agent._clear_context_overflow_warn.assert_called_once()
    assert agent._turn_received_provider_response is False
    assert agent._turn_preflight_display_snapshot is None


def test_idle_admission_reads_summary_target_ratio_tolerantly():
    """Regression: ``summary_target_ratio`` is a built-in ``ContextCompressor`` knob that
    the ``ContextEngine`` contract never declared, so a plugin engine (``lcm``) carries no
    such attribute. Reading it unguarded raised ``AttributeError`` out of
    ``build_turn_context``, which the gateway surfaces as "Something went wrong and I
    couldn't finish this reply" on every idle resume — and again from the background
    cache-expiry pass (``gateway.run_watchers_idle.idle_admitted``)."""

    def _admit(compressor):
        agent = SimpleNamespace(
            context_compressor=compressor, compression_enabled=True,
            compression_idle_compact_after_seconds=1_600, session_id="s1",
        )
        with patch("agent.turn_context._preflight_request_tokens", return_value=100_000):
            return idle_compaction_admission(
                agent, [{"role": "user", "content": "hi"}], "sys", 3_600.0
            )

    # No ratio at all (a plugin engine): the built-in default keeps the anti-thrash floor real.
    admitted = _admit(SimpleNamespace(threshold_tokens=1_000, context_length=8_000))
    assert admitted is not None
    assert admitted.tokens == 100_000
    assert 0 < admitted.floor_tokens < admitted.tokens

    # An engine that does declare its own ratio still wins over the fallback.
    admitted = _admit(SimpleNamespace(threshold_tokens=1_000, summary_target_ratio=0.5))
    assert admitted is not None
    assert admitted.floor_tokens == 500
