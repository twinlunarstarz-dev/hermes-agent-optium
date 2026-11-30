"""Behavioral regression tests for the per-tool-round compression attempt cap.

The pre-API pressure gate, the overflow/413 error handlers, and the post-tool
compaction gate all share ``compression_attempts`` as a backstop bounded by the
resolved ``compression.max_attempts`` cap (default 3). The budget is scoped to a
single tool round: each completed tool round starts a fresh budget, so compaction
keeps pace with a growing tool loop instead of going dark after the first passes.

These tests drive ``run_conversation()`` through real tool iterations with a
compressor that always demands compression and assert ``_compress_context``
fires at most ``max_compression_attempts`` times per tool round — no source
inspection, only observable behavior.
"""

from __future__ import annotations

import json
from collections import Counter
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from run_agent import AIAgent


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _tool_call(i: int):
    return SimpleNamespace(
        id=f"call_{i}",
        type="function",
        function=SimpleNamespace(name="web_search", arguments='{"query": "x"}'),
    )


def _tool_response(i: int):
    msg = SimpleNamespace(
        content=None,
        reasoning_content=None,
        reasoning=None,
        tool_calls=[_tool_call(i)],
    )
    choice = SimpleNamespace(message=msg, finish_reason="tool_calls")
    return SimpleNamespace(choices=[choice], model="test/model", usage=None)


def _stop_response():
    msg = SimpleNamespace(
        content="done",
        reasoning_content=None,
        reasoning=None,
        tool_calls=None,
    )
    choice = SimpleNamespace(message=msg, finish_reason="stop")
    return SimpleNamespace(choices=[choice], model="test/model", usage=None)


def _make_tool_defs(*names: str) -> list:
    return [
        {
            "type": "function",
            "function": {
                "name": n,
                "description": f"{n} tool",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        for n in names
    ]


def _pressured_compressor() -> MagicMock:
    """A compressor that always reports context pressure after tools run.

    ``should_defer_preflight_to_real_usage`` returns True so the turn-start
    preflight and the pre-API pressure gate stand down — isolating the
    post-tool gate as the only compression site under test.
    """
    compressor = MagicMock()
    compressor.protect_first_n = 3
    compressor.protect_last_n = 20
    compressor.threshold_tokens = 10_000
    compressor.context_length = 200_000
    compressor.last_prompt_tokens = 150_000
    compressor.awaiting_real_usage_after_compression = False
    compressor.should_compress.return_value = True
    compressor.should_defer_preflight_to_real_usage.return_value = True
    compressor.get_active_compression_failure_cooldown.return_value = None
    return compressor


@pytest.fixture()
def agent():
    with (
        patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs("web_search")),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        a = AIAgent(
            api_key="test-key-1234567890",
            base_url="https://openrouter.ai/api/v1",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            max_iterations=10,
        )
    a.client = MagicMock()
    a._cached_system_prompt = "You are helpful."
    a._use_prompt_caching = False
    a._disable_streaming = True
    a.tool_delay = 0
    a.save_trajectories = False
    a.compression_enabled = True
    a.context_compressor = _pressured_compressor()
    return a


def _run_tool_loop(agent, n_tool_iterations: int):
    """Drive one turn: ``n_tool_iterations`` tool calls, then a stop.

    Returns ``(result, compress_calls)`` where each entry is ``(round, message_count)``.
    ``round`` counts the model responses received before the compaction: 0 is turn start,
    and k is the post-tool gate after the k-th tool round or a pre-API pass before the next
    request. Entries therefore group compactions by the tool round that owns them.
    """
    responses = [_tool_response(i) for i in range(n_tool_iterations)]
    responses.append(_stop_response())
    create = agent.client.chat.completions.create
    base = create.call_count
    create.side_effect = responses

    compress_calls = []

    def _fake_compress(messages, system_message, **_kwargs):
        compress_calls.append((create.call_count - base, len(messages)))
        return messages, "compressed prompt"

    with (
        patch.object(agent, "_compress_context", side_effect=_fake_compress),
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
        patch(
            "tools.calls.handle_function_call",
            lambda name, args, task_id=None, **kwargs: json.dumps({"ok": True}),
        ),
    ):
        result = agent.run_conversation("do a lot of tool work")

    return result, compress_calls


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestPostToolCompressionAttemptCap:
    def test_post_tool_gate_waits_for_usage_after_native_checkpoint(self, agent):
        agent.context_compressor.awaiting_real_usage_after_compression = True

        result, compress_calls = _run_tool_loop(agent, n_tool_iterations=1)

        assert result["completed"] is True
        assert compress_calls == []

    def test_post_tool_compression_runs_once_per_tool_round_under_pressure(self, agent):
        """7 tool iterations under constant pressure → one post-tool compaction per round.

        Pre-API preflight stands down (deferred), so only the post-tool gate compacts. Each
        completed tool round opens its own budget and that gate fires once per round.
        """
        result, compress_calls = _run_tool_loop(agent, n_tool_iterations=7)

        assert result["completed"] is True
        assert [rnd for rnd, _ in compress_calls] == list(range(1, 8)), compress_calls

    def test_pre_api_and_post_tool_share_one_budget_per_tool_round(self, agent):
        """Pre-API and post-tool passes draw from one budget per tool round.

        Deferral is off, so both gates want to compact on every round. Each round may spend
        at most the cap across both gates, and the next tool round starts with a fresh
        budget instead of inheriting the spent one.
        """
        agent.context_compressor.should_defer_preflight_to_real_usage.return_value = False
        cap = agent.max_compression_attempts
        result, compress_calls = _run_tool_loop(agent, n_tool_iterations=7)

        assert result["completed"] is True
        per_round = Counter(rnd for rnd, _ in compress_calls)
        assert set(range(1, 8)) <= set(per_round), per_round
        assert all(per_round[rnd] == cap for rnd in range(1, 8)), per_round

    def test_cap_is_per_turn_not_per_session(self, agent):
        """A fresh turn gets a fresh attempt budget; each tool round compacts once here."""
        _result, first = _run_tool_loop(agent, n_tool_iterations=5)
        agent.client.chat.completions.create.side_effect = None
        _result, second = _run_tool_loop(agent, n_tool_iterations=5)

        assert [rnd for rnd, _ in first] == [1, 2, 3, 4, 5]
        assert [rnd for rnd, _ in second] == [1, 2, 3, 4, 5]
