"""Fitting a conversation into a window smaller than the conversation."""

from __future__ import annotations

import pytest

from fsllm import ContextPolicy, fit, would_overflow
from fsllm.context import _cut_points
from fsllm.errors import ConfigError
from fsllm.tokens import estimate
from fsllm.types import Message, ToolCall, tool_result


def chat(turns: int, size: int = 400) -> list[Message]:
    out: list[Message] = []
    for index in range(turns):
        out.append(Message("user", f"q{index} " + "x" * size))
        out.append(Message("assistant", f"a{index} " + "y" * size))
    return out


def counter(messages):
    return estimate(messages)


class TestPolicy:
    def test_prompt_budget_leaves_room_for_the_reply(self) -> None:
        assert ContextPolicy(limit_tokens=8192, reserve_output=1024).prompt_budget == 7168

    def test_refuses_a_budget_with_no_room_for_a_prompt(self) -> None:
        with pytest.raises(ConfigError, match="no room"):
            ContextPolicy(limit_tokens=512, reserve_output=1024)

    def test_refuses_keeping_nothing_recent(self) -> None:
        with pytest.raises(ConfigError):
            ContextPolicy(limit_tokens=8192, keep_last=0)


class TestFitting:
    def test_a_short_conversation_is_left_alone(self) -> None:
        turns = chat(2)
        result = fit(turns, ContextPolicy(limit_tokens=8192), counter=counter)
        assert result.messages == turns
        assert result.trimmed is False

    def test_a_long_one_is_trimmed(self) -> None:
        result = fit(chat(30), ContextPolicy(limit_tokens=4096), counter=counter)
        assert result.trimmed is True
        assert result.after <= ContextPolicy(limit_tokens=4096).prompt_budget

    def test_the_opening_turns_survive(self) -> None:
        """Losing them is how a session forgets what it is doing."""
        turns = chat(30)
        result = fit(turns, ContextPolicy(limit_tokens=4096, keep_first=2), counter=counter)
        assert result.messages[:2] == turns[:2]

    def test_the_recent_turns_survive(self) -> None:
        turns = chat(30)
        result = fit(turns, ContextPolicy(limit_tokens=4096, keep_last=6), counter=counter)
        assert result.messages[-6:] == turns[-6:]

    def test_the_middle_is_what_goes(self) -> None:
        turns = chat(30)
        result = fit(turns, ContextPolicy(limit_tokens=4096), counter=counter)
        assert all(d in turns[2:-6] for d in result.dropped)

    def test_takes_the_smallest_cut_that_works(self) -> None:
        """The regression this exists for.

        An earlier version grew the cut from the largest allowed and returned
        the first fit, which threw away 52 of 60 turns to save 2k tokens. The
        cheapest trim that works is the one to take.
        """
        turns = chat(30)
        policy = ContextPolicy(limit_tokens=4096)
        result = fit(turns, policy, counter=counter)
        assert result.after <= policy.prompt_budget
        # One fewer dropped turn must not also fit -- i.e. the cut is minimal.
        one_less = [
            *turns[: policy.keep_first],
            *turns[policy.keep_first + len(result.dropped) - 1 :],
        ]
        assert counter(one_less).tokens > policy.prompt_budget

    def test_dropped_turns_are_handed_back(self) -> None:
        """A dropped turn is only gone if the caller throws it away."""
        result = fit(chat(30), ContextPolicy(limit_tokens=4096), counter=counter)
        assert result.dropped

    def test_reports_what_it_saved(self) -> None:
        result = fit(chat(30), ContextPolicy(limit_tokens=4096), counter=counter)
        assert result.saved > 0
        assert "->" in result.summarise()

    def test_the_system_prompt_counts_against_the_budget(self) -> None:
        turns = chat(6)
        small = fit(turns, ContextPolicy(limit_tokens=3000), system=None, counter=None)
        assert small.trimmed is False
        with_system = would_overflow(turns, ContextPolicy(limit_tokens=3000), system="s" * 8000)
        assert with_system is True

    def test_tools_count_against_the_budget(self) -> None:
        from fsllm import ToolSpec

        spec = ToolSpec(
            name="f",
            description="d" * 12000,
            parameters={"type": "object", "properties": {}},
        )
        policy = ContextPolicy(limit_tokens=2500)
        assert not would_overflow(chat(2), policy)
        assert would_overflow(chat(2), policy, tools=[spec])

    def test_refuses_when_the_protected_turns_alone_are_too_big(self) -> None:
        """Not a trimming problem, and trimming harder cannot fix it."""
        with pytest.raises(ConfigError, match="protected turns"):
            fit(chat(4, size=4000), ContextPolicy(limit_tokens=2048), counter=counter)


class TestToolPairing:
    def _with_tools(self) -> list[Message]:
        call = ToolCall(id="t1", name="lookup", arguments={})
        return [
            Message("user", "q0 " + "x" * 400),
            Message("assistant", "a0 " + "y" * 400),
            Message("user", "look it up " + "x" * 400),
            Message("assistant", "", tool_calls=(call,)),
            tool_result(call, "{}" + "z" * 400),
            Message("assistant", "here you go " + "y" * 400),
            Message("user", "thanks " + "x" * 400),
            Message("assistant", "welcome " + "y" * 400),
        ]

    def test_a_cut_between_a_call_and_its_result_is_illegal(self) -> None:
        legal = _cut_points(self._with_tools())
        assert 4 not in legal  # would keep the tool_result, drop the call

    def test_cutting_after_both_is_legal(self) -> None:
        legal = _cut_points(self._with_tools())
        assert 5 in legal

    def test_fitting_never_orphans_a_tool_result(self) -> None:
        """Part 04: an orphan tool_result is a hard error on the frontier path."""
        from fsllm.providers.base import check_tool_turns

        result = fit(
            self._with_tools(),
            ContextPolicy(limit_tokens=1600, keep_first=1, keep_last=2),
            counter=counter,
        )
        check_tool_turns(result.messages)


class TestCompaction:
    def test_replaces_the_dropped_span_with_a_summary(self) -> None:
        result = fit(
            chat(30),
            ContextPolicy(limit_tokens=4096, compact=True),
            counter=counter,
            summarise=lambda span: f"{len(span)} turns about x",
        )
        assert result.summary is not None
        assert any("summarised" in m.content for m in result.messages)

    def test_the_summary_is_shorter_than_what_it_replaced(self) -> None:
        result = fit(
            chat(30),
            ContextPolicy(limit_tokens=4096, compact=True),
            counter=counter,
            summarise=lambda span: "short",
        )
        assert result.after < result.before

    def test_compaction_needs_a_summariser(self) -> None:
        with pytest.raises(ConfigError, match="summarise"):
            fit(chat(30), ContextPolicy(limit_tokens=4096, compact=True), counter=counter)

    def test_a_short_span_is_dropped_rather_than_summarised(self) -> None:
        """Do not spend a model call compressing two turns."""
        calls: list[int] = []

        def summarise(span):
            calls.append(len(span))
            return "s"

        policy = ContextPolicy(
            limit_tokens=2600, keep_first=1, keep_last=6, compact=True, min_compact_turns=8
        )
        fit(chat(6), policy, counter=counter, summarise=summarise)
        assert all(n >= 8 for n in calls)
