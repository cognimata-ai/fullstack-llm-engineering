"""Grader for Exercise 05.

No model, no network, no randomness. Sixty recorded turns and a price table,
which is why this runs in milliseconds and gives the same verdict everywhere.

Several tests are named after the specific mistake they catch. The last class
is the one worth reading twice: it checks that you noticed trimming and caching
pull against each other.
"""

from __future__ import annotations

import pytest
from fixtures import (
    BUDGET,
    CONDITIONAL_PREFIX,
    DATED_PREFIX,
    SESSION_ID_PREFIX,
    STABLE_PREFIX,
    SYSTEM,
    TOOLS,
    UNSORTED_PREFIX,
    WINDOW,
    CannotFit,
    load_session,
    session_with_tools,
    unstable_tools,
)

from fsllm.providers.base import check_tool_turns
from fsllm.types import Message

SESSION = load_session()


def codes(findings) -> set[str]:
    return {f.code for f in findings}


def chat(turns: int, size: int = 400) -> list[Message]:
    out: list[Message] = []
    for index in range(turns):
        out.append(Message("user", f"q{index} " + "x" * size))
        out.append(Message("assistant", f"a{index} " + "y" * size))
    return out


# --- measure ----------------------------------------------------------------


class TestMeasure:
    def test_counts_the_conversation(self, pf) -> None:
        assert pf.measure(SESSION) > 0

    def test_counts_the_system_prompt(self, pf) -> None:
        """It is sent on every turn and it is not in `messages`."""
        assert pf.measure(SESSION, system=SYSTEM) > pf.measure(SESSION)

    def test_counts_the_tool_definitions(self, pf) -> None:
        """Part 04: tools are re-sent every request, not registered once."""
        assert pf.measure(SESSION, tools=TOOLS) > pf.measure(SESSION)

    def test_the_session_really_does_overflow(self, pf) -> None:
        """If this ever fits, the exercise demonstrates nothing."""
        assert pf.measure(SESSION, system=SYSTEM, tools=TOOLS) > BUDGET

    def test_an_empty_conversation_is_not_a_crash(self, pf) -> None:
        assert pf.measure([]) >= 0


# --- legal_cuts -------------------------------------------------------------


class TestLegalCuts:
    def test_the_ends_are_always_legal(self, pf) -> None:
        turns = session_with_tools()
        legal = pf.legal_cuts(turns)
        assert 0 in legal and len(turns) in legal

    def test_a_cut_that_orphans_a_tool_result_is_illegal(self, pf) -> None:
        """Cutting at 2 keeps the result and drops the call that issued it."""
        assert 2 not in pf.legal_cuts(session_with_tools())

    def test_a_cut_after_the_pair_is_legal(self, pf) -> None:
        assert 3 in pf.legal_cuts(session_with_tools())

    def test_a_conversation_with_no_tools_cuts_anywhere(self, pf) -> None:
        turns = chat(3)
        assert pf.legal_cuts(turns) == set(range(len(turns) + 1))


# --- plan_trim --------------------------------------------------------------


class TestPlanTrim:
    def test_a_session_that_fits_is_left_alone(self, pf) -> None:
        plan = pf.plan_trim(chat(2), budget=BUDGET)
        assert plan.dropped == []
        assert plan.keep == chat(2)

    def test_the_real_session_is_brought_inside_budget(self, pf) -> None:
        plan = pf.plan_trim(SESSION, system=SYSTEM, tools=TOOLS)
        assert plan.tokens <= BUDGET

    def test_the_opening_survives(self, pf) -> None:
        """The order id is in turn 3 and is never repeated."""
        plan = pf.plan_trim(SESSION, system=SYSTEM, tools=TOOLS, keep_first=4)
        assert plan.keep[:4] == SESSION[:4]
        assert any("ORD-4417" in m.content for m in plan.keep)

    def test_the_recent_turns_survive(self, pf) -> None:
        plan = pf.plan_trim(SESSION, system=SYSTEM, tools=TOOLS, keep_last=6)
        assert plan.keep[-6:] == SESSION[-6:]

    def test_takes_the_smallest_cut_that_works(self, pf) -> None:
        """The bug this exists for.

        Growing the cut from the largest allowed and returning the first fit
        also terminates, and throws away fifty turns to save two thousand
        tokens. It shipped in the reference implementation and was caught by
        running it rather than by reading it.
        """
        plan = pf.plan_trim(SESSION, system=SYSTEM, tools=TOOLS)
        start, end = plan.cut_at
        assert end - start == len(plan.dropped)
        # One turn less must not fit, or the cut was not minimal.
        smaller = [*SESSION[:start], *SESSION[end - 1 :]]
        assert pf.measure(smaller, system=SYSTEM, tools=TOOLS) > BUDGET

    def test_it_does_not_gut_the_conversation(self, pf) -> None:
        plan = pf.plan_trim(SESSION, system=SYSTEM, tools=TOOLS)
        assert len(plan.dropped) < len(SESSION) // 2

    def test_dropped_turns_are_handed_back(self, pf) -> None:
        plan = pf.plan_trim(SESSION, system=SYSTEM, tools=TOOLS)
        assert plan.dropped == SESSION[plan.cut_at[0] : plan.cut_at[1]]

    def test_the_result_never_orphans_a_tool_result(self, pf) -> None:
        long_tools = session_with_tools() * 6
        plan = pf.plan_trim(long_tools, budget=2000, keep_first=1, keep_last=2)
        check_tool_turns(plan.keep)

    def test_refuses_when_the_protected_turns_alone_are_too_big(self, pf) -> None:
        with pytest.raises(CannotFit):
            pf.plan_trim(chat(4, size=8000), budget=1000, keep_first=2, keep_last=6)


# --- audit_prefix -----------------------------------------------------------


class TestAuditPrefix:
    def test_a_stable_prefix_is_clean(self, pf) -> None:
        """An audit that always complains gets switched off."""
        assert pf.audit_prefix(STABLE_PREFIX) == []

    def test_flags_a_date(self, pf) -> None:
        assert pf.VOLATILE_DATE in codes(pf.audit_prefix(DATED_PREFIX))

    def test_flags_a_session_id(self, pf) -> None:
        """Every request becomes its own prefix; the hit rate is exactly zero."""
        assert pf.VOLATILE_ID in codes(pf.audit_prefix(SESSION_ID_PREFIX))

    def test_flags_unsorted_json(self, pf) -> None:
        assert pf.UNSORTED_JSON in codes(pf.audit_prefix(UNSORTED_PREFIX))

    def test_does_not_flag_sorted_json(self, pf) -> None:
        import json

        prefix = STABLE_PREFIX + "\n" + json.dumps({"a": 1, "b": 2}, sort_keys=True)
        assert pf.UNSORTED_JSON not in codes(pf.audit_prefix(prefix))

    def test_flags_a_conditional_section(self, pf) -> None:
        assert pf.CONDITIONAL_SECTION in codes(pf.audit_prefix(CONDITIONAL_PREFIX))

    def test_flags_unsorted_tools(self, pf) -> None:
        """Tools render at position 0, so their order invalidates everything."""
        assert pf.UNSTABLE_TOOL_ORDER in codes(pf.audit_prefix(STABLE_PREFIX, unstable_tools()))

    def test_does_not_flag_sorted_tools(self, pf) -> None:
        ordered = sorted(unstable_tools(), key=lambda t: t.name)
        assert pf.UNSTABLE_TOOL_ORDER not in codes(pf.audit_prefix(STABLE_PREFIX, ordered))

    def test_finds_more_than_one_problem_at_a_time(self, pf) -> None:
        both = "Today is 2026-08-23. " + SESSION_ID_PREFIX
        assert {pf.VOLATILE_DATE, pf.VOLATILE_ID} <= codes(pf.audit_prefix(both))


# --- cache_verdict ----------------------------------------------------------


class TestCacheVerdict:
    def test_a_short_prefix_will_not_cache_at_all(self, pf) -> None:
        """Below the minimum the marker is ignored with no error."""
        verdict = pf.cache_verdict(200, calls=100)
        assert verdict.worth_it is False
        assert "minimum" in verdict.reason

    def test_the_minimum_is_per_model(self, pf) -> None:
        """512 on Opus 5, 4096 on Haiku 4.5 -- and not monotonic by generation."""
        assert pf.cache_verdict(600, model="claude-opus-5", calls=10).worth_it is True
        assert pf.cache_verdict(600, model="claude-haiku-4-5", calls=10).worth_it is False

    def test_one_call_never_pays(self, pf) -> None:
        assert pf.cache_verdict(12_000, calls=1).worth_it is False

    def test_two_calls_pay_at_five_minutes(self, pf) -> None:
        assert pf.cache_verdict(12_000, calls=2, ttl="5m").worth_it is True

    def test_two_calls_do_not_pay_at_an_hour(self, pf) -> None:
        """The 1h write costs 2x, so break-even moves from two calls to three."""
        assert pf.cache_verdict(12_000, calls=2, ttl="1h").worth_it is False
        assert pf.cache_verdict(12_000, calls=3, ttl="1h").worth_it is True

    def test_reports_the_break_even(self, pf) -> None:
        assert pf.cache_verdict(12_000, calls=1, ttl="5m").break_even_calls == 2
        assert pf.cache_verdict(12_000, calls=1, ttl="1h").break_even_calls == 3

    def test_savings_grow_with_calls(self, pf) -> None:
        assert (
            pf.cache_verdict(12_000, calls=50).saved_usd
            > pf.cache_verdict(12_000, calls=10).saved_usd
        )

    def test_the_savings_arithmetic_is_right(self, pf) -> None:
        """10 calls, 12k prefix, Opus 5 at $5/MTok in, 1.25x write, 0.1x read."""
        verdict = pf.cache_verdict(12_000, calls=10, ttl="5m")
        uncached = 10 * 12_000 * 5.00 / 1_000_000
        cached = (12_000 * 6.25 + 9 * 12_000 * 0.50) / 1_000_000
        assert verdict.saved_usd == pytest.approx(uncached - cached, rel=1e-6)

    def test_the_reason_is_a_sentence_not_a_code(self, pf) -> None:
        for verdict in (
            pf.cache_verdict(200, calls=10),
            pf.cache_verdict(12_000, calls=1),
            pf.cache_verdict(12_000, calls=10),
        ):
            assert len(verdict.reason.split()) >= 6


# --- the two halves, together -----------------------------------------------


class TestTheyPullAgainstEachOther:
    """Trimming keeps you inside the window. Caching keeps you inside the
    budget. Trimming from the front destroys the cache, because the cache is a
    prefix match -- so doing both naively is worse than doing either."""

    def test_the_system_prompt_is_never_what_gets_trimmed(self, pf) -> None:
        """It is the most valuable thing to cache and the cheapest to keep."""
        plan = pf.plan_trim(SESSION, system=SYSTEM, tools=TOOLS)
        assert all(m.role != "system" for m in plan.dropped)

    def test_trimming_shrinks_the_cacheable_prefix(self, pf) -> None:
        """The point.

        After a trim the conversation prefix is different from byte one of the
        cut onward, so everything cached after it is gone. Trimming rarely and
        in large steps is cheaper than trimming every turn -- which is why
        `plan_trim` takes the smallest cut that *works*, not the smallest
        possible one every single turn.
        """
        plan = pf.plan_trim(SESSION, system=SYSTEM, tools=TOOLS)
        before = pf.measure(SESSION, system=SYSTEM, tools=TOOLS)
        assert plan.tokens < before
        assert plan.cut_at[0] > 0  # the cut is not at the very front

    def test_a_trimmed_session_may_stop_being_worth_caching(self, pf) -> None:
        plan = pf.plan_trim(SESSION, system=SYSTEM, tools=TOOLS)
        # The system prompt alone is well under any model's minimum.
        assert pf.cache_verdict(pf.measure([], system=SYSTEM), calls=20).worth_it is False
        # The conversation that survives is what makes a prefix worth caching.
        assert plan.tokens > pf.measure([], system=SYSTEM)


@pytest.mark.parametrize(
    "name", ["measure", "legal_cuts", "plan_trim", "audit_prefix", "cache_verdict"]
)
def test_nothing_is_left_unimplemented(pf, name: str) -> None:
    import inspect

    assert "NotImplementedError" not in inspect.getsource(getattr(pf, name)), f"{name} is a stub"


def test_the_session_is_the_one_the_chapter_measures() -> None:
    """Guards the numbers above against a fixture edit."""
    assert len(SESSION) == 60
    assert WINDOW - 1024 == BUDGET
    assert any("ORD-4417" in m.content for m in SESSION[:6])
    assert any("callback" in m.content for m in SESSION[20:45])
