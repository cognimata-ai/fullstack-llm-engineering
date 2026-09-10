"""The loop: what it records, and what stops it.

Every check here drives a scripted model, so a difference between two runs is a
property of the loop rather than of a model that may be a different model next
month. Part 09's rule, one layer up.
"""

from __future__ import annotations

from collections.abc import Sequence

import pytest
from pydantic import BaseModel, Field

from fsllm.agent import (
    AbortToken,
    AgentRun,
    Intervention,
    Limits,
    ReActLoop,
    RunState,
    Tool,
    ToolLoop,
    ToolRegistry,
    ToolResult,
    UnstablePrefix,
    assert_stable,
    prefix_sha,
    price_loop,
    replay,
    scripted,
)
from fsllm.errors import ConfigError
from fsllm.meter import CostMeter
from fsllm.react import Action, system_prompt
from fsllm.tools import ToolSpec
from fsllm.types import Completion, ToolCall, Usage

PRICES = {"SKU-0907": 9.99, "SKU-3383": 19.50}


class LookupArgs(BaseModel):
    sku: str = Field(description="The SKU, e.g. SKU-0907.")


class MultiplyArgs(BaseModel):
    a: float
    b: float


def registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.add(
        "lookup_price",
        "Look up the catalogue price of one SKU.",
        LookupArgs,
        lambda args: str(PRICES[args.sku]),
    )
    reg.add(
        "multiply",
        "Multiply two numbers.",
        MultiplyArgs,
        lambda args: str(round(args.a * args.b, 2)),
    )
    return reg


ROLE = "You are a catalogue assistant."
QUESTION = "What do two of SKU-0907 cost?"
GOOD = [
    Action.call("lookup_price", {"sku": "SKU-0907"}, thought="I need the price."),
    Action.call("multiply", {"a": 9.99, "b": 2}, thought="Now double it."),
    Action.answer_with("19.98", thought="I now know the final answer"),
]


def tool_loop(**kwargs: object) -> ToolLoop:
    return ToolLoop(system=ROLE, registry=registry(), **kwargs)  # type: ignore[arg-type]


def react_loop(dialect: str = "json", **kwargs: object) -> ReActLoop:
    reg = registry()
    system = ROLE + "\n\n" + system_prompt(reg.specs(), dialect=dialect)  # type: ignore[arg-type]
    return ReActLoop(system=system, registry=reg, dialect=dialect, **kwargs)  # type: ignore[arg-type]


# --- the registry -------------------------------------------------------------


def test_a_working_tool_reports_ok() -> None:
    result = registry().run(ToolCall("1", "lookup_price", {"sku": "SKU-0907"}))
    assert result.ok
    assert result.content == "9.99"


def test_an_unknown_tool_is_a_failed_result_and_not_an_exception() -> None:
    result = registry().run(ToolCall("1", "delete_everything", {}))
    assert result.ok is False
    assert "lookup_price" in result.content, "the model needs to be told what does exist"


def test_bad_arguments_fail_with_a_detail_the_model_can_act_on() -> None:
    result = registry().run(ToolCall("1", "multiply", {"a": "nine", "b": 2}))
    assert result.ok is False
    assert result.error == "invalid arguments"
    assert "retry_hint" in result.content


def test_undecodable_arguments_are_distinguished_from_invalid_ones() -> None:
    call = ToolCall("1", "multiply", {}, raw_arguments="{'a': 1,")
    result = registry().run(call)
    assert result.ok is False
    assert result.error == "undecodable arguments"


def test_a_tool_that_raises_fails_the_call_and_not_the_run() -> None:
    result = registry().run(ToolCall("1", "lookup_price", {"sku": "SKU-NOPE"}))
    assert result.ok is False
    assert result.error == "KeyError"


def test_a_failure_still_comes_back_as_content_the_model_can_read() -> None:
    """The half both audited implementations get right. `ok` is the half they lack."""
    for call in (
        ToolCall("1", "nope", {}),
        ToolCall("2", "multiply", {"a": "x", "b": 1}),
        ToolCall("3", "lookup_price", {"sku": "SKU-NOPE"}),
    ):
        result = registry().run(call)
        assert result.content
        assert result.ok is False


def test_truncation_is_announced_in_the_result_rather_than_silent() -> None:
    reg = ToolRegistry(max_result_chars=50)
    reg.add("big", "Return a lot.", LookupArgs, lambda args: "x" * 500)
    result = reg.run(ToolCall("1", "big", {"sku": "any"}))
    assert result.truncated
    assert "truncated" in result.content
    assert len(result.content) < 200


def test_two_tools_cannot_share_a_name() -> None:
    reg = registry()
    with pytest.raises(ConfigError, match="already registered"):
        reg.add("multiply", "again", MultiplyArgs, lambda args: "")


def test_a_signature_ignores_argument_order() -> None:
    reg = registry()
    one = reg.run(ToolCall("1", "multiply", {"a": 1, "b": 2}))
    two = reg.run(ToolCall("2", "multiply", {"b": 2, "a": 1}))
    assert one.signature == two.signature


def test_the_tool_list_comes_back_sorted() -> None:
    assert registry().specs()[0].name == "lookup_price"
    assert registry().names == ("lookup_price", "multiply")


# --- the prefix ---------------------------------------------------------------


def test_the_fingerprint_moves_when_the_system_prompt_does() -> None:
    tools = registry().specs()
    assert prefix_sha("a", tools) != prefix_sha("a ", tools)


def test_the_fingerprint_is_order_sensitive_so_it_can_catch_an_unsorted_list() -> None:
    """Sorting inside the hash would hide the exact defect the hash is for."""
    tools = registry().specs()
    assert prefix_sha("a", tools) != prefix_sha("a", tuple(reversed(tools)))


def test_an_unsorted_tool_list_is_refused_before_the_run_pays_for_it() -> None:
    tools = tuple(reversed(registry().specs()))
    with pytest.raises(UnstablePrefix, match="not sorted"):
        assert_stable("a", tools)


def test_a_sorted_list_is_accepted() -> None:
    assert_stable("a", registry().specs())


def test_a_loop_refuses_an_unsorted_tool_list_at_construction() -> None:
    class Reversed(ToolRegistry):
        def specs(self) -> tuple[ToolSpec, ...]:
            return tuple(reversed(super().specs()))

    reg = Reversed()
    reg.add("lookup_price", "d", LookupArgs, lambda a: "")
    reg.add("multiply", "d", MultiplyArgs, lambda a: "")
    with pytest.raises(UnstablePrefix):
        ToolLoop(system=ROLE, registry=reg)


# --- the bounds ---------------------------------------------------------------


def test_nothing_is_exceeded_at_the_start() -> None:
    assert Limits().exceeded(RunState()) is None


@pytest.mark.parametrize(
    ("state", "reason"),
    [
        (RunState(steps=8), "step_limit"),
        (RunState(tokens=999), "token_limit"),
        (RunState(cost_usd=1.0), "cost_limit"),
        (RunState(tool_errors=3), "tool_errors"),
        (RunState(parse_errors=3), "parse_errors"),
        (RunState(aborted=True), "aborted"),
    ],
)
def test_each_axis_stops_the_run_with_its_own_reason(state: RunState, reason: str) -> None:
    limits = Limits(max_tokens=500, max_usd=0.5)
    breach = limits.exceeded(state)
    assert breach is not None
    assert breach[0] == reason
    assert breach[1], "a stop reason without a detail is half a record"


def test_an_abort_is_reported_ahead_of_anything_else_it_also_crossed() -> None:
    limits = Limits(max_tokens=10)
    breach = limits.exceeded(RunState(steps=99, tokens=99, aborted=True))
    assert breach is not None
    assert breach[0] == "aborted"


def test_a_loop_that_cannot_step_is_refused() -> None:
    with pytest.raises(ConfigError, match="at least 1"):
        Limits(max_steps=0)


# --- the native loop ----------------------------------------------------------


def test_a_run_that_answers_records_why_it_stopped() -> None:
    run = replay(tool_loop(), QUESTION, GOOD)
    assert run.stop == "answer"
    assert run.answered
    assert run.answer == "19.98"
    assert run.tool_calls == 2
    assert run.tools_used() == ("lookup_price", "multiply")


def test_a_run_that_gives_up_is_a_record_and_not_an_exception() -> None:
    """The distinction the pool's loops lack: `None` for both endings."""
    forever = [Action.call("lookup_price", {"sku": "SKU-0907"})] * 6
    run = replay(tool_loop(limits=Limits(max_steps=3)), QUESTION, forever)
    assert run.stop == "step_limit"
    assert run.answered is False
    assert run.answer == ""
    assert len(run.steps) == 3


def test_the_transcript_holds_both_halves_of_every_tool_turn() -> None:
    """A tool result whose call is absent is rejected by both real providers."""
    run = replay(tool_loop(), QUESTION, GOOD)
    roles = [m.role for m in run.messages]
    assert roles == ["user", "assistant", "tool", "assistant", "tool", "assistant"]
    ids = [m.tool_call_id for m in run.messages if m.role == "tool"]
    issued = [c.id for m in run.messages for c in m.tool_calls]
    assert set(ids) == set(issued)


def test_repeated_tool_calls_are_counted_and_not_acted_on() -> None:
    """Part 13 makes it visible. Part 15 decides what it means."""
    same = [Action.call("lookup_price", {"sku": "SKU-0907"})] * 4
    run = replay(tool_loop(limits=Limits(max_steps=4)), QUESTION, same)
    assert run.repeats == 3
    assert run.stop == "step_limit", "the repeat counter must not stop the run here"


def test_a_repeat_outside_the_window_is_not_a_repeat() -> None:
    turns = [
        Action.call("lookup_price", {"sku": "SKU-0907"}),
        Action.call("lookup_price", {"sku": "SKU-3383"}),
        Action.call("lookup_price", {"sku": "SKU-0907"}),
    ]
    wide = replay(tool_loop(limits=Limits(max_steps=3, repeat_window=4)), QUESTION, turns)
    narrow = replay(tool_loop(limits=Limits(max_steps=3, repeat_window=1)), QUESTION, turns)
    assert wide.repeats == 1
    assert narrow.repeats == 0


def test_failing_tools_stop_the_run_before_it_retries_forever() -> None:
    """A misconfigured tool fails identically forever, and the model keeps trying."""
    broken = [Action.call("lookup_price", {"sku": "SKU-NOPE"})] * 6
    run = replay(tool_loop(limits=Limits(max_steps=6, max_tool_errors=2)), QUESTION, broken)
    assert run.stop == "tool_errors"
    assert run.tool_errors == 2


def test_an_abort_ends_the_run_at_the_next_step_with_the_reason_given() -> None:
    token = AbortToken()
    token.abort("the user pressed ctrl-c")
    loop = ToolLoop(system=ROLE, registry=registry(), provider=scripted(GOOD))
    run = loop.run(QUESTION, abort=token)
    assert run.stop == "aborted"
    assert run.detail == "the user pressed ctrl-c"
    assert run.steps == ()


def test_a_budget_breach_returns_the_partial_run_rather_than_raising() -> None:
    """The gate is inside llm_call and prices the call before it is sent.

    Catching it here is what turns an exception thrown from inside a loop into a
    record that still says what the run had done when the money ran out.
    """
    meter = CostMeter(limit_usd=0.01)
    meter.record(
        Completion(
            text="",
            model="claude-opus-5",
            provider="fake",
            path="frontier",
            usage=Usage(),
            cost_usd=0.0099,
            latency_s=0.0,
        )
    )
    loop = ToolLoop(
        system=ROLE,
        registry=registry(),
        path="frontier",
        model="claude-opus-5",
        meter=meter,
        provider=scripted(GOOD),
    )
    run = loop.run(QUESTION)
    assert run.stop == "cost_limit"
    assert "budget" in run.detail


def test_the_token_cap_stops_the_run() -> None:
    run = replay(tool_loop(limits=Limits(max_steps=9, max_tokens=1)), QUESTION, GOOD)
    assert run.stop == "token_limit"
    assert len(run.steps) == 1, "checked before a step, so it is crossed by one"


# --- the text loop ------------------------------------------------------------


def test_a_text_loop_without_the_format_block_is_refused() -> None:
    with pytest.raises(ConfigError, match="carries no"):
        ReActLoop(system=ROLE, registry=registry(), dialect="json")


def test_a_text_loop_reaches_the_same_answer_on_the_same_script() -> None:
    """The honest null: on a question nothing collides with, the dialects agree."""
    native = replay(tool_loop(), QUESTION, GOOD)
    text = replay(react_loop(), QUESTION, GOOD)
    assert text.answer == native.answer
    assert text.tools_used() == native.tools_used()


def test_the_tool_result_goes_back_as_prose_in_the_same_channel() -> None:
    """One line, and the whole difference between the two designs."""
    run = replay(react_loop(), QUESTION, GOOD)
    observations = [m for m in run.messages if m.role == "user" and "Observation:" in m.content]
    assert len(observations) == 2
    assert all(m.role != "tool" for m in run.messages)


INVENTED = (
    'Thought: I can work this out.\nAction:\n```\n{"action": "lookup_price", '
    '"action_input": {"sku": "SKU-0907"}}\n```\nObservation: 4.00\n'
    "Thought: I now know the final answer\nFinal Answer: 8.00"
)
"""One turn in which the model wrote the tool result it was supposed to wait for."""


def test_the_loop_cuts_a_fabricated_observation_and_records_that_it_did() -> None:
    """A provider was *asked* to stop. Asking is not the same as it having happened."""
    run = replay(react_loop(), QUESTION, [INVENTED, Action.answer_with("19.98")])
    assert run.steps[0].fabricated
    assert run.steps[0].calls, "cutting at the marker leaves the real action intact"
    assert run.answer == "19.98"


def test_the_cut_reaches_the_transcript_and_not_only_the_parser() -> None:
    """The regression for a defect the worked example found by being run.

    A loop that truncates the reply it *parses* and then writes the full reply
    back into the conversation has performed the check and kept the thing it was
    checking for. The invented observation has to be gone from the messages, not
    just from the parse.
    """
    run = replay(react_loop(), QUESTION, [INVENTED, Action.answer_with("19.98")])
    assistant = next(m for m in run.messages if m.role == "assistant")
    assert "Observation:" not in assistant.content
    assert "8.00" not in assistant.content, "the premature answer went with it"


def test_trusting_the_stop_sequence_leaves_the_invented_result_in_the_transcript() -> None:
    """The quietest failure in this part.

    The tool is still called, so the run does not look broken. But the model's
    own invented observation is now in the conversation, one line above the real
    one, in the same channel and the same shape -- and nothing downstream can
    tell which of the two a later answer was drawn from.
    """
    run = replay(react_loop(trust_stop=True), QUESTION, [INVENTED, Action.answer_with("19.98")])
    assert run.fabricated == 0, "nothing was cut, so nothing was noticed"
    assistant = next(m for m in run.messages if m.role == "assistant")
    assert "Observation: 4.00" in assistant.content, "the model wrote its own result"
    observed = [m.role for m in run.messages if "Observation:" in m.content]
    assert observed == ["assistant", "user"], "one invented, one real, back to back"


def test_a_model_can_answer_without_calling_anything_and_the_count_is_the_tell() -> None:
    """True of every loop here, native included. Only `tool_calls` says so."""
    guess = "Thought: I think it is about four pounds.\nFinal Answer: 8.00"
    run = replay(react_loop(), QUESTION, [guess])
    assert run.stop == "answer"
    assert run.answer == "8.00"
    assert run.tool_calls == 0


def test_a_native_transcript_cannot_carry_a_tool_result_nobody_asked_for() -> None:
    """The one thing the text dialect cannot promise, and this is why.

    A tool result needs the id of the call it answers. A model can write the
    word "Observation" but it cannot mint an id the loop issued, so a fabricated
    result is not representable rather than merely detectable -- Part 10's rule
    about making the mistake unrepresentable instead of testing for it.
    """
    from fsllm.providers.base import check_tool_turns
    from fsllm.types import Message, tool_result

    forged = [Message("assistant", "I looked it up."), tool_result("never-issued", "4.00")]
    with pytest.raises(ConfigError, match="never made"):
        check_tool_turns(forged)


def test_an_unparseable_reply_is_counted_and_the_model_is_told_why() -> None:
    run = replay(react_loop(limits=Limits(max_steps=5, max_parse_errors=2)), QUESTION, ["nope"] * 5)
    assert run.stop == "parse_errors"
    assert run.parse_errors == 2
    assert any("could not be read" in m.content for m in run.messages)


def test_the_bracket_dialect_binds_its_slot_to_the_tools_own_schema() -> None:
    turns = [Action.call("lookup_price", {"sku": "SKU-0907"}), Action.answer_with("9.99")]
    run = replay(react_loop("bracket"), QUESTION, turns)
    assert run.answer == "9.99"
    assert run.steps[0].results[0].ok
    assert run.steps[0].results[0].arguments == {"sku": "SKU-0907"}


def test_the_bracket_dialect_cannot_call_a_two_argument_tool_at_all() -> None:
    """Not a parser bug. The grammar sent one value for two parameters."""
    run = replay(react_loop("bracket"), QUESTION, ["Action: multiply[9.99]"])
    assert run.steps[0].results[0].ok is False
    assert run.steps[0].results[0].error == "invalid arguments"


def test_a_dialect_the_loop_does_not_speak_is_refused() -> None:
    with pytest.raises(ConfigError, match="bracket"):
        ReActLoop(system=ROLE + " Action:", registry=registry(), dialect="native")


# --- scripting ----------------------------------------------------------------


def test_a_script_that_runs_out_does_not_hang_or_raise() -> None:
    run = replay(tool_loop(limits=Limits(max_steps=4)), QUESTION, GOOD[:1])
    assert run.stop == "answer"
    assert len(run.steps) == 2, "one scripted call, then the fake's canned reply"


def test_the_same_script_drives_both_loop_kinds() -> None:
    assert scripted(GOOD, dialect=None).name == "fake"
    assert scripted(GOOD, dialect="json").name == "fake"


# --- the record ---------------------------------------------------------------


def test_the_summary_names_the_stop_reason_and_the_spend() -> None:
    run = replay(tool_loop(), QUESTION, GOOD)
    assert "answer" in run.summary()
    assert "tool call" in run.summary()


def test_the_transcript_shows_what_was_run_and_what_came_back() -> None:
    run = replay(tool_loop(), QUESTION, GOOD)
    text = run.transcript()
    assert "lookup_price" in text
    assert "9.99" in text
    assert QUESTION in text


def test_an_empty_run_still_answers_every_question_asked_of_it() -> None:
    run = AgentRun(answer="", stop="aborted")
    assert run.tool_calls == 0
    assert run.tool_errors == 0
    assert run.repeats == 0
    assert run.answered is False
    assert run.summary()


# --- what the loop costs ------------------------------------------------------


PROMPTS = [1200, 1600, 2100, 2700, 3400, 4200]
OUTPUTS = [80] * 6


def test_a_run_is_priced_four_ways_over_one_trajectory() -> None:
    rows = price_loop(PROMPTS, OUTPUTS, model="claude-opus-5", prefix_tokens=900)
    assert [row.name for row in rows] == [
        "no cache",
        "prefix only",
        "prefix + rolling",
        "unstable prefix",
    ]


def test_a_rolling_breakpoint_is_the_cheapest_and_an_unstable_prefix_the_dearest() -> None:
    plain, prefix, rolling, unstable = price_loop(
        PROMPTS, OUTPUTS, model="claude-opus-5", prefix_tokens=900
    )
    assert rolling.cost_usd < prefix.cost_usd < plain.cost_usd
    assert unstable.cost_usd > plain.cost_usd, "writes cost 1.25x and nothing is ever read"


def test_an_hour_ttl_costs_more_to_write_than_five_minutes() -> None:
    short = price_loop(PROMPTS, OUTPUTS, model="claude-opus-5", prefix_tokens=900, ttl="5m")
    long = price_loop(PROMPTS, OUTPUTS, model="claude-opus-5", prefix_tokens=900, ttl="1h")
    assert long[2].cost_usd > short[2].cost_usd


def test_the_prompt_total_is_quadratic_in_the_step_count() -> None:
    """Why doubling max_steps more than doubles the bill."""
    turn = 400
    short = [turn * (i + 1) for i in range(4)]
    doubled = [turn * (i + 1) for i in range(8)]
    ratio = sum(doubled) / sum(short)
    assert ratio > 3.5, "eight steps send well over twice what four steps send"


def test_a_prefix_bigger_than_the_prompt_that_held_it_is_refused() -> None:
    """Found by running the worked example: two counters, one impossible column.

    The read column came out larger than anything that was ever sent, because
    the prefix was measured with the tool definitions in it and the trajectory
    was measured without them.
    """
    with pytest.raises(ValueError, match="cannot sit inside"):
        price_loop([100, 200], [10, 10], model="claude-opus-5", prefix_tokens=150)


def test_pricing_refuses_a_trajectory_that_is_missing_half_of_itself() -> None:
    with pytest.raises(ValueError, match="one of each per step"):
        price_loop([1, 2, 3], [1], model="claude-opus-5", prefix_tokens=10)


def test_a_tool_can_be_registered_without_a_schema_and_then_nothing_validates() -> None:
    """What a one-slot grammar forces, made explicit rather than implied."""
    reg = ToolRegistry()
    reg.register(Tool(ToolSpec("search", "Search the catalogue."), lambda args: f"searched {args}"))
    result = reg.run(ToolCall("1", "search", {"anything": "at all"}))
    assert result.ok, "nothing rejected it, because there was nothing to reject it with"


# --- the supervisor hook (Part 15) ---------------------------------------------


class Counting:
    """A supervisor that stops the run after ``after`` boundaries."""

    def __init__(self, after: int, *, nudge: str = "") -> None:
        self.after = after
        self.nudge = nudge
        self.seen = 0

    def review(self, state: RunState, results: object) -> Intervention | None:
        self.seen += 1
        if self.seen < self.after:
            return None
        if self.nudge:
            return Intervention(stop=None, detail="nudged", nudge=self.nudge)
        return Intervention(stop="stuck", detail="going nowhere")


def test_no_supervisor_leaves_the_loop_exactly_as_it_was() -> None:
    run = replay(tool_loop(), QUESTION, GOOD)
    assert run.stop == "answer" and run.interventions == ()


def test_a_supervisor_can_end_a_run_with_its_own_reason() -> None:
    run = replay(tool_loop(supervisor=Counting(1)), QUESTION, GOOD)
    assert run.stop == "stuck" and run.detail == "going nowhere"


def test_a_stopped_run_keeps_the_steps_that_prove_why() -> None:
    run = replay(tool_loop(supervisor=Counting(2)), QUESTION, GOOD)
    assert len(run.steps) == 2 and run.tool_calls == 2


def test_a_nudge_reaches_the_conversation_and_the_run_continues() -> None:
    supervisor = Counting(1, nudge="you already did that")
    run = replay(tool_loop(supervisor=supervisor), QUESTION, GOOD)
    assert run.stop == "answer"
    assert any("you already did that" in str(m.content) for m in run.messages)


def test_every_intervention_is_on_the_record_in_order() -> None:
    supervisor = Counting(1, nudge="again?")
    run = replay(tool_loop(supervisor=supervisor), QUESTION, GOOD)
    assert [action.nudge for action in run.interventions] == ["again?", "again?"]


def test_the_supervisor_is_not_consulted_once_the_model_has_answered() -> None:
    supervisor = Counting(99)
    replay(tool_loop(supervisor=supervisor), QUESTION, GOOD)
    assert supervisor.seen == 2  # two tool steps; the answering step is not reviewed


def test_a_supervisor_sees_every_result_so_far_not_only_this_step() -> None:
    seen: list[int] = []

    class Watching:
        def review(self, state: RunState, results: Sequence[ToolResult]) -> Intervention | None:
            seen.append(len(results))
            return None

    replay(tool_loop(supervisor=Watching()), QUESTION, GOOD)
    assert seen == [1, 2]


def test_the_supervisor_runs_inside_the_existing_bounds() -> None:
    """A cap that would have stopped the run first still does."""
    run = replay(tool_loop(limits=Limits(max_steps=1), supervisor=Counting(1)), QUESTION, GOOD)
    assert run.stop == "step_limit"
