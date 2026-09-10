"""The text dialects, and the property that no amount of prompting fixes."""

from __future__ import annotations

import pytest

from fsllm.errors import ConfigError
from fsllm.react import (
    ACTION,
    OBSERVATION,
    SLOT,
    Action,
    describe_tools,
    parse_action,
    render_action,
    round_trip,
    survives,
    system_prompt,
)
from fsllm.tools import ToolSpec

LOOKUP = ToolSpec(
    name="lookup_price",
    description="Look up the catalogue price of one SKU.",
    parameters={
        "type": "object",
        "properties": {"sku": {"type": "string"}},
        "required": ["sku"],
    },
)
MULTIPLY = ToolSpec(
    name="multiply",
    description="Multiply two numbers.",
    parameters={
        "type": "object",
        "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
        "required": ["a", "b"],
    },
)


# --- the happy path -----------------------------------------------------------


@pytest.mark.parametrize("dialect", ["bracket", "json"])
def test_a_one_argument_call_survives_both_dialects(dialect: str) -> None:
    """The bracket dialect needs the schema to get there; the json one does not."""
    action = Action.call("lookup_price", {"sku": "SKU-0907"})
    assert round_trip(action, dialect=dialect, tools=[LOOKUP])  # type: ignore[arg-type]


def test_without_the_schema_the_bracket_dialect_loses_the_argument_name() -> None:
    """`tool[value]` carries no key, so the name has to come from somewhere else."""
    action = Action.call("lookup_price", {"sku": "SKU-0907"})
    assert round_trip(action, dialect="bracket") is False
    assert round_trip(action, dialect="bracket", tools=[LOOKUP]) is True


def test_binding_a_slot_needs_a_tool_with_exactly_one_parameter() -> None:
    from fsllm.react import bind_slot, sole_parameter

    assert sole_parameter(LOOKUP) == "sku"
    assert sole_parameter(MULTIPLY) is None
    slotted = Action.call("multiply", {SLOT: "9.99"})
    assert bind_slot(slotted, MULTIPLY) == slotted


@pytest.mark.parametrize("dialect", ["bracket", "json"])
def test_a_final_answer_survives_both_dialects(dialect: str) -> None:
    assert round_trip(Action.answer_with("nine working days"), dialect=dialect)  # type: ignore[arg-type]


def test_the_thought_is_recovered_but_is_not_part_of_the_request() -> None:
    action = Action.call("lookup_price", {"sku": "SKU-1"}, thought="I need the price first.")
    back = parse_action(render_action(action, dialect="json"), dialect="json")
    assert back.thought == "I need the price first."
    assert back.same_request_as(action)


# --- the bracket dialect's one slot -------------------------------------------


def test_a_two_argument_call_cannot_be_written_in_the_bracket_dialect() -> None:
    """The deepest limit here, and the only one careful parsing cannot fix.

    `tool[input]` has one slot and no key. A registry written for it therefore
    has one string parameter per tool, which is why the source this dialect was
    read from carries no schemas at all.
    """
    two = Action.call("multiply", {"a": 9.99, "b": 2})
    with pytest.raises(ConfigError, match="one slot"):
        render_action(two, dialect="bracket")
    assert round_trip(two, dialect="bracket", tools=[MULTIPLY]) is False
    assert round_trip(two, dialect="json", tools=[MULTIPLY]) is True


def test_the_bracket_slot_is_named_so_a_tool_can_still_be_validated() -> None:
    back = parse_action("Action: search[socket wrench]", dialect="bracket")
    assert back.arguments == {SLOT: "socket wrench"}


def test_a_closing_bracket_inside_the_input_survives_by_being_greedy() -> None:
    action = Action.call("search", {SLOT: "the [2m] cable"})
    assert round_trip(action, dialect="bracket")


# --- where each dialect actually loses ----------------------------------------


def test_a_fence_in_an_argument_breaks_the_json_dialect_and_not_the_bracket_one() -> None:
    """JSON escapes quotes and newlines. It does not escape the fence around it."""
    action = Action.call("search", {SLOT: "what does ``` mean"})
    assert round_trip(action, dialect="json") is False
    assert round_trip(action, dialect="bracket") is True


def test_a_final_answer_marker_in_a_thought_ends_the_json_run_early() -> None:
    """The failure the source's own documentation warns about, made checkable."""
    action = Action.call(
        "lookup_price", {"sku": "SKU-1"}, thought="This is not a Final Answer: yet."
    )
    back = parse_action(render_action(action, dialect="json"), dialect="json")
    assert back.kind == "answer"
    assert round_trip(action, dialect="json") is False


def test_an_action_marker_in_a_thought_breaks_the_bracket_dialect() -> None:
    action = Action.call("lookup_price", {SLOT: "SKU-1"}, thought="I will use Action: lookup")
    assert round_trip(action, dialect="bracket") is False


def test_neither_dialect_loses_a_plain_awkward_string() -> None:
    """A newline in an argument is fine at the parse. It is not fine in the loop.

    Round-tripping measures what the *parser* loses. The transcript loses more:
    an argument holding an `Observation:` line desynchronises a history the loop
    writes its own `Observation:` lines into, and no parser sees that.
    """
    action = Action.call("search", {SLOT: "line one\nline two"})
    assert round_trip(action, dialect="bracket")
    assert round_trip(action, dialect="json")


# --- the parser is forgiving, and that is not enough ---------------------------


def test_a_bare_json_object_is_accepted_where_a_fenced_one_was_asked_for() -> None:
    text = 'Action: {"action": "lookup_price", "action_input": {"sku": "X"}}'
    back = parse_action(text, dialect="json")
    assert back.kind == "call"


def test_prose_after_the_blob_is_ignored() -> None:
    text = 'Action:\n```\n{"action": "m", "action_input": {}}\n```\nI will wait now.'
    assert parse_action(text, dialect="json").tool == "m"


def test_a_brace_inside_a_string_value_does_not_end_the_object_early() -> None:
    text = 'Action:\n```\n{"action": "search", "action_input": {"q": "a } brace"}}\n```'
    assert parse_action(text, dialect="json").arguments == {"q": "a } brace"}


def test_an_unparseable_reply_is_a_result_and_not_an_exception() -> None:
    """A loop has to tell the model what went wrong; an exception carries that nowhere."""
    back = parse_action("I think the answer is probably nine days.", dialect="json")
    assert back.kind == "none"
    assert back.error


def test_an_empty_action_line_does_not_crash_the_parser() -> None:
    assert parse_action(f"{ACTION}\n", dialect="bracket").kind == "none"


# --- the prompt block ---------------------------------------------------------


def test_the_tool_listing_is_sorted_so_the_prefix_is_stable() -> None:
    one = describe_tools([MULTIPLY, LOOKUP], dialect="json")
    two = describe_tools([LOOKUP, MULTIPLY], dialect="json")
    assert one == two
    assert one.index("lookup_price") < one.index("multiply")


def test_the_system_prompt_carries_the_stop_marker_the_loop_relies_on() -> None:
    prompt = system_prompt([LOOKUP], dialect="json")
    assert OBSERVATION in prompt
    assert ACTION in prompt


def test_an_unknown_dialect_is_refused_rather_than_guessed() -> None:
    with pytest.raises(ConfigError, match="unknown dialect"):
        parse_action("Action: x[y]", dialect="yaml")  # type: ignore[arg-type]


# --- the measurement ----------------------------------------------------------


def test_survives_reports_the_rate_and_names_what_was_lost() -> None:
    cases = [
        ("plain", Action.call("lookup_price", {SLOT: "SKU-1"})),
        ("fence", Action.call("search", {SLOT: "a ``` fence"})),
    ]
    report = survives(cases, dialect="json")
    assert report.total == 2
    assert report.survived == 1
    assert report.rate == pytest.approx(0.5)
    assert [label for label, _ in report.lost] == ["fence"]
    assert report.lost[0][1]


def test_an_empty_case_set_reports_one_and_means_nothing() -> None:
    assert survives([], dialect="json").rate == 1.0


def test_the_two_dialects_lose_different_cases_which_is_why_both_are_measured() -> None:
    cases = [
        ("two args", Action.call("multiply", {"a": 1, "b": 2})),
        ("fence", Action.call("search", {SLOT: "a ``` fence"})),
    ]
    tools = [LOOKUP, MULTIPLY]
    bracket = {label for label, _ in survives(cases, dialect="bracket", tools=tools).lost}
    js = {label for label, _ in survives(cases, dialect="json", tools=tools).lost}
    assert bracket == {"two args"}
    assert js == {"fence"}
