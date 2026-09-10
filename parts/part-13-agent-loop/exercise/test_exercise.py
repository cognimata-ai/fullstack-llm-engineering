"""The grader. Red against starter.py, green against solution.py.

Seventy-eight checks in six groups. Every one takes its facts as arguments: no model, no
socket, no environment. The last group runs against this part's real fixtures --
the thirty-four grammar cases and the twelve authored scenarios -- and pins the
numbers the chapter quotes.
"""

from __future__ import annotations

from types import ModuleType

import pytest
from fixtures import (
    BROKEN,
    CASES,
    GOOD_SCRIPT,
    INVENTED,
    PLANS,
    STOPS,
    STUCK_SCRIPT,
    TOOLS,
    Bounds,
    Rates,
    Run,
    State,
    ask,
    call_of,
    real_cases,
    real_scenarios,
    real_specs,
)

from fsllm.react import Action

SYSTEM = "You are a catalogue assistant. Action: use the format below."
"""Carries the action marker, because a text loop's format lives in the prompt."""

QUESTION = "What do two of SKU-0907 cost?"


def specs(pf: ModuleType) -> tuple[object, ...]:
    return pf.tool_specs(TOOLS)


def native(pf: ModuleType, script: object = GOOD_SCRIPT, **kwargs: object) -> Run:
    bounds = kwargs.pop("bounds", Bounds())
    tools = kwargs.pop("tools", TOOLS)
    return pf.run_loop(
        ask(script, dialect=None, system=SYSTEM, tools=pf.tool_specs(tools)),
        QUESTION,
        tools=tools,
        bounds=bounds,
    )


def text(pf: ModuleType, dialect: str, script: object = GOOD_SCRIPT, **kwargs: object) -> Run:
    bounds = kwargs.pop("bounds", Bounds())
    tools = kwargs.pop("tools", TOOLS)
    return pf.run_loop(
        ask(script, dialect=dialect, system=SYSTEM),
        QUESTION,
        tools=tools,
        bounds=bounds,
        dialect=dialect,
    )


# --- group one: the format ------------------------------------------------------


@pytest.mark.parametrize("dialect", ["bracket", "json"])
def test_a_one_argument_call_is_written_and_read_back_unchanged(
    pf: ModuleType, dialect: str
) -> None:
    action = Action.call("lookup", {"sku": "SKU-0907"})
    back = pf.parse_action(pf.render_action(action, dialect=dialect), dialect=dialect)
    assert back.kind == "call"
    assert back.tool == "lookup"
    assert list(back.arguments.values()) == ["SKU-0907"]


@pytest.mark.parametrize("dialect", ["bracket", "json"])
def test_a_final_answer_is_written_and_read_back_unchanged(pf: ModuleType, dialect: str) -> None:
    action = Action.answer_with("19.98")
    back = pf.parse_action(pf.render_action(action, dialect=dialect), dialect=dialect)
    assert back.kind == "answer"
    assert back.answer == "19.98"


def test_the_thought_is_recovered_and_is_not_part_of_the_request(pf: ModuleType) -> None:
    action = Action.call("lookup", {"sku": "SKU-0907"}, thought="I must not guess.")
    back = pf.parse_action(pf.render_action(action, dialect="json"), dialect="json")
    assert back.thought == "I must not guess."
    assert back.same_request_as(Action.call("lookup", {"sku": "SKU-0907"}))


def test_an_action_with_no_thought_writes_no_thought_line(pf: ModuleType) -> None:
    assert not pf.render_action(Action.answer_with("x"), dialect="json").startswith("Thought:")


def test_the_json_blob_is_written_with_sorted_keys(pf: ModuleType) -> None:
    """Two renders of one request have to be the same bytes, or nothing caches."""
    one = pf.render_action(Action.call("t", {"b": 1, "a": 2}), dialect="json")
    two = pf.render_action(Action.call("t", {"a": 2, "b": 1}), dialect="json")
    assert one == two


def test_the_bracket_dialect_refuses_a_two_argument_call(pf: ModuleType) -> None:
    """One slot, no key. This is the reason every tool here takes one argument."""
    with pytest.raises(ValueError, match="one slot"):
        pf.render_action(Action.call("multiply", {"a": 1, "b": 2}), dialect="bracket")


def test_the_bracket_slot_is_named_so_a_tool_can_still_be_validated(pf: ModuleType) -> None:
    back = pf.parse_action("Action: search[socket wrench]", dialect="bracket")
    assert back.arguments == {pf.SLOT: "socket wrench"}


def test_a_closing_bracket_inside_the_input_survives(pf: ModuleType) -> None:
    """Greedy to the last ], which is the best the grammar allows."""
    back = pf.parse_action("Action: search[the [2m] cable]", dialect="bracket")
    assert back.arguments == {pf.SLOT: "the [2m] cable"}


def test_a_bare_json_object_is_accepted_where_a_fenced_one_was_asked_for(
    pf: ModuleType,
) -> None:
    back = pf.parse_action(
        'Action: {"action": "lookup", "action_input": {"sku": "X"}}', dialect="json"
    )
    assert back.tool == "lookup"


def test_a_json_labelled_fence_is_accepted(pf: ModuleType) -> None:
    text_ = 'Action:\n```json\n{"action": "lookup", "action_input": {"sku": "X"}}\n```'
    assert pf.parse_action(text_, dialect="json").tool == "lookup"


def test_prose_after_the_blob_is_ignored(pf: ModuleType) -> None:
    text_ = 'Action:\n```\n{"action": "m", "action_input": {}}\n```\nI will wait now.'
    assert pf.parse_action(text_, dialect="json").tool == "m"


def test_a_brace_inside_a_string_value_does_not_end_the_object_early(pf: ModuleType) -> None:
    text_ = 'Action:\n```\n{"action": "search", "action_input": {"q": "a } brace"}}\n```'
    assert pf.parse_action(text_, dialect="json").arguments == {"q": "a } brace"}


@pytest.mark.parametrize("dialect", ["bracket", "json"])
def test_an_unreadable_reply_is_a_result_carrying_the_reason(pf: ModuleType, dialect: str) -> None:
    """The loop has to tell the model what was wrong; an exception carries that nowhere."""
    back = pf.parse_action("I think it is about nine pounds.", dialect=dialect)
    assert back.kind == "none"
    assert back.error


def test_an_empty_action_line_does_not_crash_the_parser(pf: ModuleType) -> None:
    assert pf.parse_action("Action:\n", dialect="bracket").kind == "none"


def test_a_marker_in_a_thought_is_taken_as_the_first_marker(pf: ModuleType) -> None:
    """No parser recovers an intent the format did not encode."""
    action = Action.call("lookup", {"sku": "X"}, thought="Not a Final Answer: yet.")
    back = pf.parse_action(pf.render_action(action, dialect="json"), dialect="json")
    assert back.kind == "answer"


def test_survives_reports_the_rate_and_names_what_was_lost(pf: ModuleType) -> None:
    report = pf.survives(CASES, dialect="json", tools=specs(pf))
    assert report.total == len(CASES)
    assert report.survived == report.total - len(report.lost)
    assert all(isinstance(label, str) for label in report.lost)


def test_an_empty_case_set_reports_one_and_means_nothing(pf: ModuleType) -> None:
    assert pf.survives([], dialect="json").rate == 1.0


def test_the_two_dialects_lose_the_same_count_and_different_cases(pf: ModuleType) -> None:
    """The whole reason `lost` holds labels rather than a number."""
    bracket = pf.survives(CASES, dialect="bracket", tools=specs(pf))
    js = pf.survives(CASES, dialect="json", tools=specs(pf))
    assert bracket.rate == js.rate
    assert set(bracket.lost) != set(js.lost)
    assert set(bracket.lost) == {"Action: in the thought", "two arguments"}
    assert set(js.lost) == {"fence in the query", "Final Answer: in the thought"}


def test_without_the_schema_the_bracket_dialect_loses_every_named_argument(
    pf: ModuleType,
) -> None:
    """`tool[value]` carries no key, so binding is the only way back."""
    unbound = pf.survives(CASES, dialect="bracket")
    bound = pf.survives(CASES, dialect="bracket", tools=specs(pf))
    assert unbound.survived < bound.survived


def test_a_two_argument_call_is_not_rescued_by_binding(pf: ModuleType) -> None:
    """One value arrived for two names. There is no correct guess."""
    report = pf.survives([("two", Action.call("multiply", {"a": 1, "b": 2}))], dialect="bracket")
    assert report.survived == 0


def test_the_stop_sequence_is_applied_by_the_loop_and_reports_that_it_fired(
    pf: ModuleType,
) -> None:
    cut, fired = pf.cut_at_stop(INVENTED)
    assert fired
    assert "Observation:" not in cut
    assert "Final Answer: 8.00" not in cut, "the premature answer goes with it"


def test_a_reply_without_the_marker_is_left_alone(pf: ModuleType) -> None:
    assert pf.cut_at_stop("Final Answer: 9") == ("Final Answer: 9", False)


# --- group two: the registry ----------------------------------------------------


def test_a_working_tool_reports_ok(pf: ModuleType) -> None:
    outcome = pf.run_tool(call_of("lookup", {"sku": "SKU-0907"}), TOOLS)
    assert outcome.ok
    assert outcome.content == "9.99"


def test_an_unknown_tool_is_a_failed_result_and_not_an_exception(pf: ModuleType) -> None:
    outcome = pf.run_tool(call_of("delete_everything", {}), TOOLS)
    assert outcome.ok is False
    assert "lookup" in outcome.content, "the model needs to be told what does exist"


def test_bad_arguments_fail_with_a_detail_the_model_can_act_on(pf: ModuleType) -> None:
    outcome = pf.run_tool(call_of("lookup", {"sku": 9}), TOOLS)
    assert outcome.ok is False
    assert "retry_hint" in outcome.content


def test_undecodable_arguments_are_told_apart_from_invalid_ones(pf: ModuleType) -> None:
    call = call_of("lookup", {})
    broken = type(call)(call.id, call.name, {}, "{'sku': 'SKU-0907',")
    first = pf.run_tool(broken, TOOLS)
    second = pf.run_tool(call_of("lookup", {"sku": 9}), TOOLS)
    assert first.ok is False and second.ok is False
    assert first.error != second.error


def test_a_tool_that_raises_fails_the_call_and_not_the_run(pf: ModuleType) -> None:
    outcome = pf.run_tool(call_of("lookup", {"sku": "SKU-NOPE"}), TOOLS)
    assert outcome.ok is False
    assert "KeyError" in outcome.error or "KeyError" in outcome.content


def test_a_missing_credential_is_a_failure_and_not_a_fact(pf: ModuleType) -> None:
    """The defect both audited implementations ship: an error returned as a result."""
    outcome = pf.run_tool(call_of("web_search", {"query": "x"}), [*TOOLS, BROKEN])
    assert outcome.ok is False
    assert outcome.content, "still readable by the model, which is the half they get right"


def test_every_failure_still_comes_back_as_content_the_model_can_read(pf: ModuleType) -> None:
    for call in (
        call_of("nope", {}),
        call_of("lookup", {"sku": 9}),
        call_of("lookup", {"sku": "SKU-NOPE"}),
    ):
        outcome = pf.run_tool(call, TOOLS)
        assert outcome.content
        assert outcome.ok is False


def test_the_tool_list_comes_back_sorted_by_name(pf: ModuleType) -> None:
    """Tools render at position 0, so an unsorted list caches nothing, silently."""
    names = [spec.name for spec in pf.tool_specs(TOOLS)]
    assert names == sorted(names)
    assert names == ["calculate", "lookup", "search"]


def test_the_fingerprint_moves_when_the_system_prompt_does(pf: ModuleType) -> None:
    assert pf.prefix_sha("a", specs(pf)) != pf.prefix_sha("a ", specs(pf))


def test_the_fingerprint_is_order_sensitive(pf: ModuleType) -> None:
    """Sorting inside the hash would hide the defect the hash is for."""
    ordered = specs(pf)
    assert pf.prefix_sha("a", ordered) != pf.prefix_sha("a", tuple(reversed(ordered)))


def test_the_fingerprint_is_stable_across_calls(pf: ModuleType) -> None:
    assert pf.prefix_sha("a", specs(pf)) == pf.prefix_sha("a", specs(pf))


# --- group three: the bounds ----------------------------------------------------


def test_nothing_is_exceeded_at_the_start(pf: ModuleType) -> None:
    assert pf.exceeded(State(), Bounds()) is None


@pytest.mark.parametrize(
    ("state", "reason"),
    [
        (State(steps=8), "step_limit"),
        (State(tokens=999), "token_limit"),
        (State(cost_usd=1.0), "cost_limit"),
        (State(tool_errors=3), "tool_errors"),
        (State(parse_errors=3), "parse_errors"),
        (State(aborted=True), "aborted"),
    ],
)
def test_each_axis_stops_the_run_with_its_own_reason(
    pf: ModuleType, state: State, reason: str
) -> None:
    breach = pf.exceeded(state, Bounds(max_tokens=500, max_usd=0.5))
    assert breach is not None
    assert breach[0] == reason
    assert breach[0] in STOPS
    assert breach[1], "a stop reason with no detail is half a record"


def test_an_abort_is_reported_ahead_of_anything_else_it_also_crossed(pf: ModuleType) -> None:
    breach = pf.exceeded(State(steps=99, tokens=99, aborted=True), Bounds(max_tokens=10))
    assert breach is not None
    assert breach[0] == "aborted"


def test_a_disabled_cap_does_not_fire(pf: ModuleType) -> None:
    assert pf.exceeded(State(tokens=10**9, cost_usd=10.0), Bounds()) is None


def test_the_detail_names_the_numbers_that_were_crossed(pf: ModuleType) -> None:
    """'Raise the cap' and 'find the bug' are different reactions."""
    breach = pf.exceeded(State(steps=4), Bounds(max_steps=4))
    assert breach is not None
    assert "4" in breach[1]


def test_three_identical_calls_inside_the_window_are_two_repeats(pf: ModuleType) -> None:
    assert pf.count_repeats(["a", "a", "a"], 4) == 2


def test_a_repeat_that_falls_out_of_the_window_is_not_a_repeat(pf: ModuleType) -> None:
    assert pf.count_repeats(["a", "b", "a"], 4) == 1
    assert pf.count_repeats(["a", "b", "a"], 1) == 0


def test_distinct_calls_never_count_as_repeats(pf: ModuleType) -> None:
    assert pf.count_repeats(["a", "b", "c", "d"], 4) == 0


# --- group four: the loop -------------------------------------------------------


def test_a_run_that_answers_records_why_it_stopped(pf: ModuleType) -> None:
    run = native(pf)
    assert run.stop == "answer"
    assert run.answer == "19.98"
    assert run.used == ("lookup", "calculate")


def test_a_run_that_gives_up_is_a_record_and_not_an_exception(pf: ModuleType) -> None:
    """The distinction the pool's loops lack: one return value for both endings."""
    forever = [Action.call("lookup", {"sku": "SKU-0907"})] * 6
    run = native(pf, forever, bounds=Bounds(max_steps=3))
    assert run.stop == "step_limit"
    assert run.answer == ""
    assert run.steps == 3


def test_the_gate_runs_before_the_call_and_not_after_the_step(pf: ModuleType) -> None:
    """A cap of one step means one model call, not two."""
    forever = [Action.call("lookup", {"sku": "SKU-0907"})] * 6
    assert native(pf, forever, bounds=Bounds(max_steps=1)).steps == 1


def test_a_native_transcript_holds_both_halves_of_every_tool_turn(pf: ModuleType) -> None:
    """A tool result whose call is absent is rejected by both real providers."""
    run = native(pf)
    roles = [m.role for m in run.messages]
    assert roles == ["user", "assistant", "tool", "assistant", "tool", "assistant"]
    issued = {c.id for m in run.messages for c in m.tool_calls}
    answered = {m.tool_call_id for m in run.messages if m.role == "tool"}
    assert answered == issued


@pytest.mark.parametrize("dialect", ["bracket", "json"])
def test_a_text_loop_reaches_the_same_answer_on_the_same_script(
    pf: ModuleType, dialect: str
) -> None:
    """The honest null: on a task nothing collides with, the dialects agree."""
    assert pf.divergence(native(pf), text(pf, dialect)) == ""


def test_a_text_loop_puts_the_tool_result_back_as_prose(pf: ModuleType) -> None:
    """One line, and the whole difference between the two designs."""
    run = text(pf, "json")
    observations = [m for m in run.messages if m.role == "user" and "Observation:" in m.content]
    assert len(observations) == 2
    assert all(m.role != "tool" for m in run.messages)


def test_the_cut_reaches_the_transcript_and_not_only_the_parser(pf: ModuleType) -> None:
    """Truncate what you parse and then send the whole reply back, and you have
    performed the check and kept the thing you were checking for."""
    run = text(pf, "json", [INVENTED, Action.answer_with("19.98")])
    assistant = next(m for m in run.messages if m.role == "assistant")
    assert "Observation:" not in assistant.content


def test_an_unreadable_reply_is_counted_and_the_model_is_told_why(pf: ModuleType) -> None:
    run = text(pf, "json", ["nope"] * 5, bounds=Bounds(max_steps=5, max_parse_errors=2))
    assert run.stop == "parse_errors"
    assert run.parse_errors == 2
    assert any("could not be read" in m.content for m in run.messages)


def test_failing_tools_stop_the_run_before_it_retries_forever(pf: ModuleType) -> None:
    """A misconfigured tool fails identically forever, and the model keeps trying."""
    run = native(
        pf, STUCK_SCRIPT, tools=[*TOOLS, BROKEN], bounds=Bounds(max_steps=6, max_tool_errors=3)
    )
    assert run.stop == "tool_errors"
    assert run.tool_errors == 3
    assert run.answer == ""


def test_a_stuck_run_leaves_the_repeats_visible_on_its_own_record(pf: ModuleType) -> None:
    """Part 13 counts them. What a repeat *means* is Part 15's subject."""
    run = native(
        pf, STUCK_SCRIPT, tools=[*TOOLS, BROKEN], bounds=Bounds(max_steps=6, max_tool_errors=3)
    )
    assert pf.count_repeats([o.signature for o in run.outcomes], 4) == 2


def test_the_bracket_dialect_binds_its_slot_to_the_tools_own_schema(pf: ModuleType) -> None:
    run = text(pf, "bracket")
    assert run.outcomes[0].ok
    assert run.outcomes[0].arguments == {"sku": "SKU-0907"}


def test_divergence_reports_the_first_difference_and_nothing_else(pf: ModuleType) -> None:
    base = Run(answer="a", stop="answer", used=("lookup",))
    assert pf.divergence(base, base) == ""
    assert "step_limit" in pf.divergence(base, Run(answer="a", stop="step_limit", used=("lookup",)))
    assert "lookup" in pf.divergence(base, Run(answer="a", stop="answer", used=()))


def test_a_lost_tool_call_with_the_right_answer_is_still_a_divergence(pf: ModuleType) -> None:
    """The reason to read the trace rather than the answer."""
    base = Run(answer="19.98", stop="answer", used=("search", "lookup"))
    other = Run(answer="19.98", stop="answer", used=("lookup",))
    assert pf.divergence(base, other) != ""


# --- group five: the bill -------------------------------------------------------

PROMPTS = [120, 260, 430, 640, 900]
OUTPUTS = [40] * 5


def test_a_run_is_priced_four_ways_in_a_fixed_order(pf: ModuleType) -> None:
    rows = pf.price_steps(PROMPTS, OUTPUTS, rates=Rates(), prefix_tokens=100)
    assert tuple(row.name for row in rows) == PLANS


def test_a_rolling_breakpoint_is_the_cheapest(pf: ModuleType) -> None:
    plain, prefix, rolling, _ = pf.price_steps(PROMPTS, OUTPUTS, rates=Rates(), prefix_tokens=100)
    assert rolling.cost_usd < prefix.cost_usd < plain.cost_usd


def test_an_unstable_prefix_costs_more_than_not_caching_at_all(pf: ModuleType) -> None:
    """Writes cost 1.25x and nothing is ever read. No error; the hit rate is the symptom."""
    plain, _, _, unstable = pf.price_steps(PROMPTS, OUTPUTS, rates=Rates(), prefix_tokens=100)
    assert unstable.cost_usd > plain.cost_usd
    assert unstable.read == 0


def test_the_rolling_plan_never_pays_a_fresh_input_token(pf: ModuleType) -> None:
    _, _, rolling, _ = pf.price_steps(PROMPTS, OUTPUTS, rates=Rates(), prefix_tokens=100)
    assert rolling.fresh == 0
    assert rolling.read == sum(PROMPTS[:-1])


def test_pricing_refuses_a_trajectory_missing_half_of_itself(pf: ModuleType) -> None:
    with pytest.raises(ValueError, match="one of each per step"):
        pf.price_steps([1, 2, 3], [1], rates=Rates(), prefix_tokens=1)


def test_a_prefix_bigger_than_the_prompt_that_held_it_is_refused(pf: ModuleType) -> None:
    """Two counters, one impossible column: read more than was ever sent."""
    with pytest.raises(ValueError, match="cannot sit inside"):
        pf.price_steps([100, 200], [10, 10], rates=Rates(), prefix_tokens=150)


# --- group six: this part's real fixtures ---------------------------------------


def test_every_lookup_the_catalogue_can_express_survives_both_dialects(pf: ModuleType) -> None:
    """The happy path, and the reason a blended rate hides everything."""
    derived = real_cases()["derived"]
    assert len(derived) == 24
    for dialect in ("bracket", "json"):
        report = pf.survives(derived, dialect=dialect, tools=real_specs())
        assert report.rate == 1.0


def test_the_awkward_layer_costs_each_dialect_two_of_ten(pf: ModuleType) -> None:
    authored = real_cases()["authored"]
    assert len(authored) == 10
    bracket = pf.survives(authored, dialect="bracket", tools=real_specs())
    js = pf.survives(authored, dialect="json", tools=real_specs())
    assert bracket.survived == 8
    assert js.survived == 8
    assert set(bracket.lost) != set(js.lost), "same rate, different failures"


def test_the_blended_rate_is_the_same_for_both_and_says_nothing(pf: ModuleType) -> None:
    """Report the layers. Blending moves the number towards the larger layer."""
    layers = real_cases()
    every = [*layers["derived"], *layers["authored"]]
    rates = {
        dialect: pf.survives(every, dialect=dialect, tools=real_specs()).rate
        for dialect in ("bracket", "json")
    }
    assert rates["bracket"] == rates["json"]
    assert round(rates["json"], 3) == 0.941


def test_four_of_the_twelve_scenarios_collide_with_a_text_dialect() -> None:
    scenarios = real_scenarios()
    assert len(scenarios) == 12
    assert sum(1 for s in scenarios if s["collision"]) == 4


def test_every_scenario_needs_more_than_one_tool_call() -> None:
    """Verified by the generator, pinned here: a one-lookup task measures nothing."""
    assert all(len(s["needs"]) >= 2 for s in real_scenarios())


def _colliding(scenario: dict[str, object], marker: str) -> Action:
    """The first scripted step whose rendered form carries ``marker``."""
    for turn in scenario["script"]:  # type: ignore[union-attr]
        if "answer" in turn:
            continue
        action = Action.call(
            turn["tool"], turn.get("arguments", {}), thought=turn.get("thought", "")
        )
        if marker in str(action.arguments) or marker in action.thought:
            return action
    raise AssertionError(f"no step of {scenario['id']!r} carries {marker!r}")


def _scenario(collision: str) -> dict[str, object]:
    return next(s for s in real_scenarios() if s["collision"] == collision)


def test_a_quoted_observation_is_destroyed_by_the_defence_against_a_fake_one(
    pf: ModuleType,
) -> None:
    """Both sides of the trap, on one real request.

    Cutting at the marker destroys the argument that contains it. Not cutting
    lets the model write its own results. There is no setting that is right,
    because there is one channel.
    """
    action = _colliding(_scenario("observation"), "Observation:")
    for dialect in ("bracket", "json"):
        rendered = pf.render_action(action, dialect=dialect)
        cut, fired = pf.cut_at_stop(rendered)
        assert fired
        assert pf.parse_action(cut, dialect=dialect).kind == "none"


def test_a_quoted_fence_is_lost_by_the_json_dialect_only(pf: ModuleType) -> None:
    action = _colliding(_scenario("fence"), "```")
    assert pf.survives([("fence", action)], dialect="json", tools=real_specs()).survived == 0
    assert pf.survives([("fence", action)], dialect="bracket", tools=real_specs()).survived == 1


def test_a_final_answer_in_a_thought_is_lost_by_the_json_dialect_only(pf: ModuleType) -> None:
    action = _colliding(_scenario("final"), "Final Answer:")
    assert pf.survives([("final", action)], dialect="json", tools=real_specs()).survived == 0
    assert pf.survives([("final", action)], dialect="bracket", tools=real_specs()).survived == 1


def test_an_action_marker_in_a_thought_is_lost_by_the_bracket_dialect_only(
    pf: ModuleType,
) -> None:
    """Four collisions, four different combinations. Neither dialect dominates."""
    action = _colliding(_scenario("action"), "Action:")
    assert pf.survives([("action", action)], dialect="bracket", tools=real_specs()).survived == 0
    assert pf.survives([("action", action)], dialect="json", tools=real_specs()).survived == 1
