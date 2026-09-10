"""The grader for Exercise 15. Red against ``starter.py``, green against ``solution.py``.

Every check takes its facts as arguments. There is no network here, no
subprocess, no clock and no environment -- which is the same thing the exercise
is about: a bound you cannot evaluate offline is a bound whose error rates
nobody knows.
"""

from __future__ import annotations

from types import ModuleType

import pytest
from fixtures import (
    CASES,
    Cap,
    State,
    alternating,
    broken,
    call,
    load_labelled,
    request_cap,
    same,
    spend_cap,
    step_cap,
    token_cap,
    walk,
)

# --- group one: is this the same call? -----------------------------------------


def test_a_signature_ignores_key_order(pf: ModuleType) -> None:
    assert pf.call_signature("read", {"a": 1, "b": 2}) == pf.call_signature(
        "read", {"b": 2, "a": 1}
    )


def test_a_signature_separates_two_tools(pf: ModuleType) -> None:
    assert pf.call_signature("read", {"p": "x"}) != pf.call_signature("write", {"p": "x"})


def test_a_signature_separates_two_argument_sets(pf: ModuleType) -> None:
    assert pf.call_signature("read", {"p": "x"}) != pf.call_signature("read", {"p": "y"})


def test_a_signature_is_a_string(pf: ModuleType) -> None:
    assert isinstance(pf.call_signature("read", {}), str)


def test_a_value_that_is_not_json_does_not_raise(pf: ModuleType) -> None:
    """A tool argument arrives from a model. A crash here kills the run."""
    assert isinstance(pf.call_signature("read", {"when": object()}), str)


def test_three_identical_calls_are_a_repeat(pf: ModuleType) -> None:
    assert pf.repeated(same(3)) == 2


def test_two_identical_calls_are_not(pf: ModuleType) -> None:
    assert pf.repeated(same(2)) is None


def test_it_reports_the_earliest_firing_point_not_the_last(pf: ModuleType) -> None:
    assert pf.repeated(same(9)) == 2


def test_different_arguments_are_not_a_repeat(pf: ModuleType) -> None:
    calls = [call("search", "hits", query=str(index)) for index in range(6)]
    assert pf.repeated(calls) is None


def test_an_empty_trajectory_is_not_a_repeat(pf: ModuleType) -> None:
    assert pf.repeated([]) is None


def test_consecutive_mode_never_fires_on_an_oscillation(pf: ModuleType) -> None:
    """The rule the audited course states, against the case it cannot see."""
    assert pf.repeated(alternating(6), mode="consecutive") is None


def test_window_mode_fires_on_the_same_oscillation(pf: ModuleType) -> None:
    assert pf.repeated(alternating(6), mode="window") == 4


def test_window_mode_still_fires_on_three_in_a_row(pf: ModuleType) -> None:
    assert pf.repeated(same(3), mode="window") == 2


def test_a_window_of_four_is_one_short_of_a_two_call_cycle(pf: ModuleType) -> None:
    assert pf.repeated(alternating(6), window=4) is None
    assert pf.repeated(alternating(6), window=5) == 4


def test_a_higher_threshold_needs_more_occurrences(pf: ModuleType) -> None:
    assert pf.repeated(same(3), threshold=4, window=6) is None
    assert pf.repeated(same(4), threshold=4, window=6) == 3


def test_a_failing_call_still_counts_as_a_repeat(pf: ModuleType) -> None:
    assert pf.repeated(broken(3)) == 2


def test_an_unknown_mode_raises(pf: ModuleType) -> None:
    with pytest.raises(ValueError):
        pf.repeated(same(4), mode="sometimes")


def test_a_window_narrower_than_the_threshold_raises(pf: ModuleType) -> None:
    with pytest.raises(ValueError):
        pf.repeated(same(4), threshold=4, window=3)


# --- group two: the walk ---------------------------------------------------------


def test_an_ascending_progression_marches(pf: ModuleType) -> None:
    assert pf.marching([0, 100, 200])


def test_a_descending_progression_marches(pf: ModuleType) -> None:
    assert pf.marching([900, 800, 700])


def test_an_uneven_progression_still_marches(pf: ModuleType) -> None:
    assert pf.marching([0, 100, 250, 600])


def test_two_values_are_not_a_progression(pf: ModuleType) -> None:
    assert not pf.marching([0, 100])


def test_a_value_that_comes_back_does_not_march(pf: ModuleType) -> None:
    assert not pf.marching([0, 100, 50, 200])


def test_a_repeated_value_does_not_march(pf: ModuleType) -> None:
    assert not pf.marching([100, 100, 100])


def test_whole_numeric_strings_march(pf: ModuleType) -> None:
    assert pf.marching(["0", "100", "200"])


def test_an_identifier_with_digits_in_it_does_not(pf: ModuleType) -> None:
    """Three lookups of three stock codes in order is healthy work."""
    assert not pf.marching(["SKU-0455", "SKU-0907", "SKU-1140"])


def test_booleans_are_not_numbers_here(pf: ModuleType) -> None:
    assert not pf.marching([False, True, True])


def test_an_offset_walk_fires(pf: ModuleType) -> None:
    assert pf.walking(walk([0, 200, 400, 600])) == 2


def test_a_walk_fires_even_though_every_page_is_new(pf: ModuleType) -> None:
    """The whole reason the shape check exists: novelty sees progress here."""
    pages = walk([0, 200, 400, 600])
    assert all(share > 0.4 for share in pf.novelty(pages))
    assert pf.walking(pages) is not None


def test_a_second_moving_argument_is_not_a_walk(pf: ModuleType) -> None:
    calls = [call("read", f"p{i}", document=f"d{i}.md", offset=i * 100) for i in range(4)]
    assert pf.walking(calls) is None


def test_two_different_tools_are_not_a_walk(pf: ModuleType) -> None:
    calls = [
        call("read" if index % 2 else "list", "x", document="d", offset=index * 100)
        for index in range(4)
    ]
    assert pf.walking(calls) is None


def test_identical_calls_are_not_a_walk(pf: ModuleType) -> None:
    assert pf.walking(same(5, "read", document="d", offset=0)) is None


def test_a_walk_shorter_than_the_window_does_not_fire(pf: ModuleType) -> None:
    assert pf.walking(walk([0, 200])) is None


def test_a_window_below_three_raises(pf: ModuleType) -> None:
    with pytest.raises(ValueError):
        pf.walking(walk([0, 200, 400]), window=2)


# --- group three: novelty and the stall --------------------------------------------


def test_the_first_result_is_all_new(pf: ModuleType) -> None:
    assert pf.novelty([call("s", "alpha beta")])[0] == 1.0


def test_a_repeated_result_is_none_new(pf: ModuleType) -> None:
    assert pf.novelty(same(2, content="alpha beta")) == (1.0, 0.0)


def test_an_empty_result_scores_zero(pf: ModuleType) -> None:
    assert pf.novelty([call("s", "")]) == (0.0,)


def test_novelty_is_a_share_not_a_count(pf: ModuleType) -> None:
    scores = pf.novelty([call("s", "alpha beta"), call("s", "alpha beta gamma delta")])
    assert scores[1] == pytest.approx(0.5)


def test_novelty_ignores_case_and_punctuation(pf: ModuleType) -> None:
    scores = pf.novelty([call("s", "Alpha, Beta."), call("s", '{"alpha": "beta"}')])
    assert scores[1] == 0.0


def test_novelty_returns_one_score_per_result(pf: ModuleType) -> None:
    assert len(pf.novelty(same(5))) == 5


def test_four_identical_results_stall(pf: ModuleType) -> None:
    assert pf.stalling(same(4)) == 3


def test_three_novel_results_do_not_stall(pf: ModuleType) -> None:
    assert pf.stalling(walk([0, 200, 400, 600])) is None


def test_a_stall_survives_every_call_being_different(pf: ModuleType) -> None:
    """The case equality cannot see: four queries, one answer."""
    calls = [call("search", "the same passage every time", query=f"q{i}") for i in range(4)]
    assert pf.repeated(calls) is None
    assert pf.stalling(calls) == 3


def test_a_higher_floor_catches_a_partially_novel_stall(pf: ModuleType) -> None:
    """A search tool whose top passage never moves and whose tail does."""
    same_passage = "the thirty day window applies from the delivery date"
    calls = [call("search", f"{same_passage} rank{index}") for index in range(4)]
    assert pf.stalling(calls) is None
    assert pf.stalling(calls, floor=0.20) == 3


def test_a_stall_window_below_two_raises(pf: ModuleType) -> None:
    with pytest.raises(ValueError):
        pf.stalling(same(4), window=1)


def test_a_floor_outside_zero_to_one_raises(pf: ModuleType) -> None:
    with pytest.raises(ValueError):
        pf.stalling(same(4), floor=1.0)


# --- group four: scoring ------------------------------------------------------------


def test_a_detector_that_never_fires_scores_zero_recall(pf: ModuleType) -> None:
    result = pf.score(lambda results: None, CASES)
    assert result.tp == 0 and result.fp == 0 and result.recall == 0.0


def test_a_detector_that_always_fires_kills_every_healthy_run(pf: ModuleType) -> None:
    result = pf.score(lambda results: 0, CASES)
    assert result.fn == 0 and result.false_positive_rate == 1.0


def test_the_four_counts_add_up_to_the_cases(pf: ModuleType) -> None:
    result = pf.score(pf.repeated, CASES)
    assert result.tp + result.fp + result.fn + result.tn == result.cases == len(CASES)


def test_the_equality_check_catches_the_identical_and_the_oscillation(pf: ModuleType) -> None:
    result = pf.score(pf.repeated, CASES)
    assert result.tp == 3 and result.fp == 0


def test_the_walk_check_fires_on_a_working_page_through(pf: ModuleType) -> None:
    """The deliberate false positive. A classifier with none has not been measured."""
    result = pf.score(pf.walking, CASES)
    assert result.fp == 1


def test_lead_counts_the_calls_a_firing_would_have_prevented(pf: ModuleType) -> None:
    rows = (type(CASES[0])("long", "stuck", at=2, results=tuple(same(10))),)
    assert pf.score(pf.repeated, rows).lead == 7.0


def test_a_detector_that_fires_on_the_last_call_saves_nothing(pf: ModuleType) -> None:
    rows = (type(CASES[0])("short", "stuck", at=2, results=tuple(same(3))),)
    assert pf.score(pf.repeated, rows).lead == 0.0


def test_wasted_counts_the_calls_after_the_onset_on_a_miss(pf: ModuleType) -> None:
    rows = (
        type(CASES[0])("missed", "stuck", at=3, results=tuple(walk([0, 1, 2, 3, 4, 5, 6, 7, 8]))),
    )
    assert pf.score(pf.repeated, rows).wasted == 6.0


def test_the_means_are_zero_when_there_is_nothing_to_average(pf: ModuleType) -> None:
    result = pf.score(lambda results: None, CASES[4:])
    assert result.lead == 0.0 and result.wasted == 0.0


def test_scoring_one_layer_uses_only_that_layer(pf: ModuleType) -> None:
    derived = pf.score(pf.repeated, load_labelled(), layer="derived")
    assert derived.cases == len(load_labelled("derived"))


def test_scoring_an_empty_layer_raises(pf: ModuleType) -> None:
    with pytest.raises(ValueError):
        pf.score(pf.repeated, CASES, layer="derived")


# --- group five: faults ---------------------------------------------------------------


def test_a_successful_call_is_not_a_fault(pf: ModuleType) -> None:
    assert pf.classify(call("lookup", "9.99")) == "ok"


def test_a_timeout_is_transient(pf: ModuleType) -> None:
    assert pf.classify(call("q", "{}", ok=False, error="TimeoutError")) == "transient"


def test_a_schema_violation_is_permanent(pf: ModuleType) -> None:
    assert pf.classify(call("q", "{}", ok=False, error="invalid arguments")) == "permanent"


def test_the_match_is_case_insensitive(pf: ModuleType) -> None:
    assert pf.classify(call("q", "{}", ok=False, error="RateLimit exceeded")) == "transient"


def test_an_unrecognised_failure_is_not_retried(pf: ModuleType) -> None:
    """Classify, or do not retry. The rule ``fsllm.retry`` already keeps."""
    assert pf.classify(call("q", "{}", ok=False, error="WhoKnows")) == "permanent"


def test_a_failure_with_no_error_string_is_permanent(pf: ModuleType) -> None:
    assert pf.classify(call("q", "{}", ok=False)) == "permanent"


def test_a_permanent_fault_gets_no_attempts(pf: ModuleType) -> None:
    cap = pf.fault_cap()
    state = State(results=(call("q", "{}", ok=False, error="unknown tool"),))
    assert cap.refuses(state) is not None
    assert "permanent" in cap.refuses(state)


def test_three_transient_faults_are_tolerated(pf: ModuleType) -> None:
    cap = pf.fault_cap()
    three = tuple(call("q", "{}", ok=False, error="TimeoutError") for _ in range(3))
    assert cap.refuses(State(results=three)) is None
    assert cap.refuses(State(results=three + three[:1])) is not None


def test_the_fault_cap_names_itself_and_its_stop(pf: ModuleType) -> None:
    cap = pf.fault_cap()
    assert cap.name == "faults<0p/3t" and cap.stop == "tool_errors"


def test_a_clean_run_is_not_refused(pf: ModuleType) -> None:
    assert pf.fault_cap().refuses(State(results=(call("lookup", "9.99"),))) is None


# --- group six: the stack -----------------------------------------------------------


def test_an_empty_stack_admits(pf: ModuleType) -> None:
    assert pf.admit([], State()).allowed


def test_a_step_cap_refuses_at_the_ceiling(pf: ModuleType) -> None:
    assert not pf.admit([step_cap(4)], State(steps=4)).allowed
    assert pf.admit([step_cap(4)], State(steps=3)).allowed


def test_an_admission_names_the_cap_and_its_stop(pf: ModuleType) -> None:
    verdict = pf.admit([step_cap(2)], State(steps=2))
    assert verdict.cap == "steps<2" and verdict.stop == "step_limit" and verdict.detail


def test_an_allowed_admission_names_nothing(pf: ModuleType) -> None:
    verdict = pf.admit([step_cap(9)], State(steps=1))
    assert verdict.allowed and verdict.cap == "" and verdict.stop == ""


def test_the_first_cap_in_the_stack_wins(pf: ModuleType) -> None:
    state = State(steps=9, usd=100.0)
    assert pf.admit([step_cap(2), spend_cap(1.0)], state).cap == "steps<2"
    assert pf.admit([spend_cap(1.0), step_cap(2)], state).cap == "spend<$1"


def test_a_token_cap_prices_the_pending_step(pf: ModuleType) -> None:
    """The half the audited governor leaves out: the breaching step has not run."""
    assert pf.admit([token_cap(1_000)], State(tokens=900, next_tokens=50)).allowed
    assert not pf.admit([token_cap(1_000)], State(tokens=900, next_tokens=200)).allowed


def test_a_request_cap_is_about_one_step_not_the_run(pf: ModuleType) -> None:
    assert pf.admit([request_cap(4_000)], State(tokens=10**6, next_tokens=100)).allowed
    assert not pf.admit([request_cap(4_000)], State(next_tokens=8_000)).allowed


def test_marginal_reports_every_cap_including_the_zeros(pf: ModuleType) -> None:
    caps = [step_cap(2), spend_cap(1_000.0)]
    rows = pf.marginal(caps, [State(steps=index) for index in range(4)])
    assert set(rows) == {"steps<2", "spend<$1000"}
    assert rows["spend<$1000"] == 0


def test_marginal_counts_only_what_no_other_cap_caught(pf: ModuleType) -> None:
    caps = [step_cap(2), token_cap(10)]
    both = State(steps=5, tokens=100)
    only_steps = State(steps=5, tokens=0)
    rows = pf.marginal(caps, [both, only_steps])
    assert rows["steps<2"] == 1 and rows["tokens<10"] == 0


def test_a_cap_alone_in_the_stack_is_marginal_for_everything_it_catches(pf: ModuleType) -> None:
    assert pf.marginal([step_cap(2)], [State(steps=5), State(steps=0)]) == {"steps<2": 1}


def test_marginal_over_no_states_is_all_zeros(pf: ModuleType) -> None:
    assert pf.marginal([step_cap(2), token_cap(10)], []) == {"steps<2": 0, "tokens<10": 0}


# --- the numbers the chapter quotes ---------------------------------------------------


def test_the_two_repeat_modes_differ_on_exactly_two_rows(pf: ModuleType) -> None:
    """One event bought, one event paid. The chapter's central comparison."""
    rows = load_labelled()
    split = [
        row.id
        for row in rows
        if (pf.repeated(row.results, mode="consecutive") is None)
        != (pf.repeated(row.results, mode="window") is None)
    ]
    assert set(split) == {"stuck-alternate", "healthy-editloop"}


def test_window_mode_buys_recall_and_pays_in_false_positives(pf: ModuleType) -> None:
    rows = load_labelled()
    left = pf.score(lambda r: pf.repeated(r, mode="consecutive"), rows)
    right = pf.score(lambda r: pf.repeated(r, mode="window"), rows)
    assert right.recall > left.recall
    assert right.false_positive_rate > left.false_positive_rate == 0.0


def test_the_three_detectors_lose_disjoint_cases(pf: ModuleType) -> None:
    rows = load_labelled()
    fired = {
        name: {row.id for row in rows if detector(row.results) is not None}
        for name, detector in (
            ("repeat", pf.repeated),
            ("walk", pf.walking),
            ("stall", pf.stalling),
        )
    }
    assert fired["repeat"] != fired["walk"] != fired["stall"] != fired["repeat"]


def test_the_walk_check_is_worth_more_per_firing_than_the_stall_check(pf: ModuleType) -> None:
    """Right, late. Neither precision nor recall can express it; ``lead`` does."""
    rows = load_labelled()
    assert pf.score(pf.stalling, rows).lead < 1.0 < pf.score(pf.walking, rows).lead


def test_the_stall_check_never_kills_a_working_run_on_this_set(pf: ModuleType) -> None:
    assert pf.score(pf.stalling, load_labelled()).false_positive_rate == 0.0


def test_the_derived_and_authored_layers_do_not_agree(pf: ModuleType) -> None:
    """Which is why the chapter reports them separately."""
    rows = load_labelled()
    derived = pf.score(pf.walking, rows, layer="derived")
    authored = pf.score(pf.walking, rows, layer="authored")
    assert derived.recall != authored.recall


def test_the_audited_five_layer_stack_has_four_layers_that_never_fire(pf: ModuleType) -> None:
    """Its own settings, on its own runaway profile."""
    caps: list[Cap] = [
        request_cap(10_000),
        step_cap(200),
        spend_cap(50.0),
        token_cap(10**9),
        spend_cap(500.0),
    ]
    states: list[State] = []
    tokens, usd = 0, 0.0
    for turn in range(201):
        step = 8_000 if turn >= 30 else 2_500
        states.append(
            State(
                steps=turn, tokens=tokens, usd=usd, next_tokens=step, next_usd=step / 1000 * 0.003
            )
        )
        tokens += step
        usd += step / 1000 * 0.003
    rows = pf.marginal(caps, states)
    assert rows["steps<200"] == 1
    assert [name for name, count in rows.items() if count == 0] == [
        "request<10000",
        "spend<$50",
        "tokens<1000000000",
        "spend<$500",
    ]
