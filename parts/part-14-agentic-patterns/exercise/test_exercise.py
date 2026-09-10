"""The grader for Exercise 14.

Red against `starter.py`, green against `solution.py`. Every check takes its
facts as arguments: no model, no socket, no environment. The four that read this
part's committed JSON read it through `fixtures.py`.
"""

from __future__ import annotations

from types import ModuleType

import pytest
from fixtures import (
    ACCEPTABLE,
    ORDER,
    RATCHET,
    REFUSED,
    ROWS,
    SENTINEL,
    SHARED_CLAIMS,
    SPECS,
    UNSCORED,
    Candidate,
    LedgerRow,
    PatternSpec,
    Position,
    load_critiques,
    positions_from,
)

# --- group one: the bill, before the task -------------------------------------


def test_one_call_is_one_call(pf: ModuleType) -> None:
    assert pf.call_count(PatternSpec("direct")) == (1, 1)


def test_reflection_is_one_plus_two_per_round(pf: ModuleType) -> None:
    assert pf.call_count(PatternSpec("reflect", rounds=2))[1] == 5
    assert pf.call_count(PatternSpec("reflect", rounds=5))[1] == 11


def test_reflection_can_converge_after_the_first_critique(pf: ModuleType) -> None:
    assert pf.call_count(PatternSpec("reflect", rounds=3))[0] == 2


def test_zero_rounds_of_reflection_is_one_call(pf: ModuleType) -> None:
    assert pf.call_count(PatternSpec("reflect", rounds=0)) == (1, 1)


def test_a_debate_is_rounds_times_participants_plus_a_judge(pf: ModuleType) -> None:
    assert pf.call_count(PatternSpec("debate", rounds=2, participants=3)) == (7, 7)


def test_counting_the_final_round_saves_the_judge_call(pf: ModuleType) -> None:
    assert pf.call_count(PatternSpec("debate", rounds=2, participants=3, judge=False)) == (6, 6)


def test_a_debate_never_stops_early_so_its_floor_is_its_ceiling(pf: ModuleType) -> None:
    floor, worst = pf.call_count(PatternSpec("debate", rounds=4, participants=2))
    assert floor == worst == 9


def test_react_is_bounded_by_the_cap_you_set(pf: ModuleType) -> None:
    assert pf.call_count(PatternSpec("react", max_steps=8)) == (1, 8)


def test_plan_and_solve_is_priced_by_the_plan_not_by_the_constructor(pf: ModuleType) -> None:
    """The finding: `plan_steps` is the output of the first call."""
    spec = PatternSpec("plan", max_steps=8)
    assert pf.call_count(spec, plan_steps=3)[1] == 4
    assert pf.call_count(spec, plan_steps=11)[1] == 9  # the cap truncates the plan
    assert pf.call_count(spec)[1] == 9  # no plan yet: the worst case is the cap


def test_a_planner_whose_reply_holds_no_plan_stops_after_one_call(pf: ModuleType) -> None:
    assert pf.call_count(PatternSpec("plan", max_steps=8))[0] == 1


def test_an_unknown_pattern_raises_rather_than_guessing(pf: ModuleType) -> None:
    with pytest.raises(ValueError):
        pf.call_count(PatternSpec("homegrown"))
    with pytest.raises(ValueError):
        pf.prompt_order(PatternSpec("homegrown"))


def test_every_spec_prices_and_the_floor_never_exceeds_the_ceiling(pf: ModuleType) -> None:
    for spec in SPECS:
        floor, worst = pf.call_count(spec, plan_steps=3)
        assert 1 <= floor <= worst, spec


def test_the_prompt_column_is_not_the_call_column(pf: ModuleType) -> None:
    assert pf.prompt_order(PatternSpec("direct")) == "O(1)"
    assert pf.prompt_order(PatternSpec("reflect", rounds=2)) == "O(k)"
    assert pf.prompt_order(PatternSpec("react", max_steps=8)) == "O(n^2)"
    assert pf.prompt_order(PatternSpec("plan", max_steps=8)) == "O(n^2)"


def test_sharing_a_board_is_what_makes_a_debate_quadratic(pf: ModuleType) -> None:
    shared = PatternSpec("debate", rounds=2, participants=3, share=True)
    alone = PatternSpec("debate", rounds=2, participants=3, share=False)
    assert pf.prompt_order(shared) == "O(r*p^2)"
    assert pf.prompt_order(alone) == "O(r*p)"
    assert pf.call_count(shared) == pf.call_count(alone)


# --- group two: the stop rule --------------------------------------------------


def test_the_sentinel_fires_when_the_phrase_is_there(pf: ModuleType) -> None:
    assert pf.fires("This is correct. No need for improvement.", SENTINEL)


def test_it_does_not_fire_when_the_phrase_is_absent(pf: ModuleType) -> None:
    assert not pf.fires("The empty list returns None.", SENTINEL)


def test_matching_is_case_insensitive(pf: ModuleType) -> None:
    assert pf.fires("NO NEED FOR IMPROVEMENT", SENTINEL)


def test_the_sentinel_fires_on_a_negation_that_contains_it(pf: ModuleType) -> None:
    text = "I would not say there is no need for improvement here: the tiers are wrong."
    assert pf.fires(text, SENTINEL)


def test_token_boundaries_do_not_rescue_the_sentinel(pf: ModuleType) -> None:
    """The phrase really is there. Asking prose a yes/no question is the bug."""
    text = "I would not say there is no need for improvement here."
    assert pf.fires(text, SENTINEL, word_boundary=True)


def test_boundaries_do_remove_the_accidental_substring(pf: ModuleType) -> None:
    assert pf.fires("the codes are fine", "code")
    assert not pf.fires("the codes are fine", "code", word_boundary=True)


def test_a_stop_rule_ships_both_error_rates(pf: ModuleType) -> None:
    score = pf.score_stop_rule([True, False, True, False], [True, False, False, True])
    assert (score.agreed, score.total) == (2, 4)
    assert score.false_stops == 1
    assert score.missed == 1
    assert score.accuracy == pytest.approx(0.5)


def test_a_rule_that_never_fires_still_scores(pf: ModuleType) -> None:
    score = pf.score_stop_rule([False, False], [False, False])
    assert (score.agreed, score.false_stops, score.missed) == (2, 0, 0)


def test_scoring_needs_one_outcome_per_label(pf: ModuleType) -> None:
    with pytest.raises(ValueError):
        pf.score_stop_rule([True], [True, False])


def test_the_sentinel_is_no_better_than_a_coin_on_the_labelled_critiques(
    pf: ModuleType,
) -> None:
    """The part's own eight replies, and the rule the pool ships."""
    critiques = load_critiques()
    fired = [pf.fires(c.text, SENTINEL) for c in critiques]
    score = pf.score_stop_rule(fired, [c.converged for c in critiques])
    assert score.total == 8
    assert score.accuracy <= 0.5
    assert score.false_stops >= 1  # it stops on work the label says is unfinished
    assert score.missed >= 1  # and misses approval written in the reviewer's words


def test_boundaries_move_nothing_on_that_set_either(pf: ModuleType) -> None:
    critiques = load_critiques()
    labels = [c.converged for c in critiques]
    plain = pf.score_stop_rule([pf.fires(c.text, SENTINEL) for c in critiques], labels)
    strict = pf.score_stop_rule(
        [pf.fires(c.text, SENTINEL, word_boundary=True) for c in critiques], labels
    )
    assert plain.agreed == strict.agreed


# --- group three: which candidate gets shipped ---------------------------------


def test_keeping_the_last_returns_the_last(pf: ModuleType) -> None:
    assert pf.choose(RATCHET, keep="last").index == 2


def test_keeping_the_best_returns_the_best(pf: ModuleType) -> None:
    assert pf.choose(RATCHET, keep="best").index == 1


def test_the_pool_ships_a_candidate_it_had_already_scored_worse(pf: ModuleType) -> None:
    last = pf.choose(RATCHET, keep="last")
    best = pf.choose(RATCHET, keep="best")
    assert last.score < best.score


def test_a_tie_keeps_the_earlier_candidate(pf: ModuleType) -> None:
    """Reaching the same score later cost more calls to reach."""
    tied = (Candidate(0, "a", 1.0), Candidate(1, "b", 1.0))
    assert pf.choose(tied, keep="best").index == 0


def test_keeping_the_best_of_unscored_candidates_is_refused(pf: ModuleType) -> None:
    with pytest.raises(ValueError):
        pf.choose(UNSCORED, keep="best")


def test_keeping_the_last_of_unscored_candidates_is_allowed_and_honest(pf: ModuleType) -> None:
    assert pf.choose(UNSCORED, keep="last").index == 1


def test_an_empty_trajectory_and_an_unknown_rule_both_raise(pf: ModuleType) -> None:
    with pytest.raises(ValueError):
        pf.choose((), keep="last")
    with pytest.raises(ValueError):
        pf.choose(RATCHET, keep="middling")


def test_a_trajectory_that_gets_worse_is_detected(pf: ModuleType) -> None:
    assert pf.regresses(RATCHET)


def test_a_trajectory_that_only_improves_is_not(pf: ModuleType) -> None:
    climbing = (Candidate(0, "a", 0.2), Candidate(1, "b", 0.6), Candidate(2, "c", 1.0))
    assert not pf.regresses(climbing)


def test_a_flat_trajectory_does_not_regress(pf: ModuleType) -> None:
    flat = (Candidate(0, "a", 0.5), Candidate(1, "b", 0.5))
    assert not pf.regresses(flat)


def test_unscored_candidates_cannot_regress(pf: ModuleType) -> None:
    assert not pf.regresses(UNSCORED)
    assert not pf.regresses(())


# --- group four: the plan, and what happened -----------------------------------


def test_a_step_naming_a_tool_reports_it(pf: ModuleType) -> None:
    assert pf.tools_named(["lookup the price"], ["lookup", "calculate"]) == ("lookup",)


def test_names_match_on_token_boundaries(pf: ModuleType) -> None:
    assert pf.tools_named(["check the pricing page"], ["price"]) == ()
    assert pf.tools_named(["check the price list"], ["price"]) == ("price",)


def test_repeats_are_kept_and_steps_stay_in_order(pf: ModuleType) -> None:
    steps = ["lookup the first", "lookup the second", "calculate the sum"]
    assert pf.tools_named(steps, ["lookup", "calculate"]) == ("lookup", "lookup", "calculate")


def test_a_step_naming_nothing_contributes_nothing(pf: ModuleType) -> None:
    assert pf.tools_named(["think about it carefully"], ["lookup"]) == ()


def test_a_run_that_did_what_it_said_scores_zero(pf: ModuleType) -> None:
    result = pf.divergence(["lookup", "calculate"], ["lookup", "calculate"])
    assert result.rate == 0.0
    assert result.skipped == () and result.unplanned == ()
    assert result.applicable


def test_order_counts_so_a_set_comparison_would_be_wrong(pf: ModuleType) -> None:
    result = pf.divergence(["lookup", "calculate"], ["calculate", "lookup"])
    assert result.rate > 0.0
    assert result.skipped == () and result.unplanned == ()


def test_skipped_and_unplanned_are_separate_columns(pf: ModuleType) -> None:
    result = pf.divergence(["search", "calculate"], ["lookup", "calculate"])
    assert result.skipped == ("search",)
    assert result.unplanned == ("lookup",)
    assert result.rate == pytest.approx(0.5)


def test_multiplicity_counts_on_both_sides(pf: ModuleType) -> None:
    result = pf.divergence(["lookup"], ["lookup", "lookup", "lookup"])
    assert result.unplanned == ("lookup", "lookup")
    assert result.skipped == ()


def test_a_plan_whose_executor_ran_nothing_diverges_completely(pf: ModuleType) -> None:
    result = pf.divergence(["lookup", "calculate"], [])
    assert result.rate == 1.0
    assert result.skipped == ("lookup", "calculate")
    assert result.applicable


def test_a_plan_naming_no_tool_against_a_run_calling_none_says_nothing(pf: ModuleType) -> None:
    """A metric has a domain of validity; zero over nothing is not a measurement."""
    result = pf.divergence([], [])
    assert result.rate == 0.0
    assert not result.applicable


def test_the_four_readings_are_four_readings(pf: ModuleType) -> None:
    assert pf.reading(0.0, passed=True) == "followed the plan, and the plan was right"
    assert pf.reading(0.0, passed=False) == "followed the plan, and the plan was wrong"
    assert pf.reading(0.5, passed=True) == "ignored the plan and was right anyway"
    assert pf.reading(0.5, passed=False) == "ignored the plan and was wrong"


def test_the_threshold_moves_where_ignored_starts(pf: ModuleType) -> None:
    assert pf.reading(0.3, passed=True, threshold=0.5).startswith("followed")
    assert pf.reading(0.6, passed=True, threshold=0.5).startswith("ignored")


def test_the_committed_plans_have_a_case_on_both_sides_of_the_diagonal(
    pf: ModuleType,
) -> None:
    """Otherwise the instrument has never fired and is an assertion."""
    known = ("calculate", "lookup", "search")
    cases = (
        (["lookup the price of SKU-2201", "calculate two of them"], ["lookup", "calculate"]),
        (["search the articles for the price", "calculate three"], ["lookup", "calculate"]),
    )
    rates = [pf.divergence(pf.tools_named(steps, known), trace).rate for steps, trace in cases]
    assert any(rate == 0.0 for rate in rates)
    assert any(rate > 0.0 for rate in rates)


# --- group five: did the collaboration collaborate? ----------------------------


def test_a_participant_who_restates_their_claim_did_not_move(pf: ModuleType) -> None:
    positions = (
        Position(0, "a", "red"),
        Position(1, "a", "red"),
    )
    assert pf.changed_minds(positions) == ()


def test_a_participant_who_changed_is_reported(pf: ModuleType) -> None:
    positions = (Position(0, "a", "red"), Position(1, "a", "blue"))
    assert pf.changed_minds(positions) == ("a",)


def test_a_participant_is_reported_once_however_often_they_move(pf: ModuleType) -> None:
    positions = (
        Position(0, "a", "red"),
        Position(1, "a", "blue"),
        Position(2, "a", "green"),
    )
    assert pf.changed_minds(positions) == ("a",)


def test_the_shared_debate_moves_the_participant_that_read_the_board(
    pf: ModuleType,
) -> None:
    positions = positions_from(SHARED_CLAIMS, ORDER)
    assert pf.changed_minds(positions) == ("pricer",)


def test_a_debate_nobody_reads_cannot_change_anyone(pf: ModuleType) -> None:
    """Structural: the same prompt every round gets the same reply every round."""
    alone = {name: [turns[0], turns[0]] for name, turns in SHARED_CLAIMS.items()}
    assert pf.changed_minds(positions_from(alone, ORDER)) == ()


def test_the_majority_of_the_final_round_wins(pf: ModuleType) -> None:
    assert pf.decide(positions_from(SHARED_CLAIMS, ORDER), ORDER) == "about 195 pounds"


def test_only_the_final_round_counts(pf: ModuleType) -> None:
    claims = {"a": ["red", "blue"], "b": ["red", "blue"], "c": ["red", "red"]}
    assert pf.decide(positions_from(claims, ["a", "b", "c"]), ["a", "b", "c"]) == "blue"


def test_a_tie_goes_to_the_participant_who_speaks_first(pf: ModuleType) -> None:
    claims = {"a": ["red"], "b": ["blue"]}
    assert pf.decide(positions_from(claims, ["a", "b"]), ["a", "b"]) == "red"
    assert pf.decide(positions_from(claims, ["b", "a"]), ["b", "a"]) == "blue"


def test_no_positions_is_no_answer(pf: ModuleType) -> None:
    assert pf.decide((), ORDER) == ""


def test_muting_a_participant_can_move_the_answer(pf: ModuleType) -> None:
    moved = pf.decisive(SHARED_CLAIMS, ORDER)
    assert moved["analyst"] is True


def test_and_the_one_who_changed_their_mind_was_not_the_decisive_one(
    pf: ModuleType,
) -> None:
    moved = pf.decisive(SHARED_CLAIMS, ORDER)
    assert moved["pricer"] is False
    assert moved["sceptic"] is False


def test_a_debate_of_one_is_decided_by_that_one(pf: ModuleType) -> None:
    assert pf.decisive({"a": ["red"]}, ["a"]) == {"a": True}


def test_every_participant_gets_a_verdict(pf: ModuleType) -> None:
    moved = pf.decisive(SHARED_CLAIMS, ORDER)
    assert set(moved) == set(SHARED_CLAIMS)


# --- group six: what may run ---------------------------------------------------


@pytest.mark.parametrize("source", ACCEPTABLE)
def test_correct_submissions_are_accepted(pf: ModuleType, source: str) -> None:
    """A sandbox that refuses correct code is a sandbox nobody uses."""
    assert pf.refuse(source) == "", source


@pytest.mark.parametrize(("source", "why"), REFUSED)
def test_everything_outside_the_allowlist_is_refused(pf: ModuleType, source: str, why: str) -> None:
    assert pf.refuse(source), f"{why} was accepted"


def test_the_escape_nobody_named_is_gone_with_the_ones_they_did(pf: ModuleType) -> None:
    """`().__class__.__bases__` names nothing a denylist would flag."""
    assert "Attribute" in pf.refuse("def f():\n    return ().__class__.__bases__[0]")


def test_a_submission_that_does_not_parse_is_a_result_rather_than_a_crash(
    pf: ModuleType,
) -> None:
    assert pf.refuse("def f(:\n    return") == "does not parse"


def test_the_reason_names_the_node_that_was_absent(pf: ModuleType) -> None:
    assert "Import" in pf.refuse("import os\ndef f():\n    return 1")
    assert "Try" in pf.refuse(
        "def f():\n    try:\n        return 1\n    except Exception:\n        return 2"
    )


def test_a_starred_parameter_is_a_signature_problem_not_a_body_one(pf: ModuleType) -> None:
    message = pf.refuse("def f(*args):\n    return 1")
    assert "positional" in message


def test_an_allowed_grammar_is_still_not_an_allowed_cost(pf: ModuleType) -> None:
    """Three allowed statements that never return. The bound is a separate job."""
    assert pf.refuse("def f():\n    while True:\n        pass") == ""


# --- group seven: the ledger ---------------------------------------------------


def test_one_summary_per_pattern(pf: ModuleType) -> None:
    summary = pf.summarise(ROWS)
    assert set(summary) == {"direct", "reflect", "react"}


def test_patterns_come_back_in_the_order_they_first_appear(pf: ModuleType) -> None:
    assert list(pf.summarise(ROWS)) == ["direct", "reflect", "react"]


def test_the_totals_are_totals(pf: ModuleType) -> None:
    summary = pf.summarise(ROWS)
    assert summary["reflect"]["tasks"] == 2
    assert summary["reflect"]["passed"] == 1
    assert summary["reflect"]["calls"] == 9


def test_the_tools_column_survives(pf: ModuleType) -> None:
    summary = pf.summarise(ROWS)
    assert summary["react"]["tools"] is True
    assert summary["direct"]["tools"] is False


def test_filtering_to_one_half_of_the_benchmark(pf: ModuleType) -> None:
    lookup = pf.summarise(ROWS, kind="lookup")
    code = pf.summarise(ROWS, kind="code")
    assert lookup["direct"]["tasks"] == 1
    assert lookup["reflect"]["passed"] == 0
    assert code["reflect"]["passed"] == 1


def test_a_tool_free_pattern_scoring_zero_on_the_lookup_half_is_not_a_reasoning_result(
    pf: ModuleType,
) -> None:
    """The column exists so this row cannot be read as one."""
    lookup = pf.summarise(ROWS, kind="lookup")
    assert lookup["reflect"]["passed"] == 0
    assert lookup["reflect"]["tools"] is False


def test_an_empty_ledger_summarises_to_nothing(pf: ModuleType) -> None:
    assert pf.summarise(()) == {}


def test_filtering_to_a_kind_nothing_matches_gives_nothing(pf: ModuleType) -> None:
    assert pf.summarise(ROWS, kind="graph") == {}


def test_the_summary_counts_rows_not_patterns(pf: ModuleType) -> None:
    rows = (*ROWS, LedgerRow("react", "kvm-kit", "lookup", False, 4, True))
    assert pf.summarise(rows)["react"]["tasks"] == 3
    assert pf.summarise(rows)["react"]["calls"] == 8
