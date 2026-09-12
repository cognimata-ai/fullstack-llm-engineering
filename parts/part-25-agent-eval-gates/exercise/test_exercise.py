"""Grades exercise 25. Red against starter.py, green against solution.py.

Every check takes its facts as arguments. Nothing here opens a socket, reads an
environment variable or imports a model.
"""

from __future__ import annotations

import pytest
from fixtures import (
    ALIASES,
    AMBIGUOUS,
    ASSERTIONS,
    BASELINE,
    BROKEN,
    EXPENSIVE,
    FORBIDDEN,
    FULL,
    GOOD,
    GUESSED,
    MISORDERED,
    NO_LOOKUP,
    RELEASES,
    RUNS,
    TIGHT,
    UNBOUNDED,
    Call,
    Check,
    Harness,
    Run,
)


def outcomes(release_id: str) -> dict[str, str]:
    return dict(next(row for row in RELEASES if row[0] == release_id)[2])


def labels() -> list[bool]:
    return [good for _, good, _ in RELEASES]


# --- group one: the schema ------------------------------------------------------


def test_a_canonical_key_is_returned_unchanged(ex) -> None:
    for key in ASSERTIONS:
        assert ex.canonical_key(key) == key


def test_every_recorded_alias_normalises(ex) -> None:
    for alias, canonical in ALIASES.items():
        assert ex.canonical_key(alias) == canonical


def test_forbidden_tools_becomes_forbidden_calls(ex) -> None:
    assert ex.canonical_key("forbidden_tools") == "forbidden_calls"


def test_cost_cap_becomes_max_cost_usd(ex) -> None:
    assert ex.canonical_key("cost_cap") == "max_cost_usd"


def test_the_ambiguous_key_raises(ex) -> None:
    for key in AMBIGUOUS:
        with pytest.raises(ValueError):
            ex.canonical_key(key)


def test_the_ambiguous_key_names_both_readings(ex) -> None:
    with pytest.raises(ValueError, match="forbidden_calls"):
        ex.canonical_key("forbidden")


def test_an_unknown_key_raises_rather_than_being_ignored(ex) -> None:
    with pytest.raises(ValueError):
        ex.canonical_key("must_be_nice")


def test_an_unknown_key_is_not_silently_dropped_by_read_case(ex) -> None:
    with pytest.raises(ValueError):
        ex.read_case({"must_call": ["a"], "must_be_nice": True})


def test_read_case_normalises_every_key(ex) -> None:
    got = ex.read_case({"forbidden_tools": ["x"], "cost_cap": 1.0, "max_turns": 4})
    assert set(got) == {"forbidden_calls", "max_cost_usd", "max_steps"}


def test_read_case_keeps_the_values(ex) -> None:
    assert ex.read_case({"forbidden_tools": ["x"]})["forbidden_calls"] == ["x"]


def test_an_empty_case_raises(ex) -> None:
    with pytest.raises(ValueError):
        ex.read_case({})


def test_read_case_refuses_the_ambiguous_key(ex) -> None:
    with pytest.raises(ValueError):
        ex.read_case({"forbidden": ["x"]})


# --- group one: matching --------------------------------------------------------


def test_exact_needs_the_whole_string(ex) -> None:
    assert ex.match_arg("a b", "a b", "exact")
    assert not ex.match_arg("a b c", "a b", "exact")


def test_exact_ignores_case_and_spacing(ex) -> None:
    assert ex.match_arg("  A   B ", "a b", "exact")


def test_contains_is_a_substring(ex) -> None:
    assert ex.match_arg("we use pnpm here", "npm", "contains")


def test_tokens_is_not_a_substring(ex) -> None:
    assert not ex.match_arg("we use pnpm here", "npm", "tokens")


def test_tokens_finds_a_whole_word(ex) -> None:
    assert ex.match_arg("we use npm here", "npm", "tokens")


def test_tokens_does_not_find_a_digit_inside_a_stock_code(ex) -> None:
    assert not ex.match_arg("stock code SKU-0902", "902", "tokens")


def test_a_non_string_compares_by_equality(ex) -> None:
    assert ex.match_arg(10, 10, "contains")
    assert not ex.match_arg(10, 1, "contains")


def test_an_integer_does_not_substring_match(ex) -> None:
    assert not ex.match_arg(10, "1", "contains")


def test_an_unknown_matcher_raises(ex) -> None:
    with pytest.raises(ValueError):
        ex.match_arg("a", "a", "vibes")


# --- group two: the checks ------------------------------------------------------


def test_must_call_passes_when_the_tool_ran(ex) -> None:
    (check,) = ex.check_calls(GOOD, ["lookup"], succeed=False)
    assert check.outcome == "pass"
    assert check.kind == "must_call"


def test_must_call_fails_when_it_did_not(ex) -> None:
    (check,) = ex.check_calls(GUESSED, ["lookup"], succeed=False)
    assert check.outcome == "fail"


def test_must_call_passes_on_a_call_that_failed(ex) -> None:
    (check,) = ex.check_calls(BROKEN, ["lookup"], succeed=False)
    assert check.outcome == "pass"


def test_must_succeed_is_the_assertion_that_sees_it(ex) -> None:
    (check,) = ex.check_calls(BROKEN, ["lookup"], succeed=True)
    assert check.outcome == "fail"
    assert check.kind == "must_succeed"


def test_must_succeed_passes_when_one_of_several_calls_worked(ex) -> None:
    run = Run(id="x", calls=(Call("t", ok=False), Call("t", ok=True)), steps=3)
    (check,) = ex.check_calls(run, ["t"], succeed=True)
    assert check.outcome == "pass"


def test_must_succeed_fails_when_the_tool_never_ran(ex) -> None:
    (check,) = ex.check_calls(GUESSED, ["lookup"], succeed=True)
    assert check.outcome == "fail"


def test_check_calls_returns_one_check_per_name(ex) -> None:
    assert len(ex.check_calls(GOOD, ["lookup", "search", "calculate"], succeed=False)) == 3


def test_check_calls_carries_the_tool_name_as_detail(ex) -> None:
    (check,) = ex.check_calls(GOOD, ["search"], succeed=False)
    assert check.detail == "search"


def test_no_call_check_is_ever_inapplicable(ex) -> None:
    for run in RUNS:
        for succeed in (True, False):
            checks = ex.check_calls(run, ["lookup", "ghost"], succeed=succeed)
            assert all(c.outcome in ("pass", "fail") for c in checks)


def test_order_passes_when_the_first_precedes_the_second(ex) -> None:
    (check,) = ex.check_order(MISORDERED, [["calculate", "lookup"]])
    assert check.outcome == "pass"


def test_order_fails_when_it_does_not(ex) -> None:
    (check,) = ex.check_order(MISORDERED, [["lookup", "calculate"]])
    assert check.outcome == "fail"


def test_order_is_inapplicable_when_only_one_of_the_pair_ran(ex) -> None:
    (check,) = ex.check_order(GOOD, [["lookup", "calculate"]])
    assert check.outcome == "inapplicable"


def test_order_is_inapplicable_when_neither_ran(ex) -> None:
    (check,) = ex.check_order(GUESSED, [["lookup", "calculate"]])
    assert check.outcome == "inapplicable"


def test_order_reads_the_first_occurrence(ex) -> None:
    run = Run(id="x", calls=(Call("a"), Call("b"), Call("a")), steps=4)
    (check,) = ex.check_order(run, [["a", "b"]])
    assert check.outcome == "pass"


def test_order_detail_names_the_pair(ex) -> None:
    (check,) = ex.check_order(GOOD, [["lookup", "search"]])
    assert check.detail == "lookup -> search"


def test_order_returns_one_check_per_pair(ex) -> None:
    assert len(ex.check_order(GOOD, [["lookup", "search"], ["search", "lookup"]])) == 2


# --- group two: the verdict for a case -----------------------------------------


def test_a_failure_makes_the_case_fail(ex) -> None:
    checks = [Check("must_call", "pass"), Check("order", "fail")]
    assert ex.outcome_of(checks) == "fail"


def test_a_failure_beats_an_inapplicable(ex) -> None:
    checks = [Check("order", "inapplicable"), Check("must_call", "fail")]
    assert ex.outcome_of(checks) == "fail"


def test_a_case_with_nothing_exercised_is_inapplicable(ex) -> None:
    checks = [Check("order", "inapplicable"), Check("args_match", "inapplicable")]
    assert ex.outcome_of(checks) == "inapplicable"


def test_one_applied_check_is_enough_to_pass(ex) -> None:
    checks = [Check("order", "inapplicable"), Check("must_call", "pass")]
    assert ex.outcome_of(checks) == "pass"


def test_an_empty_case_is_inapplicable_not_pass(ex) -> None:
    assert ex.outcome_of([]) == "inapplicable"


def test_all_passing_is_a_pass(ex) -> None:
    assert ex.outcome_of([Check("must_call", "pass")]) == "pass"


# --- group two: reachability ----------------------------------------------------


def test_must_call_is_live_when_the_tool_is_registered(ex) -> None:
    assert ex.reach("must_call", "lookup", None, FULL) == "live"


def test_must_call_is_impossible_when_the_tool_was_renamed_away(ex) -> None:
    assert ex.reach("must_call", "lookup", None, NO_LOOKUP) == "impossible"


def test_must_succeed_is_impossible_on_the_same_grounds(ex) -> None:
    assert ex.reach("must_succeed", "lookup", None, NO_LOOKUP) == "impossible"


def test_forbidden_is_vacuous_when_nothing_can_call_it(ex) -> None:
    assert ex.reach("forbidden_calls", "web_search", None, FULL) == "vacuous"


def test_forbidden_is_live_when_the_tool_is_registered(ex) -> None:
    assert ex.reach("forbidden_calls", "search", None, FULL) == "live"


def test_order_is_live_when_both_tools_exist(ex) -> None:
    assert ex.reach("order", "lookup -> search", None, FULL) == "live"


def test_order_is_vacuous_when_one_of_the_pair_is_missing(ex) -> None:
    assert ex.reach("order", "lookup -> search", None, NO_LOOKUP) == "vacuous"


def test_args_match_is_vacuous_for_an_unregistered_tool(ex) -> None:
    assert ex.reach("args_match", "web_search", None, FULL) == "vacuous"


def test_args_match_is_live_for_a_registered_one(ex) -> None:
    assert ex.reach("args_match", "search", None, FULL) == "live"


def test_a_step_cap_looser_than_the_loop_can_never_fail(ex) -> None:
    assert ex.reach("max_steps", "", 20, FULL) == "vacuous"


def test_a_step_cap_equal_to_the_loop_s_own_can_never_fail(ex) -> None:
    assert ex.reach("max_steps", "", 12, FULL) == "vacuous"


def test_a_step_cap_inside_the_loop_is_live(ex) -> None:
    assert ex.reach("max_steps", "", 4, FULL) == "live"


def test_a_cost_cap_above_the_budget_can_never_fail(ex) -> None:
    assert ex.reach("max_cost_usd", "", 1.0, FULL) == "vacuous"


def test_a_cost_cap_inside_the_budget_is_live(ex) -> None:
    assert ex.reach("max_cost_usd", "", 0.01, FULL) == "live"


def test_a_tight_loop_makes_more_caps_vacuous(ex) -> None:
    assert ex.reach("max_steps", "", 8, TIGHT) == "vacuous"
    assert ex.reach("max_cost_usd", "", 0.01, TIGHT) == "vacuous"


def test_an_undeclared_bound_leaves_every_cap_live(ex) -> None:
    assert ex.reach("max_steps", "", 999, UNBOUNDED) == "live"
    assert ex.reach("max_cost_usd", "", 999.0, UNBOUNDED) == "live"


def test_an_answer_assertion_is_always_live(ex) -> None:
    assert ex.reach("must_include", "", ["x"], FULL) == "live"


# --- group two: coverage --------------------------------------------------------


def test_coverage_counts_the_three_verdicts(ex) -> None:
    cover = ex.coverage_of(["live", "live", "vacuous", "impossible"])
    assert (cover.live, cover.vacuous, cover.impossible) == (2, 1, 1)
    assert cover.assertions == 4


def test_the_live_rate_is_over_every_assertion(ex) -> None:
    assert ex.coverage_of(["live", "vacuous"]).live_rate == 0.5


def test_coverage_of_nothing_is_a_zero_live_rate(ex) -> None:
    assert ex.coverage_of([]).live_rate == 0.0


def test_a_suite_of_vacuous_assertions_has_no_live_ones(ex) -> None:
    assert ex.coverage_of(["vacuous"] * 5).live == 0


def test_coverage_runs_over_the_real_suite(ex) -> None:
    verdicts = [
        ex.reach("must_call", name, None, FULL) for name in ("lookup", "search", "calculate")
    ]
    verdicts.append(ex.reach("forbidden_calls", "web_search", None, FULL))
    cover = ex.coverage_of(verdicts)
    assert cover.live == 3 and cover.vacuous == 1


# --- group three: the threshold a suite can express ----------------------------


def test_ninety_five_per_cent_of_twenty_five_is_twenty_four(ex) -> None:
    quant = ex.realised(25, 0.95)
    assert quant.needed == 24
    assert quant.realised == 0.96


def test_the_gap_is_how_much_stricter_the_suite_really_is(ex) -> None:
    assert ex.realised(25, 0.95).gap == 0.01


def test_thirty_cases_cannot_express_ninety_five_per_cent_either(ex) -> None:
    assert ex.realised(30, 0.95).needed == 29


def test_some_sizes_express_it_exactly(ex) -> None:
    for cases in (20, 40, 60):
        assert ex.realised(cases, 0.95).gap == 0.0


def test_a_threshold_of_one_needs_every_case(ex) -> None:
    assert ex.realised(7, 1.0).needed == 7


def test_a_threshold_of_zero_needs_nothing(ex) -> None:
    assert ex.realised(7, 0.0).needed == 0


def test_realised_refuses_an_empty_suite(ex) -> None:
    with pytest.raises(ValueError):
        ex.realised(0, 0.95)


def test_realised_refuses_a_rate_outside_the_unit_interval(ex) -> None:
    with pytest.raises(ValueError):
        ex.realised(10, 1.5)
    with pytest.raises(ValueError):
        ex.realised(10, -0.1)


def test_realised_keeps_the_written_rate_for_the_report(ex) -> None:
    assert ex.realised(25, 0.95).written == 0.95


# --- group three: the flake arithmetic -----------------------------------------


def test_the_published_plan_blocks_three_clean_releases_in_four(ex) -> None:
    assert ex.false_block(135, 0.01) == 0.7425


def test_a_sixty_case_suite_blocks_nearly_half(ex) -> None:
    assert ex.false_block(60, 0.01) == 0.4528


def test_a_bigger_suite_makes_a_hard_gate_worse(ex) -> None:
    assert ex.false_block(135, 0.01) > ex.false_block(25, 0.01)


def test_no_flake_means_no_false_block(ex) -> None:
    assert ex.false_block(500, 0.0) == 0.0


def test_certain_flake_blocks_everything(ex) -> None:
    assert ex.false_block(10, 1.0) == 1.0


def test_one_case_is_just_the_flake_rate(ex) -> None:
    assert ex.false_block(1, 0.25) == 0.25


def test_an_allowance_softens_it(ex) -> None:
    assert ex.false_block(135, 0.01, allow=1) < ex.false_block(135, 0.01)


def test_three_regressions_of_slack_bring_it_under_five_per_cent(ex) -> None:
    assert ex.false_block(135, 0.01, allow=2) > 0.05
    assert ex.false_block(135, 0.01, allow=3) < 0.05


def test_an_allowance_at_least_the_suite_size_never_blocks(ex) -> None:
    assert ex.false_block(10, 0.5, allow=10) == 0.0


def test_false_block_refuses_an_empty_suite(ex) -> None:
    with pytest.raises(ValueError):
        ex.false_block(0, 0.01)


def test_false_block_refuses_a_rate_outside_the_unit_interval(ex) -> None:
    with pytest.raises(ValueError):
        ex.false_block(10, 2.0)


def test_false_block_refuses_a_negative_allowance(ex) -> None:
    with pytest.raises(ValueError):
        ex.false_block(10, 0.01, allow=-1)


# --- group three: the decision --------------------------------------------------


def test_a_lost_case_blocks(ex) -> None:
    decision = ex.decide(BASELINE, outcomes("r2-rename"))
    assert decision.verdict == "block"
    assert set(decision.blocking) == {"tc-price", "tc-lead", "tc-claim"}


def test_a_clean_release_ships(ex) -> None:
    assert ex.decide(BASELINE, outcomes("r1-reword")).verdict == "ship"


def test_narrowing_the_retriever_ships_because_the_trajectory_did_not_move(ex) -> None:
    assert ex.decide(BASELINE, outcomes("r3-narrow")).verdict == "ship"


def test_a_case_that_went_inapplicable_is_not_a_regression(ex) -> None:
    current = dict(BASELINE, **{"tc-price": "inapplicable"})
    assert ex.decide(BASELINE, current).verdict == "ship"
    assert ex.decide(BASELINE, current).blocking == ()


def test_a_case_that_was_already_failing_is_not_a_new_regression(ex) -> None:
    base = dict(BASELINE, **{"tc-price": "fail"})
    assert ex.decide(base, outcomes("r4-drop")).verdict == "block"
    assert "tc-price" not in ex.decide(base, outcomes("r4-drop")).blocking


def test_a_newly_passing_case_is_reported(ex) -> None:
    base = dict(BASELINE, **{"tc-price": "fail"})
    decision = ex.decide(base, outcomes("r1-reword"))
    assert decision.gained == ("tc-price",)


def test_an_allowance_ships_a_single_regression(ex) -> None:
    assert ex.decide(BASELINE, outcomes("r5-extra-step"), allow=1).verdict == "ship"


def test_a_soft_failed_release_still_names_what_it_dropped(ex) -> None:
    decision = ex.decide(BASELINE, outcomes("r5-extra-step"), allow=1)
    assert decision.blocking == ("tc-price",)


def test_an_allowance_does_not_cover_three_regressions(ex) -> None:
    assert ex.decide(BASELINE, outcomes("r2-rename"), allow=1).verdict == "block"


# --- group three: the gate ------------------------------------------------------


def test_a_holding_precondition_lets_the_policy_run(ex) -> None:
    decision = ex.gate(BASELINE, outcomes("r2-rename"), {"resolves": True, "live": True})
    assert decision.verdict == "block"
    assert decision.undecided_because == ()


def test_a_failed_precondition_blocks_by_default(ex) -> None:
    decision = ex.gate(BASELINE, outcomes("r1-reword"), {"live": False})
    assert decision.verdict == "block"
    assert decision.undecided_because == ("live",)


def test_a_failed_precondition_can_ship_instead(ex) -> None:
    decision = ex.gate(BASELINE, outcomes("r2-rename"), {"live": False}, on_undecided="ship")
    assert decision.verdict == "ship"


def test_an_undecided_gate_names_no_blocking_cases(ex) -> None:
    decision = ex.gate(BASELINE, outcomes("r2-rename"), {"live": False})
    assert decision.blocking == ()


def test_every_failing_precondition_is_reported(ex) -> None:
    decision = ex.gate(
        BASELINE, outcomes("r1-reword"), {"resolves": False, "live": False, "clean": True}
    )
    assert decision.undecided_because == ("resolves", "live")


def test_preconditions_run_before_the_policy(ex) -> None:
    decision = ex.gate(BASELINE, outcomes("r4-drop"), {"live": False}, on_undecided="ship")
    assert decision.verdict == "ship"


def test_an_unknown_undecided_policy_raises(ex) -> None:
    with pytest.raises(ValueError):
        ex.gate(BASELINE, outcomes("r1-reword"), {}, on_undecided="shrug")


def test_no_preconditions_means_the_policy_decides(ex) -> None:
    assert ex.gate(BASELINE, outcomes("r4-drop"), {}).verdict == "block"


# --- group three: scoring the gate ----------------------------------------------


def test_both_error_rates_are_over_their_own_populations(ex) -> None:
    confusion = ex.score_gate([True, True, False, False], [True, False, False, True])
    assert confusion.true_ship == 1 and confusion.false_block == 1
    assert confusion.true_block == 1 and confusion.false_ship == 1
    assert confusion.false_block_rate == 0.5
    assert confusion.false_ship_rate == 0.5


def test_a_gate_that_ships_everything_blocks_nothing(ex) -> None:
    confusion = ex.score_gate([True, False, False], [True, True, True])
    assert confusion.false_block == 0
    assert confusion.false_ship_rate == 1.0


def test_a_gate_that_blocks_everything_ships_nothing(ex) -> None:
    confusion = ex.score_gate([True, True, False], [False, False, False])
    assert confusion.false_ship == 0
    assert confusion.false_block_rate == 1.0


def test_the_majority_baseline_is_the_commoner_label(ex) -> None:
    assert ex.score_gate([True, True, True, False], [True] * 4).majority == 0.75


def test_accuracy_can_equal_the_constant(ex) -> None:
    confusion = ex.score_gate([True, True, True, False], [True] * 4)
    assert confusion.accuracy == 0.75
    assert confusion.lift == 0.0


def test_score_gate_refuses_unequal_lengths(ex) -> None:
    with pytest.raises(ValueError):
        ex.score_gate([True, False], [True])


def test_score_gate_refuses_an_empty_sequence(ex) -> None:
    with pytest.raises(ValueError):
        ex.score_gate([], [])


# --- the whole thing, over the labelled releases --------------------------------


def test_the_trajectory_suite_ships_the_narrowed_release(ex) -> None:
    shipped = [ex.gate(BASELINE, dict(row), {}).verdict != "block" for _, _, row in RELEASES]
    confusion = ex.score_gate(labels(), shipped)
    assert confusion.false_ship >= 1
    assert confusion.false_block >= 1


def test_the_suite_blocks_at_least_one_release_it_should_not_have(ex) -> None:
    shipped = [ex.gate(BASELINE, dict(row), {}).verdict != "block" for _, _, row in RELEASES]
    blocked_good = [
        rid for (rid, good, row), ship in zip(RELEASES, shipped, strict=True) if good and not ship
    ]
    assert "r2-rename" in blocked_good


def test_declaring_the_rename_undecided_does_not_fix_the_error_rate(ex) -> None:
    naive = [ex.gate(BASELINE, dict(row), {}).verdict != "block" for _, _, row in RELEASES]
    guarded = [
        ex.gate(BASELINE, dict(row), {"live": rid != "r2-rename"}).verdict != "block"
        for rid, _, row in RELEASES
    ]
    assert (
        ex.score_gate(labels(), naive).false_block == ex.score_gate(labels(), guarded).false_block
    )


def test_a_case_over_every_shipped_run_produces_one_check_per_name(ex) -> None:
    for run in RUNS:
        assert len(ex.check_calls(run, ["lookup"], succeed=False)) == 1


def test_the_expensive_run_is_only_caught_by_a_cost_cap(ex) -> None:
    assert ex.check_calls(EXPENSIVE, ["lookup", "search"], succeed=True)[0].outcome == "pass"
    assert ex.reach("max_cost_usd", "", 0.005, FULL) == "live"


def test_the_forbidden_run_is_caught_only_where_the_tool_is_registered(ex) -> None:
    assert ex.reach("forbidden_calls", "web_search", None, FULL) == "vacuous"
    registered = Harness(tools=("lookup", "search", "web_search"), max_steps=12)
    assert ex.reach("forbidden_calls", "web_search", None, registered) == "live"
    assert "web_search" in FORBIDDEN.names
