"""The release gate, and the arithmetic that decides whether it can be zero-tolerance."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fsllm.errors import ConfigError
from fsllm.gate import (
    DECISIONS,
    ON_UNDECIDED,
    Baseline,
    Gate,
    MaxDrop,
    PassRate,
    Release,
    SuiteRun,
    ZeroTolerance,
    calibrated,
    false_block,
    live_enough,
    load_releases,
    ratchet,
    realised_threshold,
    report,
    reruns_needed,
    resolves,
    score_gate,
    tolerable_flake,
    uncontaminated,
)
from fsllm.trajectory import Case, Check, Coverage, Harness, Result, coverage, load_cases

DATA = Path(__file__).resolve().parents[1] / "parts" / "part-25-agent-eval-gates" / "data"


def result(case_id: str, outcome: str) -> Result:
    """A ``Result`` with one check of the requested outcome."""
    if outcome == "inapplicable":
        return Result(case_id=case_id, run_id="r", checks=(Check("order", "inapplicable"),))
    return Result(case_id=case_id, run_id="r", checks=(Check("must_call", outcome),))  # type: ignore[arg-type]


def suite(release: str, outcomes: dict[str, str], name: str = "tool_call") -> SuiteRun:
    return SuiteRun(
        release=release,
        suite=name,
        results=tuple(result(case_id, outcome) for case_id, outcome in outcomes.items()),
    )


# --- shapes --------------------------------------------------------------------


def test_there_are_three_decisions() -> None:
    assert DECISIONS == ("ship", "block", "undecided")


def test_there_are_three_answers_to_being_undecided() -> None:
    assert ON_UNDECIDED == ("ship", "block", "raise")


def test_a_suite_run_counts_all_three_outcomes() -> None:
    run = suite("r1", {"a": "pass", "b": "fail", "c": "inapplicable"})
    assert (run.passed, run.failed, run.inapplicable) == (1, 1, 1)
    assert run.total == 3


def test_the_pass_rate_denominator_is_what_was_decided() -> None:
    run = suite("r1", {"a": "pass", "b": "inapplicable"})
    assert run.decided == 1
    assert run.rate == 1.0


def test_an_entirely_inapplicable_suite_reports_nothing_rather_than_zero() -> None:
    run = suite("r1", {"a": "inapplicable"})
    assert run.decided == 0
    assert run.rate == 0.0


def test_a_baseline_claims_only_the_passing_cases() -> None:
    base = Baseline.from_run(suite("r0", {"a": "pass", "b": "fail", "c": "inapplicable"}))
    assert base.passing == frozenset({"a"})


def test_a_suite_run_summary_names_the_release() -> None:
    assert "r1" in suite("r1", {"a": "pass"}).summarise()


# --- zero tolerance ------------------------------------------------------------


def test_zero_tolerance_blocks_a_case_that_stopped_passing() -> None:
    base = Baseline.from_run(suite("r0", {"a": "pass", "b": "pass"}))
    decision = ZeroTolerance().decide(base, suite("r1", {"a": "pass", "b": "fail"}))
    assert decision.blocks
    assert decision.blocking == ("b",)


def test_zero_tolerance_ships_when_nothing_was_lost() -> None:
    base = Baseline.from_run(suite("r0", {"a": "pass"}))
    assert ZeroTolerance().decide(base, suite("r1", {"a": "pass"})).ships


def test_zero_tolerance_ignores_a_case_that_was_already_failing() -> None:
    base = Baseline.from_run(suite("r0", {"a": "fail"}))
    assert ZeroTolerance().decide(base, suite("r1", {"a": "fail"})).ships


def test_a_newly_passing_case_is_reported_rather_than_ignored() -> None:
    base = Baseline.from_run(suite("r0", {"a": "fail"}))
    decision = ZeroTolerance().decide(base, suite("r1", {"a": "pass"}))
    assert decision.gained == ("a",)


def test_a_case_that_went_inapplicable_is_not_a_regression() -> None:
    base = Baseline.from_run(suite("r0", {"a": "pass"}))
    assert ZeroTolerance().decide(base, suite("r1", {"a": "inapplicable"})).ships


# --- pass rate and its quantisation --------------------------------------------


def test_a_ninety_five_per_cent_threshold_over_twenty_five_cases_is_ninety_six() -> None:
    quant = realised_threshold(25, 0.95)
    assert quant.needed == 24
    assert quant.realised == 0.96
    assert quant.gap == 0.01
    assert quant.expressible is False


def test_some_suite_sizes_express_the_threshold_exactly() -> None:
    for cases in (20, 40, 60):
        assert realised_threshold(cases, 0.95).expressible


def test_thirty_cases_cannot_express_ninety_five_per_cent() -> None:
    assert realised_threshold(30, 0.95).needed == 29


def test_a_threshold_of_one_needs_every_case() -> None:
    assert realised_threshold(7, 1.0).needed == 7


def test_a_threshold_of_zero_needs_nothing() -> None:
    assert realised_threshold(7, 0.0).needed == 0


def test_realised_threshold_refuses_an_empty_suite() -> None:
    with pytest.raises(ValueError, match="at least one case"):
        realised_threshold(0, 0.95)


def test_realised_threshold_refuses_a_rate_outside_the_unit_interval() -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        realised_threshold(10, 1.5)


def test_pass_rate_blocks_below_the_realised_threshold() -> None:
    base = Baseline.from_run(suite("r0", dict.fromkeys("abcd", "pass")))
    current = suite("r1", {"a": "pass", "b": "pass", "c": "pass", "d": "fail"})
    decision = PassRate(0.95).decide(base, current)
    assert decision.blocks
    assert "realised" in decision.why


def test_pass_rate_is_undecided_when_nothing_was_exercised() -> None:
    base = Baseline.from_run(suite("r0", {"a": "pass"}))
    decision = PassRate(0.95).decide(base, suite("r1", {"a": "inapplicable"}))
    assert decision.verdict == "undecided"


def test_pass_rate_ships_at_the_threshold() -> None:
    base = Baseline.from_run(suite("r0", dict.fromkeys("abcd", "pass")))
    assert (
        PassRate(0.75)
        .decide(base, suite("r1", {"a": "pass", "b": "pass", "c": "pass", "d": "fail"}))
        .ships
    )


# --- max drop ------------------------------------------------------------------


def test_max_drop_ships_inside_its_allowance() -> None:
    base = Baseline.from_run(suite("r0", {"a": "pass", "b": "pass"}))
    decision = MaxDrop(allow=1).decide(base, suite("r1", {"a": "pass", "b": "fail"}))
    assert decision.ships
    assert "inside" in decision.why


def test_max_drop_blocks_beyond_it() -> None:
    base = Baseline.from_run(suite("r0", {"a": "pass", "b": "pass"}))
    assert MaxDrop(allow=1).decide(base, suite("r1", {"a": "fail", "b": "fail"})).blocks


def test_max_drop_with_zero_allowance_is_zero_tolerance() -> None:
    base = Baseline.from_run(suite("r0", {"a": "pass"}))
    current = suite("r1", {"a": "fail"})
    assert MaxDrop(allow=0).decide(base, current).verdict == (
        ZeroTolerance().decide(base, current).verdict
    )


# --- the flake arithmetic ------------------------------------------------------


def test_the_published_plan_blocks_three_clean_releases_in_four() -> None:
    assert false_block(135, 0.01).rate == 0.7425


def test_a_bigger_suite_makes_a_zero_tolerance_gate_worse() -> None:
    small = false_block(25, 0.01).rate
    big = false_block(135, 0.01).rate
    assert big > small


def test_no_flake_means_no_false_block() -> None:
    assert false_block(500, 0.0).rate == 0.0


def test_an_allowance_of_three_brings_the_published_plan_under_five_per_cent() -> None:
    assert false_block(135, 0.01, allow=2).rate > 0.05
    assert false_block(135, 0.01, allow=3).rate < 0.05


def test_the_expected_spurious_failure_count_is_the_product() -> None:
    assert false_block(100, 0.02).expected == 2.0


def test_false_block_refuses_nonsense() -> None:
    with pytest.raises(ValueError, match="at least one case"):
        false_block(0, 0.01)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        false_block(10, 2.0)
    with pytest.raises(ValueError, match="negative"):
        false_block(10, 0.01, allow=-1)


def test_a_hundred_and_thirty_five_cases_need_one_flake_in_thousands() -> None:
    flake = tolerable_flake(135, 0.05)
    assert flake == 0.00038
    assert 1 / flake > 2500


def test_the_tolerable_flake_falls_as_the_suite_grows() -> None:
    assert tolerable_flake(500, 0.05) < tolerable_flake(50, 0.05)


def test_tolerable_flake_round_trips_through_false_block() -> None:
    flake = tolerable_flake(200, 0.10)
    assert abs(false_block(200, flake).rate - 0.10) < 0.01


def test_tolerable_flake_refuses_a_budget_outside_the_open_interval() -> None:
    with pytest.raises(ValueError, match=r"\(0, 1\)"):
        tolerable_flake(10, 0.0)


def test_a_one_in_ten_flake_needs_two_consecutive_failures() -> None:
    assert reruns_needed(0.1).attempts == 2


def test_a_rare_flake_needs_only_the_one_failure() -> None:
    assert reruns_needed(0.01).attempts == 1


def test_a_common_flake_costs_more_reruns() -> None:
    assert reruns_needed(0.3).attempts > reruns_needed(0.1).attempts


def test_the_residual_is_the_flake_raised_to_the_attempts() -> None:
    rerun = reruns_needed(0.2, alpha=0.01)
    assert abs(rerun.residual - 0.2**rerun.attempts) < 1e-9


def test_reruns_needed_refuses_a_certainty() -> None:
    with pytest.raises(ValueError, match=r"\(0, 1\)"):
        reruns_needed(1.0)


# --- preconditions --------------------------------------------------------------


def test_a_five_case_suite_cannot_resolve_anything() -> None:
    assert resolves(5).holds is False


def test_a_fifty_case_suite_can() -> None:
    precondition = resolves(50)
    assert precondition.holds
    assert "change hands" in precondition.why


def test_live_enough_fails_outright_on_an_impossible_assertion() -> None:
    cover = Coverage(
        assertions=10,
        live=9,
        vacuous=0,
        impossible=1,
        by_kind={},
        dead_cases=(),
        broken_cases=("c1",),
    )
    precondition = live_enough(cover)
    assert precondition.holds is False
    assert "rotted" in precondition.why


def test_live_enough_fails_under_the_floor() -> None:
    cover = Coverage(
        assertions=10,
        live=3,
        vacuous=7,
        impossible=0,
        by_kind={},
        dead_cases=(),
        broken_cases=(),
    )
    assert live_enough(cover, floor=0.5).holds is False


def test_live_enough_passes_a_healthy_suite() -> None:
    cover = Coverage(
        assertions=10,
        live=9,
        vacuous=1,
        impossible=0,
        by_kind={},
        dead_cases=(),
        broken_cases=(),
    )
    assert live_enough(cover).holds


def test_uncontaminated_states_both_numbers() -> None:
    precondition = uncontaminated(3, 50)
    assert precondition.holds is False
    assert "3/50" in precondition.why


def test_uncontaminated_passes_a_clean_suite() -> None:
    assert uncontaminated(0, 50).holds


def test_uncontaminated_refuses_an_empty_suite() -> None:
    with pytest.raises(ValueError, match="needs a suite"):
        uncontaminated(0, 0)


def test_calibrated_reads_a_kappa_against_a_floor() -> None:
    assert calibrated(0.85).holds
    assert calibrated(0.11).holds is False


# --- the gate -------------------------------------------------------------------


def test_a_failed_precondition_produces_the_declared_verdict() -> None:
    base = Baseline.from_run(suite("r0", {"a": "pass"}))
    broken = live_enough(
        Coverage(
            assertions=1,
            live=0,
            vacuous=0,
            impossible=1,
            by_kind={},
            dead_cases=(),
            broken_cases=("a",),
        )
    )
    for on_undecided, expected in (("block", "block"), ("ship", "ship")):
        gate = Gate(policy=ZeroTolerance(), preconditions=(broken,), on_undecided=on_undecided)
        decision = gate.decide(base, suite("r1", {"a": "pass"}))
        assert decision.verdict == expected
        assert decision.undecided_because == ("live-enough",)


def test_on_undecided_raise_puts_a_person_in_the_loop() -> None:
    base = Baseline.from_run(suite("r0", {"a": "pass"}))
    broken = live_enough(
        Coverage(
            assertions=1,
            live=0,
            vacuous=0,
            impossible=1,
            by_kind={},
            dead_cases=(),
            broken_cases=("a",),
        )
    )
    gate = Gate(policy=ZeroTolerance(), preconditions=(broken,), on_undecided="raise")
    with pytest.raises(ConfigError, match="cannot decide"):
        gate.decide(base, suite("r1", {"a": "pass"}))


def test_the_gate_defaults_to_blocking_when_it_cannot_decide() -> None:
    assert Gate(policy=ZeroTolerance()).on_undecided == "block"


def test_an_unknown_undecided_policy_raises_at_construction() -> None:
    with pytest.raises(ConfigError, match="on_undecided"):
        Gate(policy=ZeroTolerance(), on_undecided="shrug")


def test_the_gate_refuses_to_compare_two_different_suites() -> None:
    base = Baseline.from_run(suite("r0", {"a": "pass"}, name="tool_call"))
    with pytest.raises(ConfigError, match="is for suite"):
        Gate(policy=ZeroTolerance()).decide(base, suite("r1", {"a": "pass"}, name="regression"))


def test_preconditions_are_checked_before_the_policy() -> None:
    base = Baseline.from_run(suite("r0", {"a": "pass"}))
    broken = live_enough(
        Coverage(
            assertions=1,
            live=0,
            vacuous=0,
            impossible=1,
            by_kind={},
            dead_cases=(),
            broken_cases=("a",),
        )
    )
    gate = Gate(policy=ZeroTolerance(), preconditions=(broken,))
    decision = gate.decide(base, suite("r1", {"a": "fail"}))
    assert decision.undecided_because
    assert decision.blocking == ()


# --- reporting ------------------------------------------------------------------


def test_a_report_prints_every_precondition_including_the_ones_that_held() -> None:
    base = Baseline.from_run(suite("r0", {"a": "pass"}))
    gate = Gate(policy=ZeroTolerance(), preconditions=(resolves(50), uncontaminated(0, 50)))
    text = report(gate, base, suite("r1", {"a": "pass"})).render()
    assert text.count("[ok  ]") == 2
    assert "SHIP" in text


def test_a_report_names_the_blocking_cases() -> None:
    base = Baseline.from_run(suite("r0", {"a": "pass"}))
    text = report(Gate(policy=ZeroTolerance()), base, suite("r1", {"a": "fail"})).render()
    assert "blocking: a" in text


# --- the ratchet -----------------------------------------------------------------


def test_a_pinned_baseline_blocks_every_release_until_the_case_is_fixed() -> None:
    runs = [
        suite("r0", {"a": "pass"}),
        suite("r1", {"a": "fail"}),
        suite("r2", {"a": "fail"}),
        suite("r3", {"a": "fail"}),
    ]
    out = ratchet(ZeroTolerance(), runs, mode="pinned")
    assert len(out.blocked) == 3
    assert out.forgiven == ()


def test_a_rolling_baseline_forgives_after_exactly_one_block() -> None:
    runs = [
        suite("r0", {"a": "pass"}),
        suite("r1", {"a": "fail"}),
        suite("r2", {"a": "fail"}),
        suite("r3", {"a": "fail"}),
    ]
    out = ratchet(ZeroTolerance(), runs, mode="rolling")
    assert out.blocked == ("r1",)
    assert out.forgiven == ("a",)


def test_a_rolling_baseline_loses_a_case_a_release_without_failing_twice() -> None:
    runs = [
        suite("r0", {"a": "pass", "b": "pass", "c": "pass"}),
        suite("r1", {"a": "fail", "b": "pass", "c": "pass"}),
        suite("r2", {"a": "fail", "b": "fail", "c": "pass"}),
        suite("r3", {"a": "fail", "b": "fail", "c": "fail"}),
    ]
    rolling = ratchet(ZeroTolerance(), runs, mode="rolling")
    pinned = ratchet(ZeroTolerance(), runs, mode="pinned")
    assert len(rolling.forgiven) == 3
    assert len(rolling.blocked) == len(pinned.blocked) == 3
    assert rolling.final_passing == 0


def test_ratchet_refuses_an_unknown_mode() -> None:
    with pytest.raises(ValueError, match="pinned"):
        ratchet(ZeroTolerance(), [suite("a", {"x": "pass"})] * 2, mode="sideways")


def test_ratchet_needs_something_to_compare() -> None:
    with pytest.raises(ValueError, match="at least one release"):
        ratchet(ZeroTolerance(), [suite("a", {"x": "pass"})])


def test_ratchet_summarise_names_the_mode() -> None:
    runs = [suite("r0", {"a": "pass"}), suite("r1", {"a": "pass"})]
    assert "pinned" in ratchet(ZeroTolerance(), runs).summarise()


# --- scoring --------------------------------------------------------------------


def test_score_gate_reports_both_error_rates_on_their_own_populations() -> None:
    base = Baseline.from_run(suite("r0", {"a": "pass"}))
    gate = Gate(policy=ZeroTolerance())
    releases = [
        (Release("good-shipped", good=True), suite("r1", {"a": "pass"})),
        (Release("good-blocked", good=True), suite("r2", {"a": "fail"})),
        (Release("bad-blocked", good=False), suite("r3", {"a": "fail"})),
        (Release("bad-shipped", good=False), suite("r4", {"a": "pass"})),
    ]
    score = score_gate(gate, base, releases)
    assert score.false_reject == 1 and score.false_accept == 1
    assert score.false_reject_rate == 0.5 and score.false_accept_rate == 0.5


def test_score_gate_refuses_an_empty_sequence() -> None:
    base = Baseline.from_run(suite("r0", {"a": "pass"}))
    with pytest.raises(ValueError, match="no labelled releases"):
        score_gate(Gate(policy=ZeroTolerance()), base, [])


# --- loading the shipped release sequence ---------------------------------------


def test_load_releases_refuses_a_file_with_no_source(tmp_path: Path) -> None:
    path = tmp_path / "r.json"
    path.write_text(json.dumps({"releases": []}), encoding="utf-8")
    with pytest.raises(ConfigError, match="source"):
        load_releases(path)


def test_load_releases_refuses_a_release_with_no_runs(tmp_path: Path) -> None:
    path = tmp_path / "r.json"
    path.write_text(
        json.dumps({"source": "derived", "releases": [{"id": "a", "good": True, "runs": []}]}),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="no runs"):
        load_releases(path)


def test_load_releases_refuses_two_releases_over_different_questions(tmp_path: Path) -> None:
    path = tmp_path / "r.json"
    path.write_text(
        json.dumps(
            {
                "source": "derived",
                "releases": [
                    {"id": "a", "good": True, "runs": [{"id": "q1"}]},
                    {"id": "b", "good": True, "runs": [{"id": "q2"}]},
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="different set of questions"):
        load_releases(path)


def test_the_shipped_releases_load_with_both_labels() -> None:
    releases = load_releases(DATA / "releases.json")
    assert len(releases) == 14
    labels = {release.good for release, _ in releases}
    assert labels == {True, False}


def test_every_shipped_release_carries_the_same_questions() -> None:
    releases = load_releases(DATA / "releases.json")
    shapes = {frozenset(run.id for run in runs) for _, runs in releases}
    assert len(shapes) == 1


def test_narrowing_the_retriever_leaves_the_call_sequence_identical() -> None:
    releases = dict((release.id, runs) for release, runs in load_releases(DATA / "releases.json"))
    base = {run.id: run.names for run in releases["r00-baseline"]}
    narrow = {run.id: run.names for run in releases["r07-narrow-search"]}
    assert base == narrow


def test_narrowing_the_retriever_is_labelled_bad_anyway() -> None:
    labels = {release.id: release.good for release, _ in load_releases(DATA / "releases.json")}
    assert labels["r07-narrow-search"] is False
    assert labels["r13-deeper-search"] is True


def test_renaming_a_tool_is_labelled_good() -> None:
    labels = {release.id: release.good for release, _ in load_releases(DATA / "releases.json")}
    assert labels["r01-rename-search"] is True
    assert labels["r02-rename-lookup"] is True


def test_the_rename_rots_the_suite_rather_than_the_agent() -> None:
    cases = load_cases(DATA / "cases.json")
    renamed = Harness(tools=("calculate", "find_docs", "lookup"), max_steps=12)
    assert live_enough(coverage(cases, renamed)).holds is False


def test_the_suite_is_live_enough_on_the_baseline_harness() -> None:
    cases = load_cases(DATA / "cases.json")
    base = Harness(tools=("calculate", "lookup", "search"), max_steps=12, budget_usd=0.05)
    assert live_enough(coverage(cases, base)).holds


def test_a_case_object_is_hashable_enough_to_use_as_a_precondition_input() -> None:
    assert isinstance(load_cases(DATA / "cases.json")[0], Case)
