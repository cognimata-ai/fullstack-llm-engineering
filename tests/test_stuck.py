"""Part 15's detectors, measured with no model, no loop and no network."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fsllm.agent import AgentRun, Step, ToolResult
from fsllm.errors import ConfigError
from fsllm.stuck import (
    AnyOf,
    RepeatDetector,
    StallDetector,
    Suspicion,
    Trajectory,
    WalkDetector,
    disagreements,
    load_trajectories,
    marching,
    novelty,
    report,
    results_of,
    score_detector,
    signature,
)
from fsllm.types import Completion, Usage

TRAJECTORIES = (
    Path(__file__).resolve().parents[1]
    / "parts"
    / "part-15-bounding-agents"
    / "data"
    / "trajectories.json"
)


def result(name: str, content: str = "x", ok: bool = True, **arguments: object) -> ToolResult:
    return ToolResult(name=name, arguments=arguments, content=content, ok=ok)


def words(count: int, seed: str) -> str:
    """A result whose word set is unique to ``seed``, for the novelty checks."""
    return " ".join(f"{seed}{index}" for index in range(count))


# --- signatures ---------------------------------------------------------------


def test_a_signature_ignores_key_order() -> None:
    assert signature("read", {"a": 1, "b": 2}) == signature("read", {"b": 2, "a": 1})


def test_a_signature_separates_two_tools_with_the_same_arguments() -> None:
    assert signature("read", {"path": "x"}) != signature("write", {"path": "x"})


def test_the_function_and_the_tool_result_agree() -> None:
    call = result("read", path="x")
    assert call.signature == signature("read", {"path": "x"})


def test_results_of_flattens_a_run_in_order() -> None:
    completion = Completion(
        text="",
        usage=Usage(),
        model="fake",
        provider="fake",
        path="fake",
        cost_usd=0.0,
        latency_s=0.0,
    )
    run = AgentRun(
        answer="",
        stop="answer",
        steps=(
            Step(index=0, completion=completion, results=(result("a"), result("b"))),
            Step(index=1, completion=completion, results=(result("c"),)),
        ),
    )
    assert [r.name for r in results_of(run)] == ["a", "b", "c"]


# --- the equality detector ------------------------------------------------------


def test_three_identical_calls_fire_the_equality_check() -> None:
    hit = RepeatDetector().check([result("s", q="x")] * 3)
    assert hit is not None and hit.kind == "repeat"


def test_two_identical_calls_do_not() -> None:
    assert RepeatDetector().check([result("s", q="x")] * 2) is None


def test_it_reports_the_earliest_point_it_would_have_fired() -> None:
    hit = RepeatDetector().check([result("s", q="x")] * 6)
    assert hit is not None and hit.at == 2


def test_different_arguments_are_not_a_repeat() -> None:
    calls = [result("s", q=str(index)) for index in range(4)]
    assert RepeatDetector().check(calls) is None


def test_consecutive_mode_never_fires_on_an_oscillation() -> None:
    """The rule as ``bryanyzhu`` states it, against the case it cannot see."""
    calls = [result("a" if index % 2 == 0 else "b") for index in range(12)]
    assert RepeatDetector(mode="consecutive").check(calls) is None


def test_window_mode_fires_on_the_same_oscillation() -> None:
    calls = [result("a" if index % 2 == 0 else "b") for index in range(12)]
    hit = RepeatDetector(mode="window").check(calls)
    assert hit is not None and hit.at == 4


def test_a_window_of_four_is_one_short_of_a_two_call_cycle() -> None:
    """Part 13's ``repeat_window`` default, and why the default here is six."""
    calls = [result("a" if index % 2 == 0 else "b") for index in range(12)]
    assert RepeatDetector(mode="window", window=4).check(calls) is None
    assert RepeatDetector(mode="window", window=5).check(calls) is not None


def test_failures_count_as_repeats_by_default() -> None:
    calls = [result("web", ok=False)] * 3
    assert RepeatDetector().check(calls) is not None


def test_failures_can_be_excluded() -> None:
    calls = [result("web", ok=False)] * 3
    assert RepeatDetector(ignore_failures=True).check(calls) is None


def test_a_threshold_below_two_is_refused() -> None:
    with pytest.raises(ConfigError):
        RepeatDetector(threshold=1)


def test_a_window_narrower_than_the_threshold_is_refused() -> None:
    with pytest.raises(ConfigError):
        RepeatDetector(threshold=4, window=3)


def test_the_evidence_names_the_repeated_call() -> None:
    hit = RepeatDetector().check([result("search", q="x")] * 3)
    assert hit is not None
    assert json.loads(hit.evidence[0])[0] == "search"


# --- marching -------------------------------------------------------------------


def test_an_ascending_progression_is_marching() -> None:
    assert marching([0, 100, 200])


def test_a_descending_progression_is_marching() -> None:
    assert marching([900, 800, 700, 600])


def test_an_uneven_progression_is_still_marching() -> None:
    assert marching([0, 100, 250])


def test_two_values_are_not_a_progression() -> None:
    assert not marching([0, 100])


def test_a_value_that_comes_back_is_not_marching() -> None:
    assert not marching([0, 100, 0])


def test_whole_numeric_strings_march() -> None:
    assert marching(["0", "100", "200"])


def test_an_identifier_with_digits_in_it_does_not() -> None:
    """The false positive an embedded-digit rule would create."""
    assert not marching(["SKU-0455", "SKU-0907", "SKU-1140"])


def test_booleans_are_not_numbers_here() -> None:
    assert not marching([False, True, True])


# --- the walk detector ----------------------------------------------------------


def test_an_offset_walk_fires() -> None:
    calls = [result("read", content=words(20, f"p{i}"), doc="d", offset=i * 100) for i in range(5)]
    hit = WalkDetector().check(calls)
    assert hit is not None and hit.kind == "walk" and hit.at == 2


def test_a_walk_fires_even_though_every_page_is_new() -> None:
    """The whole reason the shape half exists: novelty sees progress here."""
    calls = [result("read", content=words(20, f"p{i}"), doc="d", offset=i * 100) for i in range(5)]
    assert all(score > 0.5 for score in novelty(calls))
    assert WalkDetector().check(calls) is not None


def test_a_changing_second_argument_is_not_a_walk() -> None:
    calls = [result("read", content=f"p{i}", doc=f"d{i}", offset=i * 100) for i in range(5)]
    assert WalkDetector().check(calls) is None


def test_two_different_tools_are_not_a_walk() -> None:
    calls = [result("read" if i % 2 else "list", doc="d", offset=i * 100) for i in range(5)]
    assert WalkDetector().check(calls) is None


def test_identical_calls_are_not_a_walk() -> None:
    assert WalkDetector().check([result("read", doc="d", offset=0)] * 5) is None


def test_a_window_below_three_is_refused() -> None:
    with pytest.raises(ConfigError):
        WalkDetector(window=2)


def test_the_walk_evidence_lists_the_offsets() -> None:
    calls = [result("read", doc="d", offset=i * 100) for i in range(3)]
    hit = WalkDetector().check(calls)
    assert hit is not None and hit.evidence == ("0", "100", "200")


# --- novelty and the stall detector ----------------------------------------------


def test_the_first_result_is_all_new() -> None:
    assert novelty([result("s", content="alpha beta")])[0] == 1.0


def test_a_repeated_result_is_none_new() -> None:
    scores = novelty([result("s", content="alpha beta")] * 2)
    assert scores == (1.0, 0.0)


def test_an_empty_result_scores_zero() -> None:
    assert novelty([result("s", content="")]) == (0.0,)


def test_novelty_is_a_share_not_a_count() -> None:
    scores = novelty(
        [result("s", content="alpha beta"), result("s", content="alpha beta gamma delta")]
    )
    assert scores[1] == pytest.approx(0.5)


def test_four_identical_results_stall() -> None:
    hit = StallDetector().check([result("s", content="alpha beta gamma")] * 4)
    assert hit is not None and hit.kind == "stall" and hit.at == 3


def test_three_novel_results_do_not_stall() -> None:
    calls = [result("s", content=words(10, f"p{i}")) for i in range(4)]
    assert StallDetector().check(calls) is None


def test_a_stall_survives_the_calls_all_being_different() -> None:
    """The case equality cannot see: four queries, one answer."""
    calls = [result("search", content="the same passage every time", q=f"q{i}") for i in range(4)]
    assert RepeatDetector().check(calls) is None
    assert StallDetector().check(calls) is not None


def test_a_floor_outside_zero_to_one_is_refused() -> None:
    with pytest.raises(ConfigError):
        StallDetector(floor=1.0)


def test_a_stall_window_below_two_is_refused() -> None:
    with pytest.raises(ConfigError):
        StallDetector(window=1)


# --- the union -------------------------------------------------------------------


def test_a_union_fires_when_any_member_does() -> None:
    calls = [result("read", content=words(20, f"p{i}"), doc="d", offset=i * 100) for i in range(5)]
    assert AnyOf(RepeatDetector(), WalkDetector()).check(calls) is not None


def test_a_union_reports_the_earliest_member() -> None:
    calls = [result("s", content="same")] * 8
    union = AnyOf(StallDetector(), RepeatDetector())
    hit = union.check(calls)
    assert hit is not None and hit.at == 2 and hit.kind == "repeat"


def test_an_empty_union_is_refused() -> None:
    with pytest.raises(ConfigError):
        AnyOf()


def test_a_union_names_its_members() -> None:
    assert AnyOf(RepeatDetector(), WalkDetector()).name == "any-of[repeat, walk]"


# --- scoring ----------------------------------------------------------------------


def stuck(name: str, calls: list[ToolResult], at: int) -> Trajectory:
    return Trajectory(id=name, label="stuck", at=at, layer="authored", results=tuple(calls))


def healthy(name: str, calls: list[ToolResult]) -> Trajectory:
    return Trajectory(id=name, label="healthy", layer="authored", results=tuple(calls))


def test_a_detector_that_never_fires_scores_zero_recall_and_zero_kappa() -> None:
    rows = [stuck("a", [result("s", q=str(i)) for i in range(5)], 2), healthy("b", [result("s")])]
    score = score_detector(RepeatDetector(), rows)
    assert score.recall == 0.0
    assert score.false_positive_rate == 0.0
    assert score.agreement.kappa == 0.0


def test_lead_counts_the_calls_a_firing_would_have_prevented() -> None:
    rows = [stuck("a", [result("s")] * 10, 2)]
    score = score_detector(RepeatDetector(), rows)
    assert score.tp == 1
    assert score.lead == 7.0


def test_a_detector_that_fires_on_the_last_call_saves_nothing() -> None:
    rows = [stuck("a", [result("s")] * 3, 2)]
    assert score_detector(RepeatDetector(), rows).lead == 0.0


def test_wasted_counts_the_calls_after_the_onset_on_a_miss() -> None:
    rows = [stuck("a", [result("s", q=str(i)) for i in range(9)], 3)]
    score = score_detector(RepeatDetector(), rows)
    assert score.fn == 1 and score.wasted == 6.0


def test_a_false_positive_is_a_healthy_run_that_fired() -> None:
    rows = [healthy("a", [result("s")] * 4)]
    score = score_detector(RepeatDetector(), rows)
    assert score.fp == 1 and score.false_positive_rate == 1.0


def test_premature_counts_firing_before_the_labelled_onset() -> None:
    rows = [stuck("a", [result("s")] * 6, at=5)]
    assert score_detector(RepeatDetector(), rows).premature == 1


def test_scoring_an_empty_layer_raises() -> None:
    rows = [healthy("a", [result("s")])]
    with pytest.raises(ValueError, match="no trajectories"):
        score_detector(RepeatDetector(), rows, layer="derived")


def test_disagreements_names_the_rows_two_detectors_split_on() -> None:
    walkish = [result("read", content=words(20, f"p{i}"), doc="d", offset=i * 90) for i in range(4)]
    rows = [stuck("walk", walkish, 2), healthy("quiet", [result("s")])]
    assert disagreements(RepeatDetector(), WalkDetector(), rows) == ("walk",)


def test_two_identical_detectors_disagree_nowhere() -> None:
    rows = [stuck("a", [result("s")] * 5, 2)]
    assert disagreements(RepeatDetector(), RepeatDetector(), rows) == ()


# --- the fixture ------------------------------------------------------------------


def test_the_fixture_loads() -> None:
    rows = load_trajectories(TRAJECTORIES)
    assert len(rows) == 26
    assert sum(1 for row in rows if row.stuck) == 9


def test_the_fixture_declares_both_layers() -> None:
    rows = load_trajectories(TRAJECTORIES)
    assert {row.layer for row in rows} == {"derived", "authored"}


def test_a_file_with_no_declared_source_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"trajectories": []}), encoding="utf-8")
    with pytest.raises(ConfigError, match="declares no `source`"):
        load_trajectories(path)


def test_a_stuck_row_with_no_onset_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "t.json"
    path.write_text(
        json.dumps({"source": "authored", "trajectories": [{"id": "a", "label": "stuck"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="says nothing about when"):
        load_trajectories(path)


def test_an_unknown_label_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "t.json"
    path.write_text(
        json.dumps({"source": "authored", "trajectories": [{"id": "a", "label": "maybe"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="'stuck' or 'healthy'"):
        load_trajectories(path)


def test_duplicate_ids_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "t.json"
    rows = [{"id": "a", "label": "healthy"}, {"id": "a", "label": "healthy"}]
    path.write_text(json.dumps({"source": "authored", "trajectories": rows}), encoding="utf-8")
    with pytest.raises(ConfigError, match="share an id"):
        load_trajectories(path)


# --- the numbers the chapter quotes -------------------------------------------------


def test_the_two_repeat_modes_differ_by_exactly_two_rows() -> None:
    """One event each way, and the chapter's central comparison."""
    rows = load_trajectories(TRAJECTORIES)
    split = disagreements(RepeatDetector(mode="consecutive"), RepeatDetector(mode="window"), rows)
    assert set(split) == {"stuck-alternate", "healthy-editloop"}


def test_window_mode_buys_recall_and_pays_in_false_positives() -> None:
    rows = load_trajectories(TRAJECTORIES)
    left = score_detector(RepeatDetector(mode="consecutive"), rows)
    right = score_detector(RepeatDetector(mode="window"), rows)
    assert right.recall > left.recall
    assert right.false_positive_rate > left.false_positive_rate


def test_the_three_detectors_lose_disjoint_cases() -> None:
    rows = load_trajectories(TRAJECTORIES)
    assert disagreements(RepeatDetector(), WalkDetector(), rows)
    assert disagreements(WalkDetector(), StallDetector(), rows)
    assert disagreements(RepeatDetector(), StallDetector(), rows)


def test_the_union_beats_every_member_on_recall_and_on_false_positives() -> None:
    rows = load_trajectories(TRAJECTORIES)
    members = [RepeatDetector(), WalkDetector(), StallDetector()]
    union = score_detector(AnyOf(*members), rows)
    assert union.recall > max(score_detector(d, rows).recall for d in members)
    assert union.false_positive_rate > max(
        score_detector(d, rows).false_positive_rate for d in members
    )


def test_the_stall_detector_is_correct_and_nearly_worthless_here() -> None:
    """Right, late. Neither precision nor recall can say so; ``lead`` does."""
    rows = load_trajectories(TRAJECTORIES)
    stall = score_detector(StallDetector(), rows)
    walk = score_detector(WalkDetector(), rows)
    assert stall.false_positive_rate == 0.0
    assert stall.lead < 1.0 < walk.lead


def test_the_same_loop_is_invisible_when_the_tool_returns_more_padding() -> None:
    """A metric's domain of validity, set by a setting on somebody else's tool."""
    rows = {row.id: row for row in load_trajectories(TRAJECTORIES)}
    stall = StallDetector()
    assert stall.check(rows["stall-reworded"].results) is not None
    assert stall.check(rows["stall-reworded-k3"].results) is None


def test_the_floor_that_catches_it_kills_the_edit_loop() -> None:
    """Loosening a detector costs the same healthy run every time."""
    rows = load_trajectories(TRAJECTORIES)
    loose = score_detector(StallDetector(floor=0.35), rows)
    tight = score_detector(StallDetector(floor=0.10), rows)
    assert loose.recall > tight.recall
    assert loose.false_positive_rate > tight.false_positive_rate == 0.0


def test_the_walk_detector_is_exactly_chance_on_the_authored_layer() -> None:
    """The finding a blended rate hides."""
    rows = load_trajectories(TRAJECTORIES)
    assert score_detector(WalkDetector(), rows, layer="authored").agreement.kappa == 0.0
    assert score_detector(WalkDetector(), rows, layer="derived").agreement.kappa > 0.3


def test_the_report_puts_every_layer_on_its_own_row() -> None:
    rows = load_trajectories(TRAJECTORIES)
    lines = report([RepeatDetector(), WalkDetector()], rows).splitlines()
    assert len(lines) == 6
    assert "derived" in lines[0] and "authored" in lines[1] and "all" in lines[2]


def test_a_suspicion_reads_as_one_line() -> None:
    assert Suspicion("repeat", 3, "same call").summarise() == "repeat at result 3: same call"
