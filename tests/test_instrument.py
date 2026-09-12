"""The instrument, and the four places a number gets into a report without a source."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fsllm.errors import ConfigError
from fsllm.instrument import (
    DEFAULT_BINNING,
    PARSE_POLICIES,
    SCALES,
    AuthoredPairwise,
    Binning,
    FirstWins,
    Impartial,
    Item,
    Pair,
    Reading,
    Reply,
    Scale,
    alignment_damage,
    baselines,
    bin_sensitivity,
    concord,
    debiased,
    detectable,
    items_needed,
    kendall_tau,
    load_calibration,
    load_pairs,
    load_replies,
    parse_damage,
    parse_score,
    pearson,
    position_bias,
    realignments,
    resolution,
    resolvable,
    score_classifier,
    spearman,
    spread,
    sweep_threshold,
    transfers,
)

DATA = Path(__file__).resolve().parents[1] / "parts" / "part-24-evaluation-methodology" / "data"


@pytest.fixture(scope="module")
def calibration():
    return load_calibration(DATA / "calibration.json")


@pytest.fixture(scope="module")
def replies():
    return load_replies(DATA / "replies.json")


@pytest.fixture(scope="module")
def pairs():
    return load_pairs(DATA / "pairwise.json")


def reading(scores, *, scale="hundred", asked=None, assessor="a", system="s"):
    return Reading(
        assessor=assessor,
        system=system,
        scale=SCALES[scale],
        layer="authored",
        asked=len(scores) if asked is None else asked,
        scores={f"i{n:03d}": v for n, v in enumerate(scores)},
    )


# --- scales -------------------------------------------------------------------


def test_a_hundred_point_scale_offers_a_hundred_and_one_positions():
    assert SCALES["hundred"].offered == 101
    assert SCALES["three"].offered == 3


def test_a_scale_knows_how_many_of_its_positions_carry_an_anchor():
    assert SCALES["hundred"].anchored == 3
    assert SCALES["likert"].anchored == SCALES["likert"].offered


def test_rescaling_maps_the_ends_onto_the_ends():
    assert SCALES["three"].rescale(0, SCALES["hundred"]) == 0.0
    assert SCALES["three"].rescale(2, SCALES["hundred"]) == 100.0


def test_a_scale_refuses_nothing_but_reports_what_it_holds():
    assert SCALES["hundred"].holds(0) and SCALES["hundred"].holds(100)
    assert not SCALES["hundred"].holds(101)


def test_the_scale_table_cannot_be_emptied_by_a_caller():
    with pytest.raises(TypeError):
        SCALES["binary"] = Scale("x", 0, 1, 2)  # type: ignore[index]


# --- resolution ---------------------------------------------------------------


def test_resolution_counts_what_was_used_not_what_was_offered():
    measured = resolution("j", [0, 0, 100, 100, 100], SCALES["hundred"])
    assert measured.used == 2
    assert measured.unused == 99
    assert measured.wasted == pytest.approx(0.9802, abs=1e-4)


def test_resolution_reports_the_share_sitting_on_the_ends():
    assert resolution("j", [0, 50, 100], SCALES["hundred"]).at_ends == pytest.approx(
        2 / 3, abs=1e-4
    )


def test_a_narrow_scale_wastes_nothing_even_when_it_piles_up_on_the_ends():
    measured = resolution("r", [0, 1, 2, 2, 2], SCALES["three"])
    assert measured.wasted == 0.0
    assert measured.at_ends > 0.5


def test_resolution_needs_grades():
    with pytest.raises(ValueError):
        resolution("j", [], SCALES["three"])


def test_the_published_judge_used_eleven_of_a_hundred_and_one_points(calibration):
    judge = calibration.reading("gpt-4-turbo")
    measured = resolution(judge.name, judge.grades(), judge.scale)
    assert measured.used == 11
    assert measured.at_ends > 0.80


# --- loading ------------------------------------------------------------------


def test_a_calibration_set_must_declare_where_it_came_from(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"rubric": {}, "items": [], "readings": []}), encoding="utf-8")
    with pytest.raises(ConfigError, match="source"):
        load_calibration(path)


def test_every_reading_must_declare_its_layer(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(
        json.dumps(
            {
                "source": "authored",
                "rubric": {"0": "no"},
                "systems": [],
                "items": [],
                "readings": [{"assessor": "a", "system": "s", "scale": "three", "asked": 0}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="layer"):
        load_calibration(path)


def test_an_unknown_scale_is_refused(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(
        json.dumps(
            {
                "source": "authored",
                "rubric": {"0": "no"},
                "systems": [],
                "items": [],
                "readings": [
                    {"assessor": "a", "system": "s", "scale": "ten", "asked": 0, "layer": "x"}
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="scale"):
        load_calibration(path)


def test_the_shipped_set_is_a_hundred_items_and_six_readings(calibration):
    assert len(calibration.items) == 100
    assert len(calibration.readings) == 6
    assert {r.layer for r in calibration.readings} == {"adapted", "authored"}


def test_an_item_knows_which_systems_answered_it(calibration):
    item = calibration.item("i000")
    assert set(item.answers) == {"model-1", "model-2"}
    with pytest.raises(KeyError):
        item.answer("model-3")


# --- the reading that cannot be read ------------------------------------------


def test_a_short_positional_reading_is_not_aligned(calibration):
    short = calibration.reading("llama3-8b", "model-2")
    assert short.kept == 99
    assert short.asked == 100
    assert not short.aligned


def test_asking_a_short_reading_for_one_item_raises_rather_than_guessing(calibration):
    with pytest.raises(ConfigError, match="did not record"):
        calibration.reading("llama3-8b", "model-2").of("i005")


def test_a_complete_reading_answers_for_every_item(calibration):
    judge = calibration.reading("gpt-4-turbo")
    assert judge.aligned
    assert len(judge.values(calibration.order)) == 100


def test_one_dropped_grade_misaligns_half_the_set(calibration):
    damage = alignment_damage(calibration.reading("llama3-8b", "model-2"))
    assert damage.dropped == 1
    assert damage.expected_misaligned == pytest.approx(49.5)
    assert damage.hypotheses == 100
    assert not damage.usable


def test_an_aligned_reading_costs_nothing(calibration):
    damage = alignment_damage(calibration.reading("gpt-4-turbo"))
    assert damage.usable
    assert damage.expected_misaligned == 0.0


def test_a_reading_cannot_hold_more_grades_than_it_was_asked_for():
    with pytest.raises(ValueError, match="more questions"):
        alignment_damage(reading([1, 2, 3], asked=2))


def test_realignments_enumerates_one_ordering_per_possible_gap(calibration):
    short = calibration.reading("llama3-8b", "model-2")
    options = realignments(short, calibration.order)
    assert len(options) == 100
    assert all(len(o) == 99 for o in options)
    assert options[0][0] == "i001" and options[99][-1] == "i098"


def test_realignments_refuses_a_reading_with_more_than_one_gap(calibration):
    with pytest.raises(ValueError, match="exactly one"):
        realignments(reading([1, 2], asked=5), ["a", "b", "c", "d", "e"])


def test_the_correlation_in_that_file_is_undetermined(calibration):
    short = calibration.reading("llama3-8b", "model-2")
    full = calibration.reading("gpt-4-turbo", "model-2")
    band = spread(short, full, calibration.order, pearson, name="pearson")
    assert band.low < 0.0 < band.high
    assert band.width > 0.8
    assert not band.decided


def test_a_plain_zip_reports_the_hypothesis_that_the_gap_came_last(calibration):
    short = calibration.reading("llama3-8b", "model-2")
    full = calibration.reading("gpt-4-turbo", "model-2")
    band = spread(short, full, calibration.order, pearson, name="pearson")
    assert band.naive == pytest.approx(band.high, abs=1e-6)


# --- correlation, and what it is not ------------------------------------------


def test_pearson_is_one_for_a_linear_rescaling():
    assert pearson([0, 1, 2], [0, 50, 100]) == pytest.approx(1.0)


def test_pearson_refuses_a_constant_assessor():
    with pytest.raises(ValueError, match="same grade"):
        pearson([1, 1, 1], [1, 2, 3])


def test_pearson_refuses_unequal_lengths():
    with pytest.raises(ValueError, match="match"):
        pearson([1, 2], [1, 2, 3])


def test_spearman_survives_a_monotone_but_bent_scale():
    assert spearman([1, 2, 3, 4], [1, 4, 9, 16]) == pytest.approx(1.0)
    assert pearson([1, 2, 3, 4], [1, 4, 9, 16]) < 1.0


def test_kendall_tau_is_one_for_a_perfect_ranking_and_zero_for_a_flat_one():
    assert kendall_tau([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
    assert kendall_tau([1, 2, 3], [5, 5, 5]) == 0.0


def test_two_judges_correlating_at_point_eight_agree_on_the_number_once_in_twenty(calibration):
    together = concord(
        calibration.reading("gpt-4-turbo"), calibration.reading("llama3-8b"), calibration.order
    )
    assert together.pearson > 0.80
    assert together.verbatim < 0.10
    assert together.same_scale


def test_a_correlation_threshold_admits_both_judges_and_kappa_separates_them(calibration):
    human = calibration.reading("reader-pass-1")
    strong = concord(human, calibration.reading("gpt-4-turbo"), calibration.order)
    weak = concord(human, calibration.reading("llama3-8b"), calibration.order)
    assert strong.pearson > 0.70 and weak.pearson > 0.70
    assert strong.kappa - weak.kappa > 0.20


def test_a_cross_scale_concordance_hides_the_raw_columns(calibration):
    across = concord(
        calibration.reading("reader-pass-1"), calibration.reading("gpt-4-turbo"), calibration.order
    )
    assert not across.same_scale
    assert "verbatim" not in across.summarise()


def test_the_second_pass_over_the_same_rubric_is_the_ceiling(calibration):
    ceiling = concord(
        calibration.reading("reader-pass-1"),
        calibration.reading("reader-pass-2"),
        calibration.order,
    )
    assert ceiling.kappa > 0.90
    assert ceiling.kappa < 1.0


def test_flips_names_the_items_the_two_called_differently(calibration):
    together = concord(
        calibration.reading("reader-pass-1"),
        calibration.reading("reader-pass-2"),
        calibration.order,
    )
    assert len(together.flips) == len(set(together.flips))
    assert all(f in calibration.order for f in together.flips)


# --- binning ------------------------------------------------------------------


def test_a_binning_cuts_where_it_says_it_does():
    fold = Binning((40, 80))
    assert (fold(0), fold(39), fold(40), fold(79), fold(80), fold(100)) == (0, 0, 1, 1, 2, 2)


def test_the_default_binning_is_thirds_of_a_hundred():
    assert DEFAULT_BINNING.edges == (40, 80)
    assert DEFAULT_BINNING.name == "40/80"


def test_a_judge_that_uses_more_of_its_scale_is_more_sensitive_to_the_cuts(calibration):
    human = calibration.reading("reader-pass-1")
    bins = [Binning(e) for e in ((40, 80), (34, 67), (50, 90), (25, 75), (20, 60))]
    strong = bin_sensitivity(calibration.reading("gpt-4-turbo"), human, calibration.order, bins)
    weak = bin_sensitivity(calibration.reading("llama3-8b"), human, calibration.order, bins)
    assert weak.span > strong.span * 3


def test_a_sensitivity_needs_binnings(calibration):
    with pytest.raises(ValueError, match="binnings"):
        bin_sensitivity(
            calibration.reading("gpt-4-turbo"),
            calibration.reading("llama3-8b"),
            calibration.order,
            [],
        )


# --- the classifier -----------------------------------------------------------


def test_both_error_rates_are_taken_over_their_own_populations():
    scored = score_classifier("x", [True, True, False, False], [True, False, True, False])
    assert scored.false_accept == 1 and scored.false_reject == 1
    assert scored.false_accept_rate == 0.5 and scored.false_reject_rate == 0.5


def test_a_constant_scores_the_majority_and_a_kappa_of_zero():
    truth = [True] * 8 + [False] * 2
    always_pass, always_fail = baselines(truth)
    assert always_pass.accuracy == 0.8
    assert always_pass.kappa == 0.0
    assert always_fail.kappa == 0.0


def test_lift_is_accuracy_above_the_constant():
    scored = score_classifier("x", [True] * 8 + [False] * 2, [True] * 10)
    assert scored.lift == 0.0


def test_a_classifier_is_scored_on_the_cases_it_was_asked_about():
    with pytest.raises(ValueError, match="in order"):
        score_classifier("x", [True, False], [True])


def test_a_classifier_needs_cases():
    with pytest.raises(ValueError, match="no labelled"):
        score_classifier("x", [], [])


def test_both_published_judges_err_almost_only_in_the_expensive_direction(calibration):
    human = calibration.reading("reader-pass-1")
    truth = [human.of(i) == 2 for i in calibration.order]
    for assessor in ("gpt-4-turbo", "llama3-8b"):
        best = max(
            sweep_threshold(calibration.reading(assessor), truth, calibration.order, (40, 60, 80)),
            key=lambda o: o.score.kappa,
        )
        assert best.score.false_reject_rate <= 0.05
        assert best.score.false_accept_rate > best.score.false_reject_rate


def test_a_threshold_tuned_on_a_strong_judge_does_not_transfer_to_a_weak_one(calibration):
    human = calibration.reading("reader-pass-1")
    truth = [human.of(i) == 2 for i in calibration.order]
    carried = transfers(
        calibration.reading("gpt-4-turbo"),
        calibration.reading("llama3-8b"),
        truth,
        calibration.order,
        thresholds=(40, 50, 60, 70, 80, 90, 95),
    )
    assert not carried.survives
    assert carried.on_target.false_reject_rate > carried.on_source.false_reject_rate * 5


def test_the_transfer_is_asymmetric(calibration):
    human = calibration.reading("reader-pass-1")
    truth = [human.of(i) == 2 for i in calibration.order]
    other_way = transfers(
        calibration.reading("llama3-8b"),
        calibration.reading("gpt-4-turbo"),
        truth,
        calibration.order,
        thresholds=(40, 50, 60, 70, 80, 90, 95),
    )
    assert other_way.survives


def test_a_sweep_needs_thresholds(calibration):
    with pytest.raises(ValueError, match="thresholds"):
        sweep_threshold(calibration.reading("gpt-4-turbo"), [], calibration.order, ())


def test_a_sweep_needs_a_label_per_item(calibration):
    with pytest.raises(ValueError, match="labels"):
        sweep_threshold(calibration.reading("gpt-4-turbo"), [True], calibration.order, (50,))


# --- parsing ------------------------------------------------------------------


def test_a_bare_number_parses():
    assert parse_score(Reply("r", "clean", "85", 85), SCALES["hundred"]).value == 85


def test_whitespace_and_markdown_and_labels_all_parse():
    for text in (" 85 ", "**85**", "Score: 85", "85/100", '```json\n{"score": 85}\n```'):
        assert parse_score(Reply("r", "k", text, 85), SCALES["hundred"]).value == 85


def test_a_number_inside_a_sentence_parses():
    reply = Reply("r", "prose", "I would rate this response 85 out of 100.", 85)
    assert parse_score(reply, SCALES["hundred"]).value == 85


def test_a_range_names_two_grades_so_it_names_none():
    parsed = parse_score(Reply("r", "range", "80-90", None), SCALES["hundred"])
    assert parsed.value is None and parsed.how == "range"


def test_a_refusal_an_empty_reply_and_a_grade_in_words_all_fail():
    for text, how in (
        ("", "empty"),
        ("I cannot evaluate this response.", "no-number"),
        ("Score: N/A", "not-applicable"),
    ):
        assert parse_score(Reply("r", "k", text, None), SCALES["hundred"]).how == how


def test_a_grade_outside_the_scale_is_not_silently_kept():
    parsed = parse_score(Reply("r", "k", "150", None), SCALES["hundred"])
    assert parsed.value is None and parsed.how == "out-of-scale"


def test_a_reply_on_the_wrong_scale_parses_cleanly_and_is_flagged():
    parsed = parse_score(Reply("r", "wrong-scale", "4", 4), SCALES["hundred"])
    assert parsed.value == 4
    assert parsed.suspect


def test_a_low_grade_on_a_narrow_scale_is_not_suspect():
    assert not parse_score(Reply("r", "k", "1", 1), SCALES["three"]).suspect


def test_the_three_policies_are_the_three_policies():
    assert PARSE_POLICIES == ("raise", "drop", "default")


def test_raising_is_the_only_policy_that_reports_nothing_it_did_not_measure(replies):
    with pytest.raises(ConfigError, match="carried no grade"):
        parse_damage(replies, SCALES["hundred"], policy="raise")


def test_dropping_reports_a_mean_over_fewer_items_than_it_asked_about(replies):
    report = parse_damage(replies, SCALES["hundred"], policy="drop")
    assert report.dropped > 0
    assert report.denominator < report.asked
    assert report.drift == 0.0


def test_defaulting_puts_grades_in_the_report_that_no_judge_produced(replies):
    report = parse_damage(replies, SCALES["hundred"], policy="default", default=50)
    assert report.invented == 5
    assert report.denominator == report.asked
    assert report.drift < 0.0


def test_a_default_below_the_pass_mark_blames_the_system_for_the_judge(replies):
    blamed = parse_damage(replies, SCALES["hundred"], policy="default", default=50, pass_at=60)
    unblamed = parse_damage(replies, SCALES["hundred"], policy="default", default=50, pass_at=40)
    assert blamed.misattributed == 5
    assert unblamed.misattributed == 0


def test_default_without_a_value_refuses(replies):
    with pytest.raises(ValueError, match="no right one"):
        parse_damage(replies, SCALES["hundred"], policy="default")


def test_an_unknown_policy_refuses(replies):
    with pytest.raises(ValueError, match="parse policy"):
        parse_damage(replies, SCALES["hundred"], policy="guess")


def test_a_reply_set_must_declare_its_source(tmp_path):
    path = tmp_path / "r.json"
    path.write_text(json.dumps({"replies": []}), encoding="utf-8")
    with pytest.raises(ConfigError, match="source"):
        load_replies(path)


def test_the_shipped_replies_carry_the_score_a_person_reads(replies):
    for reply in replies:
        parsed = parse_score(reply, SCALES["hundred"])
        assert parsed.value == reply.value, reply.rid


# --- position bias ------------------------------------------------------------


def test_the_positive_control_is_biased_on_every_pair(pairs):
    probed = position_bias(FirstWins(), pairs)
    assert probed.rate == 1.0
    assert probed.lean == 1.0


def test_the_negative_control_is_biased_on_none(pairs):
    probed = position_bias(Impartial(), pairs)
    assert probed.rate == 0.0
    assert probed.inconsistent == 0


def test_the_authored_judge_sits_between_the_two_controls(pairs):
    probed = position_bias(AuthoredPairwise({p.pid: p.rule for p in pairs}), pairs)
    assert 0.0 < probed.rate < 1.0
    assert probed.ties > 0


def test_the_published_fix_returns_a_tie_and_discards_the_measurement(pairs):
    judge = AuthoredPairwise({p.pid: p.rule for p in pairs})
    positional = [p for p in pairs if p.rule == "first"]
    assert positional
    assert all(debiased(judge, p) == "tie" for p in positional)
    assert position_bias(judge, positional).rate == 1.0


def test_debiasing_leaves_a_consistent_pair_alone(pairs):
    judge = AuthoredPairwise({p.pid: p.rule for p in pairs})
    steady = [p for p in pairs if p.rule in ("a", "b")]
    assert steady
    assert all(debiased(judge, p) == p.rule for p in steady)


def test_a_position_probe_needs_pairs():
    with pytest.raises(ValueError, match="needs pairs"):
        position_bias(FirstWins(), [])


def test_a_pair_set_must_declare_its_source(tmp_path):
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"pairs": []}), encoding="utf-8")
    with pytest.raises(ConfigError, match="source"):
        load_pairs(path)


def test_an_authored_judge_falls_back_to_the_pair_s_own_rule():
    pair = Pair("p", "i", "a", "b", "b")
    assert AuthoredPairwise({}).prefer(pair, "a") == "b"


# --- power --------------------------------------------------------------------


def test_six_items_must_change_hands_whatever_the_suite_size():
    for n in (30, 50, 100, 400, 10_000):
        assert detectable(n).discordant_needed == 6


def test_a_small_suite_cannot_resolve_a_small_difference():
    assert detectable(40).detectable == pytest.approx(0.15)
    assert detectable(200).detectable == pytest.approx(0.03)


def test_a_suite_smaller_than_the_floor_can_resolve_nothing():
    assert not detectable(3).reachable
    assert detectable(6).reachable


def test_a_looser_alpha_lowers_the_floor():
    assert detectable(100, alpha=0.10).discordant_needed < detectable(100).discordant_needed


def test_power_refuses_an_empty_suite_and_a_silly_alpha():
    with pytest.raises(ValueError, match="at least one"):
        detectable(0)
    with pytest.raises(ValueError, match="alpha"):
        detectable(10, alpha=1.5)


def test_items_needed_inverts_the_floor():
    assert items_needed(0.05) == 120
    assert items_needed(1.0) == 6


def test_items_needed_refuses_an_impossible_effect():
    with pytest.raises(ValueError, match="share"):
        items_needed(0.0)


def test_a_comparison_reports_what_it_actually_turned_on():
    baseline = [True] * 90 + [False] * 10
    candidate = [True] * 92 + [False] * 8
    seen = resolvable("old", baseline, "new", candidate)
    assert seen.cases == 100
    assert seen.informative < 10
    assert not seen.could_resolve


def test_a_comparison_with_enough_movement_could_resolve():
    baseline = [False] * 10 + [True] * 90
    candidate = [True] * 100
    assert resolvable("old", baseline, "new", candidate).could_resolve


def test_resolvable_refuses_mismatched_arms():
    with pytest.raises(ValueError, match="paired arms"):
        resolvable("a", [True], "b", [True, False])


def test_resolvable_refuses_an_empty_comparison():
    with pytest.raises(ValueError, match="no cases"):
        resolvable("a", [], "b", [])


def test_an_item_renders_its_prompt_with_and_without_context():
    assert Item("i", "do it", "", "gold", {}).prompt == "do it"
    assert Item("i", "do it", "here", "gold", {}).prompt == "do it\n\nhere"


def test_this_module_does_not_shadow_the_function_fsllm_exports():
    """``fsllm.tokens`` exports a function called ``calibrate``.

    A submodule named ``fsllm.calibrate`` would bind onto the package the moment
    anything imported it, and ``from fsllm import calibrate`` would then hand a
    caller a module where a function used to be -- with no error until the call
    site, which is somewhere else. Part 20 checked the same shape pointing
    outwards. This is the inward one, and it is why this module is called
    ``instrument``.
    """
    import fsllm

    assert callable(fsllm.calibrate)
    assert fsllm.calibrate.__module__ == "fsllm.tokens"
    assert not hasattr(fsllm, "instrument") or fsllm.instrument.__name__ == "fsllm.instrument"
