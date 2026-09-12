"""Grades exercise 24. Red against starter.py, green against solution.py.

Every check takes its facts as arguments. Nothing here opens a socket, reads an
environment variable or imports a model.
"""

from __future__ import annotations

import pytest
from fixtures import (
    CLEAN_RESULTS,
    CORPUS,
    HIGH,
    HUMAN,
    HUMAN_AGAIN,
    ITEMS,
    LEAKED_RESULTS,
    LOW,
    POLICIES,
    REPLIES,
    SCOPES,
    SHORT_ASKED,
    SHORT_READING,
    STRONG,
    SUSPECT_CEILING,
    WEAK,
    LeakItem,
    Parsed,
    grams,
    words,
)

BINS = (40, 80)


def parsed_replies(ex):
    return [ex.read_score(text, LOW, HIGH) for _, text, _ in REPLIES]


def pools():
    return {n: {g for _, text in CORPUS for g in grams(words(text), n)} for n in (3, 5, 8, 13)}


def truth_from_human():
    return [grade == 2 for grade in HUMAN]


# --- group one: the instrument ------------------------------------------------


def test_used_points_counts_distinct_grades(ex):
    assert ex.used_points([0, 0, 100, 100, 100], 0, 100).used == 2


def test_used_points_reports_what_the_scale_offered(ex):
    assert ex.used_points([0, 50], 0, 100).offered == 101
    assert ex.used_points([0, 1, 2], 0, 2).offered == 3


def test_used_points_reports_the_share_sitting_on_the_ends(ex):
    assert ex.used_points([0, 50, 100], 0, 100).at_ends == pytest.approx(0.6667, abs=1e-4)


def test_used_points_reports_the_share_of_the_scale_never_reached_for(ex):
    assert ex.used_points([0, 0, 100], 0, 100).wasted == pytest.approx(0.9802, abs=1e-4)


def test_a_narrow_scale_wastes_nothing(ex):
    assert ex.used_points([0, 1, 2, 2], 0, 2).wasted == 0.0


def test_the_strong_judge_used_eleven_of_a_hundred_and_one_points(ex):
    measured = ex.used_points(STRONG, LOW, HIGH)
    assert measured.used == 11
    assert measured.wasted > 0.88


def test_the_strong_judge_put_most_of_its_answers_on_the_two_ends(ex):
    assert ex.used_points(STRONG, LOW, HIGH).at_ends == pytest.approx(0.83, abs=1e-9)


def test_the_weak_judge_used_more_of_the_scale(ex):
    assert ex.used_points(WEAK, LOW, HIGH).used > ex.used_points(STRONG, LOW, HIGH).used


def test_used_points_refuses_an_empty_reading(ex):
    with pytest.raises(ValueError):
        ex.used_points([], 0, 100)


def test_used_points_refuses_a_scale_that_is_not_a_scale(ex):
    with pytest.raises(ValueError):
        ex.used_points([1], 100, 0)


def test_bin_grades_cuts_where_it_says_it_does(ex):
    assert ex.bin_grades([0, 39, 40, 79, 80, 100], BINS) == (0, 0, 1, 1, 2, 2)


def test_bin_grades_handles_a_single_edge(ex):
    assert ex.bin_grades([0, 49, 50, 100], (50,)) == (0, 0, 1, 1)


def test_bin_grades_returns_a_tuple(ex):
    assert isinstance(ex.bin_grades([0], BINS), tuple)


def test_bin_grades_needs_edges(ex):
    with pytest.raises(ValueError):
        ex.bin_grades([0], ())


def test_bin_grades_refuses_edges_that_do_not_increase(ex):
    with pytest.raises(ValueError):
        ex.bin_grades([0], (80, 40))


def test_binning_the_strong_judge_leaves_two_thirds_at_the_top(ex):
    folded = ex.bin_grades(STRONG, BINS)
    assert folded.count(2) == 71


def test_weighted_kappa_is_one_for_perfect_agreement(ex):
    assert ex.weighted_kappa([0, 1, 2, 2], [0, 1, 2, 2]) == pytest.approx(1.0)


def test_weighted_kappa_is_zero_for_a_constant_assessor(ex):
    assert ex.weighted_kappa([0, 1, 2, 2, 2], [2, 2, 2, 2, 2]) == pytest.approx(0.0, abs=1e-9)


def test_weighted_kappa_costs_a_near_miss_less_than_a_reversal(ex):
    near = ex.weighted_kappa([0, 2, 0, 2, 1, 1], [0, 2, 0, 2, 2, 2])
    far = ex.weighted_kappa([0, 2, 0, 2, 1, 1], [0, 2, 0, 2, 0, 0])
    assert near == far  # linear weights: one step either way costs the same
    reversal = ex.weighted_kappa([0, 2, 0, 2, 0, 0], [0, 2, 0, 2, 2, 2])
    assert reversal < near


def test_weighted_kappa_is_zero_when_chance_agreement_is_total(ex):
    assert ex.weighted_kappa([1, 1, 1], [1, 1, 1]) == 0.0


def test_weighted_kappa_refuses_mismatched_readings(ex):
    with pytest.raises(ValueError):
        ex.weighted_kappa([1, 2], [1])


def test_weighted_kappa_refuses_an_empty_reading(ex):
    with pytest.raises(ValueError):
        ex.weighted_kappa([], [])


def test_the_strong_judge_agrees_with_the_reader_far_better_than_the_weak_one(ex):
    strong = ex.weighted_kappa(HUMAN, ex.bin_grades(STRONG, BINS))
    weak = ex.weighted_kappa(HUMAN, ex.bin_grades(WEAK, BINS))
    assert strong > 0.90
    assert weak < 0.75
    assert strong - weak > 0.20


def test_the_same_reader_twice_is_the_ceiling_and_it_is_not_one(ex):
    ceiling = ex.weighted_kappa(HUMAN, HUMAN_AGAIN)
    assert 0.90 < ceiling < 1.0


def test_rank_correlation_is_one_for_a_monotone_rescaling(ex):
    assert ex.rank_correlation([1, 2, 3, 4], [1, 4, 9, 16]) == pytest.approx(1.0)


def test_rank_correlation_needs_two_cases(ex):
    with pytest.raises(ValueError):
        ex.rank_correlation([1.0], [1.0])


def test_rank_correlation_refuses_mismatched_lengths(ex):
    with pytest.raises(ValueError):
        ex.rank_correlation([1, 2], [1])


def test_both_judges_clear_the_correlation_bar_that_kappa_separates_them_on(ex):
    strong = ex.rank_correlation([g * 50 for g in HUMAN], STRONG)
    weak = ex.rank_correlation([g * 50 for g in HUMAN], WEAK)
    assert strong > 0.70 and weak > 0.70
    kappa_gap = ex.weighted_kappa(HUMAN, ex.bin_grades(STRONG, BINS)) - ex.weighted_kappa(
        HUMAN, ex.bin_grades(WEAK, BINS)
    )
    assert kappa_gap > strong - weak


# --- group two: the decision --------------------------------------------------


def test_confusion_fills_all_four_cells(ex):
    seen = ex.confusion("x", [True, True, False, False], [True, False, True, False])
    assert (seen.true_accept, seen.false_reject, seen.false_accept, seen.true_reject) == (
        1,
        1,
        1,
        1,
    )


def test_confusion_counts_every_case_once(ex):
    seen = ex.confusion("x", [True] * 3 + [False] * 7, [True] * 10)
    assert seen.cases == 10


def test_confusion_reports_the_constant_to_beat(ex):
    assert ex.confusion("x", [True] * 8 + [False] * 2, [True] * 10).majority == 0.8


def test_the_majority_is_the_commoner_label_whichever_it_is(ex):
    assert ex.confusion("x", [False] * 9 + [True], [True] * 10).majority == 0.9


def test_confusion_refuses_a_decision_per_case_mismatch(ex):
    with pytest.raises(ValueError):
        ex.confusion("x", [True, False], [True])


def test_confusion_refuses_an_empty_set(ex):
    with pytest.raises(ValueError):
        ex.confusion("x", [], [])


def test_both_judges_err_almost_only_by_passing_a_bad_answer(ex):
    truth = truth_from_human()
    for scores in (STRONG, WEAK):
        seen = ex.carry_threshold(scores, truth, 60, name="j")
        assert seen.false_accept > seen.false_reject


def test_choose_threshold_takes_the_cheapest_operating_point(ex):
    truth = [True, True, False, False]
    scores = [90, 70, 50, 30]
    picked = ex.choose_threshold(scores, truth, (30, 60, 90), accept_cost=1.0, reject_cost=1.0)
    assert picked.threshold == 60
    assert picked.cost == 0.0


def test_choose_threshold_follows_the_price_it_is_given(ex):
    truth = [True, True, False, False]
    scores = [90, 60, 70, 30]  # one bad answer outscores one good one: no clean cut
    avoid_accepts = ex.choose_threshold(
        scores, truth, (30, 65, 95), accept_cost=100.0, reject_cost=1.0
    )
    avoid_rejects = ex.choose_threshold(
        scores, truth, (30, 65, 95), accept_cost=1.0, reject_cost=100.0
    )
    assert avoid_accepts.threshold == 95
    assert avoid_rejects.threshold == 30


def test_choose_threshold_breaks_a_tie_on_the_lower_threshold(ex):
    truth = [True, True]
    scores = [90, 95]
    assert (
        ex.choose_threshold(scores, truth, (80, 85), accept_cost=1.0, reject_cost=1.0).threshold
        == 80
    )


def test_choose_threshold_needs_thresholds(ex):
    with pytest.raises(ValueError):
        ex.choose_threshold([1], [True], (), accept_cost=1.0, reject_cost=1.0)


def test_choose_threshold_needs_a_label_per_score(ex):
    with pytest.raises(ValueError):
        ex.choose_threshold([1, 2], [True], (1,), accept_cost=1.0, reject_cost=1.0)


def test_a_threshold_chosen_on_the_strong_judge_costs_the_weak_one_dearly(ex):
    truth = truth_from_human()
    picked = ex.choose_threshold(
        STRONG, truth, (40, 50, 60, 70, 80, 90, 95), accept_cost=1.0, reject_cost=1.0
    )
    here = ex.carry_threshold(STRONG, truth, picked.threshold, name="strong")
    there = ex.carry_threshold(WEAK, truth, picked.threshold, name="weak")
    assert there.false_reject > here.false_reject * 5


def test_carry_threshold_refuses_a_mismatch(ex):
    with pytest.raises(ValueError):
        ex.carry_threshold([1, 2], [True], 1, name="x")


def test_a_bare_number_reads_as_bare(ex):
    parsed = ex.read_score("85", LOW, HIGH)
    assert parsed.value == 85 and parsed.how == "bare"


def test_whitespace_does_not_stop_a_bare_number(ex):
    assert ex.read_score("  85  ", LOW, HIGH).how == "bare"


def test_a_labelled_or_fenced_or_prose_reply_is_extracted(ex):
    for text in ("Score: 72", "**64**", '```json\n{"score": 55}\n```', "I rate this 40 of 100."):
        parsed = ex.read_score(text, LOW, HIGH)
        assert parsed.value is not None and parsed.how == "extracted", text


def test_a_range_names_two_grades_so_it_names_none(ex):
    parsed = ex.read_score("80-90", LOW, HIGH)
    assert parsed.value is None and parsed.how == "range"


def test_a_range_written_in_words_is_still_a_range(ex):
    assert ex.read_score("80 to 90", LOW, HIGH).how == "range"


def test_an_empty_completion_reads_as_empty(ex):
    assert ex.read_score("   ", LOW, HIGH).how == "empty"


def test_a_grade_in_words_carries_no_number(ex):
    assert ex.read_score("The response is correct.", LOW, HIGH).how == "no-number"


def test_an_explicit_non_answer_is_not_a_grade(ex):
    assert ex.read_score("Score: N/A", LOW, HIGH).how == "not-applicable"


def test_a_grade_outside_the_scale_is_not_silently_kept(ex):
    parsed = ex.read_score("150", LOW, HIGH)
    assert parsed.value is None and parsed.how == "out-of-scale"


def test_a_reply_on_the_wrong_scale_parses_cleanly_and_is_flagged(ex):
    parsed = ex.read_score("4", LOW, HIGH)
    assert parsed.value == 4 and parsed.suspect


def test_a_grade_above_the_suspect_ceiling_is_not_flagged(ex):
    assert not ex.read_score(str(SUSPECT_CEILING + 1), LOW, HIGH).suspect


def test_a_zero_is_a_real_grade_and_not_a_suspect_one(ex):
    parsed = ex.read_score("0", LOW, HIGH)
    assert parsed.value == 0 and not parsed.suspect


def test_a_low_grade_on_a_narrow_scale_is_not_suspect(ex):
    assert not ex.read_score("1", 0, 2).suspect


def test_every_shipped_reply_reads_as_the_grade_a_person_reads(ex):
    for _, text, expected in REPLIES:
        assert ex.read_score(text, LOW, HIGH).value == expected, text


def test_raising_is_the_only_policy_that_reports_nothing_it_did_not_measure(ex):
    with pytest.raises(AssertionError):
        ex.apply_policy(parsed_replies(ex), "raise")


def test_raising_is_silent_when_every_reply_was_readable(ex):
    clean = [Parsed(80, "bare", False), Parsed(90, "bare", False)]
    assert ex.apply_policy(clean, "raise").reported == 85.0


def test_dropping_reports_a_mean_over_a_smaller_set_than_it_asked_about(ex):
    report = ex.apply_policy(parsed_replies(ex), "drop")
    assert report.asked == len(REPLIES)
    assert report.denominator < report.asked
    assert report.dropped == report.asked - report.denominator


def test_defaulting_puts_grades_in_the_report_that_no_judge_produced(ex):
    report = ex.apply_policy(parsed_replies(ex), "default", default=50)
    assert report.invented == 6
    assert report.denominator == report.asked


def test_defaulting_below_the_pass_mark_blames_the_system_for_the_judge(ex):
    blamed = ex.apply_policy(parsed_replies(ex), "default", default=50, pass_at=60)
    spared = ex.apply_policy(parsed_replies(ex), "default", default=50, pass_at=40)
    assert blamed.misattributed == 6
    assert spared.misattributed == 0


def test_dropping_never_misattributes_because_it_reports_nothing_at_all(ex):
    assert ex.apply_policy(parsed_replies(ex), "drop", pass_at=60).misattributed == 0


def test_the_two_policies_disagree_about_the_headline(ex):
    dropped = ex.apply_policy(parsed_replies(ex), "drop")
    defaulted = ex.apply_policy(parsed_replies(ex), "default", default=50)
    assert defaulted.reported < dropped.reported


def test_default_without_a_value_refuses(ex):
    with pytest.raises(ValueError):
        ex.apply_policy(parsed_replies(ex), "default")


def test_an_unknown_policy_refuses(ex):
    with pytest.raises(ValueError):
        ex.apply_policy(parsed_replies(ex), "guess")


def test_every_policy_reports_itself_by_name(ex):
    assert POLICIES == ("raise", "drop", "default")
    readable = [Parsed(80, "bare", False)]
    assert {ex.apply_policy(readable, p, default=50).policy for p in POLICIES} == set(POLICIES)


# --- group three: the material and the suite ----------------------------------


def test_one_dropped_grade_misaligns_half_the_set(ex):
    seen = ex.misalignment(SHORT_ASKED, len(SHORT_READING))
    assert seen.hypotheses == SHORT_ASKED
    assert seen.expected_misaligned == pytest.approx(10.0)


def test_an_intact_reading_costs_nothing(ex):
    seen = ex.misalignment(20, 20)
    assert seen.hypotheses == 1 and seen.expected_misaligned == 0.0


def test_more_than_one_gap_is_not_enumerated(ex):
    seen = ex.misalignment(100, 90)
    assert seen.hypotheses == -1
    assert seen.expected_misaligned == pytest.approx(99.0)


def test_a_reading_cannot_hold_more_grades_than_it_was_asked_for(ex):
    with pytest.raises(ValueError):
        ex.misalignment(10, 11)


def test_containment_is_one_for_text_lifted_from_the_corpus(ex):
    pool = pools()[8]
    text = "A customer may return any unused item within thirty days of delivery"
    assert ex.containment(text, pool, 8).containment == 1.0


def test_containment_is_zero_for_text_that_is_not_there(ex):
    assert ex.containment("elephants orbit saturn quietly indeed today", pools()[5], 5).shared == 0


def test_a_text_shorter_than_n_is_not_testable_and_that_is_not_a_negative(ex):
    measured = ex.containment("how long?", pools()[13], 13)
    assert not measured.testable
    assert measured.containment == 0.0


def test_containment_counts_the_grams_it_actually_had(ex):
    assert ex.containment("one two three four five", pools()[3], 3).grams == 3


def test_containment_refuses_a_silly_n(ex):
    with pytest.raises(ValueError):
        ex.containment("text", set(), 0)


def test_the_prompt_scope_misses_an_answer_only_leak(ex):
    pool = pools()
    for item in ITEMS:
        if item.leak == "answer-only":
            flagged = ex.leak_scopes(item, pool, 8)
            assert "prompt" not in flagged
            assert "answer" in flagged


def test_the_prompt_scope_catches_a_quoted_question(ex):
    pool = pools()
    for item in ITEMS:
        if item.leak == "verbatim":
            assert "prompt" in ex.leak_scopes(item, pool, 8)


def test_no_scope_flags_a_paraphrase_or_a_clean_item(ex):
    pool = pools()
    for item in ITEMS:
        if item.leak in ("paraphrase", "clean"):
            assert ex.leak_scopes(item, pool, 8) == (), item.lid


def test_both_is_the_only_scope_that_catches_every_leak(ex):
    pool = pools()
    caught = {
        scope: sum(
            1 for item in ITEMS if item.contaminated and scope in ex.leak_scopes(item, pool, 8)
        )
        for scope in SCOPES
    }
    leaked = sum(1 for item in ITEMS if item.contaminated)
    assert caught["both"] == leaked
    assert caught["prompt"] < leaked


def test_leak_scopes_returns_them_in_the_order_scopes_names_them(ex):
    quoted = next(item for item in ITEMS if item.leak == "verbatim")
    flagged = ex.leak_scopes(quoted, pools(), 8)
    assert list(flagged) == [scope for scope in SCOPES if scope in flagged]


def test_leak_scopes_refuses_an_n_with_no_pool(ex):
    with pytest.raises(KeyError):
        ex.leak_scopes(ITEMS[0], pools(), 99)


def test_a_short_question_is_reported_clean_by_the_published_length(ex):
    short = LeakItem("s", "how long?", "Within a month of the parcel arriving.", "verbatim")
    assert ex.leak_scopes(short, pools(), 13) == ()


def test_six_items_must_change_hands_whatever_the_suite_size(ex):
    for n in (30, 50, 100, 400, 10_000):
        assert ex.smallest_detectable(n).discordant_needed == 6


def test_a_small_suite_cannot_resolve_a_small_difference(ex):
    assert ex.smallest_detectable(40).detectable == pytest.approx(0.15)
    assert ex.smallest_detectable(200).detectable == pytest.approx(0.03)


def test_a_suite_below_the_floor_can_resolve_nothing(ex):
    assert not ex.smallest_detectable(3).reachable
    assert ex.smallest_detectable(6).reachable


def test_a_looser_alpha_lowers_the_floor(ex):
    assert (
        ex.smallest_detectable(100, alpha=0.10).discordant_needed
        < ex.smallest_detectable(100).discordant_needed
    )


def test_smallest_detectable_refuses_an_empty_suite(ex):
    with pytest.raises(ValueError):
        ex.smallest_detectable(0)


def test_smallest_detectable_refuses_a_silly_alpha(ex):
    with pytest.raises(ValueError):
        ex.smallest_detectable(10, alpha=0.0)


def test_quoting_the_source_takes_a_lexical_system_from_nothing_to_everything(ex):
    measured = ex.inflation(LEAKED_RESULTS, CLEAN_RESULTS)
    assert measured.leaked_score == 1.0
    assert measured.clean_score == 0.0
    assert measured.gap == 1.0


def test_only_the_facts_the_two_surfaces_disagree_on_carry_information(ex):
    measured = ex.inflation([True, True, False], [True, False, False])
    assert measured.facts == 3
    assert measured.discordant == 1


def test_four_matched_facts_cannot_reach_the_floor_however_large_the_effect(ex):
    measured = ex.inflation(LEAKED_RESULTS, CLEAN_RESULTS)
    assert measured.gap == 1.0
    assert not measured.resolvable


def test_enough_matched_facts_can(ex):
    measured = ex.inflation([True] * 8, [False] * 8)
    assert measured.resolvable


def test_inflation_refuses_unmatched_surfaces(ex):
    with pytest.raises(ValueError):
        ex.inflation([True], [True, False])


def test_inflation_refuses_an_empty_comparison(ex):
    with pytest.raises(ValueError):
        ex.inflation([], [])
