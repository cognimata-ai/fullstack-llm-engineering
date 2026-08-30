"""Grader for exercise 11. Red against ``starter.py``, green against ``solution.py``.

Five groups, in the order the numbers are built: grades, then the metrics over
them, then the property that catches a broken metric, then pooling, then the
judge. The last group runs against this curriculum's real corpus and pins the
part's findings -- including the two Part 07 published, which your metrics have
to reproduce or five parts of tables stop being comparable.

No network, no subprocess, no environment. Every fact arrives as an argument.
"""

from __future__ import annotations

import pytest
from fixtures import (
    ANSWER_END,
    ANSWER_START,
    ANSWERING,
    CONSTANT,
    CORPUS,
    HUMAN,
    IRRELEVANT,
    PARTIAL,
    READER,
    SCRIPT,
    TOPICAL,
    judged,
    piece,
    real_rankings,
)

K = 5


# --- grading ------------------------------------------------------------------


def test_a_chunk_covering_the_answer_is_answering(pf) -> None:  # type: ignore[no-untyped-def]
    assert pf.grade_of(SCRIPT, piece(ANSWER_START, ANSWER_END)) == ANSWERING


def test_a_chunk_holding_most_of_the_answer_still_is(pf) -> None:  # type: ignore[no-untyped-def]
    """Sixty of a hundred characters is above the threshold."""
    assert pf.grade_of(SCRIPT, piece(140, 400)) == ANSWERING


def test_a_chunk_clipping_the_answer_is_demoted_to_partial(pf) -> None:  # type: ignore[no-untyped-def]
    """The demotion that makes boundary damage visible to a metric."""
    assert pf.grade_of(SCRIPT, piece(180, 400)) == PARTIAL


def test_the_two_halves_of_a_bisected_answer_grade_differently(pf) -> None:  # type: ignore[no-untyped-def]
    """A binary check calls both of these a hit. Grading does not."""
    assert pf.grade_of(SCRIPT, piece(0, 160)) == ANSWERING
    assert pf.grade_of(SCRIPT, piece(160, 400)) == PARTIAL


def test_a_chunk_elsewhere_in_the_document_is_topical(pf) -> None:  # type: ignore[no-untyped-def]
    assert pf.grade_of(SCRIPT, piece(200, 400)) == TOPICAL


def test_a_chunk_in_an_unjudged_document_is_irrelevant(pf) -> None:  # type: ignore[no-untyped-def]
    assert pf.grade_of(SCRIPT, piece(0, 200, "delivery")) == IRRELEVANT


def test_the_highest_grade_a_chunk_reaches_wins(pf) -> None:  # type: ignore[no-untyped-def]
    """It overlaps the topical whole-document region and covers the answer."""
    assert pf.grade_of(SCRIPT, piece(0, 400)) == ANSWERING


def test_a_supporting_region_in_another_document_is_partial(pf) -> None:  # type: ignore[no-untyped-def]
    assert pf.grade_of(SCRIPT, piece(50, 150, "business")) == PARTIAL


def test_a_zero_width_region_is_ignored_rather_than_dividing_by_zero(pf) -> None:  # type: ignore[no-untyped-def]
    assert pf.grade_of((judged(ANSWERING, 100, 100),), piece(0, 400)) == IRRELEVANT


def test_the_overlap_threshold_is_honoured(pf) -> None:  # type: ignore[no-untyped-def]
    """Forty of a hundred characters passes at 0.25 and fails at 0.5."""
    clipping = piece(160, 400)
    assert pf.grade_of(SCRIPT, clipping, min_overlap=0.25) == ANSWERING
    assert pf.grade_of(SCRIPT, clipping, min_overlap=0.5) == PARTIAL


# --- the ideal ranking --------------------------------------------------------


def test_the_ideal_grades_every_chunk_in_the_corpus(pf) -> None:  # type: ignore[no-untyped-def]
    assert pf.ideal_grades(SCRIPT, CORPUS) == [3, 2, 2, 1, 1, 0, 0]


def test_the_ideal_is_sorted_best_first(pf) -> None:  # type: ignore[no-untyped-def]
    ideal = pf.ideal_grades(SCRIPT, CORPUS)
    assert ideal == sorted(ideal, reverse=True)


def test_the_ideal_does_not_depend_on_what_was_retrieved(pf) -> None:  # type: ignore[no-untyped-def]
    """The whole of the fix. It is a property of the corpus and the labels."""
    assert pf.ideal_grades(SCRIPT, CORPUS) == pf.ideal_grades(SCRIPT, tuple(reversed(CORPUS)))


def test_an_unjudged_corpus_grades_all_zero(pf) -> None:  # type: ignore[no-untyped-def]
    assert pf.ideal_grades((), CORPUS) == [0] * len(CORPUS)


# --- dcg and ndcg -------------------------------------------------------------


def test_position_one_is_undiscounted(pf) -> None:  # type: ignore[no-untyped-def]
    assert pf.dcg([3], 1) == 7.0


def test_exponential_gain_is_two_to_the_grade_minus_one(pf) -> None:  # type: ignore[no-untyped-def]
    assert pf.dcg([2], 1) == 3.0
    assert pf.dcg([1], 1) == 1.0
    assert pf.dcg([0], 1) == 0.0


def test_linear_gain_is_the_grade(pf) -> None:  # type: ignore[no-untyped-def]
    assert pf.dcg([3], 1, exponential=False) == 3.0


def test_rank_two_is_discounted_by_log2_of_three(pf) -> None:  # type: ignore[no-untyped-def]
    assert pf.dcg([0, 3], 2) == pytest.approx(7.0 / 1.5849625007)


def test_k_truncates_and_does_not_pad(pf) -> None:  # type: ignore[no-untyped-def]
    assert pf.dcg([3, 3, 3], 1) == pf.dcg([3], 1)
    assert pf.dcg([3], 10) == pf.dcg([3], 1)


def test_a_negative_k_is_refused(pf) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError):
        pf.dcg([3], -1)


def test_a_perfect_ranking_scores_one(pf) -> None:  # type: ignore[no-untyped-def]
    ideal = pf.ideal_grades(SCRIPT, CORPUS)
    assert pf.ndcg_at_k(ideal, ideal, K) == pytest.approx(1.0)


def test_nothing_relevant_in_the_corpus_scores_zero(pf) -> None:  # type: ignore[no-untyped-def]
    """Not 1.0. Found all zero of them is not a perfect ranking."""
    assert pf.ndcg_at_k([0, 0], [0, 0], 2) == 0.0


def test_a_worse_ordering_scores_less(pf) -> None:  # type: ignore[no-untyped-def]
    ideal = [3, 2, 1, 0]
    assert pf.ndcg_at_k([3, 2, 1, 0], ideal, 4) > pf.ndcg_at_k([1, 2, 3, 0], ideal, 4)


def test_the_gain_convention_can_reorder_two_rankings(pf) -> None:  # type: ignore[no-untyped-def]
    """One excellent result against two mediocre ones. The two gains disagree."""
    ideal = [3, 2, 2]
    assert pf.ndcg_at_k([3, 0, 0], ideal, 3) > pf.ndcg_at_k([2, 2, 0], ideal, 3)
    assert pf.ndcg_at_k([2, 2, 0], ideal, 3, exponential=False) > pf.ndcg_at_k(
        [3, 0, 0], ideal, 3, exponential=False
    )


def test_an_unsorted_ideal_is_refused(pf) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError):
        pf.ndcg_at_k([3], [1, 3], 2)


def test_retrieving_less_never_helps_when_the_ideal_is_right(pf) -> None:  # type: ignore[no-untyped-def]
    """The defect, stated as arithmetic. 0.613 rising to 0.832."""
    ideal = [3, 3, 0, 0, 0, 0]
    assert pf.ndcg_at_k([3, 0, 0, 0, 0], ideal, 10) == pytest.approx(0.613, abs=5e-4)
    assert pf.ndcg_at_k([3, 0, 0, 0, 0, 3], ideal, 10) == pytest.approx(0.832, abs=5e-4)


# --- the binary metrics -------------------------------------------------------


def test_hit_rate_is_one_when_anything_relevant_is_in_range(pf) -> None:  # type: ignore[no-untyped-def]
    assert pf.hit_rate([0, 0, 3], 3) == 1.0
    assert pf.hit_rate([0, 0, 3], 2) == 0.0


def test_the_threshold_changes_what_counts(pf) -> None:  # type: ignore[no-untyped-def]
    assert pf.hit_rate([2, 0], 2) == 0.0
    assert pf.hit_rate([2, 0], 2, threshold=PARTIAL) == 1.0


def test_recall_divides_by_the_corpus_not_the_ranking(pf) -> None:  # type: ignore[no-untyped-def]
    assert pf.recall_at_k([3, 0, 0], relevant=4, k=3) == 0.25


def test_recall_normalised_by_what_was_found_is_always_one(pf) -> None:  # type: ignore[no-untyped-def]
    """The nDCG defect one level simpler, and the reason `relevant` is an argument."""
    grades = [3, 0, 0]
    found = sum(1 for grade in grades if grade >= ANSWERING)
    assert pf.recall_at_k(grades, relevant=found, k=3) == 1.0
    assert pf.recall_at_k(grades, relevant=4, k=3) < 1.0


def test_recall_is_zero_when_nothing_relevant_exists(pf) -> None:  # type: ignore[no-untyped-def]
    assert pf.recall_at_k([0, 0], relevant=0, k=2) == 0.0


def test_recall_never_exceeds_one(pf) -> None:  # type: ignore[no-untyped-def]
    assert pf.recall_at_k([3, 3, 3], relevant=2, k=3) == 1.0


def test_precision_divides_by_k_not_by_what_came_back(pf) -> None:  # type: ignore[no-untyped-def]
    assert pf.precision_at_k([3], 5) == 0.2
    assert pf.precision_at_k([3, 3, 0, 0, 0], 5) == 0.4


def test_precision_at_zero_is_zero_rather_than_an_error(pf) -> None:  # type: ignore[no-untyped-def]
    assert pf.precision_at_k([3], 0) == 0.0


def test_reciprocal_rank_counts_from_one(pf) -> None:  # type: ignore[no-untyped-def]
    assert pf.reciprocal_rank([3]) == 1.0
    assert pf.reciprocal_rank([0, 3]) == 0.5
    assert pf.reciprocal_rank([0, 0, 3]) == pytest.approx(1 / 3)


def test_reciprocal_rank_is_zero_when_nothing_relevant_appears(pf) -> None:  # type: ignore[no-untyped-def]
    assert pf.reciprocal_rank([0, 0, 2]) == 0.0


def test_average_precision_rewards_ranking_and_recall_together(pf) -> None:  # type: ignore[no-untyped-def]
    early = pf.average_precision([3, 3, 0, 0], relevant=2, k=4)
    late = pf.average_precision([0, 0, 3, 3], relevant=2, k=4)
    assert early == 1.0
    assert late < early


def test_average_precision_charges_for_a_relevant_chunk_never_returned(pf) -> None:  # type: ignore[no-untyped-def]
    assert pf.average_precision([3], relevant=1, k=5) == 1.0
    assert pf.average_precision([3], relevant=2, k=5) == 0.5


# --- the property that catches a broken metric --------------------------------


def test_a_correct_scorer_never_rewards_deleting_a_result(pf) -> None:  # type: ignore[no-untyped-def]
    ideal = [3, 3, 1, 0, 0, 0]
    assert not pf.rewards_truncation(lambda g: pf.ndcg_at_k(g, ideal, 10), [3, 0, 0, 0, 0, 3])


def test_the_pools_scorer_does(pf) -> None:  # type: ignore[no-untyped-def]
    """Ideal from the retrieved list: delete the deepest hit and the score rises."""
    assert pf.rewards_truncation(
        lambda g: pf.ndcg_at_k(g, sorted(g, reverse=True), 10), [3, 0, 0, 0, 0, 3]
    )


def test_nothing_relevant_means_nothing_to_delete(pf) -> None:  # type: ignore[no-untyped-def]
    assert not pf.rewards_truncation(lambda g: pf.ndcg_at_k(g, [0], 10), [0, 0, 0])


def test_self_normalised_recall_is_degenerate_rather_than_perverse(pf) -> None:  # type: ignore[no-untyped-def]
    """Same root cause as the nDCG bug, different symptom.

    Normalise recall by what you retrieved and it does not reward truncation --
    it stops moving at all, reporting 1.000 for every ranking that found
    anything. A metric can fail this check, or it can fail by never varying.
    """

    def broken(grades: list[int]) -> float:
        found = sum(1 for grade in grades if grade >= ANSWERING)
        return pf.recall_at_k(grades, relevant=max(1, found), k=10)

    assert not pf.rewards_truncation(broken, [3, 0, 0, 0, 0, 3])
    assert broken([3, 0, 0, 0, 0, 3]) == broken([3]) == 1.0


# --- pooling ------------------------------------------------------------------


def test_pooling_keeps_a_region_a_contributor_reached(pf) -> None:  # type: ignore[no-untyped-def]
    kept = pf.pool({"q1": SCRIPT}, {"q1": [piece(ANSWER_START, ANSWER_END)]})
    assert any(judgment.grade == ANSWERING for judgment in kept["q1"])


def test_pooling_drops_a_document_no_contributor_touched(pf) -> None:  # type: ignore[no-untyped-def]
    kept = pf.pool({"q1": SCRIPT}, {"q1": [piece(ANSWER_START, ANSWER_END)]})
    assert all(judgment.doc_id == "returns" for judgment in kept["q1"])


def test_pooling_is_per_question(pf) -> None:  # type: ignore[no-untyped-def]
    """A chunk assessed for one question was never assessed for another."""
    both = {"q1": SCRIPT, "q2": (judged(ANSWERING, 0, 100, qid="q2"),)}
    kept = pf.pool(both, {"q1": [piece(0, 400)]})
    assert "q2" not in kept


def test_a_question_with_nothing_left_is_absent(pf) -> None:  # type: ignore[no-untyped-def]
    assert pf.pool({"q1": SCRIPT}, {"q1": [piece(0, 200, "delivery")]}) == {}


def test_overlapping_a_region_is_enough_to_pool_it(pf) -> None:  # type: ignore[no-untyped-def]
    """The generous rule, so any bias measured with it is a floor."""
    kept = pf.pool({"q1": SCRIPT}, {"q1": [piece(195, 205)]})
    assert len(kept["q1"]) == 2


# --- the judge ----------------------------------------------------------------


def test_perfect_agreement_is_one(pf) -> None:  # type: ignore[no-untyped-def]
    assert pf.cohen_kappa(HUMAN, HUMAN).kappa == 1.0


def test_a_constant_assessor_scores_a_kappa_of_zero(pf) -> None:  # type: ignore[no-untyped-def]
    """0.80 accuracy on a skewed set, and it has learned nothing."""
    agreement = pf.cohen_kappa(HUMAN, CONSTANT)
    assert agreement.observed == pytest.approx(0.8)
    assert agreement.kappa == 0.0


def test_agreement_worse_than_chance_is_negative(pf) -> None:  # type: ignore[no-untyped-def]
    assert pf.cohen_kappa([0, 0, 1, 1], [1, 1, 0, 0]).kappa < 0.0


def test_linear_weights_forgive_a_near_miss(pf) -> None:  # type: ignore[no-untyped-def]
    """The scale is ordinal: calling a 2 a 1 is not calling it a 0."""
    truth = [2, 2, 0, 0]
    near, far = [1, 2, 0, 0], [0, 2, 0, 0]
    assert pf.cohen_kappa(truth, near, weighted=True).kappa > pf.cohen_kappa(truth, near).kappa
    assert (
        pf.cohen_kappa(truth, near, weighted=True).kappa
        > pf.cohen_kappa(truth, far, weighted=True).kappa
    )


def test_kappa_reports_the_chance_rate_it_corrected_for(pf) -> None:  # type: ignore[no-untyped-def]
    assert pf.cohen_kappa(HUMAN, CONSTANT).expected == pytest.approx(0.8)


def test_mismatched_or_empty_agreement_is_refused(pf) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError):
        pf.cohen_kappa([1, 2], [1])
    with pytest.raises(ValueError):
        pf.cohen_kappa([], [])


def test_a_constant_judge_scores_the_majority_baseline(pf) -> None:  # type: ignore[no-untyped-def]
    scores = pf.judge_scores(HUMAN, CONSTANT)
    assert scores.accuracy == 0.8
    assert scores.majority == 0.8
    assert scores.lift == 0.0


def test_the_two_error_rates_are_counted_separately(pf) -> None:  # type: ignore[no-untyped-def]
    """Lenient passes a wrong answer; harsh reverts a real improvement."""
    scores = pf.judge_scores(HUMAN, READER)
    assert scores.lenient == 1
    assert scores.harsh == 1


def test_a_judge_that_grades_everything_wrong_is_only_harsh(pf) -> None:  # type: ignore[no-untyped-def]
    scores = pf.judge_scores(HUMAN, (0,) * len(HUMAN))
    assert scores.harsh == 8
    assert scores.lenient == 0


def test_scoring_a_judge_on_the_wrong_cases_is_refused(pf) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError):
        pf.judge_scores(HUMAN, CONSTANT[:5])
    with pytest.raises(ValueError):
        pf.judge_scores([], [])


# --- against the real pipeline ------------------------------------------------


def test_hit_rate_reproduces_what_part_seven_published(pf) -> None:  # type: ignore[no-untyped-def]
    """0.940 on the structural arm. Five parts of tables depend on this."""
    ranked, _corpus, qrels, cases = real_rankings()
    hits = [
        pf.hit_rate(
            [pf.grade_of(qrels.for_qid(case.qid), hit.chunk) for hit in ranked[case.qid]], K
        )
        for case in cases.cases
    ]
    assert round(sum(hits) / len(hits), 4) == 0.94


def test_mrr_reproduces_what_part_seven_published(pf) -> None:  # type: ignore[no-untyped-def]
    ranked, _corpus, qrels, cases = real_rankings()
    ranks = [
        pf.reciprocal_rank(
            [pf.grade_of(qrels.for_qid(case.qid), hit.chunk) for hit in ranked[case.qid]]
        )
        for case in cases.cases
    ]
    assert round(sum(ranks) / len(ranks), 4) == 0.83


def test_ndcg_on_the_real_corpus_matches_the_chapter(pf) -> None:  # type: ignore[no-untyped-def]
    ranked, corpus, qrels, cases = real_rankings()
    scores = [
        pf.ndcg_at_k(
            [pf.grade_of(qrels.for_qid(case.qid), hit.chunk) for hit in ranked[case.qid]],
            pf.ideal_grades(qrels.for_qid(case.qid), corpus),
            K,
        )
        for case in cases.cases
    ]
    assert round(sum(scores) / len(scores), 3) == 0.799


def test_the_pools_metric_fires_on_half_the_real_questions(pf) -> None:  # type: ignore[no-untyped-def]
    """26 of 50. On half this eval set, retrieving less would score better."""
    ranked, _corpus, qrels, cases = real_rankings(depth=10)
    fires = sum(
        1
        for case in cases.cases
        if pf.rewards_truncation(
            lambda g: pf.ndcg_at_k(g, sorted(g, reverse=True), 10),
            [pf.grade_of(qrels.for_qid(case.qid), hit.chunk) for hit in ranked[case.qid]],
        )
    )
    assert fires == 26


def test_the_corrected_metric_never_fires_on_the_real_questions(pf) -> None:  # type: ignore[no-untyped-def]
    ranked, corpus, qrels, cases = real_rankings(depth=10)
    for case in cases.cases:
        ideal = pf.ideal_grades(qrels.for_qid(case.qid), corpus)
        grades = [pf.grade_of(qrels.for_qid(case.qid), hit.chunk) for hit in ranked[case.qid]]
        assert not pf.rewards_truncation(lambda g, i=ideal: pf.ndcg_at_k(g, i, 10), grades)


def test_pooling_the_real_run_drops_a_quarter_of_the_labels(pf) -> None:  # type: ignore[no-untyped-def]
    """One arm at depth five leaves 129 of 171. The rest is what pooling costs.

    The worked example pools two arms and keeps 141, which is the shape of the
    effect: more contributing systems, more of the corpus assessed, less bias.
    """
    ranked, _corpus, qrels, cases = real_rankings(depth=10)
    judgments = {case.qid: qrels.for_qid(case.qid) for case in cases.cases}
    contributed = {case.qid: [hit.chunk for hit in ranked[case.qid][:5]] for case in cases.cases}
    kept = pf.pool(judgments, contributed)
    assert sum(len(items) for items in kept.values()) < len(qrels)
    assert sum(len(items) for items in kept.values()) == 129
