"""Graded relevance, the metrics over it, and the nDCG bug the pool ships."""

from __future__ import annotations

import json
import math

import pytest

from fsllm.chunk import Chunk
from fsllm.embed import Hit
from fsllm.errors import ConfigError
from fsllm.metrics import (
    ANSWERING,
    IRRELEVANT,
    PARTIAL,
    TOPICAL,
    Judgment,
    Judgments,
    average_precision,
    dcg,
    gain,
    graded,
    hit_rate,
    ideal_grades,
    load_judgments,
    ndcg_at_k,
    pool,
    pool_bias,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    relevant_count,
    rewards_truncation,
    score_query,
    score_run,
    table,
)

GOLD_START, GOLD_END = 100, 200


def chunk(start: int, end: int, doc: str = "returns", ordinal: int = 0) -> Chunk:
    return Chunk(text="x", doc_id=doc, start=start, end=end, ordinal=ordinal)


def hit(chunk_: Chunk, rank: int = 0) -> Hit:
    return Hit(chunk=chunk_, score=1.0 - rank / 100, rank=rank)


def judgments(*items: Judgment, **kwargs: object) -> Judgments:
    chosen = items or (
        Judgment("q01", "returns", GOLD_START, GOLD_END, ANSWERING, "the answering sentence"),
        Judgment("q01", "returns", 0, GOLD_START, TOPICAL, "same policy, other clauses"),
    )
    return Judgments(judgments=chosen, min_overlap=0.5, **kwargs)  # type: ignore[arg-type]


class TestGrading:
    def test_a_chunk_covering_the_answer_is_answering(self) -> None:
        assert judgments().grade_of("q01", chunk(90, 260)) == ANSWERING

    def test_a_chunk_clipping_the_answer_is_partial(self) -> None:
        """The demotion that makes boundary damage visible to a metric."""
        assert judgments().grade_of("q01", chunk(180, 400)) == PARTIAL

    def test_the_two_halves_of_a_cut_answer_grade_differently(self) -> None:
        """Binary `covers` calls both of these a hit; grading does not."""
        judged = judgments()
        assert judged.grade_of("q01", chunk(0, 160)) == ANSWERING
        assert judged.grade_of("q01", chunk(160, 400)) == PARTIAL

    def test_a_chunk_elsewhere_in_the_document_is_topical(self) -> None:
        assert judgments().grade_of("q01", chunk(0, 90)) == TOPICAL

    def test_a_chunk_in_another_document_is_irrelevant(self) -> None:
        assert judgments().grade_of("q01", chunk(90, 260, doc="delivery")) == IRRELEVANT

    def test_an_unjudged_question_grades_everything_zero(self) -> None:
        assert judgments().grade_of("q99", chunk(90, 260)) == IRRELEVANT

    def test_the_highest_reachable_grade_wins(self) -> None:
        """A chunk spanning a topical region and the answer is answering."""
        assert judgments().grade_of("q01", chunk(0, 400)) == ANSWERING

    def test_a_grade_outside_the_scale_is_refused(self) -> None:
        with pytest.raises(ConfigError, match="grade 4"):
            Judgment("q01", "returns", 0, 10, 4)


class TestIdeal:
    def test_the_ideal_comes_from_the_corpus_not_the_ranking(self) -> None:
        corpus = [chunk(0, 90, ordinal=0), chunk(90, 260, ordinal=1), chunk(0, 5, "other", 2)]
        assert ideal_grades(judgments(), "q01", corpus) == [ANSWERING, TOPICAL, IRRELEVANT]

    def test_the_ideal_is_sorted_best_first(self) -> None:
        corpus = [chunk(0, 5, "other"), chunk(90, 260, ordinal=1)]
        assert ideal_grades(judgments(), "q01", corpus) == [ANSWERING, IRRELEVANT]

    def test_relevant_count_reads_the_corpus(self) -> None:
        ideal = [ANSWERING, ANSWERING, PARTIAL, TOPICAL, IRRELEVANT]
        assert relevant_count(ideal) == 2
        assert relevant_count(ideal, threshold=PARTIAL) == 3


class TestGain:
    def test_exponential_gain_is_the_modern_convention(self) -> None:
        assert gain(3) == 7.0
        assert gain(0) == 0.0

    def test_linear_gain_is_the_grade(self) -> None:
        assert gain(3, exponential=False) == 3.0

    def test_the_two_conventions_can_swap_two_rankings(self) -> None:
        """One excellent result against two mediocre ones. They disagree."""
        ideal = [3, 2, 2]
        one_good = ndcg_at_k([3, 0, 0], ideal, 3)
        two_fair = ndcg_at_k([2, 2, 0], ideal, 3)
        assert one_good > two_fair
        one_good_linear = ndcg_at_k([3, 0, 0], ideal, 3, exponential=False)
        two_fair_linear = ndcg_at_k([2, 2, 0], ideal, 3, exponential=False)
        assert two_fair_linear > one_good_linear


class TestDcg:
    def test_position_one_is_undiscounted(self) -> None:
        assert dcg([3], 1) == 7.0

    def test_later_positions_are_discounted_by_log2_of_the_rank(self) -> None:
        assert dcg([0, 3], 2) == pytest.approx(7.0 / math.log2(3))

    def test_k_truncates_rather_than_pads(self) -> None:
        assert dcg([3, 3, 3], 1) == dcg([3], 1)

    def test_a_negative_k_is_refused(self) -> None:
        with pytest.raises(ValueError, match="negative"):
            dcg([3], -1)


class TestNdcgAndTheBug:
    """The defect in `ed-donner/llm_engineering`, stated as arithmetic."""

    def test_a_perfect_ranking_scores_one(self) -> None:
        assert ndcg_at_k([3, 1, 0], [3, 1, 0], 3) == pytest.approx(1.0)

    def test_nothing_relevant_in_the_corpus_scores_zero(self) -> None:
        assert ndcg_at_k([0, 0], [0, 0], 2) == 0.0

    def test_the_broken_ideal_reports_a_perfect_score_for_one_of_two(self) -> None:
        """Retrieving one relevant chunk of two, and calling it flawless."""
        retrieved = [3, 0, 0, 0, 0]
        broken = ndcg_at_k(retrieved, sorted(retrieved, reverse=True), 5)
        assert broken == pytest.approx(1.0)

    def test_the_correct_ideal_reports_the_miss(self) -> None:
        assert ndcg_at_k([3, 0, 0, 0, 0], [3, 3, 0, 0, 0], 5) == pytest.approx(0.613, abs=5e-4)

    def test_retrieving_one_more_relevant_chunk_lowers_the_broken_score(self) -> None:
        """The sharp form of the defect: the metric rewards returning less."""
        before = [3, 0, 0, 0, 0]
        after = [3, 0, 0, 0, 0, 3]
        broken_before = ndcg_at_k(before, sorted(before, reverse=True), 10)
        broken_after = ndcg_at_k(after, sorted(after, reverse=True), 10)
        assert broken_before == pytest.approx(1.0)
        assert broken_after == pytest.approx(0.832, abs=5e-4)
        assert broken_after < broken_before

    def test_the_correct_metric_rises_for_the_same_change(self) -> None:
        ideal = [3, 3, 0, 0, 0, 0]
        assert ndcg_at_k([3, 0, 0, 0, 0, 3], ideal, 10) > ndcg_at_k([3, 0, 0, 0, 0], ideal, 10)

    def test_a_correct_scorer_does_not_reward_deleting_a_result(self) -> None:
        ideal = [3, 3, 1, 0, 0, 0]
        assert not rewards_truncation(lambda g: ndcg_at_k(g, ideal, 10), [3, 0, 0, 0, 0, 3])

    def test_the_pools_scorer_does(self) -> None:
        """Delete the deepest relevant result and the broken metric goes up."""
        broken = rewards_truncation(
            lambda g: ndcg_at_k(g, sorted(g, reverse=True), 10), [3, 0, 0, 0, 0, 3]
        )
        assert broken

    def test_nothing_relevant_means_nothing_to_delete(self) -> None:
        assert not rewards_truncation(lambda g: ndcg_at_k(g, [0], 10), [0, 0, 0])

    def test_an_unsorted_ideal_is_refused(self) -> None:
        with pytest.raises(ValueError, match="sorted best-first"):
            ndcg_at_k([3], [1, 3], 2)


class TestBinaryMetrics:
    def test_hit_rate_is_one_when_anything_relevant_is_in_range(self) -> None:
        assert hit_rate([0, 0, 3], 3) == 1.0
        assert hit_rate([0, 0, 3], 2) == 0.0

    def test_the_threshold_changes_the_answer(self) -> None:
        """A graded set makes every binary metric threshold-dependent."""
        assert hit_rate([2, 0], 2) == 0.0
        assert hit_rate([2, 0], 2, threshold=PARTIAL) == 1.0

    def test_recall_divides_by_the_corpus_not_the_ranking(self) -> None:
        assert recall_at_k([3, 0, 0], relevant=4, k=3) == 0.25

    def test_recall_with_the_ranking_as_its_denominator_is_always_one(self) -> None:
        """The same defect as the nDCG one, one level simpler."""
        grades = [3, 0, 0]
        found = sum(1 for g in grades if g >= ANSWERING)
        assert recall_at_k(grades, relevant=found, k=3) == 1.0
        assert recall_at_k(grades, relevant=4, k=3) < 1.0

    def test_recall_is_zero_when_nothing_relevant_exists(self) -> None:
        assert recall_at_k([0, 0], relevant=0, k=2) == 0.0

    def test_precision_divides_by_k_not_by_what_was_returned(self) -> None:
        assert precision_at_k([3], 5) == 0.2

    def test_reciprocal_rank_counts_from_one(self) -> None:
        assert reciprocal_rank([0, 3]) == 0.5
        assert reciprocal_rank([3]) == 1.0
        assert reciprocal_rank([0, 0]) == 0.0

    def test_average_precision_rewards_ranking_and_recall_together(self) -> None:
        early = average_precision([3, 3, 0, 0], relevant=2, k=4)
        late = average_precision([0, 0, 3, 3], relevant=2, k=4)
        assert early == 1.0
        assert late < early

    def test_average_precision_charges_for_a_relevant_chunk_never_returned(self) -> None:
        assert average_precision([3], relevant=1, k=5) == 1.0
        assert average_precision([3], relevant=2, k=5) == 0.5


class TestTwoThingsCalledRecall:
    """One name, two quantities, and opposite answers on the same empty input."""

    def test_the_index_one_measures_an_index_against_exact_search(self) -> None:
        from fsllm.index import Neighbour
        from fsllm.index import recall_at_k as index_recall

        def near(*positions: int) -> list[Neighbour]:
            return [Neighbour(position=p, score=1.0) for p in positions]

        assert index_recall(near(7, 8, 0), near(7, 8, 9), 3) == 0.6667

    def test_this_one_measures_a_ranking_against_a_judgment_set(self) -> None:
        assert recall_at_k([3, 3, 0], relevant=3, k=3) == pytest.approx(2 / 3)

    def test_they_disagree_about_the_empty_case(self) -> None:
        """Nothing to find is a perfect index and a zero-scoring retrieval."""
        from fsllm.index import recall_at_k as index_recall

        assert index_recall([], [], 3) == 1.0
        assert recall_at_k([], 0, 3) == 0.0
        assert index_recall.__module__ != recall_at_k.__module__


class TestScoring:
    def test_a_query_score_carries_the_grades_it_came_from(self) -> None:
        corpus = [chunk(0, 90, ordinal=0), chunk(90, 260, ordinal=1)]
        score = score_query("q01", [hit(corpus[1])], judgments(), corpus, k=5)
        assert score.grades == (ANSWERING,)
        assert score.relevant == 1
        assert score.hit == 1.0

    def test_a_run_averages_over_questions_and_keeps_the_per_query_column(self) -> None:
        corpus = [chunk(0, 90, ordinal=0), chunk(90, 260, ordinal=1)]
        rankings = {"q01": [hit(corpus[1])], "q02": [hit(corpus[0])]}
        result = score_run("dense", rankings, judgments(), corpus, k=5)
        assert result.queries == 2
        assert result.hit_rate == 0.5
        assert result.column("hit") == (1.0, 0.0)

    def test_an_unknown_column_is_refused(self) -> None:
        corpus = [chunk(90, 260)]
        result = score_run("dense", {"q01": [hit(corpus[0])]}, judgments(), corpus, k=5)
        with pytest.raises(KeyError, match="nonsense"):
            result.column("nonsense")

    def test_the_table_states_the_settings_that_make_rows_comparable(self) -> None:
        corpus = [chunk(90, 260)]
        result = score_run("dense", {"q01": [hit(corpus[0])]}, judgments(), corpus, k=5)
        rendered = table([result])
        assert "k=5" in rendered
        assert "answering" in rendered
        assert "exponential gain" in rendered

    def test_an_empty_table_says_so(self) -> None:
        assert table([]) == "no arms"


SPLIT = (
    Judgment("q01", "returns", GOLD_START, GOLD_END, ANSWERING, "the answering sentence"),
    Judgment("q01", "elsewhere", 0, 100, ANSWERING, "the same fact, said again"),
)
"""Two answering regions in two documents. A pool that reaches one misses the other."""


class TestPooling:
    def test_pooling_keeps_only_what_a_contributor_reached(self) -> None:
        pooled = pool(Judgments(judgments=SPLIT), {"q01": [chunk(90, 260, "returns")]})
        assert len(pooled) == 1
        assert pooled.judgments[0].doc_id == "returns"

    def test_a_region_no_pooled_chunk_touched_becomes_irrelevant(self) -> None:
        """The pooling assumption, and the whole of what it costs."""
        pooled = pool(Judgments(judgments=SPLIT), {"q01": [chunk(90, 260, "returns")]})
        assert pooled.grade_of("q01", chunk(0, 100, "elsewhere")) == IRRELEVANT
        assert Judgments(judgments=SPLIT).grade_of("q01", chunk(0, 100, "elsewhere")) == ANSWERING

    def test_a_chunk_that_merely_clips_a_region_still_pools_it(self) -> None:
        """Overlap, not coverage: the generous rule, so the measured bias is a floor."""
        pooled = pool(judgments(), {"q01": [chunk(95, 105)]})
        assert len(pooled) == 2

    def test_a_chunk_pooled_for_one_question_is_not_judged_for_another(self) -> None:
        """Pooling is per query. Pooling globally hides the whole effect."""
        judged = Judgments(
            judgments=(
                Judgment("q01", "returns", GOLD_START, GOLD_END, ANSWERING),
                Judgment("q02", "returns", GOLD_START, GOLD_END, ANSWERING),
            )
        )
        pooled = pool(judged, {"q01": [chunk(90, 260, "returns")]})
        assert pooled.qids == ("q01",)
        assert pooled.grade_of("q02", chunk(90, 260, "returns")) == IRRELEVANT

    def test_pooling_records_that_it_pooled(self) -> None:
        pooled = pool(judgments(source="derived"), {"q01": [chunk(90, 260)]})
        assert "pooled" in pooled.source
        assert "derived" in pooled.source

    def test_dropping_labels_flatters_an_arm_that_never_finds_them(self) -> None:
        """Not the direction people expect: a smaller ideal is easier to match."""
        corpus = [chunk(90, 260, "returns", 0), chunk(0, 100, "elsewhere", 1)]
        judged = Judgments(judgments=SPLIT)
        rankings = {"q01": [hit(corpus[0])]}
        complete = score_run("bm25", rankings, judged, corpus, k=5)
        pooled = score_run("bm25", rankings, pool(judged, {"q01": [corpus[0]]}), corpus, k=5)
        bias = pool_bias(complete, pooled, contributed=False)
        assert complete.recall == 0.5
        assert pooled.recall == 1.0
        assert bias.delta > 0
        assert "not in" in bias.summarise()

    def test_comparing_two_different_arms_is_refused(self) -> None:
        corpus = [chunk(90, 260)]
        one = score_run("a", {"q01": [hit(corpus[0])]}, judgments(), corpus, k=5)
        two = score_run("b", {"q01": [hit(corpus[0])]}, judgments(), corpus, k=5)
        with pytest.raises(ValueError, match="same arm scored twice"):
            pool_bias(one, two, contributed=True)

    def test_an_unknown_metric_is_refused(self) -> None:
        corpus = [chunk(90, 260)]
        one = score_run("a", {"q01": [hit(corpus[0])]}, judgments(), corpus, k=5)
        with pytest.raises(ValueError, match="not a metric"):
            pool_bias(one, one, contributed=True, metric="f1")


class TestLoading:
    def _write(self, tmp_path, payload: dict[str, object]) -> object:  # type: ignore[no-untyped-def]
        path = tmp_path / "qrels.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_a_file_without_a_source_is_refused(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        path = self._write(tmp_path, {"judgments": []})
        with pytest.raises(ConfigError, match="does not declare a `source`"):
            load_judgments(path)  # type: ignore[arg-type]

    def test_a_declared_file_loads(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        path = self._write(
            tmp_path,
            {
                "source": "derived+authored",
                "min_overlap": 0.5,
                "corpus_sha256": "abc",
                "judgments": [
                    {"qid": "q01", "doc_id": "returns", "start": 0, "end": 10, "grade": 3}
                ],
            },
        )
        judged = load_judgments(path)  # type: ignore[arg-type]
        assert judged.source == "derived+authored"
        assert judged.qids == ("q01",)

    def test_a_moved_corpus_is_refused(self) -> None:
        judged = judgments(corpus_sha256="abc")
        with pytest.raises(ConfigError, match="corpus has changed"):
            judged.verify("def")

    def test_the_fingerprint_moves_when_a_label_does(self) -> None:
        one = judgments()
        two = judgments(
            Judgment("q01", "returns", GOLD_START, GOLD_END, PARTIAL),
            Judgment("q01", "returns", 0, GOLD_START, TOPICAL),
        )
        assert one.fingerprint != two.fingerprint


class TestGradesReproduceStageTwo:
    def test_hit_rate_at_answering_is_part_seven_s_recall(self) -> None:
        """The check that keeps Part 11's tables comparable with Parts 07-10."""
        from fsllm.evalset import EvalCase, covers

        case = EvalCase("q01", "?", "lexical", "returns", GOLD_START, GOLD_END, "a" * 100)
        judged = judgments()
        for start, end in [(0, 160), (160, 400), (0, 90), (90, 260)]:
            block = chunk(start, end)
            binary = covers(block, case, 0.5)
            assert binary == (judged.grade_of("q01", block) >= ANSWERING)

    def test_graded_returns_one_grade_per_chunk_in_order(self) -> None:
        chunks = [chunk(90, 260), chunk(0, 90), chunk(0, 5, "other")]
        assert graded(judgments(), "q01", chunks) == [ANSWERING, TOPICAL, IRRELEVANT]
