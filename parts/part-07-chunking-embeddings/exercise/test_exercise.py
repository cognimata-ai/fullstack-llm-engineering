"""Grader for Exercise 07.

No model, no network, no randomness. Fifty-four articles, fifty questions and
two recorded encoders, which is why this runs in about a second and gives the
same verdict everywhere.

The last class is the one worth reading twice. It checks that you noticed a
bake-off is a decision rather than a table.
"""

from __future__ import annotations

import pytest
from fixtures import (
    DEFAULT_K,
    TARGET_WORDS,
    Scored,
    corpus_hash,
    documents,
    frozen_evalset,
    generated_evalset,
    policy,
    reference_chunks,
    retriever,
    synthetic_results,
)

from fsllm.chunk import ChunkPolicy, block_spans, document_text
from fsllm.evalset import EvalCase, EvalSet

DOCS = documents()
FROZEN = frozen_evalset()
ONE = next((doc_id, blocks) for doc_id, blocks in DOCS if doc_id == "returns-window")


def chunks_of(pf, name: str = "structural"):
    """One arm's chunks over the whole corpus.

    ``structural`` is the learner's own chunker -- that is the one this exercise
    asks for. The other two arms come from the library, because a bake-off needs
    three arms and re-implementing a sliding window is not the lesson.
    """
    if name == "structural":
        return [
            c for doc_id, blocks in DOCS for c in pf.chunk_structural(doc_id, blocks, policy(name))
        ]
    return reference_chunks(name)


def case(doc_id: str = "returns", start: int = 100, end: int = 200) -> EvalCase:
    return EvalCase("q", "why?", "paraphrase", doc_id, start, end, "because")


# --- chunk_structural ---------------------------------------------------------


class TestChunkStructural:
    def test_it_produces_chunks(self, pf) -> None:
        assert len(pf.chunk_structural(*ONE, policy("structural"))) >= 2

    def test_offsets_point_into_the_document_text(self, pf) -> None:
        text = document_text(ONE[1])
        for chunk in pf.chunk_structural(*ONE, policy("structural")):
            assert 0 <= chunk.start < chunk.end <= len(text)

    def test_it_never_splits_a_block(self, pf) -> None:
        """A heading stays with what it introduces; a list stays a list."""
        spans = [(s, e) for _, s, e in block_spans(ONE[1])]
        for chunk in pf.chunk_structural(*ONE, ChunkPolicy(target_words=500)):
            for start, end in spans:
                inside = chunk.start <= start and end <= chunk.end
                outside = end <= chunk.start or start >= chunk.end
                assert inside or outside, f"chunk {chunk.ordinal} cuts a block"

    def test_a_heading_is_never_a_chunk_on_its_own(self, pf) -> None:
        """Two words that retrieve for every question about the section."""
        chunks = pf.chunk_structural(*ONE, ChunkPolicy(target_words=12, min_words=4))
        assert all(c.words > 4 for c in chunks), [c.text for c in chunks if c.words <= 4]

    def test_a_block_bigger_than_the_target_is_broken_at_a_sentence(self, pf) -> None:
        chunks = pf.chunk_structural(*ONE, ChunkPolicy(target_words=18, min_words=5))
        assert len(chunks) > 3
        assert sum(1 for c in chunks if c.text.rstrip().endswith(".")) >= 2

    def test_a_short_tail_is_folded_back(self, pf) -> None:
        chunks = pf.chunk_structural(*ONE, ChunkPolicy(target_words=40, min_words=30))
        assert chunks[-1].words >= 30

    def test_the_heading_prefix_does_not_move_the_span(self, pf) -> None:
        """The text is the payload; the span is the provenance. Move it and
        every gold-span score becomes subtly wrong."""
        text = document_text(ONE[1])
        with_heading = pf.chunk_structural(
            *ONE, ChunkPolicy(target_words=TARGET_WORDS, prepend_heading=True)
        )
        without = pf.chunk_structural(*ONE, ChunkPolicy(target_words=TARGET_WORDS))
        assert [(c.start, c.end) for c in with_heading] == [(c.start, c.end) for c in without]
        prefixed = [c for c in with_heading if c.text != text[c.start : c.end]]
        assert prefixed, "no chunk carried its heading"

    def test_ordinals_are_contiguous(self, pf) -> None:
        chunks = pf.chunk_structural(*ONE, policy("structural"))
        assert [c.ordinal for c in chunks] == list(range(len(chunks)))

    def test_the_document_id_travels(self, pf) -> None:
        assert {c.doc_id for c in pf.chunk_structural(*ONE, policy("structural"))} == {ONE[0]}

    def test_it_covers_the_whole_document(self, pf) -> None:
        """Chunks that leave gaps lose content silently."""
        chunks = pf.chunk_structural(*ONE, policy("structural"))
        covered = sum(c.end - c.start for c in chunks)
        assert covered > 0.9 * len(document_text(ONE[1]))

    def test_it_matches_the_reference_on_the_whole_corpus(self, pf) -> None:
        mine = chunks_of(pf)
        theirs = reference_chunks("structural")
        assert len(mine) == len(theirs)
        assert [c.start for c in mine] == [c.start for c in theirs]


# --- covers -------------------------------------------------------------------


class TestCovers:
    def test_a_chunk_holding_the_whole_span_counts(self, pf) -> None:
        chunks = pf.chunk_structural(*ONE, ChunkPolicy(target_words=1000))
        gold = case(doc_id=ONE[0], start=chunks[0].start, end=chunks[0].start + 40)
        assert pf.covers(chunks[0], gold, 0.5)

    def test_a_chunk_from_another_document_never_counts(self, pf) -> None:
        """Twenty-five product pages say nearly the same thing."""
        chunks = pf.chunk_structural(*ONE, ChunkPolicy(target_words=1000))
        gold = case(doc_id="product-sku-2201", start=chunks[0].start, end=chunks[0].start + 40)
        assert not pf.covers(chunks[0], gold, 0.5)

    def test_most_of_the_span_counts(self, pf) -> None:
        chunks = pf.chunk_structural(*ONE, ChunkPolicy(target_words=1000))
        gold = case(doc_id=ONE[0], start=chunks[0].end - 30, end=chunks[0].end + 20)
        assert pf.covers(chunks[0], gold, 0.5)

    def test_a_sliver_does_not(self, pf) -> None:
        """Half an answer in the prompt is most of the way to a wrong answer."""
        chunks = pf.chunk_structural(*ONE, ChunkPolicy(target_words=1000))
        gold = case(doc_id=ONE[0], start=chunks[0].end - 10, end=chunks[0].end + 90)
        assert not pf.covers(chunks[0], gold, 0.5)

    def test_a_chunk_beside_the_span_does_not(self, pf) -> None:
        chunks = pf.chunk_structural(*ONE, policy("structural"))
        gold = case(doc_id=ONE[0], start=chunks[0].end + 5, end=chunks[0].end + 60)
        assert not pf.covers(chunks[0], gold, 0.5)

    def test_a_zero_length_span_is_not_a_hit(self, pf) -> None:
        chunks = pf.chunk_structural(*ONE, policy("structural"))
        assert not pf.covers(chunks[0], case(doc_id=ONE[0], start=10, end=10), 0.5)


# --- score_arm ----------------------------------------------------------------


def scored(pf, chunker: str, name: str, k: int = DEFAULT_K) -> Scored:
    chunks = chunks_of(pf, chunker)
    engine = retriever(name)
    engine.index(chunks)
    return pf.score_arm(engine, FROZEN, k=k, arm=f"{chunker} x {name}", chunks=chunks)


class TestScoreArm:
    def test_a_real_arm_scores_well_on_a_real_corpus(self, pf) -> None:
        result = scored(pf, "structural", "bge")
        assert 0.8 < result.recall <= 1.0
        assert 0.0 < result.mrr <= result.recall

    def test_per_case_is_one_entry_per_question(self, pf) -> None:
        """What makes a paired comparison possible, and what people drop."""
        result = scored(pf, "structural", "bge")
        assert len(result.per_case) == len(FROZEN)
        assert set(result.per_case) <= {0.0, 1.0}

    def test_recall_is_the_mean_of_per_case(self, pf) -> None:
        result = scored(pf, "structural", "bm25")
        assert result.recall == pytest.approx(sum(result.per_case) / len(result.per_case), abs=1e-4)

    def test_mrr_never_exceeds_recall(self, pf) -> None:
        """A hit at rank 0 contributes 1.0; anything deeper contributes less."""
        for chunker in ("fixed", "sliding", "structural"):
            result = scored(pf, chunker, "bge")
            assert result.mrr <= result.recall + 1e-9

    def test_recall_rises_with_k(self, pf) -> None:
        assert (
            scored(pf, "structural", "bge", k=10).recall
            >= scored(pf, "structural", "bge", k=1).recall
        )

    def test_the_cost_fields_describe_the_index(self, pf) -> None:
        result = scored(pf, "structural", "bm25")
        assert result.chunks == len(chunks_of(pf, "structural"))
        assert 20 < result.median_words < 120

    def test_an_empty_eval_set_is_not_a_crash(self, pf) -> None:
        chunks = chunks_of(pf)
        engine = retriever("bm25")
        engine.index(chunks)
        empty = EvalSet(cases=(), min_overlap=0.5)
        assert pf.score_arm(engine, empty, k=5, arm="x", chunks=chunks).recall == 0.0

    def test_a_dense_arm_beats_bm25_on_paraphrases(self, pf) -> None:
        """The reason a neural encoder is in the bake-off at all."""
        paraphrase = FROZEN.of_kind("paraphrase")
        chunks = chunks_of(pf)
        results = {}
        for name in ("bm25", "bge"):
            engine = retriever(name)
            engine.index(chunks)
            results[name] = pf.score_arm(
                engine, paraphrase, k=DEFAULT_K, arm=name, chunks=chunks
            ).recall
        assert results["bge"] > results["bm25"]


# --- looks_generated ----------------------------------------------------------


class TestLooksGenerated:
    def test_the_frozen_set_is_clean(self, pf) -> None:
        """It was written against documents, so its spans fall where sentences
        are, not where chunk edges are."""
        report = pf.looks_generated(FROZEN, chunks_of(pf))
        assert not report.leaky
        assert report.total == len(FROZEN)

    def test_a_set_written_from_the_chunks_is_caught(self, pf) -> None:
        chunks = chunks_of(pf)
        report = pf.looks_generated(generated_evalset(chunks), chunks)
        assert report.leaky
        assert report.rate > 0.9

    def test_a_generated_set_is_only_leaky_against_its_own_arm(self, pf) -> None:
        """The precise reason the numbers cannot be pooled: each arm would be
        scored on questions shaped by its own boundaries."""
        mine = chunks_of(pf, "structural")
        other = chunks_of(pf, "fixed")
        generated = generated_evalset(mine)
        assert pf.looks_generated(generated, mine).leaky
        assert not pf.looks_generated(generated, other).leaky

    def test_the_reason_is_a_sentence(self, pf) -> None:
        for evalset in (FROZEN, generated_evalset(chunks_of(pf))):
            report = pf.looks_generated(evalset, chunks_of(pf))
            assert len(report.reason.split()) >= 8

    def test_an_empty_eval_set_is_not_leaky(self, pf) -> None:
        report = pf.looks_generated(EvalSet(cases=()), chunks_of(pf))
        assert not report.leaky
        assert report.total == 0


# --- choose_arm ---------------------------------------------------------------


class TestChooseArm:
    def results(self) -> list[Scored]:
        return synthetic_results()

    def test_an_arm_that_cannot_fit_the_prompt_is_not_a_candidate(self, pf) -> None:
        """`huge` wins on recall and needs 2,000 words at k=5."""
        choice = pf.choose_arm(self.results(), k=5, budget_words=600)
        assert choice.arm != "huge"
        assert "huge" in choice.over_budget

    def test_among_tied_arms_the_cheapest_index_wins(self, pf) -> None:
        choice = pf.choose_arm(self.results(), k=5, budget_words=600)
        assert choice.arm == "tied-cheap"

    def test_the_tie_is_reported(self, pf) -> None:
        choice = pf.choose_arm(self.results(), k=5, budget_words=600)
        assert set(choice.tied_with) == {"big-winner", "tied-mid"}

    def test_a_clear_loser_is_not_in_the_tie(self, pf) -> None:
        choice = pf.choose_arm(self.results(), k=5, budget_words=600)
        assert "clear-loser" not in choice.tied_with

    def test_a_genuinely_better_arm_is_chosen_on_its_merits(self, pf) -> None:
        only = [r for r in self.results() if r.arm in ("big-winner", "clear-loser")]
        choice = pf.choose_arm(only, k=5, budget_words=600)
        assert choice.arm == "big-winner"
        assert choice.tied_with == ()

    def test_nothing_affordable_is_an_answer_not_a_winner(self, pf) -> None:
        with pytest.raises(ValueError, match="no arm fits"):
            pf.choose_arm(self.results(), k=5, budget_words=10)

    def test_the_reason_is_a_sentence(self, pf) -> None:
        choice = pf.choose_arm(self.results(), k=5, budget_words=600)
        assert len(choice.reason.split()) >= 10

    def test_a_bigger_budget_still_prefers_the_cheap_tied_arm(self, pf) -> None:
        """`huge` is now affordable and genuinely better, so it should win."""
        choice = pf.choose_arm(self.results(), k=5, budget_words=100_000)
        assert choice.arm == "huge"


# --- the whole point ----------------------------------------------------------


class TestABakeOffIsADecision:
    """Nine numbers in a table are not a result. The result is which arm you
    ship, and being able to say why that one rather than the one above it."""

    def test_the_top_arms_on_the_real_corpus_are_tied(self, pf) -> None:
        results = [scored(pf, chunker, "bge") for chunker in ("fixed", "sliding", "structural")]
        choice = pf.choose_arm(results, k=DEFAULT_K, budget_words=1_000)
        assert choice.tied_with, "on fifty questions these three are not separable"

    def test_and_the_choice_falls_to_cost(self, pf) -> None:
        results = [scored(pf, chunker, "bge") for chunker in ("fixed", "sliding", "structural")]
        choice = pf.choose_arm(results, k=DEFAULT_K, budget_words=1_000)
        cheapest = min(
            r.chunks for r in results if r.arm == choice.arm or r.arm in choice.tied_with
        )
        assert next(r for r in results if r.arm == choice.arm).chunks == cheapest

    def test_a_frozen_set_scores_every_arm_and_a_generated_one_cannot(self, pf) -> None:
        for chunker in ("fixed", "structural"):
            chunks = chunks_of(pf, chunker)
            assert not pf.looks_generated(FROZEN, chunks).leaky
            assert pf.looks_generated(generated_evalset(chunks), chunks).leaky

    def test_the_corpus_still_matches_what_the_set_was_frozen_against(self, pf) -> None:
        FROZEN.verify(corpus_hash())


@pytest.mark.parametrize(
    "name", ["chunk_structural", "covers", "score_arm", "looks_generated", "choose_arm"]
)
def test_nothing_is_left_unimplemented(pf, name: str) -> None:
    import inspect

    assert "NotImplementedError" not in inspect.getsource(getattr(pf, name)), f"{name} is a stub"


def test_the_corpus_is_the_one_the_chapter_measures() -> None:
    """Guards every number above against a fixture edit."""
    assert len(DOCS) == 54
    assert len(FROZEN) == 50
    assert len(FROZEN.of_kind("lexical")) == 18
    assert len(FROZEN.of_kind("paraphrase")) == 32
    assert FROZEN.corpus_sha256 == corpus_hash()
