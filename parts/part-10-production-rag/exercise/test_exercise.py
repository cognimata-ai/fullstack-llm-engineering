"""Grader for exercise 10. Red against ``starter.py``, green against ``solution.py``.

Six groups, in the order a query passes through them. The last group runs the
real pipeline over this curriculum's corpus, and its two central checks are the
part's central finding: the same cross-encoder, on the same six questions, gets
them right on one chunker's output and wrong on another's.

No network, no subprocess, no environment. Every fact arrives as an argument.
"""

from __future__ import annotations

import pytest
from fixtures import (
    MEASURED,
    Measured,
    Scripted,
    arms,
    cross_encoder,
    duplicate_probes,
    hits,
    indexed,
    passages,
    pool,
    ranking,
)

from fsllm.errors import ConfigError
from fsllm.rag import assemble, fact_in
from fsllm.rerank import Ranked
from fsllm.rewrite import IdentityRewriter, MultiQueryRetriever

K = 5
DEPTH = 20


# --- fuse ---------------------------------------------------------------------


def test_a_document_both_arms_rank_first_wins(pf) -> None:  # type: ignore[no-untyped-def]
    fused = pf.fuse([ranking("x", ["returns", "fees"]), ranking("y", ["returns", "pay"])])
    assert fused[0].chunk.doc_id == "returns"
    assert fused[0].score == round(2 / (pf.RRF_K + 1), 6)


def test_the_score_is_the_sum_of_reciprocal_ranks(pf) -> None:  # type: ignore[no-untyped-def]
    fused = pf.fuse([ranking("x", ["returns", "fees", "pay"])])
    assert [f.score for f in fused] == [round(1 / (pf.RRF_K + n + 1), 6) for n in range(3)]


def test_fusion_is_a_union_not_an_intersection(pf) -> None:  # type: ignore[no-untyped-def]
    fused = pf.fuse([ranking("x", ["returns", "fees"]), ranking("y", ["pay", "warranty"])])
    assert {f.chunk.doc_id for f in fused} == {"returns", "fees", "pay", "warranty"}


def test_an_arm_that_missed_a_document_is_absent_from_its_ranks(pf) -> None:  # type: ignore[no-untyped-def]
    fused = pf.fuse([ranking("x", ["returns", "fees"]), ranking("y", ["returns"])])
    only = next(f for f in fused if f.chunk.doc_id == "fees")
    assert only.ranks == {"x": 1}
    assert only.only_from == "x"


def test_agreement_beats_a_single_arms_conviction(pf) -> None:  # type: ignore[no-untyped-def]
    fused = pf.fuse([ranking("x", ["pay", "returns"]), ranking("y", ["warranty", "returns"])])
    assert fused[0].chunk.doc_id == "returns"


def test_ranks_are_recorded_per_arm(pf) -> None:  # type: ignore[no-untyped-def]
    fused = pf.fuse([ranking("x", ["returns", "fees"]), ranking("y", ["fees", "returns"])])
    found = {f.chunk.doc_id: f.ranks for f in fused}
    assert found["returns"] == {"x": 0, "y": 1}
    assert found["fees"] == {"x": 1, "y": 0}


def test_fused_ranks_are_contiguous_from_zero(pf) -> None:  # type: ignore[no-untyped-def]
    fused = pf.fuse([ranking("x", ["returns", "fees"]), ranking("y", ["pay", "warranty"])])
    assert [f.rank for f in fused] == [0, 1, 2, 3]


def test_the_order_is_deterministic(pf) -> None:  # type: ignore[no-untyped-def]
    rankings = [ranking("x", ["returns", "fees", "pay"]), ranking("y", ["pay", "fees", "returns"])]
    assert [f.chunk.doc_id for f in pf.fuse(rankings)] == [
        f.chunk.doc_id for f in pf.fuse(rankings)
    ]


def test_identity_is_the_span_not_the_object(pf) -> None:  # type: ignore[no-untyped-def]
    """Two arms return the same document as two different objects."""
    from fsllm.chunk import Chunk
    from fsllm.embed import Hit

    original = pool()[0]
    twin = Chunk(
        text="a different summary of the same span",
        doc_id=original.doc_id,
        start=original.start,
        end=original.end,
        ordinal=original.ordinal,
    )
    fused = pf.fuse([ranking("x", ["returns"]), Ranked.of("y", [Hit(twin, 1.0, 0)])])
    assert len(fused) == 1
    assert fused[0].arms == 2


def test_the_same_text_at_a_different_span_is_two_documents(pf) -> None:  # type: ignore[no-untyped-def]
    from fsllm.chunk import Chunk
    from fsllm.embed import Hit

    original = pool()[0]
    later = Chunk(text=original.text, doc_id=original.doc_id, start=900, end=960, ordinal=9)
    fused = pf.fuse([ranking("x", ["returns"]), Ranked.of("y", [Hit(later, 1.0, 0)])])
    assert len(fused) == 2


def test_two_arms_with_the_same_name_is_an_error(pf) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ConfigError):
        pf.fuse([ranking("x", ["returns"]), ranking("x", ["fees"])])


def test_a_constant_below_one_is_an_error(pf) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ConfigError):
        pf.fuse([ranking("x", ["returns"])], k=0)


def test_an_empty_fusion_is_empty(pf) -> None:  # type: ignore[no-untyped-def]
    assert pf.fuse([]) == []
    assert pf.fuse([Ranked.of("x", [])]) == []


def test_the_limit_truncates(pf) -> None:  # type: ignore[no-untyped-def]
    assert len(pf.fuse([ranking("x", ["returns", "fees", "pay", "warranty"])], limit=2)) == 2


def test_the_top_score_is_the_same_on_every_query(pf) -> None:  # type: ignore[no-untyped-def]
    """What min-max normalisation destroys, and why rank fusion is preferred."""
    tight = pf.fuse([ranking("x", ["returns", "fees"]), ranking("y", ["returns", "fees"])])
    loose = pf.fuse(
        [
            ranking("x", ["returns", "fees", "pay", "warranty"]),
            ranking("y", ["returns", "warranty", "pay", "fees"]),
        ]
    )
    assert tight[0].score == loose[0].score


# --- rescued ------------------------------------------------------------------


def test_rescued_counts_what_each_arm_found_alone(pf) -> None:  # type: ignore[no-untyped-def]
    fused = pf.fuse([ranking("x", ["returns", "fees"]), ranking("y", ["returns", "pay"])])
    assert pf.rescued(fused) == {"both": 1, "x": 1, "y": 1}


def test_both_is_present_even_when_it_is_zero(pf) -> None:  # type: ignore[no-untyped-def]
    fused = pf.fuse([ranking("x", ["returns"]), ranking("y", ["pay"])])
    assert pf.rescued(fused)["both"] == 0


def test_rescued_of_nothing_is_a_column_not_a_hole(pf) -> None:  # type: ignore[no-untyped-def]
    assert pf.rescued([]) == {"both": 0}


# --- rerank -------------------------------------------------------------------


def test_the_reranker_reorders_by_the_cross_encoder(pf) -> None:  # type: ignore[no-untyped-def]
    encoder = Scripted({"returns": -5.0, "fees": 8.0, "pay": 1.0})
    out = pf.rerank("q", hits(["returns", "fees", "pay"]), encoder, depth=3, k=3)
    assert [r.chunk.doc_id for r in out] == ["fees", "pay", "returns"]


def test_it_records_where_each_result_came_from(pf) -> None:  # type: ignore[no-untyped-def]
    encoder = Scripted({"returns": -5.0, "fees": 8.0})
    out = pf.rerank("q", hits(["returns", "fees"]), encoder, depth=2, k=2)
    assert [(r.rank, r.was, r.moved) for r in out] == [(0, 1, 1), (1, 0, -1)]


def test_only_the_head_is_rescored(pf) -> None:  # type: ignore[no-untyped-def]
    """A list half rescored and half not is two scales in one column."""
    encoder = Scripted({"returns": 1.0, "fees": 2.0})
    out = pf.rerank("q", hits(["returns", "fees", "pay", "warranty"]), encoder, depth=2, k=4)
    assert {r.chunk.doc_id for r in out} == {"returns", "fees"}


def test_k_bounds_what_comes_back(pf) -> None:  # type: ignore[no-untyped-def]
    encoder = Scripted({"returns": 1.0, "fees": 2.0, "pay": 3.0})
    out = pf.rerank("q", hits(["returns", "fees", "pay"]), encoder, depth=3, k=1)
    assert len(out) == 1
    assert out[0].chunk.doc_id == "pay"


def test_an_empty_ranking_costs_no_model_call(pf) -> None:  # type: ignore[no-untyped-def]
    encoder = Scripted({})
    assert pf.rerank("q", [], encoder, depth=5, k=5) == []
    assert encoder.calls == 0


def test_the_encoder_is_called_once_not_once_per_passage(pf) -> None:  # type: ignore[no-untyped-def]
    encoder = Scripted({"returns": 1.0, "fees": 2.0, "pay": 3.0})
    pf.rerank("q", hits(["returns", "fees", "pay"]), encoder, depth=3, k=3)
    assert encoder.calls == 1


def test_ties_keep_the_retrievers_order(pf) -> None:  # type: ignore[no-untyped-def]
    encoder = Scripted({"returns": 1.0, "fees": 1.0, "pay": 1.0})
    out = pf.rerank("q", hits(["returns", "fees", "pay"]), encoder, depth=3, k=3)
    assert [r.chunk.doc_id for r in out] == ["returns", "fees", "pay"]


def test_a_score_count_mismatch_is_an_error(pf) -> None:  # type: ignore[no-untyped-def]
    class Short:
        name = "short"

        def score(self, query: str, texts: list[str]) -> list[float]:
            return [1.0]

    with pytest.raises(ConfigError):
        pf.rerank("q", hits(["returns", "fees"]), Short(), depth=2, k=2)


# --- promotion ----------------------------------------------------------------


def test_promotion_reports_a_reranker_that_did_nothing(pf) -> None:  # type: ignore[no-untyped-def]
    encoder = Scripted({"returns": 3.0, "fees": 2.0, "pay": 1.0})
    out = pf.rerank("q", hits(["returns", "fees", "pay"]), encoder, depth=3, k=3)
    assert pf.promotion(out) == {"kept": 1.0, "mean_move": 0.0, "max_move": 0.0}


def test_promotion_reports_a_reranker_that_moved_the_list(pf) -> None:  # type: ignore[no-untyped-def]
    encoder = Scripted({"returns": 1.0, "fees": 2.0, "pay": 3.0})
    out = pf.rerank("q", hits(["returns", "fees", "pay"]), encoder, depth=3, k=3)
    assert pf.promotion(out)["kept"] < 1.0
    assert pf.promotion(out)["max_move"] == 2.0


def test_promotion_of_nothing_does_not_divide_by_zero(pf) -> None:  # type: ignore[no-untyped-def]
    assert pf.promotion([]) == {"kept": 0.0, "mean_move": 0.0, "max_move": 0.0}


# --- verify -------------------------------------------------------------------


CITED = ["returns", "business", "fees"]


def test_a_correct_citation_verifies(pf) -> None:  # type: ignore[no-untyped-def]
    report = pf.verify("Business accounts have 60 days [2].", passages(CITED))
    assert report.verified == 1
    assert report.precision == 1.0
    assert report.misattributed == ()


def test_a_figure_lifted_from_another_passage_is_misattributed(pf) -> None:  # type: ignore[no-untyped-def]
    """The failure a whole-prompt groundedness check scores as correct."""
    report = pf.verify("Business accounts have 60 days [1].", passages(CITED))
    assert report.misattributed == ("60",)
    assert report.unsupported == ()
    assert report.verified == 0


def test_a_fabricated_figure_is_unsupported(pf) -> None:  # type: ignore[no-untyped-def]
    report = pf.verify("The window is 45 days [1].", passages(CITED))
    assert report.unsupported == ("45",)
    assert report.misattributed == ()


def test_a_marker_past_the_end_is_dangling(pf) -> None:  # type: ignore[no-untyped-def]
    report = pf.verify("The fee is 12.50 [9].", passages(CITED))
    assert report.dangling == (9,)


def test_markers_are_one_based(pf) -> None:  # type: ignore[no-untyped-def]
    report = pf.verify("A customer has thirty days [1].", passages(CITED))
    assert report.dangling == ()
    assert report.verified == 0 or report.claims[0].markers == (1,)


def test_citing_several_passages_needs_only_one_to_support_it(pf) -> None:  # type: ignore[no-untyped-def]
    report = pf.verify("Business accounts have 60 days [1][2].", passages(CITED))
    assert report.verified == 1


def test_an_uncited_claim_is_counted_but_not_verified(pf) -> None:  # type: ignore[no-untyped-def]
    report = pf.verify("The fee is 12.50 pounds.", passages(CITED))
    assert report.checked == 1
    assert report.cited == 0
    assert report.coverage == 0.0


def test_a_sentence_with_nothing_checkable_is_not_verified(pf) -> None:  # type: ignore[no-untyped-def]
    report = pf.verify("It depends on the courier [1].", passages(CITED))
    assert report.checked == 0
    assert report.verified == 0


def test_marker_digits_are_not_read_as_claims(pf) -> None:  # type: ignore[no-untyped-def]
    """`[2]` is a digit. Treat it as a claim and every cited sentence verifies."""
    report = pf.verify("It depends [2].", passages(CITED))
    assert report.checked == 0


def test_coverage_and_precision_answer_different_questions(pf) -> None:  # type: ignore[no-untyped-def]
    answer = "Business accounts have 60 days [1]. The fee is 12.50 pounds [3]."
    report = pf.verify(answer, passages(CITED))
    assert report.coverage == 1.0
    assert report.precision == 0.5


def test_an_empty_answer_does_not_divide_by_zero(pf) -> None:  # type: ignore[no-untyped-def]
    report = pf.verify("", passages(CITED))
    assert report.precision == 0.0
    assert report.coverage == 0.0


# --- choose_depth -------------------------------------------------------------


def test_the_shallowest_depth_within_the_margin_wins(pf) -> None:  # type: ignore[no-untyped-def]
    """0.93 at depth 5, 10 and 20. Paying for 20 buys nothing."""
    assert pf.choose_depth(MEASURED).depth == 5


def test_a_reranker_that_cannot_beat_having_none_is_not_shipped(pf) -> None:  # type: ignore[no-untyped-def]
    flat = (
        Measured(depth=0, quality=0.92, calls=0),
        Measured(depth=5, quality=0.93, calls=5),
        Measured(depth=20, quality=0.93, calls=20),
    )
    assert pf.choose_depth(flat).depth == 0


def test_a_real_gain_is_taken(pf) -> None:  # type: ignore[no-untyped-def]
    steep = (
        Measured(depth=0, quality=0.50, calls=0),
        Measured(depth=5, quality=0.70, calls=5),
        Measured(depth=20, quality=0.90, calls=20),
    )
    assert pf.choose_depth(steep).depth == 20


def test_the_reason_carries_a_number(pf) -> None:  # type: ignore[no-untyped-def]
    """ "It scored highest" is not a defence."""
    reason = pf.choose_depth(MEASURED).reason
    assert any(character.isdigit() for character in reason)
    assert len(reason.split()) >= 6


def test_nothing_measured_is_an_error(pf) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ConfigError):
        pf.choose_depth([])


# --- end to end ---------------------------------------------------------------


def _pipeline(arm: str) -> MultiQueryRetriever:
    dense, sparse = arms(arm)
    retriever = MultiQueryRetriever(arms=(dense, sparse), rewriter=IdentityRewriter(), depth=DEPTH)
    retriever.index(indexed(arm))
    return retriever


def _first_place(pf, arm: str, *, rerank: bool) -> float:  # type: ignore[no-untyped-def]
    """Share of the six near-duplicate probes whose **answering chunk** ranks first.

    The answering chunk, not the right document. On a 25-word arm a product
    page has seven chunks and only one of them holds the price, so "the right
    page came first" is satisfied by a chunk that cannot answer.
    """
    from fsllm.embed import Hit

    retriever = _pipeline(arm)
    encoder = cross_encoder(arm)
    probes = duplicate_probes()
    first = 0
    for probe in probes:
        deep = retriever.search(probe.question, DEPTH)
        if rerank:
            top = [
                Hit(r.chunk, r.score, r.rank)
                for r in pf.rerank(probe.question, deep, encoder, depth=DEPTH, k=K)
            ]
        else:
            top = deep[:K]
        first += bool(top) and _answers(top[0], probe)
    return first / len(probes)


def _answers(hit, probe) -> bool:  # type: ignore[no-untyped-def]
    from fsllm.evalset import covers

    return covers(hit.chunk, probe.case, 0.5) and fact_in(hit.chunk.text, probe.fact)


def test_retrieval_already_wins_on_the_shipped_chunkers(pf) -> None:  # type: ignore[no-untyped-def]
    """Both 70-word arms put the right product page first without any reranking.

    A window starting at the top of a 200-word product page carries the page's
    *title*, so the retriever has the product name to match and there is no
    headroom for a reranker to work in.
    """
    for arm in ("structural", "fixed"):
        before, after = _first_place(pf, arm, rerank=False), _first_place(pf, arm, rerank=True)
        assert before == 1.0, arm
        assert after == 1.0, arm


def test_a_reranker_is_worth_the_headroom_the_retriever_left(pf) -> None:  # type: ignore[no-untyped-def]
    """The finding this part is built around, and it is not the expected one.

    At 25 words the price parts company with the product name, so retrieval
    puts the right page first on only a third of the six near-duplicate
    questions. The same cross-encoder that changes nothing on the 70-word arms
    takes this one to 1.000.

    A reranker's value is exactly the headroom the retriever left it. Neither
    half of that sentence is a property of the reranker.
    """
    assert _first_place(pf, "narrow", rerank=False) < 0.5
    assert _first_place(pf, "narrow", rerank=True) == 1.0


def test_the_fused_ranking_reproduces_the_libraries(pf) -> None:  # type: ignore[no-untyped-def]
    """Your fusion and `fsllm.rerank.fuse` must agree on the real corpus."""
    from fsllm.rerank import fuse as reference

    dense, sparse = arms("structural")
    probe = duplicate_probes()[0]
    rankings = [
        Ranked.of("dense", dense.search(probe.question, DEPTH)),
        Ranked.of("bm25", sparse.search(probe.question, DEPTH)),
    ]
    mine = pf.fuse(rankings)
    theirs = reference(rankings)
    assert [f.chunk.doc_id for f in mine] == [f.chunk.doc_id for f in theirs]
    assert [f.score for f in mine] == [f.score for f in theirs]


def test_a_citing_answer_over_the_real_corpus_verifies(pf) -> None:  # type: ignore[no-untyped-def]
    from fsllm.cite import CitingReader

    retriever = _pipeline("structural")
    probe = duplicate_probes()[0]
    built = assemble(retriever.search(probe.question, K), budget_chars=6000)
    answer = CitingReader().read(probe.question, built.text)
    report = pf.verify(answer, built.passages)
    assert report.dangling == ()
    assert report.precision == 1.0
