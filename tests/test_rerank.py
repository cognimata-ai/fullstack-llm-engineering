"""Rank fusion, cross-encoder reranking, and the alignment bug neither can have."""

from __future__ import annotations

import pytest

from fsllm.chunk import Chunk
from fsllm.embed import Hit
from fsllm.errors import ConfigError
from fsllm.rerank import (
    RRF_K,
    Fused,
    FusedRetriever,
    Ranked,
    RecordedCrossEncoder,
    Reranked,
    Reranker,
    as_hits,
    cross_encoder_available,
    fuse,
    promotion,
    rescued,
)


def chunk(name: str, start: int = 0) -> Chunk:
    return Chunk(text=f"text of {name}", doc_id=name, start=start, end=start + 10, ordinal=0)


A, B, C, D = (chunk(n) for n in "abcd")


def ranking(name: str, chunks: list[Chunk]) -> Ranked:
    return Ranked.of(name, [Hit(c, 1.0 - n / 10, n) for n, c in enumerate(chunks)])


# --- fusion -------------------------------------------------------------------


def test_a_document_both_arms_rank_first_wins() -> None:
    fused = fuse([ranking("x", [A, B]), ranking("y", [A, C])])
    assert fused[0].chunk.doc_id == "a"
    assert fused[0].score == round(2 / (RRF_K + 1), 6)
    assert fused[0].arms == 2


def test_the_score_is_the_sum_of_reciprocal_ranks() -> None:
    fused = fuse([ranking("x", [A, B, C])])
    assert [round(f.score, 6) for f in fused] == [round(1 / (RRF_K + n + 1), 6) for n in range(3)]


def test_fusion_is_a_union_not_an_intersection() -> None:
    """A document only one arm found keeps its place. That is the point of fusing."""
    fused = fuse([ranking("x", [A, B]), ranking("y", [C, D])])
    assert {f.chunk.doc_id for f in fused} == {"a", "b", "c", "d"}


def test_an_arm_that_missed_a_document_is_absent_rather_than_last() -> None:
    fused = fuse([ranking("x", [A, B]), ranking("y", [A])])
    only_b = next(f for f in fused if f.chunk.doc_id == "b")
    assert only_b.ranks == {"x": 1}
    assert only_b.only_from == "x"


def test_two_mediocre_placements_beat_one_first_place() -> None:
    """The behaviour k=60 is chosen for: agreement outranks a single arm's conviction."""
    fused = fuse([ranking("x", [D, A]), ranking("y", [C, A])])
    assert fused[0].chunk.doc_id == "a"


def test_ranks_are_recorded_per_arm() -> None:
    fused = fuse([ranking("x", [A, B]), ranking("y", [B, A])])
    by_doc = {f.chunk.doc_id: f.ranks for f in fused}
    assert by_doc["a"] == {"x": 0, "y": 1}
    assert by_doc["b"] == {"x": 1, "y": 0}


def test_the_fused_order_is_deterministic() -> None:
    rankings = [ranking("x", [A, B, C]), ranking("y", [C, B, A])]
    assert [f.chunk.doc_id for f in fuse(rankings)] == [f.chunk.doc_id for f in fuse(rankings)]


def test_ranks_are_assigned_from_zero_and_are_contiguous() -> None:
    fused = fuse([ranking("x", [A, B]), ranking("y", [C, D])])
    assert [f.rank for f in fused] == [0, 1, 2, 3]


def test_the_constant_trades_agreement_against_conviction() -> None:
    """What k actually controls, worked out rather than asserted.

    Two arms placing a document 6th score ``2/(k+6)``; one arm placing another
    1st scores ``1/(k+1)``. Agreement wins exactly when ``k > 4``. So the
    standard 60 is deep in agreement territory, and a small k is one arm's
    conviction beating both arms' consensus.

    (Two *second* places always beat one first, for every legal k. The knob is
    subtler than "winner takes all".)
    """
    # Arm-specific filler, so A is the only document both arms return.
    left = [chunk(f"l{n}") for n in range(4)]
    right = [chunk(f"r{n}") for n in range(4)]
    shallow = [ranking("x", [D, *left, A]), ranking("y", [C, *right, A])]
    assert fuse(shallow, k=60)[0].chunk.doc_id == "a"
    assert fuse(shallow, k=1)[0].chunk.doc_id in {"c", "d"}


def test_the_same_document_from_two_arms_is_one_result() -> None:
    """Identity is the span. Two arms return two objects for one document."""
    twin = Chunk(text="different text", doc_id="a", start=0, end=10, ordinal=0)
    fused = fuse([ranking("x", [A]), Ranked.of("y", [Hit(twin, 1.0, 0)])])
    assert len(fused) == 1
    assert fused[0].arms == 2


def test_the_same_text_at_a_different_span_is_two_results() -> None:
    later = Chunk(text=A.text, doc_id="a", start=99, end=109, ordinal=1)
    fused = fuse([ranking("x", [A]), Ranked.of("y", [Hit(later, 1.0, 0)])])
    assert len(fused) == 2


def test_two_arms_with_the_same_name_is_an_error() -> None:
    with pytest.raises(ConfigError, match="share a name"):
        fuse([ranking("x", [A]), ranking("x", [B])])


def test_a_constant_below_one_is_an_error() -> None:
    with pytest.raises(ConfigError, match="at least 1"):
        fuse([ranking("x", [A])], k=0)


def test_an_empty_fusion_is_empty() -> None:
    assert fuse([]) == []
    assert fuse([Ranked.of("x", [])]) == []


def test_the_limit_truncates() -> None:
    assert len(fuse([ranking("x", [A, B, C, D])], limit=2)) == 2


def test_rescued_counts_what_each_arm_found_alone() -> None:
    fused = fuse([ranking("x", [A, B]), ranking("y", [A, C])])
    assert rescued(fused) == {"both": 1, "x": 1, "y": 1}


def test_the_top_score_does_not_depend_on_the_query() -> None:
    """The property min-max normalisation destroys, and why RRF is preferred.

    Two arms agreeing on first place is 2/61 whatever else came back -- so the
    number is comparable across queries in a way a per-query normaliser is not.
    """
    tight = fuse([ranking("x", [A, B]), ranking("y", [A, B])])
    loose = fuse([ranking("x", [A, B, C, D]), ranking("y", [A, D, C, B])])
    assert tight[0].score == loose[0].score


def test_as_hits_preserves_the_fused_order() -> None:
    fused = fuse([ranking("x", [A, B]), ranking("y", [B])])
    hits = as_hits(fused)
    assert [h.chunk.doc_id for h in hits] == [f.chunk.doc_id for f in fused]
    assert [h.rank for h in hits] == [0, 1]


# --- reranking ----------------------------------------------------------------


class Scripted:
    """A cross-encoder whose answer you control exactly."""

    name = "scripted"

    def __init__(self, by_doc: dict[str, float]) -> None:
        self.by_doc = by_doc
        self.calls = 0

    def score(self, query: str, passages: list[str]) -> list[float]:
        self.calls += 1
        return [self.by_doc[p.removeprefix("text of ")] for p in passages]


def hits(chunks: list[Chunk]) -> list[Hit]:
    return [Hit(c, 1.0 - n / 10, n) for n, c in enumerate(chunks)]


def test_the_reranker_reorders_by_the_cross_encoder() -> None:
    encoder = Scripted({"a": -5.0, "b": 8.0, "c": 1.0})
    out = Reranker(encoder).rerank("q", hits([A, B, C]), k=3)
    assert [r.chunk.doc_id for r in out] == ["b", "c", "a"]


def test_it_records_where_each_result_came_from() -> None:
    out = Reranker(Scripted({"a": -5.0, "b": 8.0})).rerank("q", hits([A, B]), k=2)
    assert [(r.rank, r.was, r.moved) for r in out] == [(0, 1, 1), (1, 0, -1)]


def test_only_the_head_is_rescored() -> None:
    """A list half rescored and half not is two scales in one column."""
    encoder = Scripted({"a": 1.0, "b": 2.0})
    out = Reranker(encoder, depth=2).rerank("q", hits([A, B, C, D]), k=4)
    assert {r.chunk.doc_id for r in out} == {"a", "b"}


def test_k_bounds_what_comes_back() -> None:
    out = Reranker(Scripted({"a": 1.0, "b": 2.0, "c": 3.0})).rerank("q", hits([A, B, C]), k=1)
    assert len(out) == 1
    assert out[0].chunk.doc_id == "c"


def test_an_empty_ranking_costs_no_model_call() -> None:
    encoder = Scripted({})
    assert Reranker(encoder).rerank("q", [], k=5) == []
    assert encoder.calls == 0


def test_ties_keep_the_original_order() -> None:
    out = Reranker(Scripted({"a": 1.0, "b": 1.0, "c": 1.0})).rerank("q", hits([A, B, C]), k=3)
    assert [r.chunk.doc_id for r in out] == ["a", "b", "c"]


def test_promotion_reports_a_reranker_that_did_nothing() -> None:
    out = Reranker(Scripted({"a": 3.0, "b": 2.0, "c": 1.0})).rerank("q", hits([A, B, C]), k=3)
    assert promotion(out) == {"kept": 1.0, "mean_move": 0.0, "max_move": 0.0}


def test_promotion_reports_a_reranker_that_moved_the_list() -> None:
    out = Reranker(Scripted({"a": 1.0, "b": 2.0, "c": 3.0})).rerank("q", hits([A, B, C]), k=3)
    assert promotion(out)["kept"] < 1.0
    assert promotion(out)["max_move"] == 2.0


def test_promotion_of_nothing_does_not_divide_by_zero() -> None:
    assert promotion([])["kept"] == 0.0


def test_a_score_count_mismatch_is_an_error() -> None:
    class Short:
        name = "short"

        def score(self, query: str, passages: list[str]) -> list[float]:
            return [1.0]

    with pytest.raises(ConfigError, match="returned 1 scores"):
        Reranker(Short()).rerank("q", hits([A, B]), k=2)


# --- the recorded cross-encoder -----------------------------------------------


def test_a_recorded_pair_replays() -> None:
    recorded = RecordedCrossEncoder({("q", "text of a"): 4.5})
    assert recorded.score("q", ["text of a"]) == [4.5]


def test_an_unrecorded_pair_raises_rather_than_guessing() -> None:
    recorded = RecordedCrossEncoder({("q", "text of a"): 4.5})
    with pytest.raises(ConfigError, match="no recorded cross-encoder score"):
        recorded.score("q", ["text of b"])


def test_the_recording_is_keyed_on_the_pair_not_the_position() -> None:
    """A change of depth or fusion order must not shift a score onto another passage."""
    recorded = RecordedCrossEncoder({("q", "text of a"): 1.0, ("q", "text of b"): 9.0})
    assert recorded.score("q", ["text of b", "text of a"]) == [9.0, 1.0]


def test_cross_encoder_availability_is_a_fact_not_a_dependency() -> None:
    assert isinstance(cross_encoder_available(), bool)


# --- the composed retriever ---------------------------------------------------


class Arm:
    def __init__(self, name: str, order: list[Chunk]) -> None:
        self.name = name
        self.order = order

    def index(self, chunks: list[Chunk]) -> None:
        pass

    def search(self, query: str, k: int) -> list[Hit]:
        return hits(self.order)[:k]


def test_a_fused_retriever_combines_its_arms() -> None:
    retriever = FusedRetriever(arms=(Arm("x", [A, B]), Arm("y", [B, A])))
    retriever.index([A, B])
    assert {h.chunk.doc_id for h in retriever.search("q", 2)} == {"a", "b"}
    assert len(retriever.last_fused) == 2


def test_a_fused_retriever_can_rerank_after_fusing() -> None:
    retriever = FusedRetriever(
        arms=(Arm("x", [A, B]), Arm("y", [A, B])),
        reranker=Reranker(Scripted({"a": 0.0, "b": 5.0})),
    )
    retriever.index([A, B])
    assert [h.chunk.doc_id for h in retriever.search("q", 2)] == ["b", "a"]


def test_one_arm_is_legal_and_means_no_fusion() -> None:
    """The ablation table needs a row where the upgrade is off."""
    retriever = FusedRetriever(arms=(Arm("x", [A, B, C]),))
    retriever.index([A])
    assert [h.chunk.doc_id for h in retriever.search("q", 3)] == ["a", "b", "c"]


def test_a_retriever_with_no_arms_is_an_error() -> None:
    with pytest.raises(ConfigError, match="at least one arm"):
        FusedRetriever(arms=())


def test_the_name_says_what_it_is() -> None:
    plain = FusedRetriever(arms=(Arm("x", [A]), Arm("y", [A])))
    assert plain.name == "rrf(x+y)"
    with_rerank = FusedRetriever(arms=(Arm("x", [A]),), reranker=Reranker(Scripted({}), name="rr"))
    assert with_rerank.name == "rrf(x)+rr"


def test_a_fused_record_is_a_plain_dataclass() -> None:
    item = Fused(chunk=A, score=0.5, rank=0, ranks={"x": 0})
    assert item.best_rank == 0
    assert Reranked(chunk=A, score=1.0, rank=0, was=3).moved == 3
