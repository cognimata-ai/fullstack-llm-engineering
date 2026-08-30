"""Combining a dense and a lexical retriever, and what normalisation cannot fix."""

from __future__ import annotations

import pytest

from fsllm.chunk import Chunk
from fsllm.embed import Bm25Retriever, DenseRetriever, HashingEncoder, Hit, Retriever
from fsllm.errors import ConfigError
from fsllm.hybrid import (
    NORMALISERS,
    HybridRetriever,
    identity,
    minmax,
    rescued_by,
    zscore,
)


def chunk(text: str, doc: str, ordinal: int = 0) -> Chunk:
    return Chunk(text=text, doc_id=doc, start=0, end=len(text), ordinal=ordinal)


CORPUS = [
    chunk("A customer may return any unused item within thirty days of delivery.", "returns", 0),
    chunk("Business accounts have sixty days to return an unused item.", "business", 1),
    chunk("We accept Visa, Mastercard, American Express and bank transfer.", "pay", 2),
    chunk("A monitor arm that sags needs its gas spring tension increased.", "arm", 3),
    chunk("A warranty replacement is dispatched within two working days.", "warranty", 4),
    chunk("Delivery to UK mainland takes one working day from dispatch.", "delivery", 5),
]


class Fixed:
    """A retriever with a scripted answer. Lets a test control both arms exactly."""

    def __init__(self, name: str, ranking: list[tuple[int, float]]) -> None:
        self.name = name
        self.ranking = ranking
        self._chunks: list[Chunk] = []

    def index(self, chunks) -> None:
        self._chunks = list(chunks)

    def search(self, query: str, k: int) -> list[Hit]:
        return [
            Hit(self._chunks[position], score, rank)
            for rank, (position, score) in enumerate(self.ranking[:k])
        ]


class TestNormalisers:
    def test_minmax_puts_the_set_on_zero_to_one(self) -> None:
        assert minmax([2.0, 4.0, 6.0]) == [0.0, 0.5, 1.0]

    def test_minmax_survives_a_flat_set(self) -> None:
        assert minmax([3.0, 3.0]) == [1.0, 1.0]

    def test_minmax_depends_on_the_result_set_not_the_score(self) -> None:
        """The structural weakness, in one assertion.

        The same document with the same score normalises differently depending
        on what else came back — which is why any weight tuned across queries is
        averaging over a moving transform, and why Part 10 fuses ranks instead.
        """
        # The same document, with the same score of 9.0, in two result sets.
        assert minmax([10.0, 9.0, 8.0])[1] == 0.5
        assert minmax([10.0, 9.0, 1.0])[1] == pytest.approx(0.889, abs=1e-3)

    def test_zscore_keeps_more_of_the_shape(self) -> None:
        runaway = zscore([10.0, 1.0, 0.9, 0.8])
        assert runaway[0] > runaway[1] + 0.2

    def test_zscore_survives_a_flat_set(self) -> None:
        assert zscore([2.0, 2.0]) == [0.5, 0.5]

    def test_identity_changes_nothing(self) -> None:
        assert identity([3.0, 1.0]) == [3.0, 1.0]

    def test_empty_input_is_not_a_crash(self) -> None:
        assert minmax([]) == zscore([]) == []

    def test_every_normaliser_is_registered(self) -> None:
        assert set(NORMALISERS) == {"none", "minmax", "zscore"}


def hybrid(weight: float = 0.5, **kwargs) -> HybridRetriever:
    combined = HybridRetriever(
        DenseRetriever(HashingEncoder()), Bm25Retriever(), weight=weight, **kwargs
    )
    combined.index(CORPUS)
    return combined


class TestHybrid:
    def test_it_is_a_retriever(self) -> None:
        """So Part 07's evaluate() can score it without knowing what it is."""
        assert isinstance(hybrid(), Retriever)

    def test_it_returns_k_hits_in_descending_order(self) -> None:
        hits = hybrid().search("how long to return an unused item", 3)
        assert len(hits) == 3
        assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
        assert [h.rank for h in hits] == [0, 1, 2]

    def test_weight_one_is_the_dense_arm_alone(self) -> None:
        dense = DenseRetriever(HashingEncoder())
        dense.index(CORPUS)
        alone = [h.chunk.doc_id for h in dense.search("monitor arm tension", 3)]
        combined = [h.chunk.doc_id for h in hybrid(weight=1.0).search("monitor arm tension", 3)]
        assert combined[0] == alone[0]

    def test_weight_zero_is_the_lexical_arm_alone(self) -> None:
        sparse = Bm25Retriever()
        sparse.index(CORPUS)
        alone = [h.chunk.doc_id for h in sparse.search("Visa Mastercard", 2)]
        combined = [h.chunk.doc_id for h in hybrid(weight=0.0).search("Visa Mastercard", 2)]
        assert combined[0] == alone[0]

    def test_a_weight_outside_zero_to_one_is_refused(self) -> None:
        with pytest.raises(ConfigError, match="between 0 and 1"):
            HybridRetriever(DenseRetriever(HashingEncoder()), Bm25Retriever(), weight=1.5)

    def test_searching_before_indexing_is_an_error(self) -> None:
        combined = HybridRetriever(DenseRetriever(HashingEncoder()), Bm25Retriever())
        with pytest.raises(ConfigError, match="nothing indexed"):
            combined.search("anything", 3)

    def test_a_chunk_only_one_arm_found_still_gets_through(self) -> None:
        """The case hybrid exists for: a document one arm cannot see."""
        dense = Fixed("dense", [(0, 0.9), (1, 0.8)])
        sparse = Fixed("sparse", [(2, 12.0), (3, 4.0)])
        combined = HybridRetriever(dense, sparse, weight=0.5, depth=4)
        combined.index(CORPUS)
        found = {hit.chunk.doc_id for hit in combined.search("q", 4)}
        assert {"returns", "pay"} <= found

    def test_explain_says_which_arm_found_what(self) -> None:
        dense = Fixed("dense", [(0, 0.9)])
        sparse = Fixed("sparse", [(2, 12.0)])
        combined = HybridRetriever(dense, sparse, weight=0.5, depth=4)
        combined.index(CORPUS)
        by_doc = {item.chunk.doc_id: item for item in combined.explain("q", 4)}
        assert by_doc["returns"].only_from == "dense"
        assert by_doc["pay"].only_from == "sparse"

    def test_a_chunk_both_arms_found_is_not_marked_as_either(self) -> None:
        dense = Fixed("dense", [(0, 0.9), (2, 0.5)])
        sparse = Fixed("sparse", [(2, 12.0), (0, 3.0)])
        combined = HybridRetriever(dense, sparse, weight=0.5, depth=4)
        combined.index(CORPUS)
        assert all(item.only_from == "" for item in combined.explain("q", 2))

    def test_the_weight_moves_the_ranking(self) -> None:
        dense = Fixed("dense", [(0, 1.0), (1, 0.0)])
        sparse = Fixed("sparse", [(1, 10.0), (0, 0.0)])
        for weight, winner in ((0.9, "returns"), (0.1, "business")):
            combined = HybridRetriever(dense, sparse, weight=weight, depth=4)
            combined.index(CORPUS)
            assert combined.search("q", 1)[0].chunk.doc_id == winner

    def test_depth_bounds_what_can_be_rescued(self) -> None:
        """Pull too few from each arm and the second one never gets a say."""
        shallow = hybrid(depth=1).search("how long to return an unused item", 5)
        deep = hybrid(depth=6).search("how long to return an unused item", 5)
        assert len(deep) >= len(shallow)

    def test_the_name_records_the_weight(self) -> None:
        assert hybrid(weight=0.7).name == "hybrid(w=0.7)"


class TestRescuedBy:
    def test_it_counts_each_arm_s_unique_contributions(self) -> None:
        dense = Fixed("dense", [(0, 0.9)])
        sparse = Fixed("sparse", [(2, 12.0)])
        combined = HybridRetriever(dense, sparse, weight=0.5, depth=4)
        combined.index(CORPUS)
        counts = rescued_by(combined, ["q"], 4)
        assert counts == {"dense": 1, "sparse": 1, "both": 0}

    def test_full_agreement_means_the_combination_is_a_re_sort(self) -> None:
        """If neither arm contributes anything the other missed, one arm would do."""
        same = [(0, 0.9), (1, 0.5)]
        combined = HybridRetriever(Fixed("d", same), Fixed("s", same), weight=0.5, depth=4)
        combined.index(CORPUS)
        counts = rescued_by(combined, ["q"], 2)
        assert counts["dense"] == counts["sparse"] == 0
        assert counts["both"] == 2
