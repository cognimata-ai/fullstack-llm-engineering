"""Grader for exercise 08. Red against `starter.py`, green against `solution.py`.

Every check takes its facts as arguments. Nothing here reads the environment,
opens a socket or calls a model: the vectors come from a seed and the encoder is
a recording, so this file is the same on your laptop, in CI and offline.

The five groups follow the five functions, and the last group is the one worth
reading twice -- it runs your work against this curriculum's real corpus and its
frozen fifty questions, which is the only place a wrong answer stops being an
abstraction.
"""

from __future__ import annotations

import math
from types import ModuleType

import pytest
from fixtures import (
    CORPUS_SIZE,
    K,
    Point,
    cells_and_centroids,
    chunks,
    dense_retriever,
    evalset,
    indexed,
    measured_points,
    queries,
    scripted,
    sparse_retriever,
    truth,
    vectors,
)

from fsllm.evalset import covers
from fsllm.hybrid import identity, minmax
from fsllm.index import Neighbour

DEPTH = 20
"""How deep each arm is asked before combining. Part 07's shape: a few times k,
so a chunk only one arm found still has room to be rescued."""


def key(chunk: object) -> tuple[str, int]:
    """What identifies a chunk. ``ordinal`` alone does not -- it restarts at
    zero in every document, so two chunks from two documents share it."""
    return (chunk.doc_id, chunk.ordinal)  # type: ignore[attr-defined]


def unit(degrees: float) -> tuple[float, ...]:
    """A unit vector at an angle. Lets a test say exactly where a point sits."""
    radians = math.radians(degrees)
    return (math.cos(radians), math.sin(radians))


# base, three neighbours bunched on one side, one on the other.
BEARINGS = (0.0, 5.0, 8.0, 11.0, -80.0)
COMPASS = [unit(d) for d in BEARINGS]
BASE, NEAR_A, NEAR_B, NEAR_C, ACROSS = range(5)


class TestRecallAtK:
    """The ruler. Everything else in this part is measured with it."""

    def test_perfect_agreement_is_one(self, pf: ModuleType) -> None:
        exact = [Neighbour(3, 0.9), Neighbour(7, 0.8)]
        assert pf.recall_at_k(exact, exact, 2) == 1.0

    def test_it_is_set_overlap_not_order(self, pf: ModuleType) -> None:
        """A reranker can fix order; nothing can put back a missing chunk."""
        exact = [Neighbour(3, 0.9), Neighbour(7, 0.8)]
        shuffled = [Neighbour(7, 0.8), Neighbour(3, 0.9)]
        assert pf.recall_at_k(shuffled, exact, 2) == 1.0

    def test_a_missing_neighbour_costs_proportionally(self, pf: ModuleType) -> None:
        exact = [Neighbour(i, 1.0) for i in range(4)]
        assert pf.recall_at_k(exact[:3], exact, 4) == 0.75
        assert pf.recall_at_k(exact[:1], exact, 4) == 0.25

    def test_finding_nothing_is_zero(self, pf: ModuleType) -> None:
        assert pf.recall_at_k([], [Neighbour(1, 0.5)], 1) == 0.0

    def test_it_only_looks_at_the_first_k(self, pf: ModuleType) -> None:
        """Scoring a list longer than k would credit an index for work nobody sees."""
        exact = [Neighbour(1, 0.9), Neighbour(2, 0.8)]
        long = [Neighbour(9, 0.9), Neighbour(1, 0.8), Neighbour(2, 0.7)]
        assert pf.recall_at_k(long, exact, 2) == 0.5

    def test_an_empty_exact_set_is_perfect(self, pf: ModuleType) -> None:
        """There was nothing to miss. Dividing by zero here is the other answer."""
        assert pf.recall_at_k([], [], 3) == 1.0

    def test_k_must_be_positive(self, pf: ModuleType) -> None:
        with pytest.raises(ValueError, match="k must be positive"):
            pf.recall_at_k([], [], 0)


class TestSearchIvf:
    """What an inverted file looks at, and what it charges for looking."""

    def test_probing_every_cell_finds_the_exact_answer(self, pf: ModuleType) -> None:
        corpus, probes, exact = vectors(), queries(), truth()
        centroids, cells = cells_and_centroids()
        for probe, wanted in zip(probes, exact, strict=True):
            found, _ = pf.search_ivf(probe, corpus, centroids, cells, nprobe=len(cells), k=K)
            assert [n.position for n in found] == [n.position for n in wanted]

    def test_probing_every_cell_costs_more_than_a_flat_scan(self, pf: ModuleType) -> None:
        """The centroid comparisons are pure overhead once no cell is skipped.

        This is the row nobody prints, and it is why an index has to be measured
        rather than assumed: here it is exact, and strictly worse than not
        having one.
        """
        centroids, cells = cells_and_centroids()
        _, comparisons = pf.search_ivf(
            queries()[0], vectors(), centroids, cells, nprobe=len(cells), k=K
        )
        assert comparisons == CORPUS_SIZE + len(centroids)
        assert comparisons > CORPUS_SIZE

    def test_one_probe_is_cheap_and_lossy(self, pf: ModuleType) -> None:
        corpus, probes, exact = vectors(), queries(), truth()
        centroids, cells = cells_and_centroids()
        scores, costs = [], []
        for probe, wanted in zip(probes, exact, strict=True):
            found, comparisons = pf.search_ivf(probe, corpus, centroids, cells, nprobe=1, k=K)
            scores.append(pf.recall_at_k(found, wanted, K))
            costs.append(comparisons)
        assert max(costs) < CORPUS_SIZE
        assert 0.0 < sum(scores) / len(scores) < 1.0

    def test_more_probes_never_lose_recall(self, pf: ModuleType) -> None:
        corpus, probes, exact = vectors(), queries(), truth()
        centroids, cells = cells_and_centroids()
        previous = 0.0
        for nprobe in (1, 2, 4, 8, 16):
            scores = [
                pf.recall_at_k(
                    pf.search_ivf(probe, corpus, centroids, cells, nprobe=nprobe, k=K)[0],
                    wanted,
                    K,
                )
                for probe, wanted in zip(probes, exact, strict=True)
            ]
            mean = sum(scores) / len(scores)
            assert mean >= previous - 1e-9, f"nprobe={nprobe} lost recall"
            previous = mean

    def test_more_probes_never_cost_less(self, pf: ModuleType) -> None:
        centroids, cells = cells_and_centroids()
        costs = [
            pf.search_ivf(queries()[0], vectors(), centroids, cells, nprobe=n, k=K)[1]
            for n in (1, 2, 4, 8)
        ]
        assert costs == sorted(costs)

    def test_results_come_back_in_descending_order(self, pf: ModuleType) -> None:
        centroids, cells = cells_and_centroids()
        found, _ = pf.search_ivf(queries()[3], vectors(), centroids, cells, nprobe=4, k=K)
        assert [n.score for n in found] == sorted((n.score for n in found), reverse=True)

    def test_it_returns_what_it_has_when_the_cell_is_small(self, pf: ModuleType) -> None:
        """Fewer than k is an honest answer; padding with strangers is not."""
        corpus = [unit(0.0), unit(90.0), unit(180.0)]
        centroids = [unit(0.0), unit(120.0)]
        cells = [[0], [1, 2]]
        found, comparisons = pf.search_ivf(unit(1.0), corpus, centroids, cells, nprobe=1, k=5)
        assert [n.position for n in found] == [0]
        assert comparisons == 3

    def test_an_empty_corpus_is_not_a_crash(self, pf: ModuleType) -> None:
        assert pf.search_ivf(queries()[0], [], [], [], nprobe=1, k=K) == ([], 0)

    def test_it_is_deterministic(self, pf: ModuleType) -> None:
        centroids, cells = cells_and_centroids()
        first = pf.search_ivf(queries()[1], vectors(), centroids, cells, nprobe=2, k=K)
        second = pf.search_ivf(queries()[1], vectors(), centroids, cells, nprobe=2, k=K)
        assert first == second


class TestSelectNeighbours:
    """Graph pruning, where the wrong rule passes every test but the last one."""

    def test_it_keeps_the_link_across_the_gap(self, pf: ModuleType) -> None:
        """The whole exercise, in one assertion.

        Three candidates bunched five to eleven degrees off the base and one at
        eighty degrees the other way. Keeping the two *nearest* gives two links
        into the same huddle. The heuristic keeps one of the huddle and the link
        across, because the second huddle member is closer to the first than it
        is to the base.
        """
        kept = pf.select_neighbours(BASE, [NEAR_A, NEAR_B, NEAR_C, ACROSS], COMPASS, 2)
        assert kept == [NEAR_A, ACROSS]
        assert kept != [NEAR_A, NEAR_B], "that is the nearest-two rule, and it disconnects"

    def test_it_tops_up_rather_than_leaving_a_node_sparse(self, pf: ModuleType) -> None:
        """A node with room to spare and no links is a node the search falls off."""
        kept = pf.select_neighbours(BASE, [NEAR_A, NEAR_B, NEAR_C, ACROSS], COMPASS, 4)
        assert sorted(kept) == sorted([NEAR_A, NEAR_B, NEAR_C, ACROSS])
        assert kept[:2] == [NEAR_A, ACROSS], "the heuristic's picks come first"

    def test_it_respects_the_limit(self, pf: ModuleType) -> None:
        assert len(pf.select_neighbours(BASE, [NEAR_A, NEAR_B, NEAR_C, ACROSS], COMPASS, 3)) == 3
        assert pf.select_neighbours(BASE, [NEAR_A, ACROSS], COMPASS, 0) == []

    def test_it_never_links_a_node_to_itself(self, pf: ModuleType) -> None:
        assert BASE not in pf.select_neighbours(BASE, [BASE, NEAR_A, ACROSS], COMPASS, 3)

    def test_it_never_repeats_a_link(self, pf: ModuleType) -> None:
        kept = pf.select_neighbours(BASE, [NEAR_A, NEAR_A, ACROSS, ACROSS], COMPASS, 4)
        assert len(kept) == len(set(kept))

    def test_the_graph_it_builds_stays_in_one_piece(self, pf: ModuleType) -> None:
        """The bug this exists to prevent, as a property of the whole graph.

        Give every node its forty nearest as candidates and keep eight. Nearest-
        only pruning fills each list with the node's own cluster, the long links
        are always the least similar and so always the ones dropped, and the
        graph falls into one island per cluster. Writing this part, that version
        left 55 of 131 nodes unreachable and scored 0.08 recall while every
        other test on this page passed.
        """
        corpus = vectors()
        links: list[set[int]] = [set() for _ in corpus]
        for position, vector in enumerate(corpus):
            ranked = sorted(
                range(len(corpus)),
                key=lambda other: -pf.dot(vector, corpus[other]),
            )
            candidates = [other for other in ranked if other != position][:40]
            for other in pf.select_neighbours(position, candidates, corpus, 8):
                links[position].add(other)
                links[other].add(position)

        seen, stack = {0}, [0]
        while stack:
            for other in links[stack.pop()]:
                if other not in seen:
                    seen.add(other)
                    stack.append(other)
        assert len(seen) == len(corpus), f"only {len(seen)} of {len(corpus)} reachable"


class TestCombine:
    """Two rankings, one list, and the arithmetic that makes the weight mean something."""

    def test_a_chunk_only_one_arm_found_still_gets_through(self, pf: ModuleType) -> None:
        """The case hybrid search exists for. Intersecting the lists loses it."""
        pool = chunks()
        dense = scripted([(0, 0.9), (1, 0.5)], pool)
        sparse = scripted([(2, 40.0), (3, 4.0)], pool)
        found = {key(item.chunk) for item in pf.combine(dense, sparse, weight=0.5, k=4)}
        assert key(pool[0]) in found
        assert key(pool[2]) in found

    def test_normalising_stops_bm25_swamping_the_cosine(self, pf: ModuleType) -> None:
        """Same inputs, same weight, two different winners.

        A cosine lives in about [0.3, 0.9] and a BM25 score is unbounded. Skip
        the normalisation and `0.6 * dense + 0.4 * sparse` is not a weighting,
        it is an accident of the second arm's scale.
        """
        pool = chunks()
        dense = scripted([(0, 0.9), (1, 0.8)], pool)
        sparse = scripted([(2, 40.0), (0, 10.0)], pool)
        raw = pf.combine(dense, sparse, weight=0.6, k=3, normalise=identity)
        scaled = pf.combine(dense, sparse, weight=0.6, k=3, normalise=minmax)
        assert key(raw[0].chunk) == key(pool[2])
        assert key(scaled[0].chunk) == key(pool[0])

    def test_the_weight_moves_the_ranking(self, pf: ModuleType) -> None:
        pool = chunks()
        dense = scripted([(0, 1.0), (1, 0.0)], pool)
        sparse = scripted([(1, 10.0), (0, 0.0)], pool)
        assert key(pf.combine(dense, sparse, weight=0.9, k=1)[0].chunk) == key(pool[0])
        assert key(pf.combine(dense, sparse, weight=0.1, k=1)[0].chunk) == key(pool[1])

    def test_it_records_which_arm_ranked_what(self, pf: ModuleType) -> None:
        """Without this the weight is superstition rather than an argument."""
        pool = chunks()
        combined = pf.combine(
            scripted([(0, 0.9)], pool), scripted([(2, 40.0)], pool), weight=0.5, k=2
        )
        found = {key(item.chunk): item for item in combined}
        assert found[key(pool[0])].dense_rank == 0
        assert found[key(pool[0])].sparse_rank is None
        assert found[key(pool[2])].sparse_rank == 0
        assert found[key(pool[2])].dense_rank is None
        assert found[key(pool[0])].only_from == "dense"
        assert found[key(pool[2])].only_from == "sparse"

    def test_a_chunk_both_arms_found_belongs_to_neither(self, pf: ModuleType) -> None:
        pool = chunks()
        combined = pf.combine(
            scripted([(0, 0.9), (1, 0.4)], pool),
            scripted([(0, 12.0), (1, 3.0)], pool),
            weight=0.5,
            k=2,
        )
        assert all(item.only_from == "" for item in combined)

    def test_it_returns_k_in_descending_order(self, pf: ModuleType) -> None:
        pool = chunks()
        combined = pf.combine(
            scripted([(0, 0.9), (1, 0.6), (2, 0.3)], pool),
            scripted([(3, 12.0), (4, 6.0)], pool),
            weight=0.5,
            k=3,
        )
        assert len(combined) == 3
        assert [i.total for i in combined] == sorted((i.total for i in combined), reverse=True)

    def test_one_empty_arm_is_the_other_arm(self, pf: ModuleType) -> None:
        pool = chunks()
        dense = scripted([(0, 0.9), (1, 0.5)], pool)
        combined = pf.combine(dense, [], weight=0.5, k=2)
        assert [key(i.chunk) for i in combined] == [key(pool[0]), key(pool[1])]

    def test_two_empty_arms_are_an_empty_list(self, pf: ModuleType) -> None:
        assert pf.combine([], [], weight=0.5, k=5) == []


class TestChooseIndex:
    """The decision, including the answer the audited pool never reaches."""

    def test_it_picks_the_cheapest_that_clears_the_floors(self, pf: ModuleType) -> None:
        verdict = pf.choose_index(measured_points(), min_recall=0.90)
        assert verdict.label == "ivf-nprobe=4"

    def test_it_rejects_an_index_slower_than_the_scan_it_replaces(self, pf: ModuleType) -> None:
        """`ivf-nprobe=16` has perfect recall and costs more than a flat scan.

        Any rule that sorts on recall ships it. It is strictly worse than having
        no index at all.
        """
        verdict = pf.choose_index(measured_points(), min_recall=1.0)
        assert verdict.label == "flat"
        assert "ivf-nprobe=16" in verdict.rejected

    def test_it_rejects_on_recall_too(self, pf: ModuleType) -> None:
        verdict = pf.choose_index(measured_points(), min_recall=0.90)
        assert "ivf-nprobe=1" in verdict.rejected

    def test_a_thin_saving_is_not_worth_an_index(self, pf: ModuleType) -> None:
        """1.8x for a build, a graph in memory and three points of recall."""
        verdict = pf.choose_index(measured_points(), min_recall=0.90, min_speedup=2.0)
        assert "hnsw-ef=64" in verdict.rejected
        verdict = pf.choose_index(measured_points(), min_recall=0.96, min_speedup=1.5)
        assert verdict.label == "hnsw-ef=64"

    def test_no_index_is_a_real_answer(self, pf: ModuleType) -> None:
        verdict = pf.choose_index(measured_points(), min_recall=0.99, min_speedup=2.0)
        assert verdict.label == "flat"

    def test_rejections_keep_the_order_they_arrived_in(self, pf: ModuleType) -> None:
        verdict = pf.choose_index(measured_points(), min_recall=0.99)
        assert verdict.rejected == ("ivf-nprobe=1", "ivf-nprobe=4", "hnsw-ef=64", "ivf-nprobe=16")

    def test_a_tie_on_cost_goes_to_the_higher_recall(self, pf: ModuleType) -> None:
        points = [
            Point("flat", 1.0, 300.0),
            Point("a", 0.93, 100.0),
            Point("b", 0.97, 100.0),
        ]
        assert pf.choose_index(points, min_recall=0.90).label == "b"

    def test_without_a_ruler_there_is_no_decision(self, pf: ModuleType) -> None:
        with pytest.raises(ValueError, match="flat"):
            pf.choose_index([Point("ivf", 0.9, 50.0)], min_recall=0.5)

    def test_the_reason_is_a_sentence(self, pf: ModuleType) -> None:
        for floor in (0.90, 0.99):
            verdict = pf.choose_index(measured_points(), min_recall=floor)
            assert len(verdict.reason.split()) >= 10


class TestOnTheRealCorpus:
    """The same functions against this curriculum's own corpus and frozen questions."""

    def test_four_probes_recover_most_of_the_exact_answer(self, pf: ModuleType) -> None:
        corpus, probes, exact = vectors(), queries(), truth()
        centroids, cells = cells_and_centroids()
        scores = [
            pf.recall_at_k(
                pf.search_ivf(probe, corpus, centroids, cells, nprobe=4, k=K)[0], wanted, K
            )
            for probe, wanted in zip(probes, exact, strict=True)
        ]
        assert sum(scores) / len(scores) >= 0.80

    def test_hybrid_beats_both_arms_on_the_frozen_fifty(self, pf: ModuleType) -> None:
        """Part 07 measured why: BM25 wins the lexical half and loses the rest.

        The eval set is pinned to *document* spans, so the same fifty questions
        score a dense arm, a lexical arm and a combination of the two without a
        single new label.
        """
        pool = chunks()
        cases = evalset().cases
        dense, sparse = indexed(dense_retriever()), indexed(sparse_retriever())

        def hit(retrieved: list, case: object) -> int:
            return int(any(covers(item.chunk, case, 0.5) for item in retrieved))

        dense_score = sum(hit(dense.search(c.question, K), c) for c in cases) / len(cases)
        sparse_score = sum(hit(sparse.search(c.question, K), c) for c in cases) / len(cases)
        combined = [
            pf.combine(
                dense.search(case.question, DEPTH),
                sparse.search(case.question, DEPTH),
                weight=0.5,
                k=K,
            )
            for case in cases
        ]
        hybrid_score = sum(hit(found, case) for found, case in zip(combined, cases, strict=True))
        hybrid_score /= len(cases)

        assert len(pool) > 100
        assert hybrid_score >= dense_score
        assert hybrid_score > sparse_score
        assert hybrid_score >= 0.96

    def test_at_this_size_the_verdict_is_no_index(self, pf: ModuleType) -> None:
        """Three hundred vectors, sixteen cells. The honest answer is the one
        nobody ships: measured on this corpus, no probe setting clears both
        floors, so the exact scan wins.
        """
        corpus, probes, exact = vectors(), queries(), truth()
        centroids, cells = cells_and_centroids()
        points = [Point("flat", 1.0, float(len(corpus)))]
        for nprobe in (1, 4, 16):
            results = [
                pf.search_ivf(probe, corpus, centroids, cells, nprobe=nprobe, k=K)
                for probe in probes
            ]
            recall = sum(
                pf.recall_at_k(found, wanted, K)
                for (found, _), wanted in zip(results, exact, strict=True)
            ) / len(probes)
            cost = sum(comparisons for _, comparisons in results) / len(probes)
            points.append(Point(f"ivf-nprobe={nprobe}", recall, cost))
        assert pf.choose_index(points, min_recall=0.99, min_speedup=2.0).label == "flat"
