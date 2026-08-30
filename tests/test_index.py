"""Approximate indexes, and the exact answers they are measured against."""

from __future__ import annotations

import pytest

from fsllm.errors import ConfigError
from fsllm.index import (
    FlatIndex,
    HnswIndex,
    IvfIndex,
    Neighbour,
    clustered_vectors,
    exact_answers,
    load_vectors,
    measure,
    recall_at_k,
    save_vectors,
    sweep,
    vector_bytes,
)

CORPUS = clustered_vectors(240, 16, clusters=12, seed=1)
QUERIES = clustered_vectors(12, 16, clusters=12, seed=99)
K = 5
TRUTH = exact_answers(CORPUS, QUERIES, k=K)


class TestClusteredVectors:
    def test_it_is_deterministic(self) -> None:
        """A corpus that differs between runs cannot compare two indexes."""
        assert clustered_vectors(20, 8, seed=3) == clustered_vectors(20, 8, seed=3)

    def test_a_different_seed_is_a_different_corpus(self) -> None:
        assert clustered_vectors(20, 8, seed=3) != clustered_vectors(20, 8, seed=4)

    def test_vectors_are_unit_length(self) -> None:
        for vector in clustered_vectors(10, 8, seed=1):
            assert sum(v * v for v in vector) == pytest.approx(1.0, abs=1e-9)

    def test_it_clumps_rather_than_scattering(self) -> None:
        """Uniform noise makes every index look better than it will be."""
        vectors = clustered_vectors(60, 16, clusters=4, spread=0.2, seed=1)
        near = sum(x * y for x, y in zip(vectors[0], vectors[4], strict=True))
        far = sum(x * y for x, y in zip(vectors[0], vectors[1], strict=True))
        assert near > far


class TestFlat:
    def test_it_finds_the_true_nearest(self) -> None:
        index = FlatIndex()
        index.build(CORPUS)
        found, _ = index.search(CORPUS[7], 1)
        assert found[0].position == 7

    def test_it_compares_against_everything(self) -> None:
        index = FlatIndex()
        index.build(CORPUS)
        _, stats = index.search(QUERIES[0], K)
        assert stats.comparisons == len(CORPUS)

    def test_it_returns_k_results_in_order(self) -> None:
        index = FlatIndex()
        index.build(CORPUS)
        found, _ = index.search(QUERIES[0], K)
        assert len(found) == K
        assert [n.score for n in found] == sorted((n.score for n in found), reverse=True)

    def test_an_empty_index_is_not_a_crash(self) -> None:
        index = FlatIndex()
        index.build([])
        assert index.search(QUERIES[0], K) == ([], type(index.search(QUERIES[0], K)[1])(0))


class TestIvf:
    def test_more_probes_never_lose_recall(self) -> None:
        previous = 0.0
        for nprobe in (1, 2, 4, 8):
            index = IvfIndex(nlist=16, nprobe=nprobe)
            index.build(CORPUS)
            point = measure(index, QUERIES, TRUTH, k=K, flat_comparisons=len(CORPUS))
            assert point.recall >= previous - 1e-9
            previous = point.recall

    def test_probing_every_cell_is_exact(self) -> None:
        index = IvfIndex(nlist=8, nprobe=8)
        index.build(CORPUS)
        assert measure(index, QUERIES, TRUTH, k=K).recall == 1.0

    def test_one_probe_is_cheap_and_lossy(self) -> None:
        """A vector in an unprobed cell is invisible however close it is."""
        index = IvfIndex(nlist=16, nprobe=1)
        index.build(CORPUS)
        point = measure(index, QUERIES, TRUTH, k=K, flat_comparisons=len(CORPUS))
        assert point.comparisons < len(CORPUS)
        assert point.recall < 1.0

    def test_it_is_deterministic(self) -> None:
        """Evenly spaced seeds, not random ones."""
        first, second = IvfIndex(nlist=8), IvfIndex(nlist=8)
        first.build(CORPUS)
        second.build(CORPUS)
        assert first.cell_sizes == second.cell_sizes

    def test_every_vector_lands_in_exactly_one_cell(self) -> None:
        index = IvfIndex(nlist=12)
        index.build(CORPUS)
        assert sum(index.cell_sizes) == len(CORPUS)

    def test_probing_more_cells_than_exist_is_refused(self) -> None:
        with pytest.raises(ConfigError, match="flat scan with extra steps"):
            IvfIndex(nlist=4, nprobe=8)

    def test_an_empty_corpus_is_not_a_crash(self) -> None:
        index = IvfIndex(nlist=4)
        index.build([])
        assert index.search(QUERIES[0], K)[0] == []


class TestHnsw:
    def test_the_bottom_layer_stays_connected(self) -> None:
        """The bug this cost a rebuild to find.

        Keeping the *nearest* m neighbours fills every node's list with its own
        cluster and drops the long links between clusters. On this part's real
        corpus that left 55 of 131 nodes unreachable and recall at 0.08.
        """
        index = HnswIndex(m=6, ef_construction=48)
        index.build(CORPUS)
        seen = {index._entry}
        stack = [index._entry]
        while stack:
            current = stack.pop()
            for other in index._graph[current].get(0, []):
                if other not in seen:
                    seen.add(other)
                    stack.append(other)
        assert len(seen) == len(CORPUS), f"only {len(seen)} of {len(CORPUS)} reachable"

    def test_a_wider_beam_never_loses_recall(self) -> None:
        previous = 0.0
        for ef_search in (4, 16, 64):
            index = HnswIndex(m=8, ef_construction=64, ef_search=ef_search)
            index.build(CORPUS)
            recall = measure(index, QUERIES, TRUTH, k=K).recall
            assert recall >= previous - 1e-9
            previous = recall

    def test_more_construction_effort_helps_at_first(self) -> None:
        thin = HnswIndex(m=6, ef_construction=8, ef_search=32)
        thick = HnswIndex(m=6, ef_construction=64, ef_search=32)
        thin.build(CORPUS)
        thick.build(CORPUS)
        assert (
            measure(thick, QUERIES, TRUTH, k=K).recall >= measure(thin, QUERIES, TRUTH, k=K).recall
        )

    def test_it_looks_at_less_than_everything(self) -> None:
        index = HnswIndex(m=6, ef_construction=48, ef_search=8)
        index.build(CORPUS)
        point = measure(index, QUERIES, TRUTH, k=K, flat_comparisons=len(CORPUS))
        assert point.comparisons < len(CORPUS)

    def test_degree_is_bounded(self) -> None:
        """Memory has to be predictable, so links per node are capped."""
        index = HnswIndex(m=6, ef_construction=48)
        index.build(CORPUS)
        for node in index._graph:
            for level, links in node.items():
                limit = 12 if level == 0 else 6
                assert len(links) <= limit

    def test_it_is_deterministic(self) -> None:
        first, second = HnswIndex(m=6, seed=3), HnswIndex(m=6, seed=3)
        first.build(CORPUS)
        second.build(CORPUS)
        assert first.links == second.links
        assert first.search(QUERIES[0], K)[0] == second.search(QUERIES[0], K)[0]

    def test_a_useless_degree_is_refused(self) -> None:
        with pytest.raises(ConfigError, match="a list"):
            HnswIndex(m=1)

    def test_an_empty_corpus_is_not_a_crash(self) -> None:
        index = HnswIndex()
        index.build([])
        assert index.search(QUERIES[0], K)[0] == []


class TestRecall:
    def test_perfect_agreement_is_one(self) -> None:
        exact = [Neighbour(1, 0.9), Neighbour(2, 0.8)]
        assert recall_at_k(exact, exact, 2) == 1.0

    def test_it_is_set_overlap_not_order(self) -> None:
        """A reranker can fix order. Nothing downstream can fix a missing chunk."""
        exact = [Neighbour(1, 0.9), Neighbour(2, 0.8)]
        shuffled = [Neighbour(2, 0.8), Neighbour(1, 0.9)]
        assert recall_at_k(shuffled, exact, 2) == 1.0

    def test_a_missing_neighbour_costs_proportionally(self) -> None:
        exact = [Neighbour(i, 1.0) for i in range(4)]
        assert recall_at_k(exact[:3], exact, 4) == 0.75

    def test_finding_nothing_is_zero(self) -> None:
        assert recall_at_k([], [Neighbour(1, 0.5)], 1) == 0.0

    def test_k_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="k must be positive"):
            recall_at_k([], [], 0)


class TestSweep:
    def test_it_measures_every_value(self) -> None:
        points = sweep(
            lambda nprobe: IvfIndex(nlist=16, nprobe=nprobe),
            (1, 2, 4),
            CORPUS,
            QUERIES,
            k=K,
            label="nprobe",
        )
        assert [p.label for p in points] == ["nprobe=1", "nprobe=2", "nprobe=4"]
        assert points[0].recall <= points[-1].recall

    def test_speedup_is_relative_to_a_flat_scan(self) -> None:
        points = sweep(lambda nprobe: IvfIndex(nlist=16, nprobe=nprobe), (1,), CORPUS, QUERIES, k=K)
        assert points[0].speedup > 1.0

    def test_memory_includes_the_structure_not_just_the_vectors(self) -> None:
        points = sweep(lambda m: HnswIndex(m=m, ef_construction=32), (4,), CORPUS, QUERIES, k=K)
        assert points[0].memory_bytes > vector_bytes(len(CORPUS), 16)

    def test_measure_refuses_mismatched_inputs(self) -> None:
        index = FlatIndex()
        index.build(CORPUS)
        with pytest.raises(ValueError, match="one exact answer list per query"):
            measure(index, QUERIES, TRUTH[:2], k=K)


class TestPersistence:
    def test_vectors_survive_a_round_trip(self, tmp_path) -> None:
        path = str(tmp_path / "vectors.bin")
        written = save_vectors(CORPUS[:10], path)
        assert written > 0
        back = load_vectors(path)
        assert len(back) == 10
        for original, restored in zip(CORPUS[:10], back, strict=True):
            assert restored == pytest.approx(original, abs=1e-6)

    def test_the_size_is_what_the_arithmetic_says(self, tmp_path) -> None:
        path = str(tmp_path / "vectors.bin")
        written = save_vectors(CORPUS[:10], path)
        assert written == vector_bytes(10, 16) + 8


class TestTheIndexIsNotAlwaysWorthIt:
    """The measurement the audited pool never makes, and its uncomfortable answer."""

    def test_a_small_corpus_barely_benefits(self) -> None:
        small = CORPUS[:60]
        truth = exact_answers(small, QUERIES, k=K)
        index = IvfIndex(nlist=8, nprobe=4)
        index.build(small)
        point = measure(index, QUERIES, truth, k=K, flat_comparisons=len(small))
        assert point.speedup < 4.0, "on 60 vectors an index is mostly overhead"

    def test_probing_everything_is_slower_than_a_flat_scan(self) -> None:
        """The centroid comparisons are pure overhead once nprobe = nlist."""
        index = IvfIndex(nlist=16, nprobe=16)
        index.build(CORPUS)
        point = measure(index, QUERIES, TRUTH, k=K, flat_comparisons=len(CORPUS))
        assert point.recall == 1.0
        assert point.comparisons > len(CORPUS)
