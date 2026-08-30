"""Approximate vector indexes, and the measurement that says what they cost you.

Part 07's :class:`~fsllm.embed.DenseRetriever` compares the query with every
chunk. That is exact, it is the right thing to build first, and it stops being
the right thing to ship somewhere between a hundred thousand and a million
vectors. What replaces it is an **approximate** index: a structure that looks at
a fraction of the vectors and usually returns the same answer.

*Usually* is doing a great deal of work in that sentence, and it is the word
nothing in the audited pool measures. A configuration is copied -- ``m=16``,
``ef_construction=512``, ``nprobe=10`` -- and the recall it buys is never
checked against the exact answer it is approximating. The exact answer is not
expensive to compute on a corpus you can still hold in memory; it is expensive
to compute *later*, which is exactly why it has to be computed *now*, while the
corpus is small enough that both are cheap.

Three indexes here, and the first one is the ruler:

* :class:`FlatIndex` -- exact brute force. Every query touches every vector.
  Its answers are the ground truth the other two are scored against.
* :class:`IvfIndex` -- partition the vectors into ``nlist`` cells, search the
  ``nprobe`` nearest ones. One knob, and it fails in a way you can reason
  about: a vector in an unprobed cell is invisible however close it is.
* :class:`HnswIndex` -- a navigable small-world graph. Better recall for the
  same work on most data, harder to reason about, and three knobs that
  interact.

**Cost is counted, not timed.** Every search reports the number of vector
comparisons it performed. Wall-clock is the thing you actually care about and
the thing that cannot be asserted in a test: it varies with the machine, the
interpreter and what else is running. Comparisons are deterministic, they are
what the wall-clock is proportional to, and a claim expressed in them survives
being re-run on somebody else's laptop.
"""

from __future__ import annotations

import math
import random
import struct
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from fsllm.embed import Vector
from fsllm.errors import ConfigError


@dataclass(frozen=True, slots=True)
class Neighbour:
    """One result: which vector, and how similar."""

    position: int
    score: float


@dataclass(frozen=True, slots=True)
class SearchStats:
    """What one query actually did.

    Attributes:
        comparisons: Vector distance computations. **The cost number this
            module reports**, because it is deterministic and wall-clock is
            not. A flat index over N vectors always reports N.
        visited: Distinct candidates considered. Lower than ``comparisons``
            when a structure revisits a node.
        hops: Graph or cell traversal steps. Zero for a flat scan.
    """

    comparisons: int
    visited: int = 0
    hops: int = 0


@runtime_checkable
class VectorIndex(Protocol):
    """Build once, search many times, and say what each search cost."""

    name: str

    def build(self, vectors: Sequence[Vector]) -> None: ...

    def search(self, query: Vector, k: int) -> tuple[list[Neighbour], SearchStats]: ...


def _dot(a: Vector, b: Vector) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def _top(scored: list[tuple[float, int]], k: int) -> list[Neighbour]:
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    return [Neighbour(position, round(score, 6)) for score, position in scored[:k]]


# --- the ruler ----------------------------------------------------------------


@dataclass(slots=True)
class FlatIndex:
    """Exact search. Every query compares against every vector.

    Linear in the corpus and correct by construction, which makes it two useful
    things at once: what to ship until it hurts, and the ground truth every
    approximate index is measured against.

    It has no parameters. That is the point of it.
    """

    name: str = "flat"
    _vectors: list[Vector] = field(default_factory=list, repr=False)
    build_comparisons: int = 0

    def build(self, vectors: Sequence[Vector]) -> None:
        self._vectors = list(vectors)
        self.build_comparisons = 0

    def search(self, query: Vector, k: int) -> tuple[list[Neighbour], SearchStats]:
        scored = [(_dot(query, vector), position) for position, vector in enumerate(self._vectors)]
        return _top(scored, k), SearchStats(comparisons=len(self._vectors))

    @property
    def vectors(self) -> int:
        return len(self._vectors)


# --- inverted file ------------------------------------------------------------


@dataclass(slots=True)
class IvfIndex:
    """Partition into cells, search the nearest few.

    Build: cluster the vectors into ``nlist`` cells and remember which cell each
    belongs to. Search: compare the query with the ``nlist`` centroids, then
    scan the ``nprobe`` closest cells.

    The failure is easy to reason about and that is its main virtue. **A vector
    in an unprobed cell is invisible**, however close it is to the query. Points
    near a cell boundary are the ones that go missing, so recall is worst
    exactly where the data is densest and the neighbours are closest -- which is
    the opposite of the intuition that "close things are easy".

    Attributes:
        nlist: Number of cells. The usual starting point is around the square
            root of the corpus size; this module makes you pass it because the
            square root is a heuristic, not a result.
        nprobe: Cells searched per query. The recall knob, and the only one.
        iterations: Lloyd's-algorithm passes. Deterministic: the initial
            centroids are evenly spaced picks from the corpus, not random ones,
            so an index built twice is the same index.
    """

    nlist: int = 16
    nprobe: int = 4
    iterations: int = 8
    name: str = ""
    _vectors: list[Vector] = field(default_factory=list, repr=False)
    _centroids: list[Vector] = field(default_factory=list, repr=False)
    _cells: list[list[int]] = field(default_factory=list, repr=False)
    build_comparisons: int = 0

    def __post_init__(self) -> None:
        if self.nprobe > self.nlist:
            raise ConfigError(
                f"nprobe ({self.nprobe}) cannot exceed nlist ({self.nlist}); probing "
                "every cell is a flat scan with extra steps"
            )
        self.name = self.name or f"ivf(nlist={self.nlist},nprobe={self.nprobe})"

    def build(self, vectors: Sequence[Vector]) -> None:
        self._vectors = list(vectors)
        count = len(self._vectors)
        if count == 0:
            self._centroids, self._cells = [], []
            return
        lists = min(self.nlist, count)
        # Evenly spaced seeds rather than random ones: an index that differs
        # between two builds cannot be compared with itself, let alone with
        # another index.
        step = max(1, count // lists)
        centroids = [list(self._vectors[i * step % count]) for i in range(lists)]
        comparisons = 0

        assignments = [0] * count
        for _ in range(self.iterations):
            moved = False
            for position, vector in enumerate(self._vectors):
                best, best_score = 0, -2.0
                for index, centroid in enumerate(centroids):
                    score = sum(x * y for x, y in zip(vector, centroid, strict=True))
                    comparisons += 1
                    if score > best_score:
                        best, best_score = index, score
                if assignments[position] != best:
                    assignments[position] = best
                    moved = True
            totals = [[0.0] * len(centroids[0]) for _ in centroids]
            counts = [0] * len(centroids)
            for position, cell in enumerate(assignments):
                counts[cell] += 1
                for dimension, value in enumerate(self._vectors[position]):
                    totals[cell][dimension] += value
            for cell, total in enumerate(totals):
                if counts[cell]:
                    norm = math.sqrt(sum(v * v for v in total)) or 1.0
                    centroids[cell] = [v / norm for v in total]
            if not moved:
                break

        self._centroids = [tuple(c) for c in centroids]
        self._cells = [[] for _ in self._centroids]
        for position, cell in enumerate(assignments):
            self._cells[cell].append(position)
        self.build_comparisons = comparisons

    def search(self, query: Vector, k: int) -> tuple[list[Neighbour], SearchStats]:
        if not self._vectors:
            return [], SearchStats(comparisons=0)
        centroid_scores = [
            (_dot(query, centroid), cell) for cell, centroid in enumerate(self._centroids)
        ]
        centroid_scores.sort(key=lambda pair: (-pair[0], pair[1]))
        probed = [cell for _, cell in centroid_scores[: self.nprobe]]
        comparisons = len(self._centroids)
        scored: list[tuple[float, int]] = []
        for cell in probed:
            for position in self._cells[cell]:
                scored.append((_dot(query, self._vectors[position]), position))
                comparisons += 1
        return _top(scored, k), SearchStats(
            comparisons=comparisons, visited=len(scored), hops=len(probed)
        )

    @property
    def cell_sizes(self) -> list[int]:
        """How many vectors per cell. A wildly uneven split is a bad index."""
        return [len(cell) for cell in self._cells]


# --- navigable small world ----------------------------------------------------


@dataclass(slots=True)
class HnswIndex:
    """A layered proximity graph, searched greedily from the top down.

    Every vector gets a random maximum level; the top levels are sparse and act
    as an express lane, the bottom level holds everything. A search starts at
    the single top node, greedily walks closer at each level, then does a
    beam search of width ``ef_search`` on the bottom.

    Three knobs, and they do not do the same thing:

    * ``m`` -- neighbours kept per node. Sets the graph's density, and therefore
      its **memory**: an index of N vectors stores roughly ``N * m`` links on
      top of the vectors themselves.
    * ``ef_construction`` -- beam width while inserting. Buys a better graph,
      once, at build time. jamwithai's OpenSearch config sets it to 512 with the
      comment "higher value = better recall, slower indexing" -- a direction
      rather than a number, which is what this module exists to supply.
    * ``ef_search`` -- beam width at query time. The only one you can change
      after building, and therefore the one to sweep first.

    Deterministic given ``seed``: level assignment is the only randomness and it
    is drawn from a seeded generator, so two builds of the same corpus produce
    the same graph.
    """

    m: int = 8
    ef_construction: int = 32
    ef_search: int = 16
    seed: int = 0
    name: str = ""
    _vectors: list[Vector] = field(default_factory=list, repr=False)
    _levels: list[int] = field(default_factory=list, repr=False)
    _graph: list[dict[int, list[int]]] = field(default_factory=list, repr=False)
    _entry: int = -1
    build_comparisons: int = 0

    def __post_init__(self) -> None:
        if self.m < 2:
            raise ConfigError("m must be at least 2; a graph with one link per node is a list")
        self.name = self.name or f"hnsw(m={self.m},ef={self.ef_search})"

    # -- construction
    def build(self, vectors: Sequence[Vector]) -> None:
        self._vectors = list(vectors)
        self._graph = [{} for _ in self._vectors]
        self._levels = []
        self._entry = -1
        self.build_comparisons = 0
        if not self._vectors:
            return
        rng = random.Random(self.seed)
        scale = 1.0 / math.log(self.m)
        for position in range(len(self._vectors)):
            level = int(-math.log(rng.random() or 1e-12) * scale)
            self._levels.append(level)
            self._insert(position, level)

    def _neighbours(self, position: int, level: int) -> list[int]:
        return self._graph[position].get(level, [])

    def _degree(self, level: int) -> int:
        """Links kept per node. Twice as many on the bottom layer.

        The bottom holds every vector and is the only layer that has to stay
        connected, so it gets the wider budget. This is the standard shape and
        it is load-bearing rather than decorative.
        """
        return self.m * 2 if level == 0 else self.m

    def _select(self, base: int, candidates: Sequence[int], limit: int) -> list[int]:
        """Choose which links to keep -- for **diversity**, not similarity.

        The obvious rule is "keep the ``limit`` nearest", and it is wrong in a
        way that does not show up until you measure recall. Nearest-only
        pruning fills every node's list with its own tight cluster, the
        long-range links that connect clusters get dropped, and the graph
        silently falls apart: on this part's corpus that version left 55 of 131
        nodes unreachable from the entry point and scored 0.08 recall.

        The fix is Malkov and Yashunin's heuristic. Walk the candidates from
        nearest outward and keep one only if it is closer to ``base`` than to
        anything already kept. A candidate sitting inside an existing
        neighbour's territory adds nothing; one in a direction not yet covered
        is the link that keeps the graph navigable.
        """
        scored = sorted(
            ((_dot(self._vectors[base], self._vectors[other]), other) for other in candidates),
            key=lambda pair: -pair[0],
        )
        self.build_comparisons += len(scored)
        kept: list[int] = []
        for score, other in scored:
            if len(kept) >= limit:
                break
            if all(score > _dot(self._vectors[other], self._vectors[chosen]) for chosen in kept):
                kept.append(other)
        self.build_comparisons += len(kept) * len(kept)
        if len(kept) < limit:
            # Never end up with fewer links than the budget allows: a sparse
            # node is a node the search can fall off.
            for _, other in scored:
                if len(kept) >= limit:
                    break
                if other not in kept:
                    kept.append(other)
        return kept

    def _link(self, a: int, b: int, level: int) -> None:
        for source, target in ((a, b), (b, a)):
            links = self._graph[source].setdefault(level, [])
            if target not in links:
                links.append(target)
        limit = self._degree(level)
        for source in (a, b):
            links = self._graph[source][level]
            if len(links) > limit:
                self._graph[source][level] = self._select(source, links, limit)

    def _insert(self, position: int, level: int) -> None:
        if self._entry < 0:
            self._entry = position
            for layer in range(level + 1):
                self._graph[position][layer] = []
            return
        current = self._entry
        top = self._levels[self._entry]
        for layer in range(top, level, -1):
            current, hops = self._greedy(self._vectors[position], current, layer)
            self.build_comparisons += hops
        for layer in range(min(level, top), -1, -1):
            candidates, comparisons = self._beam(
                self._vectors[position], current, layer, self.ef_construction
            )
            self.build_comparisons += comparisons
            chosen = self._select(position, [other for _, other in candidates], self._degree(layer))
            for other in chosen:
                self._link(position, other, layer)
            current = candidates[0][1] if candidates else current
        if level > top:
            for layer in range(top + 1, level + 1):
                self._graph[position].setdefault(layer, [])
            self._entry = position

    # -- traversal
    def _greedy(self, query: Vector, start: int, level: int) -> tuple[int, int]:
        current = start
        best = _dot(query, self._vectors[current])
        comparisons = 1
        moved = True
        while moved:
            moved = False
            for other in self._neighbours(current, level):
                score = _dot(query, self._vectors[other])
                comparisons += 1
                if score > best:
                    current, best, moved = other, score, True
        return current, comparisons

    def _beam(
        self, query: Vector, start: int, level: int, width: int
    ) -> tuple[list[tuple[float, int]], int]:
        seen = {start}
        start_score = _dot(query, self._vectors[start])
        comparisons = 1
        frontier = [(start_score, start)]
        results = [(start_score, start)]
        while frontier:
            frontier.sort(key=lambda pair: -pair[0])
            score, current = frontier.pop(0)
            if results and score < min(s for s, _ in results) and len(results) >= width:
                break
            for other in self._neighbours(current, level):
                if other in seen:
                    continue
                seen.add(other)
                other_score = _dot(query, self._vectors[other])
                comparisons += 1
                results.append((other_score, other))
                frontier.append((other_score, other))
            results.sort(key=lambda pair: -pair[0])
            del results[width:]
        return results, comparisons

    def search(self, query: Vector, k: int) -> tuple[list[Neighbour], SearchStats]:
        if not self._vectors:
            return [], SearchStats(comparisons=0)
        current = self._entry
        comparisons = 0
        hops = 0
        for layer in range(self._levels[self._entry], 0, -1):
            current, used = self._greedy(query, current, layer)
            comparisons += used
            hops += 1
        results, used = self._beam(query, current, 0, max(self.ef_search, k))
        comparisons += used
        return (
            [Neighbour(position, round(score, 6)) for score, position in results[:k]],
            SearchStats(comparisons=comparisons, visited=len(results), hops=hops),
        )

    @property
    def links(self) -> int:
        """Total directed links. The graph's memory, before the vectors."""
        return sum(len(links) for node in self._graph for links in node.values())


# --- measuring ----------------------------------------------------------------


def recall_at_k(approximate: Sequence[Neighbour], exact: Sequence[Neighbour], k: int) -> float:
    """Share of the exact top-``k`` an approximate search actually returned.

    Set overlap, not order. An index that returns the right ``k`` vectors in a
    different order has lost nothing a reranker cannot fix; one that returns
    four of five has lost a document that no later stage can recover, because
    nothing downstream ever sees it.

    This is the number the audited pool never computes, and it is cheap: the
    exact answer is a linear scan over a corpus you can still hold in memory.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    truth = {n.position for n in exact[:k]}
    if not truth:
        return 1.0
    found = {n.position for n in approximate[:k]}
    return round(len(found & truth) / len(truth), 4)


@dataclass(frozen=True, slots=True)
class SweepPoint:
    """One configuration, measured.

    Attributes:
        label: What was varied, as it appears in a table.
        recall: Mean recall against exact search, over the queries.
        comparisons: Mean vector comparisons per query. The cost.
        speedup: Comparisons a flat scan would have done, divided by these.
        build_comparisons: What building the index cost, once.
        memory_bytes: Vectors plus whatever the structure adds.
    """

    label: str
    recall: float
    comparisons: float
    speedup: float
    build_comparisons: int = 0
    memory_bytes: int = 0

    def summarise(self) -> str:
        return (
            f"{self.label:28} recall {self.recall:.3f}  "
            f"{self.comparisons:8.1f} comparisons  {self.speedup:5.1f}x"
        )


def vector_bytes(count: int, dim: int, *, precision: int = 4) -> int:
    """Bytes the raw vectors occupy. Four per component unless told otherwise."""
    return count * dim * precision


def measure(
    index: VectorIndex,
    queries: Sequence[Vector],
    truth: Sequence[Sequence[Neighbour]],
    *,
    k: int,
    label: str = "",
    build_comparisons: int = 0,
    memory_bytes: int = 0,
    flat_comparisons: int = 0,
) -> SweepPoint:
    """Score one built index against exact answers already computed."""
    if len(queries) != len(truth):
        raise ValueError("one exact answer list per query")
    recalls: list[float] = []
    costs: list[int] = []
    for query, exact in zip(queries, truth, strict=True):
        found, stats = index.search(query, k)
        recalls.append(recall_at_k(found, exact, k))
        costs.append(stats.comparisons)
    mean_cost = sum(costs) / len(costs) if costs else 0.0
    return SweepPoint(
        label=label or index.name,
        recall=round(sum(recalls) / len(recalls), 4) if recalls else 1.0,
        comparisons=round(mean_cost, 2),
        speedup=round(flat_comparisons / mean_cost, 2) if mean_cost and flat_comparisons else 1.0,
        build_comparisons=build_comparisons,
        memory_bytes=memory_bytes,
    )


def exact_answers(
    vectors: Sequence[Vector], queries: Sequence[Vector], *, k: int
) -> list[list[Neighbour]]:
    """The ground truth. A flat scan, computed once, reused by every sweep."""
    flat = FlatIndex()
    flat.build(vectors)
    return [flat.search(query, k)[0] for query in queries]


def sweep(
    build: Callable[[int], VectorIndex],
    values: Sequence[int],
    vectors: Sequence[Vector],
    queries: Sequence[Vector],
    *,
    k: int,
    label: str = "",
) -> list[SweepPoint]:
    """Vary one parameter, rebuild if it needs rebuilding, and measure each value.

    ``build`` takes the parameter and returns an unbuilt index. Rebuilding for
    every value is deliberate: ``ef_search`` could be changed in place, and
    ``m`` and ``nlist`` could not, so doing it uniformly keeps the comparison
    honest about which knobs are free after the fact -- a distinction the
    chapter makes and the code should not quietly erase.
    """
    truth = exact_answers(vectors, queries, k=k)
    dim = len(vectors[0]) if vectors else 0
    flat_cost = len(vectors)
    points: list[SweepPoint] = []
    for value in values:
        index = build(value)
        index.build(vectors)
        extra = 0
        if isinstance(index, HnswIndex):
            extra = index.links * 4
        elif isinstance(index, IvfIndex):
            extra = len(index.cell_sizes) * dim * 4
        points.append(
            measure(
                index,
                queries,
                truth,
                k=k,
                label=f"{label}={value}" if label else index.name,
                build_comparisons=getattr(index, "build_comparisons", 0),
                memory_bytes=vector_bytes(len(vectors), dim) + extra,
                flat_comparisons=flat_cost,
            )
        )
    return points


def clustered_vectors(
    count: int, dim: int, *, clusters: int = 24, spread: float = 0.35, seed: int = 0
) -> list[Vector]:
    """A deterministic synthetic corpus, for measuring an index at scale.

    Real embeddings are not uniform on the sphere -- they clump, because
    documents clump -- and an index measured on uniform noise looks better than
    it will ever be in production. So this draws ``clusters`` centres and
    scatters points around them, which is the property that matters: an IVF cell
    boundary has something to cut through, and a graph has communities to bridge.

    Deterministic given ``seed``, so a curve measured today can be compared with
    the same curve measured next month.

    Args:
        count: Vectors to make.
        dim: Dimensions. Lower than a real encoder's on purpose -- this is for
            measuring index behaviour, and pure-Python dot products are linear
            in the dimension.
        clusters: How many centres.
        spread: Standard deviation of the scatter, relative to the centres.
        seed: Fixed, because a corpus that differs between runs cannot be used
            to compare two indexes.
    """
    rng = random.Random(seed)
    centres = [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(max(1, clusters))]
    out: list[Vector] = []
    for position in range(count):
        centre = centres[position % len(centres)]
        raw = [value + rng.gauss(0.0, spread) for value in centre]
        norm = math.sqrt(sum(v * v for v in raw)) or 1.0
        out.append(tuple(v / norm for v in raw))
    return out


def save_vectors(vectors: Sequence[Vector], path: str) -> int:
    """Write vectors as float32. Returns bytes written.

    Persistence is the half of "vector store" that is not "vector index", and
    the number it produces is the one that decides whether a rebuild is a
    coffee break or an outage.
    """
    dim = len(vectors[0]) if vectors else 0
    payload = struct.pack("<II", len(vectors), dim) + b"".join(
        struct.pack(f"<{dim}f", *vector) for vector in vectors
    )
    with open(path, "wb") as handle:
        handle.write(payload)
    return len(payload)


def load_vectors(path: str) -> list[Vector]:
    """Read what :func:`save_vectors` wrote."""
    with open(path, "rb") as handle:
        raw = handle.read()
    count, dim = struct.unpack_from("<II", raw, 0)
    stride = dim * 4
    return [
        tuple(struct.unpack_from(f"<{dim}f", raw, 8 + position * stride))
        for position in range(count)
    ]


__all__ = [
    "FlatIndex",
    "HnswIndex",
    "IvfIndex",
    "Neighbour",
    "SearchStats",
    "SweepPoint",
    "VectorIndex",
    "clustered_vectors",
    "exact_answers",
    "load_vectors",
    "measure",
    "recall_at_k",
    "save_vectors",
    "sweep",
    "vector_bytes",
]
