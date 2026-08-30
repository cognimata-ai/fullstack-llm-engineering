"""Exercise 08 -- reference solution. Generated from ``starter.py``.

Do not read this before attempting the exercise; the value is in getting the
graph pruning and the decision rule wrong first.

Five functions. The first is the ruler, the next two are the two index families
in miniature, the fourth is hybrid search, and the fifth is the one the audited
pool never writes: given the measurements, **should you ship an index at all?**

Nothing here calls a model, opens a socket or reads the environment. The vectors
are generated from a seed and the encoder is a recording, so the grader runs
offline in about a second.

Run `make grade PART=part-08-vector-stores` to see how you are doing.
"""

from __future__ import annotations

from collections.abc import Sequence

from fixtures import Point, Verdict

from fsllm.embed import Hit, Vector
from fsllm.hybrid import Contribution, Normaliser, minmax
from fsllm.index import Neighbour

__all__ = [
    "choose_index",
    "combine",
    "recall_at_k",
    "search_ivf",
    "select_neighbours",
]

MIN_SPEEDUP = 2.0
"""Below roughly this, an approximate index does not repay its build cost, its
memory or its recall risk. Not a law of nature -- a defensible default, and the
point is that there *is* a floor rather than "the index was faster"."""

ROUNDING = 6
"""Decimal places for a returned score, so two runs compare equal."""


# --- provided helper ----------------------------------------------------------


def dot(a: Vector, b: Vector) -> float:
    """Similarity between two vectors. Provided.

    The fixtures' vectors are unit length, so the dot product *is* the cosine
    and no division is needed. Every "comparison" this exercise counts is one
    call to this function.
    """
    return sum(x * y for x, y in zip(a, b, strict=True))


# --- your work ----------------------------------------------------------------


def recall_at_k(
    approximate: Sequence[Neighbour],
    exact: Sequence[Neighbour],
    k: int,
) -> float:
    """How much of the true answer the approximate index found.

    The measurement everything else in this part depends on. An approximate
    index is only meaningful against the exact answer, and the exact answer is a
    flat scan -- which is cheap to run once, offline, and is the reason
    ``fixtures.truth()`` exists.

    Take the first ``k`` of each, compare them as **sets of positions**, and
    return the share of the exact set that the approximate one recovered.

    Args:
        approximate: What the index returned, best first.
        exact: What a flat scan returns, best first.
        k: How many to compare.

    Returns:
        A value in ``[0.0, 1.0]``. An empty exact set is perfect recall, because
        there was nothing to miss.

    Raises:
        ValueError: ``k`` is not positive. Recall at zero is not a number.

    Note:
        **Sets, not order.** A reranker can fix the order of a list; nothing
        downstream can put back a chunk the index never returned. Scoring order
        here would conflate the two and make an index look broken for returning
        the right five documents in a different sequence.

        This is the same shape as Part 07's recall, deliberately, because the
        two numbers get multiplied together in practice: end-to-end recall is at
        most the chunker's recall times the index's.
    """
    if k <= 0:
        raise ValueError(f"k must be positive, not {k}")
    wanted = {n.position for n in exact[:k]}
    if not wanted:
        return 1.0
    found = {n.position for n in approximate[:k]}
    return len(wanted & found) / len(wanted)


def search_ivf(
    query: Vector,
    vectors: Sequence[Vector],
    centroids: Sequence[Vector],
    cells: Sequence[Sequence[int]],
    *,
    nprobe: int,
    k: int,
) -> tuple[list[Neighbour], int]:
    """Search an inverted-file index, and report honestly what it cost.

    The partition is already built -- ``fixtures.cells_and_centroids()`` hands
    you the centroids and, for each, the positions of the vectors assigned to
    it. Building it is not what this exercise is about. Deciding what to look at
    is.

    The algorithm:

    1. Score the query against **every centroid**.
    2. Take the ``nprobe`` best cells, highest similarity first, breaking a tie
       on the lower cell index so two runs agree.
    3. Score the query against every vector in those cells.
    4. Return the ``k`` best, highest first, and the total number of vector
       comparisons you made.

    Similarity is the dot product; the fixtures' vectors are unit length, so
    that is cosine.

    Args:
        query: The probe.
        vectors: The corpus, indexed by position.
        centroids: One per cell.
        cells: ``cells[i]`` holds the positions assigned to centroid ``i``.
        nprobe: How many cells to open.
        k: How many neighbours to return.

    Returns:
        ``(neighbours, comparisons)``. Scores rounded to :data:`ROUNDING`
        places. Fewer than ``k`` neighbours when the probed cells hold fewer.

    Note:
        **Count the centroid comparisons.** They are comparisons: the same dot
        product against a vector of the same width. Leave them out and probing
        every cell looks free, when in fact ``nprobe == len(cells)`` is a flat
        scan *plus* the centroids and is measurably **slower** than not having
        an index. That row is in this part's worked example and it is the point
        of counting rather than timing.

        **A vector in an unprobed cell is invisible however close it is.** That
        is not a bug to fix, it is what IVF is: the recall you lose is the price
        of the comparisons you skip, and the only way to know the exchange rate
        is to measure it.

        An empty corpus returns ``([], 0)`` rather than raising.
    """
    if not vectors or not centroids:
        return [], 0
    ranked = sorted(
        ((dot(query, centroid), cell) for cell, centroid in enumerate(centroids)),
        key=lambda pair: (-pair[0], pair[1]),
    )
    comparisons = len(centroids)
    scored: list[tuple[float, int]] = []
    for _, cell in ranked[:nprobe]:
        for position in cells[cell]:
            scored.append((dot(query, vectors[position]), position))
            comparisons += 1
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    found = [Neighbour(position, round(score, ROUNDING)) for score, position in scored[:k]]
    return found, comparisons


def select_neighbours(
    base: int,
    candidates: Sequence[int],
    vectors: Sequence[Vector],
    limit: int,
) -> list[int]:
    """Choose which links a graph node keeps. For **diversity**, not similarity.

    Every HNSW node has a bounded number of links, so building the graph means
    repeatedly throwing candidates away. The obvious rule -- keep the ``limit``
    nearest -- is wrong in a way that no test of the pruning function itself
    will catch, and that only shows up as recall.

    Nearest-only pruning fills each node's list with its own tight cluster. The
    long links between clusters are always the least similar candidates, so they
    are always the ones dropped, and the graph quietly falls into disconnected
    islands. Writing this part, that version left 55 of 131 nodes unreachable
    from the entry point and scored **0.08** recall while every unit test passed.

    Malkov and Yashunin's heuristic instead:

    1. Order the candidates by similarity to ``base``, most similar first,
       breaking a tie on the lower position.
    2. Walk that order and keep a candidate only when it is closer to ``base``
       than to **every** neighbour already kept. A candidate sitting inside a
       kept neighbour's territory adds nothing; one in a direction nothing
       covers yet is the link that keeps the graph navigable.
    3. Stop at ``limit``.
    4. If step 2 kept fewer than ``limit``, top up from the remaining candidates
       in the same similarity order. A node with room to spare and no links in
       it is a node the search can fall off.

    Args:
        base: The node choosing its links.
        candidates: Positions it could link to, in any order.
        vectors: The corpus, indexed by position.
        limit: Maximum links to keep.

    Returns:
        Kept positions, most similar to ``base`` first. Never contains ``base``
        and never repeats a position.

    Note:
        Read step 2 as a question about *coverage*: "is there already a link
        pointing that way?" The comparison ``sim(base, c) > sim(c, kept)`` is
        exactly that question, which is why it compares two candidates with each
        other rather than both with ``base``.
    """
    ranked = sorted(
        ((dot(vectors[base], vectors[other]), other) for other in candidates if other != base),
        key=lambda pair: (-pair[0], pair[1]),
    )
    kept: list[int] = []
    for score, other in ranked:
        if len(kept) >= limit:
            break
        if other in kept:
            continue
        if all(score > dot(vectors[other], vectors[chosen]) for chosen in kept):
            kept.append(other)
    for _, other in ranked:
        if len(kept) >= limit:
            break
        if other not in kept:
            kept.append(other)
    return kept


def combine(
    dense_hits: Sequence[Hit],
    sparse_hits: Sequence[Hit],
    *,
    weight: float,
    k: int,
    normalise: Normaliser = minmax,
) -> list[Contribution]:
    """Fuse two rankings into one, keeping what each arm contributed.

    Part 07 measured BM25 winning on questions that reuse the document's wording
    and losing on paraphrases, with the dense arm the other way round. Running
    both and combining beats either -- if the combining is done properly.

    The algorithm:

    1. Normalise **each arm's scores on its own**, using ``normalise``, over the
       list that arm returned for *this* query.
    2. Key every hit by ``(chunk.doc_id, chunk.ordinal)`` and merge the two
       lists into one set of :class:`~fsllm.hybrid.Contribution` records.
    3. ``total = weight * dense + (1 - weight) * sparse``. A chunk one arm did
       not return scores **zero** on that side and keeps its place.
    4. Sort by descending ``total``, breaking a tie on ``doc_id`` then
       ``ordinal``, and return the first ``k``.

    Each record keeps ``dense_rank`` and ``sparse_rank`` -- the chunk's position
    in that arm's input list, or ``None`` when the arm did not return it.

    Args:
        dense_hits: One arm's ranking, best first.
        sparse_hits: The other arm's ranking, best first.
        weight: Share given to the dense arm, 0 to 1.
        k: How many to return.
        normalise: Per-arm, per-query score transform.

    Returns:
        Up to ``k`` contributions, best first.

    Note:
        **Union, not intersection.** The single most common way to write this
        function is to keep only the chunks both arms returned, which throws
        away precisely the case hybrid search exists for: the document one arm
        cannot see. The grader has a test whose right answer is a chunk that
        appears in exactly one input list.

        **Normalise per arm.** Normalising the merged list, or skipping it, lets
        an unbounded BM25 score of 14 swamp a cosine of 0.82 and the weight
        stops meaning anything.

        Keeping ``dense_rank`` and ``sparse_rank`` is what later makes the
        weight arguable rather than superstitious: it is how you find out
        whether the second arm is rescuing documents or just re-sorting the
        first one's.
    """
    dense_scores = normalise([hit.score for hit in dense_hits])
    sparse_scores = normalise([hit.score for hit in sparse_hits])
    merged: dict[tuple[str, int], Contribution] = {}
    for rank, (hit, score) in enumerate(zip(dense_hits, dense_scores, strict=True)):
        key = (hit.chunk.doc_id, hit.chunk.ordinal)
        merged[key] = Contribution(hit.chunk, rank, None, score, 0.0, weight * score)
    for rank, (hit, score) in enumerate(zip(sparse_hits, sparse_scores, strict=True)):
        key = (hit.chunk.doc_id, hit.chunk.ordinal)
        share = (1.0 - weight) * score
        existing = merged.get(key)
        if existing is None:
            merged[key] = Contribution(hit.chunk, None, rank, 0.0, score, share)
        else:
            merged[key] = Contribution(
                existing.chunk,
                existing.dense_rank,
                rank,
                existing.dense,
                score,
                existing.total + share,
            )
    ordered = sorted(
        merged.values(),
        key=lambda item: (-item.total, item.chunk.doc_id, item.chunk.ordinal),
    )
    return ordered[:k]


def choose_index(
    points: Sequence[Point],
    *,
    min_recall: float,
    min_speedup: float = MIN_SPEEDUP,
) -> Verdict:
    """Given the measurements, decide what to ship -- including "no index".

    Every tutorial in the audited pool builds an index. None of them measures
    whether it helped. This function is that measurement turned into a decision,
    and on a small corpus its honest answer is the flat scan.

    1. **Find the ruler.** The point labelled ``"flat"`` is the exact baseline:
       full recall, a full scan. Without it there is nothing to compare against
       and no decision to make.
    2. **Rule out.** A candidate is rejected when its ``recall`` is below
       ``min_recall``, or when its speedup -- ``flat.comparisons /
       point.comparisons`` -- is below ``min_speedup``. Record every rejected
       label in the order it appears in ``points``.
    3. **Among the survivors, take the cheapest**: fewest ``comparisons``.
       Break a tie on the higher recall.
    4. **If nothing survives, ship ``"flat"``** and say why. That is a result,
       not a failure.

    Args:
        points: Measured configurations, including the flat baseline.
        min_recall: The recall floor, set by what the application can lose.
        min_speedup: How much cheaper than the flat scan an index has to be
            before it is worth having at all.

    Returns:
        A :class:`Verdict`. ``reason`` is a sentence of at least ten words that
        names the step which decided it.

    Raises:
        ValueError: ``points`` contains no ``"flat"`` baseline.

    Note:
        Step 2's speedup test is the one that matters and the one nobody writes.
        A configuration that probes every cell has perfect recall and costs
        *more* comparisons than the flat scan it replaced, because the centroid
        scoring is pure overhead. It will win any decision rule that sorts on
        recall, and it is strictly worse than having no index.

        Note also what this function does **not** do: pick the highest recall.
        The flat scan always has the highest recall, is always available, and is
        the right answer far more often than the pool's zero examples suggest.
    """
    flat = next((p for p in points if p.label == "flat"), None)
    if flat is None:
        raise ValueError("no flat baseline in points; without a ruler there is no decision")

    survivors: list[Point] = []
    rejected: list[str] = []
    for point in points:
        if point.label == "flat":
            continue
        gain = speedup(point, flat)
        if point.recall < min_recall or gain < min_speedup:
            rejected.append(point.label)
        else:
            survivors.append(point)

    if not survivors:
        return Verdict(
            label="flat",
            reason=(
                f"no configuration cleared both floors, so the exact scan wins: it costs "
                f"{flat.comparisons:.0f} comparisons, nothing to build and nothing to keep "
                f"in memory, and its recall is 1.000 by definition"
            ),
            rejected=tuple(rejected),
        )

    winner = min(survivors, key=lambda p: (p.comparisons, -p.recall))
    return Verdict(
        label=winner.label,
        reason=(
            f"{winner.label} is the cheapest configuration clearing recall {min_recall:.2f} "
            f"and a {min_speedup:g}x floor, at {winner.comparisons:.0f} comparisons against "
            f"the flat scan's {flat.comparisons:.0f}, a {speedup(winner, flat):.1f}x saving"
        ),
        rejected=tuple(rejected),
    )


# --- provided -----------------------------------------------------------------


def speedup(point: Point, flat: Point) -> float:
    """Comparisons saved, relative to the exact scan. Provided."""
    return flat.comparisons / point.comparisons if point.comparisons else 0.0


def render(points: Sequence[Point], flat: Point) -> str:
    """A table of measured configurations. Provided."""
    lines = [f"{'config':16} {'recall':>7} {'compare':>8} {'speedup':>8} {'memory':>9}"]
    lines += [
        f"{p.label:16} {p.recall:>7.3f} {p.comparisons:>8.1f} "
        f"{speedup(p, flat):>7.1f}x {p.memory_bytes / 1024:>8.1f}K"
        for p in points
    ]
    return "\n".join(lines)


# The names below are what the stubs above need.
_HINTS = (Contribution, Hit, Neighbour, Point, Vector, Verdict, dot, minmax)
