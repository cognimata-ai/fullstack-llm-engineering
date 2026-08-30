"""Hybrid search: two retrievers, one result list, and the scale problem.

Part 07 measured the thing that makes this necessary. On the frozen eval set
BM25 scores 0.944 on questions that reuse the document's wording and 0.812 on
paraphrases; the dense encoder scores 1.000 and 0.906. Neither dominates, the
questions users actually ask are a mix of both, and choosing between them means
choosing which half of your traffic to serve badly.

So run both and combine. The combining is where it goes wrong, and it goes
wrong for a reason worth understanding rather than a bug worth fixing.

**The two scores are not on the same scale and never will be.** A cosine is
bounded in ``[-1, 1]`` and, on real text, occupies about ``[0.3, 0.9]``. A BM25
score is unbounded, corpus-dependent and query-dependent: Part 07 measured 8 to
22 for answerable questions on this corpus and 1 to 4 for unanswerable ones, and
those numbers mean nothing on a different corpus. ``0.7 * dense + 0.3 * bm25``
is therefore not a weighting. It is an accident.

The standard repair is to normalise each arm's scores before weighting, which
this module implements because it is what vector stores actually do -- and then
to notice what normalising cannot fix:

**Min-max normalisation is computed over the returned set, so the same document
with the same score gets a different normalised score depending on what else
came back.** A query with one strong match and nine weak ones puts its winner at
1.0. A query with ten near-identical matches also puts its winner at 1.0. The
weight you tuned on the first query means something different on the second.

That is the argument for combining **ranks** instead of scores, which is
Reciprocal Rank Fusion, which is Part 10. This module goes as far as score
combination goes, measures it against both single arms, and shows the seam.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from fsllm.chunk import Chunk
from fsllm.embed import Hit, Retriever
from fsllm.errors import ConfigError

Normaliser = Callable[[Sequence[float]], list[float]]
"""Map one arm's scores onto a comparable range. Always per query."""


def identity(scores: Sequence[float]) -> list[float]:
    """No normalisation. Here so "we did not normalise" is a choice you can name."""
    return list(scores)


def minmax(scores: Sequence[float]) -> list[float]:
    """Scale the returned set onto ``[0, 1]``.

    What OpenSearch's normalisation processor does by default, and what most
    hybrid implementations mean by "normalise".

    Its weakness is structural rather than incidental: the transform depends on
    the *result set*, so the top hit is 1.0 whether it beat the runner-up by a
    mile or by nothing. Two queries with wildly different confidence produce
    identically-shaped score distributions, and any weight tuned across queries
    is averaging over that.
    """
    if not scores:
        return []
    low, high = min(scores), max(scores)
    if high - low < 1e-12:
        return [1.0 for _ in scores]
    return [(score - low) / (high - low) for score in scores]


def zscore(scores: Sequence[float]) -> list[float]:
    """Centre and scale by the spread, then shift onto a positive range.

    Keeps more of the shape than min-max -- a runaway winner stays a runaway --
    and still cannot be compared across queries, because the mean and the spread
    are themselves per query. Better, not fixed.
    """
    if not scores:
        return []
    count = len(scores)
    mean = sum(scores) / count
    variance = sum((score - mean) ** 2 for score in scores) / count
    spread = variance**0.5
    if spread < 1e-12:
        return [0.5 for _ in scores]
    return [0.5 + (score - mean) / (4 * spread) for score in scores]


NORMALISERS: dict[str, Normaliser] = {
    "none": identity,
    "minmax": minmax,
    "zscore": zscore,
}


@dataclass(frozen=True, slots=True)
class Contribution:
    """Where one chunk's hybrid score came from. For explaining a result.

    Attributes:
        chunk: The retrieved chunk.
        dense_rank: Position in the dense arm's list, or ``None`` if it did not
            appear at all.
        sparse_rank: Same for the lexical arm.
        dense: Normalised dense score, zero when absent.
        sparse: Normalised lexical score, zero when absent.
        total: The weighted combination.
    """

    chunk: Chunk
    dense_rank: int | None
    sparse_rank: int | None
    dense: float
    sparse: float
    total: float

    @property
    def only_from(self) -> str:
        """Which arm found this alone, if either. The reason hybrid helps."""
        if self.dense_rank is None:
            return "sparse"
        if self.sparse_rank is None:
            return "dense"
        return ""


@dataclass(slots=True)
class HybridRetriever:
    """Two retrievers, normalised and weighted into one ranking.

    Attributes:
        dense: Usually a :class:`~fsllm.embed.DenseRetriever`.
        sparse: Usually a :class:`~fsllm.embed.Bm25Retriever`.
        weight: Share given to the dense arm, from 0 to 1. ``0.5`` is an equal
            split; there is no principled default and this module will not
            pretend otherwise.
        normalise: Which :data:`Normaliser`. Defaults to min-max because that is
            what stores do, not because it is right.
        depth: How many results to pull from each arm before combining. Too
            small and a document that only one arm found never gets the chance
            to be rescued by the other -- which is the whole point of running
            two. Three to four times ``k`` is the usual shape.

    Note:
        A chunk found by one arm and missed by the other scores zero on the
        missing side rather than being dropped. That asymmetry is deliberate:
        the case hybrid search exists for is precisely the document one arm
        cannot see.
    """

    dense: Retriever
    sparse: Retriever
    weight: float = 0.5
    normalise: Normaliser = minmax
    depth: int = 20
    name: str = ""
    _chunks: list[Chunk] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        if not 0.0 <= self.weight <= 1.0:
            raise ConfigError(f"weight must be between 0 and 1, not {self.weight}")
        self.name = self.name or f"hybrid(w={self.weight:g})"

    def index(self, chunks: Sequence[Chunk]) -> None:
        self._chunks = list(chunks)
        self.dense.index(chunks)
        self.sparse.index(chunks)

    def explain(self, query: str, k: int) -> list[Contribution]:
        """The combined ranking, with each arm's contribution kept separate.

        This is the diagnostic that makes a weight defensible. A hybrid result
        list that cannot say which arm found what is a number nobody can tune.
        """
        if not self._chunks:
            raise ConfigError("nothing indexed; call index() before search()")
        dense_hits = self.dense.search(query, self.depth)
        sparse_hits = self.sparse.search(query, self.depth)

        dense_scores = self.normalise([hit.score for hit in dense_hits])
        sparse_scores = self.normalise([hit.score for hit in sparse_hits])

        merged: dict[tuple[str, int], Contribution] = {}
        for rank, (hit, score) in enumerate(zip(dense_hits, dense_scores, strict=True)):
            key = (hit.chunk.doc_id, hit.chunk.ordinal)
            merged[key] = Contribution(hit.chunk, rank, None, score, 0.0, self.weight * score)
        for rank, (hit, score) in enumerate(zip(sparse_hits, sparse_scores, strict=True)):
            key = (hit.chunk.doc_id, hit.chunk.ordinal)
            existing = merged.get(key)
            share = (1.0 - self.weight) * score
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

    def search(self, query: str, k: int) -> list[Hit]:
        return [
            Hit(item.chunk, round(item.total, 6), rank)
            for rank, item in enumerate(self.explain(query, k))
        ]


def rescued_by(retriever: HybridRetriever, queries: Sequence[str], k: int) -> dict[str, int]:
    """How often each arm contributed a result the other did not find.

    The number that says whether hybrid search is doing anything. If every
    result in the combined list was already in both arms' lists, the combination
    is an expensive re-sort and one arm would have done.
    """
    counts = {"dense": 0, "sparse": 0, "both": 0}
    for query in queries:
        for item in retriever.explain(query, k):
            counts[item.only_from or "both"] += 1
    return counts


__all__ = [
    "NORMALISERS",
    "Contribution",
    "HybridRetriever",
    "Normaliser",
    "identity",
    "minmax",
    "rescued_by",
    "zscore",
]
