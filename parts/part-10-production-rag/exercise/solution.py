"""Exercise 10 -- reference solution. Generated from ``starter.py``.

Do not read this before attempting the exercise; the value is in writing the
fusion yourself and finding out why the deepest rerank is not the answer.

Six functions. The first is the one the audited pool gets wrong. The second and
third are reranking and the measurement that says whether it did anything. The
fourth is a citation check that can tell a fabricated claim from a misattributed
one. The fifth is the decision nobody writes down: given the measurements, how
deep should the reranker go -- and should there be one?

Nothing here calls a model, opens a socket or reads the environment. The
cross-encoder is a recording and every check takes its facts as arguments.

Run `make grade PART=part-10-production-rag` to see how you are doing.
"""

from __future__ import annotations

from collections.abc import Sequence

from fixtures import Choice, Measured

from fsllm.chunk import Chunk
from fsllm.cite import CitationReport, Claim, checkable_items, parse_citations
from fsllm.embed import Hit
from fsllm.errors import ConfigError
from fsllm.rag import Passage, fact_in
from fsllm.rerank import CrossEncoder, Fused, Ranked, Reranked

__all__ = [
    "choose_depth",
    "fuse",
    "promotion",
    "rerank",
    "rescued",
    "verify",
]

RRF_K = 60
"""The rank-fusion constant from Cormack, Clarke and Buettcher (2009)."""

MIN_GAIN = 0.02
"""Quality a deeper rerank must add to justify the calls it costs.

Not a law of nature -- a defensible floor. The point is that there *is* one,
and that a rule which sorts on quality alone always picks the deepest row.
"""


# --- your work ----------------------------------------------------------------


def fuse(rankings: Sequence[Ranked], *, k: int = RRF_K, limit: int = 0) -> list[Fused]:
    """Reciprocal Rank Fusion over any number of rankings.

    ``score(d) = sum over arms that returned d of 1 / (k + rank + 1)``

    The only from-scratch fusion in the audited pool is broken: it min-max
    normalises an array of BM25 scores in **corpus order** and an array of
    vector scores in **similarity order** and adds them elementwise. Same
    length, no error, every result the wrong document.

    You cannot make that mistake here, because a :class:`~fsllm.rerank.Ranked`
    carries :class:`~fsllm.embed.Hit` objects and a ``Hit`` carries its chunk.
    That is the lesson: the fix for a class of bug is a shape that cannot
    express it, not a test for the instance you thought of.

    Four things the grader checks past the arithmetic.

    * **Identity is the span**, ``(doc_id, start, end)`` -- not the text and not
      the object. Two arms return the same document as two different objects.
    * **It is a union.** A document one arm found and the other missed keeps its
      place, scoring on the arm that ranked it.
    * **An arm that did not return a document is absent from ``ranks``**, not
      present with a large number. "Not in the top twenty" is not a rank.
    * **Ties are deterministic**: best single-arm rank, then arm name, then the
      span. Two runs must agree exactly or no measurement is reproducible.

    Args:
        rankings: The arms' rankings. Two arms sharing a name is a
            :class:`~fsllm.errors.ConfigError` -- one would overwrite the other
            in ``ranks`` and the score would count an arm twice.
        k: The damping constant. ``k < 1`` is a ``ConfigError``.
        limit: Truncate the result. ``0`` returns everything.
    """
    if k < 1:
        raise ConfigError(f"the RRF constant must be at least 1, got {k}")
    names = [ranking.name for ranking in rankings]
    if len(set(names)) != len(names):
        raise ConfigError(f"two rankings share a name ({sorted(names)})")

    def key(chunk: Chunk) -> tuple[str, int, int]:
        return (chunk.doc_id, chunk.start, chunk.end)

    scores: dict[tuple[str, int, int], float] = {}
    ranks: dict[tuple[str, int, int], dict[str, int]] = {}
    chunks: dict[tuple[str, int, int], Chunk] = {}
    order: dict[tuple[str, int, int], tuple[int, str]] = {}
    for ranking in rankings:
        for position, hit in enumerate(ranking.hits):
            identity = key(hit.chunk)
            scores[identity] = scores.get(identity, 0.0) + 1.0 / (k + position + 1)
            ranks.setdefault(identity, {})[ranking.name] = position
            chunks.setdefault(identity, hit.chunk)
            candidate = (position, ranking.name)
            if identity not in order or candidate < order[identity]:
                order[identity] = candidate

    ordered = sorted(scores, key=lambda identity: (-scores[identity], order[identity], identity))
    if limit:
        ordered = ordered[:limit]
    return [
        Fused(
            chunk=chunks[identity],
            score=round(scores[identity], 6),
            rank=rank,
            ranks=ranks[identity],
        )
        for rank, identity in enumerate(ordered)
    ]


def rescued(fused: Sequence[Fused]) -> dict[str, int]:
    """How many results each arm contributed **alone**, plus ``"both"``.

    The number that says whether the second arm is earning its keep. Near zero
    for every single arm and the fusion is an expensive re-sort: one arm would
    have done, and you would only find that out by counting.

    Returns:
        Arm name to count, with ``"both"`` for documents more than one arm
        returned. ``"both"`` is present even when it is zero, so a table has a
        column rather than a hole.
    """
    counts: dict[str, int] = {"both": 0}
    for item in fused:
        if item.only_from:
            counts[item.only_from] = counts.get(item.only_from, 0) + 1
        else:
            counts["both"] += 1
    return counts


def rerank(
    query: str,
    hits: Sequence[Hit],
    encoder: CrossEncoder,
    *,
    depth: int,
    k: int,
) -> list[Reranked]:
    """Rescore the first ``depth`` hits with a cross-encoder and return the best ``k``.

    A bi-encoder embeds the query and the passage separately, which is why a
    corpus can be indexed once. A cross-encoder reads the pair together in one
    forward pass, which is why it is better and why it cannot be indexed: the
    cost is one call per **candidate**, at query time, on every request.

    Three rules the grader checks.

    * **Only the head is rescored.** Everything past ``depth`` is dropped, not
      kept at its old rank. A list half rescored and half not is two scales in
      one column and the boundary between them is invisible.
    * **``was`` records where each result came from**, so ``was - rank`` is the
      promotion. Without it there is no way to tell a reranker that reordered
      the list from one that agreed with the retriever about everything.
    * **An empty ranking costs no model call.** Cross-encoder calls are the
      expensive thing in this part; spending one on nothing is a bug you will
      only see in a bill.

    Ties keep the retriever's order.
    """
    head = list(hits[:depth])
    if not head:
        return []
    scores = encoder.score(query, [hit.chunk.text for hit in head])
    if len(scores) != len(head):
        raise ConfigError(f"the cross-encoder returned {len(scores)} scores for {len(head)}")
    ordered = sorted(zip(scores, head, strict=True), key=lambda pair: (-pair[0], pair[1].rank))
    return [
        Reranked(chunk=hit.chunk, score=round(score, 6), rank=rank, was=hit.rank)
        for rank, (score, hit) in enumerate(ordered[:k])
    ]


def promotion(items: Sequence[Reranked]) -> dict[str, float]:
    """How much the reranker actually moved the list.

    Returns ``kept`` (share of results whose rank did not change), ``mean_move``
    and ``max_move``, rounded to four places. ``kept == 1.0`` is a model call
    per candidate that bought nothing, and it is the outcome nobody reports.

    An empty input returns zeros rather than dividing by them.
    """
    if not items:
        return {"kept": 0.0, "mean_move": 0.0, "max_move": 0.0}
    moves = [item.moved for item in items]
    return {
        "kept": round(sum(1 for m in moves if m == 0) / len(moves), 4),
        "mean_move": round(sum(moves) / len(moves), 4),
        "max_move": float(max(moves)),
    }


def verify(answer: str, passages: Sequence[Passage]) -> CitationReport:
    """Check every claim in an answer against the passage it cites.

    A citation is a claim about provenance, so it is either true or false. A
    model emits ``[3]`` as easily as it emits the sentence; what makes it a
    citation rather than a footnote is that somebody checked.

    Use :func:`fsllm.cite.parse_citations` to split the answer into sentences
    and read their markers, and :func:`fsllm.cite.checkable_items` for the
    figures and names in each. Markers are **1-based**, matching the ``[1]``
    labels :func:`fsllm.rag.assemble` writes.

    Sort each checkable item into one of three:

    * **supported** -- found in a passage this sentence cites;
    * **elsewhere** -- found in the context but not in the cited passage. This
      is the interesting one, and the one Part 09's groundedness check scores
      as correct: the pipeline had the fact and the answer attributed it to the
      wrong place;
    * **missing** -- nowhere in the context.

    A marker pointing past the end of ``passages`` is **dangling**. A sentence
    citing several passages is satisfied if any one supports the item -- the
    marker says "see these", not "see all of these".
    """
    claims: list[Claim] = []
    dangling: set[int] = set()
    whole = "\n\n".join(passage.text for passage in passages)
    for sentence, markers in parse_citations(answer):
        for marker in markers:
            if not 1 <= marker <= len(passages):
                dangling.add(marker)
        cited = [passages[m - 1].text for m in markers if 1 <= m <= len(passages)]
        supported: list[str] = []
        elsewhere: list[str] = []
        missing: list[str] = []
        for item in checkable_items(sentence):
            if any(fact_in(text, item) for text in cited):
                supported.append(item)
            elif fact_in(whole, item):
                elsewhere.append(item)
            else:
                missing.append(item)
        claims.append(
            Claim(
                text=sentence,
                markers=markers,
                checkable=tuple(supported + elsewhere + missing),
                supported=tuple(supported),
                elsewhere=tuple(elsewhere),
                missing=tuple(missing),
            )
        )
    return CitationReport(
        claims=tuple(claims), dangling=tuple(sorted(dangling)), passages=len(passages)
    )


def choose_depth(points: Sequence[Measured]) -> Choice:
    """Decide how deep to rerank, including not at all.

    Every row costs ``depth`` cross-encoder calls **per query, forever**, and
    quality flattens long before cost does. So the rule needs two clauses, not
    one:

    * take the **shallowest** depth whose quality is within :data:`MIN_GAIN` of
      the best measured quality -- past that point you are paying for noise;
    * and if depth ``0`` is already within that margin, **do not rerank**. A
      reranker that cannot beat not having one is a per-request model call
      buying a rounding error.

    ``reason`` must name the depth it beat and by how much. "It scored highest"
    is not a defence when the row above scored the same for a third of the
    calls, and the grader checks that the sentence carries a number.
    """
    if not points:
        raise ConfigError("nothing measured, so nothing to choose between")
    best = max(point.quality for point in points)
    within = sorted(
        (point for point in points if best - point.quality <= MIN_GAIN),
        key=lambda point: point.calls,
    )
    picked = within[0]
    deepest = max(points, key=lambda point: point.calls)
    if picked.depth == 0:
        return Choice(
            depth=0,
            reason=(
                f"not reranking scores {picked.quality:.2f} against {deepest.quality:.2f} at "
                f"depth {deepest.depth}, a gain of {deepest.quality - picked.quality:.2f} "
                f"for {deepest.calls} calls per query"
            ),
        )
    return Choice(
        depth=picked.depth,
        reason=(
            f"depth {picked.depth} scores {picked.quality:.2f} against {deepest.quality:.2f} "
            f"at depth {deepest.depth}, a difference of "
            f"{deepest.quality - picked.quality:.2f} for {deepest.calls - picked.calls} "
            "more calls per query"
        ),
    )
