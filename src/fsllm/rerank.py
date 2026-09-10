"""Combining rankings, and rescoring them with a model that reads both sides.

Two result-side upgrades, in the order they run.

**Fusion** merges several rankings into one. Part 08 combined *scores* and hit
the wall that follows from it: a cosine and a BM25 score are on unrelated
scales, so they have to be normalised, and normalising is per query, so the
combined number means something different on the next question. Reciprocal Rank
Fusion combines **ranks** instead. There is nothing to normalise, so nothing can
leak.

**Reranking** throws the combined list at a cross-encoder -- a model that reads
the query and the passage *together* rather than embedding each alone -- and
reorders it. It is the most expensive thing in a retrieval pipeline per result
and usually the largest single quality win, and this part measures both halves
of that sentence.

## The bug this module is shaped to prevent

The only from-scratch fusion in the audited pool is broken. It takes an array of
BM25 scores in **corpus order**, an array of vector scores in **similarity
order**, min-max normalises both and adds them elementwise. The arrays are the
same length, the arithmetic runs, and every result is the wrong document. It
produces a plausible ranking of unrelated chunks and nothing about the output
says so.

The fix is not a test. It is that :func:`fuse` takes
:class:`~fsllm.embed.Hit` objects, which carry the chunk they scored, so there
is no bare parallel array to misalign. **Make the bug unrepresentable rather
than testing for it** -- a test only catches the instance you thought of.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from importlib.util import find_spec
from pathlib import Path
from typing import Protocol, runtime_checkable

from fsllm.chunk import Chunk
from fsllm.embed import Hit, Retriever, digest
from fsllm.errors import ConfigError

RRF_K = 60
"""The rank-fusion constant, from Cormack, Clarke and Buettcher (2009).

Sixty is the value the paper reports and the value production search engines
ship; ``jamwithai``'s OpenSearch config uses it too, which is one of the few
constants in the audited pool that is *not* arbitrary. It damps the difference
between the top ranks: at ``k=60`` first place scores 1/61 and second 1/62, a
1.6% gap, so a document two arms rank highly beats one that a single arm ranks
first. Lower it and the fusion becomes winner-takes-all; raise it and every
document scores the same. Part 10 sweeps it rather than quoting it.
"""

DEFAULT_DEPTH = 20
"""How deep each arm is read before fusing or reranking.

A document one arm missed can only be rescued if the other arm's list reaches
it, and a reranker can only promote what it was given. Three to four times the
final ``k``. The cost of depth is linear in the reranker and free in fusion,
which is why they take the same number for different reasons.
"""

MS_MARCO = "Xenova/ms-marco-MiniLM-L-6-v2"
"""A cross-encoder trained on MS MARCO, in ONNX. ~80MB, CPU, no torch."""


# --- fusion -------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Ranked:
    """One arm's ranking, with the arm's name attached.

    The name is not decoration. Fusion's most useful diagnostic is *which* arm
    found a document, and a fused list built from anonymous rankings cannot
    answer it.

    Attributes:
        name: The arm, e.g. ``"bm25"`` or ``"dense:bge"``. Also used for a
            deterministic tie-break, so two runs order equal scores alike.
        hits: The arm's ranking, best first.
    """

    name: str
    hits: tuple[Hit, ...]

    @classmethod
    def of(cls, name: str, hits: Sequence[Hit]) -> Ranked:
        return cls(name=name, hits=tuple(hits))


@dataclass(frozen=True, slots=True)
class Fused:
    """One document in the fused ranking, and how each arm placed it.

    Attributes:
        chunk: The document.
        score: Its RRF score. Bounded by ``arms / (k + 1)`` and, unlike a
            min-max normalised score, **the same scale on every query** -- it
            depends on the ranks assigned, not on what else came back.
        rank: Position in the fused list, from 0.
        ranks: Arm name to the rank it gave, from 0. An arm that did not return
            the document is **absent** rather than present with a large rank,
            because "not in the top twenty" is not a rank and pretending it is
            one invents a number.
    """

    chunk: Chunk
    score: float
    rank: int
    ranks: dict[str, int]

    @property
    def arms(self) -> int:
        return len(self.ranks)

    @property
    def only_from(self) -> str:
        """The single arm that found it, or ``""`` when more than one did."""
        return next(iter(self.ranks)) if len(self.ranks) == 1 else ""

    @property
    def best_rank(self) -> int:
        return min(self.ranks.values()) if self.ranks else 0


def _key(chunk: Chunk) -> tuple[str, int, int]:
    """Document identity: the span, not the text.

    Two arms return the same chunk as two different objects, and the same
    *text* can legitimately appear twice in a corpus. The span is what makes
    them the same document.
    """
    return (chunk.doc_id, chunk.start, chunk.end)


def fuse(rankings: Sequence[Ranked], *, k: int = RRF_K, limit: int = 0) -> list[Fused]:
    """Reciprocal Rank Fusion over any number of rankings.

    ``score(d) = sum over arms that returned d of 1 / (k + rank + 1)``

    Three properties worth knowing before using it.

    **Nothing is normalised, so nothing can leak.** A rank is a rank on every
    arm and every query. This is the whole reason to prefer it to the weighted
    score sum of Part 08, whose weight means something different per query
    because the normaliser is fitted per query.

    **It is a union, not an intersection.** A document one arm found and the
    other missed keeps its place, scoring on the one arm that ranked it. Taking
    the intersection would discard exactly the case fusion exists for.

    **The score is not a relevance estimate.** It is bounded above by
    ``arms / (k + 1)`` -- 0.0328 for two arms at ``k=60`` -- and it says how
    highly the arms ranked a document *relative to what else they returned*.
    Both arms always return something, so a question the corpus cannot answer
    produces a top RRF score indistinguishable from one it can. A refusal gate
    still has to read a raw arm score, exactly as in Part 08.

    Args:
        rankings: The arms' rankings. Duplicate arm names are an error, because
            a document's ``ranks`` map would silently lose one of them.
        k: The damping constant. See :data:`RRF_K`.
        limit: Truncate the fused list. ``0`` returns everything.

    Returns:
        The fused ranking, best first. Ties break on best single-arm rank, then
        arm name, then document span, so two runs agree exactly.
    """
    if k < 1:
        raise ConfigError(f"the RRF constant must be at least 1, got {k}")
    names = [ranking.name for ranking in rankings]
    if len(set(names)) != len(names):
        raise ConfigError(
            f"two rankings share a name ({sorted(names)}). Each arm's rank would "
            "overwrite the other's in the ranks map, and the fused score would be "
            "computed from one arm while claiming two."
        )

    scores: dict[tuple[str, int, int], float] = {}
    ranks: dict[tuple[str, int, int], dict[str, int]] = {}
    chunks: dict[tuple[str, int, int], Chunk] = {}
    order: dict[tuple[str, int, int], tuple[int, str]] = {}
    for ranking in rankings:
        for position, hit in enumerate(ranking.hits):
            key = _key(hit.chunk)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + position + 1)
            ranks.setdefault(key, {})[ranking.name] = position
            chunks.setdefault(key, hit.chunk)
            candidate = (position, ranking.name)
            if key not in order or candidate < order[key]:
                order[key] = candidate

    ordered = sorted(scores, key=lambda key: (-scores[key], order[key], key))
    if limit:
        ordered = ordered[:limit]
    return [
        Fused(chunk=chunks[key], score=round(scores[key], 6), rank=rank, ranks=ranks[key])
        for rank, key in enumerate(ordered)
    ]


def as_hits(fused: Sequence[Fused]) -> list[Hit]:
    """The fused ranking as plain hits, for anything that takes a ranking."""
    return [Hit(item.chunk, item.score, item.rank) for item in fused]


def rescued(fused: Sequence[Fused]) -> dict[str, int]:
    """How many results each arm contributed alone, plus ``"both"``.

    Near zero for every arm and the fusion is an expensive re-sort: one arm
    would have done. Part 08 asked the same question of its score-weighted
    combination and got 17% / 17% / 66% on this corpus.
    """
    counts: dict[str, int] = {"both": 0}
    for item in fused:
        if item.only_from:
            counts[item.only_from] = counts.get(item.only_from, 0) + 1
        else:
            counts["both"] += 1
    return counts


# --- cross-encoder reranking --------------------------------------------------


@runtime_checkable
class CrossEncoder(Protocol):
    """Score a query against each of several passages, reading both together."""

    name: str

    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


def cross_encoder_available() -> bool:
    """Whether fastembed is importable here. It is not a dependency."""
    return find_spec("fastembed") is not None


def fastembed_cross_encoder(model: str = MS_MARCO) -> CrossEncoder:
    """A live cross-encoder, if somebody installed one.

    ONNX on CPU, about 80MB, no torch:

        uv run --with fastembed python …

    Same standing as :func:`fsllm.embed.fastembed_encoder`: **not** in
    ``pyproject.toml``, because CI runs ``uv sync --all-extras`` and
    ``import fsllm`` has to stay free of an inference runtime. The recording
    exists so that decision costs the reader nothing.

    Raises:
        ConfigError: fastembed is not installed.
    """
    if not cross_encoder_available():
        raise ConfigError(
            "fastembed is not installed, so there is no live cross-encoder. Use the "
            "recorded one, or `uv run --with fastembed python …` to score live."
        )
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    encoder = TextCrossEncoder(model_name=model)

    @dataclass(slots=True)
    class _Live:
        name: str

        def score(self, query: str, passages: Sequence[str]) -> list[float]:
            return [float(value) for value in encoder.rerank(query, list(passages))]

    return _Live(name=model)


@dataclass(slots=True)
class RecordedCrossEncoder:
    """Replays scores recorded from a real cross-encoder.

    Keyed by ``(query, passage)`` rather than by position, so a change to the
    retrieval depth or the fusion order cannot silently shift a score onto the
    wrong passage -- which is the same class of bug as the broken fusion this
    module is shaped against.

    A pair that was never recorded raises. A cross-encoder that invents a
    plausible score for an unseen passage would make every downstream number a
    number about the invention.
    """

    scores: dict[tuple[str, str], float]
    name: str = MS_MARCO

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        out: list[float] = []
        for passage in passages:
            value = self.scores.get((query, passage))
            if value is None:
                raise ConfigError(
                    f"no recorded cross-encoder score for a {len(passage)}-character "
                    f"passage against {query[:48]!r}. The recording covers the committed "
                    "queries against the committed chunks; a new query or a new chunker "
                    "needs `uv run --with fastembed …` or a regenerated recording."
                )
            out.append(value)
        return out

    @classmethod
    def read(
        cls,
        path: Path,
        texts: Sequence[str],
        *,
        extra: Sequence[Path] = (),
    ) -> RecordedCrossEncoder:
        """Load a recording and rehydrate it against the passages it covers.

        The file stores a **digest** per passage rather than the passage, because
        a cross-encoder recording is one score per (query, passage) pair and
        writing the passage out each time would be megabytes of duplicated
        corpus. ``texts`` supplies them back.

        ``texts`` may be a **subset** of what was recorded -- scoring the
        54-article corpus against a file that also covers three engineered
        documents is a normal thing to want -- so a digest that does not resolve
        is skipped. What is not normal is *none* of them resolving, which means
        the recording and the corpus are unrelated, and that raises.

        The strict check lives one level down instead: :meth:`score` refuses a
        pair it does not hold. A missing pair is loud at the moment it matters
        and names the fix.

        ``extra`` stacks further recordings over the first, the same way
        :class:`fsllm.embed.RecordedEncoder` does and for the same reason: a
        later part that adds documents to the corpus records **only the pairs it
        adds** rather than regenerating a superset. Two files claiming the same
        pair is a drift waiting to happen; one file per part, stacked, is not.
        Later files win, and every file has to declare the same model -- scores
        from two cross-encoders in one table is a ranking that looks ordinary
        and is noise.
        """
        by_digest = {digest(text): text for text in texts}
        scores: dict[tuple[str, str], float] = {}
        missing: set[str] = set()
        model = ""
        for source in (Path(path), *[Path(p) for p in extra]):
            payload = json.loads(source.read_text(encoding="utf-8"))
            if not payload.get("recorded"):
                raise ConfigError(f"{source} does not declare itself a recording")
            found = str(payload["model"])
            if model and found != model:
                raise ConfigError(
                    f"layered cross-encoder recordings disagree: {model} against {found}. "
                    "Scores from two models in one table produce a ranking that looks "
                    "ordinary and is noise."
                )
            model = found
            for row in payload["queries"]:
                query = str(row["q"])
                for key, value in row["scores"].items():
                    text = by_digest.get(key)
                    if text is None:
                        missing.add(key)
                        continue
                    scores[(query, text)] = float(value)
        if not scores:
            raise ConfigError(
                f"{path} covers {len(missing)} passages and none of them is in the corpus "
                "it was given. The recording and the chunker are describing different "
                "things; regenerate it."
            )
        return cls(scores=scores, name=model)


@dataclass(frozen=True, slots=True)
class Reranked:
    """One passage after rescoring, with where it was before.

    Attributes:
        chunk: The document.
        score: The cross-encoder's score. Unbounded and **not** a probability;
            on MS MARCO models it runs from roughly -12 to +11 and is
            comparable within a query and not across queries.
        rank: Position after reranking, from 0.
        was: Position before, from 0. ``was - rank`` is the promotion, and the
            distribution of that number is what says whether the reranker did
            anything.
    """

    chunk: Chunk
    score: float
    rank: int
    was: int

    @property
    def moved(self) -> int:
        return self.was - self.rank


@dataclass(slots=True)
class Reranker:
    """Rescore a retrieved list with a cross-encoder and reorder it.

    A bi-encoder embeds the query and the passage separately and compares two
    vectors, which is why it can index a corpus once. A cross-encoder reads the
    pair together in one forward pass, which is why it is better and why it
    cannot be indexed: the cost is one model call per *candidate*, at query
    time. ``depth`` is therefore the entire cost knob, and this part measures
    what each step of it buys.

    Attributes:
        encoder: Anything satisfying :class:`CrossEncoder`.
        depth: How many candidates to rescore.
        name: For a results table.
    """

    encoder: CrossEncoder
    depth: int = DEFAULT_DEPTH
    name: str = ""

    def __post_init__(self) -> None:
        self.name = self.name or f"rerank:{self.encoder.name}"

    def rerank(self, query: str, hits: Sequence[Hit], k: int) -> list[Reranked]:
        """Rescore the first ``depth`` hits and return the best ``k``.

        Only the head is rescored. Everything below ``depth`` is discarded
        rather than kept at its old rank: a list half rescored and half not is
        two scales in one column, and the boundary between them is invisible.
        """
        head = list(hits[: self.depth])
        if not head:
            return []
        scores = self.encoder.score(query, [hit.chunk.text for hit in head])
        if len(scores) != len(head):
            raise ConfigError(
                f"the cross-encoder returned {len(scores)} scores for {len(head)} passages"
            )
        ordered = sorted(
            zip(scores, head, strict=True),
            key=lambda pair: (-pair[0], pair[1].rank),
        )
        return [
            Reranked(chunk=hit.chunk, score=round(score, 6), rank=rank, was=hit.rank)
            for rank, (score, hit) in enumerate(ordered[:k])
        ]


def reranked_as_hits(items: Sequence[Reranked]) -> list[Hit]:
    return [Hit(item.chunk, item.score, item.rank) for item in items]


def promotion(items: Sequence[Reranked]) -> dict[str, float]:
    """How much the reranker actually moved the list.

    ``kept`` is the share of the returned list that was already in the same
    place. A reranker that keeps everything is a model call per candidate
    buying nothing, and it is the outcome nobody reports.
    """
    if not items:
        return {"kept": 0.0, "mean_move": 0.0, "max_move": 0.0}
    moves = [item.moved for item in items]
    return {
        "kept": round(sum(1 for m in moves if m == 0) / len(moves), 4),
        "mean_move": round(sum(moves) / len(moves), 4),
        "max_move": float(max(moves)),
    }


# --- the composed retriever ---------------------------------------------------


@dataclass(slots=True)
class FusedRetriever:
    """Several arms, read deep, combined by rank, optionally reranked.

    A :class:`~fsllm.embed.Retriever`, so it drops into anything that already
    takes one -- including Part 09's ``NaiveRag`` and the capstone's session.

    Attributes:
        arms: The retrievers to combine. One arm is legal and means "no fusion",
            which is what makes an ablation table possible.
        reranker: ``None`` to skip reranking.
        depth: How deep each arm is read before fusing.
        k_rrf: The fusion constant.
        name: For a results table.
    """

    arms: tuple[Retriever, ...]
    reranker: Reranker | None = None
    depth: int = DEFAULT_DEPTH
    k_rrf: int = RRF_K
    name: str = ""
    _last: list[Fused] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        if not self.arms:
            raise ConfigError("a FusedRetriever needs at least one arm")
        parts = "+".join(arm.name for arm in self.arms)
        self.name = self.name or (
            f"rrf({parts})" + (f"+{self.reranker.name}" if self.reranker else "")
        )

    def index(self, chunks: Sequence[Chunk]) -> None:
        for arm in self.arms:
            arm.index(chunks)

    def fused(self, query: str) -> list[Fused]:
        """The fused ranking for a query, before any reranking."""
        return fuse(
            [Ranked.of(arm.name, arm.search(query, self.depth)) for arm in self.arms],
            k=self.k_rrf,
        )

    def search(self, query: str, k: int) -> list[Hit]:
        self._last = self.fused(query)
        if self.reranker is None:
            return as_hits(self._last[:k])
        return reranked_as_hits(self.reranker.rerank(query, as_hits(self._last), k))

    @property
    def last_fused(self) -> list[Fused]:
        """The fusion behind the last search, for provenance reporting."""
        return list(self._last)


__all__ = [
    "DEFAULT_DEPTH",
    "MS_MARCO",
    "RRF_K",
    "CrossEncoder",
    "Fused",
    "FusedRetriever",
    "Ranked",
    "RecordedCrossEncoder",
    "Reranked",
    "Reranker",
    "as_hits",
    "cross_encoder_available",
    "fastembed_cross_encoder",
    "fuse",
    "promotion",
    "reranked_as_hits",
    "rescued",
]
