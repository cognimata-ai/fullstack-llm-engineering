"""Ranking metrics, and the shapes that stop them being wrong.

Five parts of Stage 2 have quoted recall and MRR. Both are binary: a chunk
either covers the answering span or it does not, and Part 09 showed what that
buys and what it hides -- recall reached 1.000 on a probe set whose answer rate
was 0.467, because *the answer was in the prompt* is a ceiling on answer quality
rather than an estimate of it.

This module adds the metrics that see more than a binary hit, and it is written
around one defect that the audited pool ships and that is worth naming
precisely.

**The defect.** ``ed-donner/llm_engineering``'s ``week5/evaluation/eval.py``
computes nDCG like this::

    relevances = [1 if kw in doc.text else 0 for doc in retrieved[:k]]
    ideal = sorted(relevances, reverse=True)
    return dcg(relevances, k) / dcg(ideal, k)

The ideal is derived from the **retrieved list**. That is not a normalisation,
it is a rescaling by the thing being measured, and it has a consequence sharper
than "blind to recall":

    Retrieving one more relevant document can *lower* the score.

Retrieve one relevant document at rank 1 and nothing else: DCG and IDCG are
both 7, nDCG is 1.000. Now retrieve a second relevant document at rank 6 --
strictly more of what the user wanted. DCG rises to 9.494, but the ideal
becomes ``[3, 3, 0, …]`` and IDCG rises faster, to 11.417. The score **falls to
0.832**. A system optimising this metric learns to return fewer results, and
the metric agrees with it.

The fix is one word: the ideal comes from the **judgment set**, not the
ranking. :func:`ndcg_at_k` therefore takes ``ideal`` as a separate argument and
:func:`ideal_grades` builds it by grading the whole corpus, so producing the
ed-donner ideal takes a deliberate act rather than a plausible-looking line.
:func:`rewards_truncation` is the property, stated as a check you can run
against any implementation including your own -- and against the pool's, which
fails it.

**Grades are spans, not chunk ids.** Part 07's rule holds here or nothing else
in Stage 2 survives: a judgment names a region of a document, and a chunk's
grade is computed from the regions it overlaps. That is what lets one judgment
set score two chunkers. A judgment set keyed on chunk ids -- which is what
every graded set in the pool would be -- dies the moment the chunker moves, and
would take the answer to "did the chunker help?" with it.

**One rule produces four grades.** A judgment carries the grade a chunk earns
by *covering* it. A chunk that only clips the region cannot answer from it, so
it is demoted to :data:`PARTIAL`. That single demotion produces the ladder
without a second rule:

===== ============ =========================================================
Grade Name         What earns it
===== ============ =========================================================
3     answering    Covers at least ``min_overlap`` of the answering span.
2     partial      Clips the answering span, or covers a supporting one.
1     topical      Touches a region judged relevant but not answer-bearing.
0     irrelevant   Everything else, including everything unjudged.
===== ============ =========================================================

At ``min_overlap = 0.5`` a cut span always leaves one side above the threshold,
so binary recall calls a chunker that bisects the answer a *hit*. Grading sees
the same cut as a 3 and a 2, and gives the arm that returns only the small half
partial credit where recall gives it a zero. Both directions matter, and
neither is visible without grades.

**Two things in this package are called ``recall_at_k``.**
:func:`fsllm.index.recall_at_k` is the share of an *exact* search's answers that
an approximate index reproduces -- a property of the index. This one is the
share of a query's relevant chunks that reached the top ``k`` -- a property of
the retrieval. They are different quantities with the same name because both
names are standard, and a report that does not say which it means is not
reproducible. ``tests/test_metrics.py`` pins the difference.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from fsllm.chunk import Chunk
from fsllm.embed import Hit
from fsllm.errors import ConfigError

IRRELEVANT = 0
TOPICAL = 1
PARTIAL = 2
ANSWERING = 3

GRADES: dict[int, str] = {
    IRRELEVANT: "irrelevant",
    TOPICAL: "topical",
    PARTIAL: "partial",
    ANSWERING: "answering",
}
"""The four grades, and their names. Quote the scale beside any nDCG."""

DEFAULT_THRESHOLD = ANSWERING
"""What a *binary* metric counts as relevant, unless told otherwise.

Every binary metric over a graded judgment set has a threshold, and the choice
changes the answer. At :data:`ANSWERING` this module's ``hit_rate`` and ``mrr``
reproduce :func:`fsllm.evalset.evaluate` exactly, which is what keeps Part 11's
tables comparable with Parts 07 to 10. At :data:`PARTIAL` an arm that returns
half of a bisected answer is credited with a hit. Neither is wrong; a report
that does not say which it used is.
"""


# --- judgments ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Judgment:
    """One region of one document, graded for one question.

    Attributes:
        qid: The question this judgement is about.
        doc_id: Which document the region is in.
        start: Character offset into the document text, inclusive.
        end: Character offset, exclusive.
        grade: What a chunk *covering* this region earns. A chunk that merely
            clips it earns at most :data:`PARTIAL`.
        why: One sentence saying why, in the assessor's words. A judgment set
            you cannot argue with is a judgment set nobody will correct.
    """

    qid: str
    doc_id: str
    start: int
    end: int
    grade: int
    why: str = ""

    def __post_init__(self) -> None:
        if self.grade not in GRADES:
            raise ConfigError(f"grade {self.grade} is not one of {sorted(GRADES)}")

    @property
    def span(self) -> int:
        return self.end - self.start


@dataclass(frozen=True, slots=True)
class Judgments:
    """Graded relevance for a set of questions, over one corpus.

    Attributes:
        judgments: Every judgement, in a fixed order.
        min_overlap: Share of a judged region a chunk must cover to earn its
            full grade. Shared with :class:`fsllm.evalset.EvalSet`, and the
            same 0.5 -- two thresholds for the same idea is how two tables stop
            being comparable.
        corpus_sha256: What the corpus hashed to when these were written.
        source: How the labels were produced. ``load_judgments`` refuses a file
            that does not say, for the same reason
            :func:`fsllm.rewrite.load_rewrites` does: a fixture whose
            provenance is not written down gets quoted as if it were measured.
        note: Free text carried through from the file.
    """

    judgments: tuple[Judgment, ...]
    min_overlap: float = 0.5
    corpus_sha256: str = ""
    source: str = ""
    note: str = ""
    _by_qid: dict[str, tuple[Judgment, ...]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        grouped: dict[str, list[Judgment]] = {}
        for judgment in self.judgments:
            grouped.setdefault(judgment.qid, []).append(judgment)
        self._by_qid.update({qid: tuple(items) for qid, items in grouped.items()})

    def __len__(self) -> int:
        return len(self.judgments)

    @property
    def qids(self) -> tuple[str, ...]:
        return tuple(self._by_qid)

    def for_qid(self, qid: str) -> tuple[Judgment, ...]:
        return self._by_qid.get(qid, ())

    @property
    def fingerprint(self) -> str:
        """Hash of the labels. Quote it beside any nDCG this set produced."""
        payload = "\n".join(
            f"{j.qid}\t{j.doc_id}\t{j.start}\t{j.end}\t{j.grade}" for j in self.judgments
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def verify(self, corpus_sha256: str) -> None:
        """Refuse to score against a corpus these labels were not written for.

        Raises:
            ConfigError: The corpus has moved, so the offsets point at
                different sentences and every grade below would be wrong.
        """
        if self.corpus_sha256 and corpus_sha256 != self.corpus_sha256:
            raise ConfigError(
                "the corpus has changed since these judgments were written "
                f"({corpus_sha256[:12]}… against {self.corpus_sha256[:12]}…). "
                "A relevance grade is an offset into a document; re-derive the "
                "judgments deliberately rather than scoring against the old ones."
            )

    def grade_of(self, qid: str, chunk: Chunk, *, min_overlap: float | None = None) -> int:
        """What one chunk earns for one question.

        The highest grade of any judged region it reaches, where *reaching* a
        region means covering ``min_overlap`` of it. A chunk that overlaps a
        region without covering it holds part of the fact and cannot answer
        from it, so it is demoted to :data:`PARTIAL` -- which is where the
        boundary damage of Part 09 becomes visible to a metric.
        """
        threshold = self.min_overlap if min_overlap is None else min_overlap
        best = IRRELEVANT
        for judgment in self.for_qid(qid):
            if judgment.doc_id != chunk.doc_id or judgment.span <= 0:
                continue
            overlap = chunk.overlaps(judgment.start, judgment.end)
            if not overlap:
                continue
            covered = overlap / judgment.span >= threshold
            earned = judgment.grade if covered else min(judgment.grade, PARTIAL)
            best = max(best, earned)
        return best


def load_judgments(path: Path) -> Judgments:
    """Read a judgment set, refusing one that does not declare its source.

    Raises:
        ConfigError: The file does not say how its labels were produced.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    source = str(payload.get("source", ""))
    if not source:
        raise ConfigError(
            f"{Path(path).name} does not declare a `source`. Relevance labels are the "
            "measuring instrument, so how they were produced -- derived by rule, "
            "authored by a person, or generated by a model -- decides what any number "
            "computed from them means. Add the field rather than defaulting it."
        )
    judgments = tuple(
        Judgment(
            qid=str(item["qid"]),
            doc_id=str(item["doc_id"]),
            start=int(item["start"]),
            end=int(item["end"]),
            grade=int(item["grade"]),
            why=str(item.get("why", "")),
        )
        for item in payload["judgments"]
    )
    return Judgments(
        judgments=judgments,
        min_overlap=float(payload.get("min_overlap", 0.5)),
        corpus_sha256=str(payload.get("corpus_sha256", "")),
        source=source,
        note=str(payload.get("note", "")),
    )


# --- grading a ranking --------------------------------------------------------


def graded(
    judgments: Judgments,
    qid: str,
    chunks: Sequence[Chunk],
    *,
    min_overlap: float | None = None,
) -> list[int]:
    """The grade of each chunk, in the order given. Ranking order, for a ranking."""
    return [judgments.grade_of(qid, chunk, min_overlap=min_overlap) for chunk in chunks]


def ideal_grades(
    judgments: Judgments,
    qid: str,
    corpus: Sequence[Chunk],
    *,
    min_overlap: float | None = None,
) -> list[int]:
    """Every corpus chunk's grade for one question, best first.

    **This is the argument the pool's nDCG gets wrong.** The ideal ranking is a
    property of the corpus and the labels; it does not depend on what any
    retriever returned, and computing it from the ranking makes the metric
    reward retrieving less. Passing ``corpus`` here costs one scan and is the
    entire fix.
    """
    grades = graded(judgments, qid, corpus, min_overlap=min_overlap)
    grades.sort(reverse=True)
    return grades


def relevant_count(ideal: Sequence[int], *, threshold: int = DEFAULT_THRESHOLD) -> int:
    """How many chunks in the corpus are relevant at ``threshold``.

    Recall's denominator. Counting the *retrieved* relevant chunks instead is
    the same defect as the nDCG one, one level simpler, and produces a recall
    that is 1.000 whenever anything relevant is found.
    """
    return sum(1 for grade in ideal if grade >= threshold)


# --- the metrics --------------------------------------------------------------


def gain(grade: int, *, exponential: bool = True) -> float:
    """Relevance to gain.

    Two conventions are in use and they disagree about rankings. Linear gain is
    the grade; exponential gain is ``2**grade - 1``, from Burges et al. (2005),
    and it is what "nDCG" means in most modern papers because it makes one
    highly relevant document worth more than several mediocre ones. Report
    which you used -- the choice can swap two arms.
    """
    return float(2**grade - 1) if exponential else float(grade)


def dcg(grades: Sequence[int], k: int, *, exponential: bool = True) -> float:
    """Discounted cumulative gain over the first ``k`` positions.

    The discount is ``log2(rank + 1)`` with ranks counted from 1, so position 1
    is undiscounted. ``k`` truncates; it does not pad.
    """
    if k < 0:
        raise ValueError("k cannot be negative")
    return sum(
        gain(grade, exponential=exponential) / math.log2(position + 2)
        for position, grade in enumerate(grades[:k])
    )


def ndcg_at_k(
    grades: Sequence[int],
    ideal: Sequence[int],
    k: int,
    *,
    exponential: bool = True,
) -> float:
    """Normalised DCG, with the ideal taken from the judgment set.

    Args:
        grades: The grade of each retrieved chunk, in rank order.
        ideal: The grade of **every judged chunk in the corpus**, best first --
            see :func:`ideal_grades`. Passing ``sorted(grades, reverse=True)``
            here is the pool's bug: it makes the metric reward deleting a
            result, which :func:`rewards_truncation` detects.
        k: Truncation for both the ranking and the ideal. nDCG@k with a
            judgment set larger than ``k`` is still 1.000 for a perfect top
            ``k``, which is correct and is why recall@k belongs beside it.
        exponential: Gain convention. See :func:`gain`.

    Returns:
        A score in ``[0, 1]``. Zero when nothing relevant exists, which is the
        honest answer: there was nothing to find.

    Raises:
        ValueError: ``ideal`` is not sorted best-first, which means it is not
            an ideal ranking and the ratio would be meaningless.
    """
    if any(a < b for a, b in itertools.pairwise(ideal)):
        raise ValueError(
            "the ideal ranking must be sorted best-first; it is the judgment set "
            "in its best possible order, not the order something retrieved"
        )
    best = dcg(ideal, k, exponential=exponential)
    if best <= 0.0:
        return 0.0
    return dcg(grades, k, exponential=exponential) / best


def hit_rate(grades: Sequence[int], k: int, *, threshold: int = DEFAULT_THRESHOLD) -> float:
    """Whether anything relevant reached the top ``k``. One query, 0 or 1.

    At ``threshold=ANSWERING`` this is exactly what Parts 07 to 10 called
    recall, because those eval sets pin one answering span per question and
    "found it" and "found all of it" coincide.
    """
    return 1.0 if any(grade >= threshold for grade in grades[:k]) else 0.0


def recall_at_k(
    grades: Sequence[int],
    relevant: int,
    k: int,
    *,
    threshold: int = DEFAULT_THRESHOLD,
) -> float:
    """Share of the corpus's relevant chunks that reached the top ``k``.

    Args:
        grades: Grades of the retrieved chunks, in rank order.
        relevant: How many relevant chunks exist -- from
            :func:`relevant_count` over the corpus, never from ``grades``.
        k: Truncation.
        threshold: What counts as relevant.

    Returns:
        ``0.0`` when nothing relevant exists. There is no defensible other
        answer, and returning 1.0 for "found all zero of them" flatters every
        unanswerable question in an eval set.
    """
    if relevant <= 0:
        return 0.0
    found = sum(1 for grade in grades[:k] if grade >= threshold)
    return min(1.0, found / relevant)


def precision_at_k(grades: Sequence[int], k: int, *, threshold: int = DEFAULT_THRESHOLD) -> float:
    """Share of the top ``k`` that is relevant.

    Divided by ``k`` rather than by the number retrieved, so an arm that
    returns three results is not rewarded for returning three. With one
    answering span per question this is recall divided by ``k`` and carries no
    extra information -- which is why Part 07 left it out and why it is here
    now that grades make several chunks relevant at once.
    """
    if k <= 0:
        return 0.0
    return sum(1 for grade in grades[:k] if grade >= threshold) / k


def reciprocal_rank(grades: Sequence[int], *, threshold: int = DEFAULT_THRESHOLD) -> float:
    """One over the rank of the first relevant chunk, counting from 1."""
    for position, grade in enumerate(grades):
        if grade >= threshold:
            return 1.0 / (position + 1)
    return 0.0


def average_precision(
    grades: Sequence[int],
    relevant: int,
    k: int,
    *,
    threshold: int = DEFAULT_THRESHOLD,
) -> float:
    """Precision at each relevant hit, averaged over the relevant chunks.

    The one binary metric that rewards *ranking* and *recall* at once: MRR
    stops at the first hit and recall ignores order. Divided by the corpus's
    relevant count, so a relevant chunk that never appeared costs the score --
    the same denominator discipline as :func:`recall_at_k`.
    """
    if relevant <= 0:
        return 0.0
    found = 0
    total = 0.0
    for position, grade in enumerate(grades[:k]):
        if grade >= threshold:
            found += 1
            total += found / (position + 1)
    return total / relevant


Scorer = Callable[[Sequence[int]], float]
"""A ranking metric as a function of one ranking's grades. See :func:`rewards_truncation`."""


def rewards_truncation(score: Scorer, grades: Sequence[int]) -> bool:
    """Does this metric go **up** when a relevant result is deleted?

    The property the pool's nDCG breaks, written as a check you can run against
    any implementation including your own. Take a ranking, delete its last
    relevant result and everything after it, and re-score. A metric that scores
    the shorter list higher is one a system improves by returning less, and any
    system tuned on it will learn exactly that.

    The check has to be handed the metric as a *function of the ranking*,
    because that is where the defect lives: a scorer that closes over an ideal
    computed from the judgment set passes, and one that derives its ideal
    inside, from its argument, fails::

        ideal = ideal_grades(judgments, qid, corpus)
        rewards_truncation(lambda g: ndcg_at_k(g, ideal, 10), grades)
        # -> False, correct

        rewards_truncation(lambda g: ndcg_at_k(g, sorted(g, reverse=True), 10), grades)
        # -> True, the pool's version

    Returns:
        ``False`` when there is nothing relevant to delete, which is the
        answer that keeps the check from firing on an empty ranking.
    """
    relevant = [position for position, grade in enumerate(grades) if grade > IRRELEVANT]
    if not relevant:
        return False
    truncated = list(grades[: relevant[-1]])
    return score(truncated) > score(list(grades))


# --- scoring a run ------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class QueryScore:
    """Every metric for one question, plus the grades they were computed from."""

    qid: str
    grades: tuple[int, ...]
    relevant: int
    hit: float
    recall: float
    precision: float
    reciprocal_rank: float
    average_precision: float
    ndcg: float


@dataclass(frozen=True, slots=True)
class Metrics:
    """One arm's numbers, and everything needed to compare it with another.

    Attributes:
        arm: The configuration's name.
        k: Truncation. Quote it; nDCG@5 and nDCG@10 are different metrics.
        threshold: The grade a binary metric counted as relevant. Quote it too.
        exponential: The gain convention. Quote it as well.
        queries: How many questions went in.
        hit_rate, recall, precision, mrr, mean_ap, ndcg: Means over questions.
        per_query: The per-question scores, so a paired comparison is possible.
        fingerprint: Of the judgment set these came from.
    """

    arm: str
    k: int
    threshold: int
    exponential: bool
    queries: int
    hit_rate: float
    recall: float
    precision: float
    mrr: float
    mean_ap: float
    ndcg: float
    per_query: tuple[QueryScore, ...]
    fingerprint: str = ""

    def column(self, metric: str) -> tuple[float, ...]:
        """One metric's per-question values, for :func:`fsllm.stats.compare`."""
        names = {"hit": "hit", "recall": "recall", "precision": "precision", "ndcg": "ndcg"}
        names |= {"mrr": "reciprocal_rank", "ap": "average_precision"}
        if metric not in names:
            raise KeyError(f"no per-question column named {metric!r}")
        return tuple(float(getattr(score, names[metric])) for score in self.per_query)

    def summarise(self) -> str:
        return (
            f"{self.arm:36} hit {self.hit_rate:.3f}  recall {self.recall:.3f}  "
            f"prec {self.precision:.3f}  mrr {self.mrr:.3f}  "
            f"map {self.mean_ap:.3f}  ndcg {self.ndcg:.3f}"
        )


def score_query(
    qid: str,
    hits: Sequence[Hit],
    judgments: Judgments,
    corpus: Sequence[Chunk],
    *,
    k: int,
    threshold: int = DEFAULT_THRESHOLD,
    exponential: bool = True,
    min_overlap: float | None = None,
) -> QueryScore:
    """Every metric for one question, with the ideal taken from ``corpus``."""
    grades = graded(judgments, qid, [hit.chunk for hit in hits], min_overlap=min_overlap)
    ideal = ideal_grades(judgments, qid, corpus, min_overlap=min_overlap)
    relevant = relevant_count(ideal, threshold=threshold)
    return QueryScore(
        qid=qid,
        grades=tuple(grades),
        relevant=relevant,
        hit=hit_rate(grades, k, threshold=threshold),
        recall=recall_at_k(grades, relevant, k, threshold=threshold),
        precision=precision_at_k(grades, k, threshold=threshold),
        reciprocal_rank=reciprocal_rank(grades[:k], threshold=threshold),
        average_precision=average_precision(grades, relevant, k, threshold=threshold),
        ndcg=ndcg_at_k(grades, ideal, k, exponential=exponential),
    )


def score_run(
    arm: str,
    rankings: Mapping[str, Sequence[Hit]],
    judgments: Judgments,
    corpus: Sequence[Chunk],
    *,
    k: int,
    threshold: int = DEFAULT_THRESHOLD,
    exponential: bool = True,
    min_overlap: float | None = None,
) -> Metrics:
    """Score one arm's rankings against a judgment set.

    Args:
        arm: Appears in the table.
        rankings: ``qid`` to that question's hits, in rank order. Taking a
            mapping rather than a retriever keeps the arithmetic testable
            without an index, and lets a recorded run be scored twice under
            two thresholds.
        judgments: The graded labels.
        corpus: Every chunk the arm could have returned. This is where the
            ideal ranking and recall's denominator come from.
        k, threshold, exponential, min_overlap: As :func:`score_query`.
    """
    scores = [
        score_query(
            qid,
            rankings[qid],
            judgments,
            corpus,
            k=k,
            threshold=threshold,
            exponential=exponential,
            min_overlap=min_overlap,
        )
        for qid in rankings
    ]
    total = len(scores) or 1

    def mean(name: str) -> float:
        return round(sum(float(getattr(s, name)) for s in scores) / total, 4)

    return Metrics(
        arm=arm,
        k=k,
        threshold=threshold,
        exponential=exponential,
        queries=len(scores),
        hit_rate=mean("hit"),
        recall=mean("recall"),
        precision=mean("precision"),
        mrr=mean("reciprocal_rank"),
        mean_ap=mean("average_precision"),
        ndcg=mean("ndcg"),
        per_query=tuple(scores),
        fingerprint=judgments.fingerprint,
    )


def table(results: Sequence[Metrics]) -> str:
    """A comparison table, with the settings that make the rows comparable."""
    if not results:
        return "no arms"
    head = results[0]
    gain_name = "exponential" if head.exponential else "linear"
    rows = [
        f"k={head.k}  relevant at grade >= {head.threshold} ({GRADES[head.threshold]})  "
        f"{gain_name} gain  judgments {head.fingerprint[:12]}…",
        f"{'arm':36} {'hit':>6} {'recall':>7} {'prec':>6} {'mrr':>6} {'map':>6} {'ndcg':>6}",
    ]
    rows += [
        f"{r.arm:36} {r.hit_rate:>6.3f} {r.recall:>7.3f} {r.precision:>6.3f} "
        f"{r.mrr:>6.3f} {r.mean_ap:>6.3f} {r.ndcg:>6.3f}"
        for r in results
    ]
    return "\n".join(rows)


# --- pooling ------------------------------------------------------------------


def pool(judgments: Judgments, contributed: Mapping[str, Sequence[Chunk]]) -> Judgments:
    """The judgments a set of contributing chunks would have got assessed.

    Nobody labels a whole corpus against a whole query set. TREC pools the top
    ``d`` of every participating system, has a person judge the pool, and
    treats everything outside it as irrelevant. That assumption is the price of
    the method, and its cost is invisible from inside a pooled evaluation: a
    system that did not contribute to the pool is scored against labels
    collected without it, and every good result it finds that nobody else found
    is scored as a miss.

    This corpus is small enough to judge exhaustively, so the cost can be
    *measured* rather than argued about -- see :func:`pool_bias`. That is the
    only reason to keep a toy corpus around after the toy stage.

    **Pooling is per query.** A chunk an assessor read while judging question
    seven was never judged for question twelve, so the pool is a mapping from
    ``qid`` rather than one flat set. Pooling globally is a far more generous
    assumption than the method makes, and on a corpus this size it is generous
    enough to hide the effect entirely -- the first version of this function
    did exactly that and measured a bias of 0.000 at every pool depth.

    A judgment survives when some chunk pooled *for its own question*
    **overlaps its region at all**, because an assessor handed that chunk has
    read the region and can label it. Overlap rather than coverage is the
    faithful rule and it is the generous one, so the bias measured below is a
    floor.

    Args:
        judgments: The complete set.
        contributed: ``qid`` to every chunk any pooled system returned **for
            that question**.

    Returns:
        A :class:`Judgments` holding only the labels the pool would have
        produced, with ``source`` marked as pooled.
    """
    kept = []
    for judgment in judgments.judgments:
        for chunk in contributed.get(judgment.qid, ()):
            if chunk.doc_id == judgment.doc_id and chunk.overlaps(judgment.start, judgment.end):
                kept.append(judgment)
                break
    return Judgments(
        judgments=tuple(kept),
        min_overlap=judgments.min_overlap,
        corpus_sha256=judgments.corpus_sha256,
        source=f"pooled from {judgments.source or 'unknown'}",
        note="everything outside the pool is assumed irrelevant",
    )


@dataclass(frozen=True, slots=True)
class PoolBias:
    """What pooling did to one arm's score.

    Attributes:
        arm: The configuration.
        contributed: Whether this arm was in the pool.
        complete: nDCG against the exhaustive judgments.
        pooled: nDCG against the pooled ones.
        delta: ``pooled - complete``. Positive means pooling *flattered* the
            arm, which is the direction people do not expect: dropping labels
            shrinks the ideal ranking, so the denominator falls too.
    """

    arm: str
    contributed: bool
    complete: float
    pooled: float
    delta: float

    def summarise(self) -> str:
        mark = "in pool " if self.contributed else "not in  "
        return (
            f"{self.arm:26} {mark} complete {self.complete:.3f}  "
            f"pooled {self.pooled:.3f}  {self.delta:+.3f}"
        )


def pool_bias(
    complete: Metrics,
    pooled: Metrics,
    *,
    contributed: bool,
    metric: str = "ndcg",
) -> PoolBias:
    """Compare one arm's score under complete and pooled judgments.

    Raises:
        ValueError: Two different arms were passed, or ``metric`` is not one
            this record carries.
    """
    if complete.arm != pooled.arm:
        raise ValueError(
            f"comparing {complete.arm!r} against {pooled.arm!r}; pool bias is the "
            "same arm scored twice, not two arms scored once"
        )
    if metric not in {"hit_rate", "recall", "precision", "mrr", "mean_ap", "ndcg"}:
        raise ValueError(f"{metric!r} is not a metric a run carries")
    left = float(getattr(complete, metric))
    right = float(getattr(pooled, metric))
    return PoolBias(
        arm=complete.arm,
        contributed=contributed,
        complete=round(left, 4),
        pooled=round(right, 4),
        delta=round(right - left, 4),
    )


__all__ = [
    "ANSWERING",
    "DEFAULT_THRESHOLD",
    "GRADES",
    "IRRELEVANT",
    "PARTIAL",
    "TOPICAL",
    "Judgment",
    "Judgments",
    "Metrics",
    "PoolBias",
    "QueryScore",
    "Scorer",
    "average_precision",
    "dcg",
    "gain",
    "graded",
    "hit_rate",
    "ideal_grades",
    "load_judgments",
    "ndcg_at_k",
    "pool",
    "pool_bias",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "relevant_count",
    "rewards_truncation",
    "score_query",
    "score_run",
    "table",
]
