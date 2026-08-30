"""Exercise 11 -- the metrics, and the properties that say they are right. Edit this file.

Thirteen functions in four groups.

**Grading.** Turn a judgment set of *regions* into a grade for a *chunk*, and
build the ideal ranking the whole corpus supports. That second function is the
one the audited pool gets wrong, and getting it right is one argument.

**Ranking metrics.** hit rate, recall@k, precision@k, MRR, MAP and nDCG@k over
graded relevance -- plus ``rewards_truncation``, which is not a metric but a
check on one.

**Pooling.** What a judgment set looks like when only the top of each system was
ever assessed, and everything outside it is called irrelevant.

**The judge.** Chance-corrected agreement, and the two error rates an accuracy
score hides.

Nothing here calls a model, opens a socket or reads the environment. Every check
takes its facts as arguments.

Run `make grade PART=part-11-rag-evaluation` to see how you are doing.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from fixtures import Agreement, Scores

from fsllm.chunk import Chunk
from fsllm.metrics import Judgment

__all__ = [
    "average_precision",
    "cohen_kappa",
    "dcg",
    "grade_of",
    "hit_rate",
    "ideal_grades",
    "judge_scores",
    "ndcg_at_k",
    "pool",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "rewards_truncation",
]

IRRELEVANT, TOPICAL, PARTIAL, ANSWERING = 0, 1, 2, 3
"""The four grades. `PARTIAL` is what a chunk earns when it only clips a region."""

DEFAULT_THRESHOLD = ANSWERING
"""What a binary metric counts as relevant unless told otherwise.

Every binary metric over a graded judgment set has one, the choice changes the
answer, and a report that does not state it is not reproducible.
"""


# --- your work: grading -------------------------------------------------------


def grade_of(
    judgments: Sequence[Judgment],
    chunk: Chunk,
    *,
    min_overlap: float = 0.5,
) -> int:
    """The grade one chunk earns for one question.

    ``judgments`` holds every graded region for a single question -- some of
    them in documents this chunk is not from.

    One rule, and it produces the whole four-point ladder:

    * A judgment in a different document, or one this chunk does not touch at
      all, earns nothing.
    * A chunk that **covers** ``min_overlap`` of a region earns that region's
      full grade.
    * A chunk that only **clips** a region cannot answer from it, so it is
      demoted to at most :data:`PARTIAL`.
    * The chunk's grade is the highest it earns from any region.

    ``Chunk.overlaps(start, end)`` gives the characters shared with a span.

    The demotion is where boundary damage becomes visible to a metric. At
    ``min_overlap = 0.5`` a chunker that bisects the answering sentence always
    leaves one side above the threshold, so a binary check calls it a clean hit;
    grading sees a 3 and a 2.

    Args:
        judgments: Every judgment for one question.
        chunk: The retrieved unit to grade.
        min_overlap: Share of a region a chunk must cover to earn its grade.

    Returns:
        A grade in ``0..3``.
    """
    raise NotImplementedError


def ideal_grades(
    judgments: Sequence[Judgment],
    corpus: Sequence[Chunk],
    *,
    min_overlap: float = 0.5,
) -> list[int]:
    """Every corpus chunk's grade for one question, best first.

    **This is the argument the audited pool gets wrong.** ``ed-donner``'s nDCG
    builds its ideal from ``sorted(retrieved_relevances, reverse=True)`` -- the
    best possible ordering of what it happened to return. That is not a
    normalisation; it is a rescaling by the thing being measured, and
    :func:`rewards_truncation` will show you what it does.

    The ideal ranking is a property of the corpus and the labels. It does not
    move when a retriever improves.

    Returns:
        Grades for every chunk in ``corpus``, sorted best first.
    """
    raise NotImplementedError


# --- your work: ranking metrics -----------------------------------------------


def dcg(grades: Sequence[int], k: int, *, exponential: bool = True) -> float:
    """Discounted cumulative gain over the first ``k`` positions.

    ``gain / log2(rank + 1)`` with ranks counted from **1**, so position one is
    undiscounted. Gain is ``2**grade - 1`` under the exponential convention --
    what "nDCG" means in most modern work, after Burges et al. (2005) -- and
    simply ``grade`` under the linear one. Report which you used: the choice can
    swap two arms.

    ``k`` truncates. It does not pad: a ranking shorter than ``k`` is scored on
    what it has.

    Raises:
        ValueError: ``k`` is negative.
    """
    raise NotImplementedError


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
        ideal: The grade of every judged chunk in the **corpus**, best first --
            from :func:`ideal_grades`.
        k: Truncation, applied to both.
        exponential: Gain convention, passed to :func:`dcg`.

    Returns:
        A score in ``[0, 1]``. **Zero when nothing relevant exists**, which is
        the honest answer: there was nothing to find, and a metric that returns
        1.0 for "found all zero of them" flatters every unanswerable question.

    Raises:
        ValueError: ``ideal`` is not sorted best-first. An ideal ranking that is
            not in its best order is not an ideal ranking, and the ratio would
            mean nothing.
    """
    raise NotImplementedError


def hit_rate(grades: Sequence[int], k: int, *, threshold: int = DEFAULT_THRESHOLD) -> float:
    """Whether anything relevant reached the top ``k``. One question, 0.0 or 1.0."""
    raise NotImplementedError


def recall_at_k(
    grades: Sequence[int],
    relevant: int,
    k: int,
    *,
    threshold: int = DEFAULT_THRESHOLD,
) -> float:
    """Share of the corpus's relevant chunks that reached the top ``k``.

    ``relevant`` is how many relevant chunks **exist**, counted over the whole
    corpus. Counting the retrieved relevant ones instead is the same defect as
    the nDCG one, one level simpler, and it produces a recall of 1.000 whenever
    anything relevant is found at all.

    Returns:
        ``0.0`` when nothing relevant exists. Never above 1.0.
    """
    raise NotImplementedError


def precision_at_k(grades: Sequence[int], k: int, *, threshold: int = DEFAULT_THRESHOLD) -> float:
    """Share of the top ``k`` that is relevant.

    Divided by ``k``, not by how many results came back, so an arm that returns
    three results is not rewarded for returning three.
    """
    raise NotImplementedError


def reciprocal_rank(grades: Sequence[int], *, threshold: int = DEFAULT_THRESHOLD) -> float:
    """One over the rank of the first relevant chunk, counting from 1. Zero if none."""
    raise NotImplementedError


def average_precision(
    grades: Sequence[int],
    relevant: int,
    k: int,
    *,
    threshold: int = DEFAULT_THRESHOLD,
) -> float:
    """Precision at each relevant hit, averaged over the corpus's relevant count.

    The one binary metric that rewards ranking *and* recall together: MRR stops
    at the first hit and recall ignores order. Dividing by ``relevant`` rather
    than by the number found is what makes a relevant chunk that never appeared
    cost the score.
    """
    raise NotImplementedError


def rewards_truncation(score: Callable[[Sequence[int]], float], grades: Sequence[int]) -> bool:
    """Does this metric go **up** when a relevant result is deleted?

    Not a metric -- a check on one, and the one that catches the pool's nDCG.
    Delete the last relevant result and everything after it, then re-score. A
    metric that prefers the shorter list is a metric a system improves by
    returning less, and anything tuned on it will learn exactly that.

    ``score`` is the metric as a function of one ranking's grades, because that
    is where the defect lives::

        rewards_truncation(lambda g: ndcg_at_k(g, ideal, 10), grades)   # False
        rewards_truncation(lambda g: ndcg_at_k(g, sorted(g, reverse=True), 10), grades)  # True

    Returns:
        ``False`` when there is nothing relevant to delete.
    """
    raise NotImplementedError


# --- your work: pooling -------------------------------------------------------


def pool(
    judgments: Mapping[str, Sequence[Judgment]],
    contributed: Mapping[str, Sequence[Chunk]],
) -> dict[str, tuple[Judgment, ...]]:
    """The judgments a set of contributing systems would have got assessed.

    Nobody labels a whole corpus against a whole question set. TREC pools the
    top ``d`` of every participating system, has a person judge the pool, and
    calls everything outside it irrelevant. That assumption is the price of the
    method and it is invisible from inside a pooled evaluation.

    **Pooling is per question.** A chunk an assessor read while judging question
    seven was never judged for question twelve. Pooling globally is a far more
    generous assumption than the method makes -- generous enough, on a corpus
    this size, to hide the effect completely.

    A judgment survives when some chunk pooled *for its own question* overlaps
    its region at all: an assessor handed that chunk has read the region and can
    label it. Overlap rather than coverage is the faithful rule and it is the
    generous one, so any bias measured with it is a floor.

    Args:
        judgments: ``qid`` to that question's judgments.
        contributed: ``qid`` to every chunk any pooled system returned for it.

    Returns:
        The surviving judgments, keyed by ``qid``. A question with nothing left
        does not appear.
    """
    raise NotImplementedError


# --- your work: the judge -----------------------------------------------------


def cohen_kappa(a: Sequence[int], b: Sequence[int], *, weighted: bool = False) -> Agreement:
    """Chance-corrected agreement between two assessors on the same cases.

    ``kappa = (observed - expected) / (1 - expected)``, where ``expected`` is
    the agreement the two would reach by chance given their own marginal rates.
    One is perfect, zero is chance, and **negative happens** -- do not clip it.

    Report this instead of accuracy whenever the labels are skewed. On a set
    where 80% of answers are good, an assessor that says "good" every time
    scores 0.80 accuracy and a kappa of exactly zero, and only one of those two
    numbers has noticed that it learned nothing.

    With ``weighted``, disagreements cost in proportion to how far apart the two
    labels are, scaled by the range of the labels seen. **Use it whenever the
    scale is ordinal** -- wrong/partial/right is ordinal, and the unweighted
    form charges a near miss the same as a reversal.

    Raises:
        ValueError: The sequences differ in length, or are empty.
    """
    raise NotImplementedError


def judge_scores(human: Sequence[int], machine: Sequence[int]) -> Scores:
    """A judge against human labels: accuracy, the baseline, and both error rates.

    ``majority`` is what always answering the commonest **human** label would
    have scored. It goes in the table beside the accuracy so the comparison
    cannot be skipped.

    The two error rates are not interchangeable and must not be added. A
    *lenient* judge grades higher than the human: a wrong answer passes, the
    regression suite stays green and the failure ships. A *harsh* judge grades
    lower: a real improvement gets reverted.

    Raises:
        ValueError: The sequences differ in length, or are empty.
    """
    raise NotImplementedError
