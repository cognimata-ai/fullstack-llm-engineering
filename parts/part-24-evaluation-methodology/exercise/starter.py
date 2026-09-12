"""Exercise 24 -- audit an evaluation, not the thing it evaluates.

Thirteen functions in three groups. Not one needs a model, a key or a network:
every number here is arithmetic over four judge readings, fourteen replies and
sixteen labelled items.

    make grade PART=part-24-evaluation-methodology

**Group one -- is the instrument an instrument?** A scale has the resolution its
assessor reproduces, not the one its author wrote down. Then the two statistics
people quote about agreement, only one of which is one.

**Group two -- the decision.** A judge is a classifier, so it ships both error
rates and the constant to beat. A threshold is a decision about which error you
would rather make, so it is chosen against a stated cost. And a harness has to
decide what to do with a reply it cannot read, which is a third decision nobody
writes down.

**Group three -- the material, and what the suite can resolve.** Contamination is
a property of two strings and is exactly measurable, once you say which half of
the item you are looking at. Then the floor under every paired comparison, which
does not move with the number of items.

Read ``fixtures.py`` for the records these take and return. ``words``, ``grams``,
``ranks``, ``pearson`` and ``mcnemar_exact`` are given: the exercise is the
methodology, not the notation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from fixtures import (
    HIGH,  # noqa: F401 - the top of the published judges' scale
    LOW,  # noqa: F401 - the bottom of it
    POLICIES,  # noqa: F401 - raise, drop, default
    SCOPES,  # noqa: F401 - prompt, answer, both
    SUSPECT_CEILING,  # noqa: F401 - where a five-point answer would land
    Confusion,
    Floor,
    Inflation,
    LeakItem,
    Misalignment,
    Operating,
    Overlap,
    Parsed,
    PolicyReport,
    Resolution,
    grams,  # noqa: F401 - runs of n tokens
    mcnemar_exact,  # noqa: F401 - the exact paired test
    pearson,  # noqa: F401 - the statistic being argued with
    ranks,  # noqa: F401 - tie-averaged ranks
    words,  # noqa: F401 - lowercase alphanumeric tokens
)

# --- group one: is the instrument an instrument? ------------------------------


def used_points(grades: Sequence[int], low: int, high: int) -> Resolution:
    """Count what an assessor did with the scale, not what the scale offered.

    ``offered`` is every integer from ``low`` to ``high`` inclusive. ``used`` is
    how many of them appear. ``at_ends`` is the share of grades sitting on
    ``low`` or ``high``. ``wasted`` is the share of offered positions that never
    appear, rounded to four places.

    A mean over a hundred-point scale that carries eleven answers is precision
    nobody has, and this is the column that says so.

    Raises:
        ValueError: No grades, or ``high`` is not above ``low``.
    """
    raise NotImplementedError


def bin_grades(grades: Sequence[int], edges: Sequence[int]) -> tuple[int, ...]:
    """Fold a wide scale onto ``len(edges) + 1`` grades.

    A grade below ``edges[0]`` becomes 0, one below ``edges[1]`` becomes 1, and
    so on; anything at or above the last edge becomes ``len(edges)``.

    The binning is **part of the measurement**, not the presentation: on this
    part's own data, moving the cuts across five defensible positions moves one
    judge's agreement with a reader by a quarter of a kappa.

    Raises:
        ValueError: No edges, or the edges are not strictly increasing.
    """
    raise NotImplementedError


def weighted_kappa(a: Sequence[int], b: Sequence[int]) -> float:
    """Chance-corrected agreement on an ordinal scale, with linear weights.

    Disagreement between two grades costs ``abs(x - y) / spread``, where
    ``spread`` is the range of grades that appear in either sequence (or 1 when
    every grade is the same). Expected disagreement comes from the two
    assessors' own marginal rates, so an assessor that uses one grade often
    agrees by accident often and is corrected for it.

    Return ``(1 - observed_disagreement / expected_disagreement)``, rounded to
    six places, and exactly ``0.0`` when expected disagreement is zero.

    **Report this instead of accuracy whenever the labels are skewed.** On a set
    where two thirds of the answers are good, an assessor that says "good" every
    time scores 0.67 accuracy and a kappa of zero.

    Raises:
        ValueError: Unequal lengths, or empty.
    """
    raise NotImplementedError


def rank_correlation(a: Sequence[float], b: Sequence[float]) -> float:
    """Spearman's rho: ``pearson`` over tie-averaged ranks, to six places.

    Here to be compared against :func:`weighted_kappa` rather than used. Both
    published judges clear the correlation bar every source quotes; only one of
    them is a judge you would ship.

    Raises:
        ValueError: Unequal lengths, or fewer than two cases.
    """
    raise NotImplementedError


# --- group two: the decision --------------------------------------------------


def confusion(name: str, truth: Sequence[bool], called: Sequence[bool]) -> Confusion:
    """Score any yes/no instrument, with each error rate over its own population.

    ``majority`` is what always answering the commoner label would score,
    rounded to four places. It is in the record so a table cannot be published
    without the baseline beside it.

    Raises:
        ValueError: Unequal lengths, or nothing to score.
    """
    raise NotImplementedError


def choose_threshold(
    scores: Sequence[int],
    truth: Sequence[bool],
    thresholds: Sequence[int],
    *,
    accept_cost: float,
    reject_cost: float,
) -> Operating:
    """Pick an operating point against a stated price for each kind of mistake.

    An item passes when its score is at or above the threshold. The cost of a
    threshold is ``false_accept * accept_cost + false_reject * reject_cost``.
    Return the cheapest; break ties on the lower threshold, so the answer does
    not depend on iteration order.

    The two costs have no default on purpose. They are not symmetric -- a false
    accept ships a wrong answer behind a green suite, a false reject reverts a
    real improvement -- and a default would quietly make one of them free.

    Raises:
        ValueError: No thresholds, or the labels do not match the scores.
    """
    raise NotImplementedError


def carry_threshold(
    scores: Sequence[int], truth: Sequence[bool], threshold: int, *, name: str
) -> Confusion:
    """Apply a threshold chosen elsewhere and report what it costs here.

    An operating point is a decision taken against one instrument's distribution
    of scores. Carrying it to a second instrument carries the number and not the
    decision, and on this part's data the transfer is asymmetric: the threshold
    that costs the strong judge one false reject in sixty-six costs the weak one
    twelve.

    Raises:
        ValueError: The labels do not match the scores.
    """
    raise NotImplementedError


def read_score(text: str, low: int, high: int) -> Parsed:
    """Recover a grade from a judge's reply, as forgivingly as the grammar allows.

    Return a :class:`Parsed` whose ``how`` is, in this order of precedence:

    * ``"empty"`` -- nothing but whitespace. ``value`` is ``None``.
    * ``"range"`` -- two numbers joined by ``-`` or ``to``. ``None``: a range
      names two grades, so it names none.
    * ``"not-applicable"`` -- the reply contains ``N/A`` or ``NA`` as a word,
      case-insensitively. ``None``.
    * ``"no-number"`` -- no digits anywhere. ``None``.
    * ``"out-of-scale"`` -- the first number is outside ``low..high``. ``None``.
    * ``"bare"`` -- the whole reply is that number.
    * ``"extracted"`` -- the number was found inside something else.

    ``suspect`` is True when a grade parsed, the scale runs to 100, and the
    grade is between 1 and ``SUSPECT_CEILING`` inclusive -- where an answer on a
    five-point scale would land. Nothing failed, so no policy for failures
    reaches it.
    """
    raise NotImplementedError


def apply_policy(
    parsed: Sequence[Parsed],
    policy: str,
    *,
    default: int | None = None,
    pass_at: int | None = None,
) -> PolicyReport:
    """Price one policy for unreadable replies against the same set of replies.

    * ``"raise"`` -- refuse if any reply is unreadable. This is the only policy
      whose number means what it says.
    * ``"drop"`` -- report the mean over the readable ones. ``dropped`` counts
      what left the report; the denominator is smaller than the set you asked
      about, and nothing says so.
    * ``"default"`` -- substitute ``default`` for every unreadable reply.
      ``invented`` counts grades in the report that no judge produced.

    ``reported`` is the mean of the kept grades, rounded to four places, or
    ``0.0`` when nothing is kept. ``misattributed`` is non-zero only for
    ``"default"``, and only when ``pass_at`` is given and the substituted value
    falls below it: those are items recorded as failures of the system under
    test that were failures of the judge.

    Raises:
        ValueError: Unknown policy, or ``"default"`` with no value to substitute.
        AssertionError: ``"raise"`` and a reply carried no grade. Use a plain
            ``assert`` with a message naming the count -- the policy working is
            not an error in your code.
    """
    raise NotImplementedError


# --- group three: the material, and what the suite can resolve ----------------


def misalignment(asked: int, kept: int) -> Misalignment:
    """Price a positional reading that lost grades to a parse failure.

    The cost of a dropped grade is not the grade. A list that is shorter than
    the item set has every grade after the gap sitting against the item before
    the one it belongs to, and the harness recorded which grades it kept rather
    than which items they were for.

    With exactly one gap, ``hypotheses`` is ``asked`` and
    ``expected_misaligned`` is ``(asked - 1) / 2`` -- half the set. With none,
    ``hypotheses`` is 1 and nothing is misaligned. With more than one, the
    enumeration is not worth doing at this size: report ``hypotheses`` as ``-1``
    and ``expected_misaligned`` as ``float(asked - 1)``.

    Round ``expected_misaligned`` to four places.

    Raises:
        ValueError: More grades were kept than were asked for.
    """
    raise NotImplementedError


def containment(text: str, pool: set[tuple[str, ...]], n: int) -> Overlap:
    """Measure one text against a corpus's ``n``-grams.

    ``testable`` is False when the text is shorter than ``n`` tokens, so it has
    no gram to check. **That is not a negative.** Every implementation of this
    check reads the resulting zero as *clean*, and on this part's own frozen
    eval set forty-three of fifty questions are below the published length.

    Raises:
        ValueError: ``n`` below one.
    """
    raise NotImplementedError


def leak_scopes(
    item: LeakItem, pools: Mapping[int, set[tuple[str, ...]]], n: int
) -> tuple[str, ...]:
    """Which of ``SCOPES`` flag this item, in the order ``SCOPES`` names them.

    A scope flags the item when the text for that scope is testable at ``n`` and
    shares at least one gram with the pool. ``"prompt"`` is the question,
    ``"answer"`` is the gold, ``"both"`` is the two joined by a single space.

    The scope is the axis nobody names, and it is where the leak lives: a
    benchmark generated from documentation is answer-side contaminated by
    construction, and every published script checks the prompt.

    Raises:
        KeyError: ``pools`` has no entry for ``n``.
    """
    raise NotImplementedError


def smallest_detectable(cases: int, *, alpha: float = 0.05) -> Floor:
    """The floor under every paired comparison, before any data.

    ``discordant_needed`` is the smallest ``k`` for which ``mcnemar_exact(0, k)``
    is at or below ``alpha`` -- the number of items that must change hands, with
    none going the other way, before a difference can clear the bar.
    ``detectable`` is that count over ``cases``, rounded to four places.
    ``reachable`` is whether the suite has that many items at all.

    **It does not move with the number of items.** At the conventional level it
    is six, whether the suite has thirty items or ten thousand, so a forty-item
    suite cannot show a difference smaller than fifteen per cent of itself
    however carefully it is run.

    Raises:
        ValueError: Fewer than one case, or ``alpha`` outside ``(0, 1)``.
    """
    raise NotImplementedError


def inflation(leaked: Sequence[bool], clean: Sequence[bool], *, alpha: float = 0.05) -> Inflation:
    """Compare two surfaces of the same facts, paired.

    ``leaked[i]`` and ``clean[i]`` are the same fact asked two ways, so the
    comparison is paired and the unit that varies is the fact. ``discordant`` is
    how many facts the two surfaces disagreed on, in either direction --
    the only items that carry information about the difference.
    ``resolvable`` is whether that count reaches the floor from
    :func:`smallest_detectable`.

    Comparing contaminated items against *other* items measures the items.
    Comparing two surfaces of the same fact, from the same document, differing
    only in wording, measures the leak.

    Raises:
        ValueError: Unequal lengths, or nothing to compare.
    """
    raise NotImplementedError
