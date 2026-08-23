"""Exercise 03 — prove it or drop it. Edit this file.

You have an eval log: 30 routing cases, two system prompts, five repeats each.
One pass over it shows 73.3% for the old prompt and 93.3% for the new one, and
somebody is about to put that twenty-point improvement in a changelog.

Your job is the arithmetic that decides whether they may.

Nothing here calls a model. Every function is pure -- a log in, a number out --
which is why the grader runs offline in milliseconds and gives the same verdict
on every machine. It is also why these functions are worth writing carefully:
they are the part of an eval that people skip, and skipping them is how a team
spends a quarter tuning noise.

Run `make grade PART=part-03-empirical-prompting` to see how you are doing.
"""

from __future__ import annotations

import math
import random

from fixtures import Outcome, PairedCase, UnpairedEval

__all__ = [
    "Outcome",
    "PairedCase",
    "UnpairedEval",
    "bootstrap_delta_ci",
    "cohens_kappa",
    "discordant_counts",
    "mcnemar_exact",
    "paired_cases",
    "power_at",
    "success_rates",
]


# --- your work --------------------------------------------------------------


def success_rates(outcomes: list[Outcome], *, variant: str) -> dict[str, tuple[float, int]]:
    """Per-case success rate and repeat count, for one prompt variant.

    Args:
        outcomes: The whole log. Outcomes for other variants are ignored.
        variant: Which prompt to score, e.g. ``"sp-001"``.

    Returns:
        ``{case_id: (rate, repeats)}`` -- the fraction of that case's repeats
        the variant got right, and how many repeats there were.

    Raises:
        UnpairedEval: The same ``(case_id, repeat)`` appears twice for this
            variant. Two logs were concatenated, and left alone the duplicate
            silently doubles that case's weight in every number downstream.
    """
    raise NotImplementedError


def paired_cases(outcomes: list[Outcome], *, baseline: str, candidate: str) -> list[PairedCase]:
    """Pair the two runs case by case, refusing anything that is not paired.

    Both prompts saw the same messages, so the comparison is *paired* and the
    case is the unit of analysis. Everything downstream depends on that holding,
    and this is the only function positioned to check it.

    Args:
        outcomes: The whole log.
        baseline: The variant being compared against.
        candidate: The variant hoping to replace it.

    Returns:
        One :class:`PairedCase` per case, sorted by ``case_id``.

    Raises:
        UnpairedEval: Either variant has no outcomes at all; a case is scored
            under only one variant; or the two variants used a different number
            of repeats for the same case.

    Note:
        The missing-case check is the one that matters most in practice. Calls
        fail -- malformed JSON, a timeout, a rate limit that exhausts the retry
        ladder -- and the case they failed on quietly leaves the candidate's
        denominator. Since the calls that fail are disproportionately the hard
        ones, that alone manufactures an improvement. Refuse, do not repair: you
        cannot know whether the missing case would have passed.
    """
    raise NotImplementedError


def discordant_counts(pairs: list[PairedCase], *, threshold: float = 0.5) -> tuple[int, int]:
    """Count the cases the two prompts disagree about.

    A case counts as correct for a variant when its success rate is **strictly
    above** ``threshold`` -- a majority of its repeats.

    Args:
        pairs: Output of :func:`paired_cases`.
        threshold: Majority bar. With an even repeat count a case can tie at
            exactly this value, in which case it counts as wrong.

    Returns:
        ``(b, c)`` where ``b`` is the number of cases only the *baseline* gets
        right and ``c`` the number only the *candidate* gets right.

    Note:
        Cases both prompts get right, and cases both get wrong, are discarded.
        They carry no information about which prompt is better -- that is the
        insight McNemar's test is built on, and the reason a 30-case eval has
        far less evidence in it than 30 suggests.
    """
    raise NotImplementedError


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for ``b`` and ``c`` discordant pairs.

    Under the null hypothesis the candidate is neither better nor worse, so each
    disagreement is a fair coin: given ``n = b + c`` disagreements, the number
    landing each way is Binomial(n, 0.5). The p-value is twice the smaller tail
    -- the probability of a split at least this lopsided, in either direction.

    Args:
        b: Cases only the baseline gets right.
        c: Cases only the candidate gets right.

    Returns:
        A p-value in ``(0, 1]``, capped at 1.0. Exactly ``1.0`` when ``b`` and
        ``c`` are both zero, because there is nothing to test.

    Raises:
        ValueError: Either count is negative.

    Note:
        ``n`` is the number of **disagreements**, never the number of cases. An
        implementation that reaches for the case count is testing a hypothesis
        nobody asked about, and will call almost anything significant.
        ``math.comb`` is in the standard library; you do not need scipy.
    """
    raise NotImplementedError


def bootstrap_delta_ci(
    pairs: list[PairedCase],
    *,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile confidence interval for the mean per-case delta.

    Draw ``len(pairs)`` **cases** with replacement, take the mean of their
    deltas, repeat ``n_resamples`` times, and report the middle ``confidence``
    of the resulting distribution.

    Args:
        pairs: Output of :func:`paired_cases`.
        n_resamples: How many bootstrap replicates to draw.
        confidence: Interval width, e.g. ``0.95``.
        seed: Seeds a :class:`random.Random` so the answer is reproducible.

    Returns:
        ``(low, high)`` for the mean of ``candidate_rate - baseline_rate``.

    Raises:
        ValueError: ``pairs`` is empty.

    Note:
        Resample the **case**, carrying both of its rates together. That is what
        keeps the comparison paired: the two prompts saw the same messages, so
        the case is what would have been different had you drawn a different
        eval set. Resampling the 300 individual calls instead -- 150 from one
        arm, 150 from the other, shuffled independently -- answers a question
        about two unrelated experiments, and answers it with the wrong width.

        Use ``random.Random(seed)`` rather than the module-level functions, so
        two graders on two machines agree.
    """
    raise NotImplementedError


def cohens_kappa(labels_a: list[str], labels_b: list[str]) -> float:
    """Chance-corrected agreement between two annotators.

    ``kappa = (observed - expected) / (1 - expected)``, where ``observed`` is
    the fraction of items the two annotators labelled identically and
    ``expected`` is the fraction they would match on by chance given each
    annotator's own label frequencies:

        expected = sum over labels L of  P_a(L) * P_b(L)

    Args:
        labels_a: One annotator's labels, in item order.
        labels_b: The other's, same items, same order.

    Returns:
        ``1.0`` for perfect agreement, ``0.0`` for chance, negative for worse
        than chance. Return ``1.0`` when ``expected`` reaches 1.0 -- every item
        carries the same label under both annotators, so kappa is a zero divided
        by a zero and there is no disagreement to correct for.

    Raises:
        ValueError: The two lists differ in length, or are empty.

    Note:
        Raw agreement flatters itself whenever one label dominates. Two
        reviewers who each answer "acceptable" nine times in ten agree 82% of
        the time by arithmetic alone, before either of them reads anything.
        Kappa subtracts that floor, and it is the number to report.
    """
    raise NotImplementedError


def power_at(
    n_cases: int,
    *,
    p_improved: float,
    p_regressed: float,
    alpha: float = 0.05,
    trials: int = 2_000,
    seed: int = 0,
) -> float:
    """Simulate how often an eval of this size would notice a real improvement.

    For each of ``trials`` simulated evals, draw ``n_cases`` cases. Each case is
    one of three things: improved by the candidate with probability
    ``p_improved``, broken by it with probability ``p_regressed``, or unaffected
    otherwise. Count the improvements and regressions, run :func:`mcnemar_exact`
    on them, and record whether it clears ``alpha``.

    Args:
        n_cases: Size of the simulated eval.
        p_improved: True fraction of cases the candidate fixes.
        p_regressed: True fraction it breaks.
        alpha: Significance threshold.
        trials: Simulated evals to run. More is smoother, not more correct.
        seed: Seeds a :class:`random.Random`.

    Returns:
        The fraction of simulated evals reaching ``p < alpha`` -- the test's
        *power* against that effect at that size.

    Raises:
        ValueError: A probability is negative, or the two sum above 1.

    Note:
        This is the function that decides an eval budget, and it is why 30 cases
        is a number to be talked out of. Run it before you commission the
        labelling, not after the result disappoints you.
    """
    raise NotImplementedError


# --- provided ---------------------------------------------------------------


def mean_delta(pairs: list[PairedCase]) -> float:
    """Mean of ``candidate_rate - baseline_rate`` across cases. The point estimate."""
    return sum(p.delta for p in pairs) / len(pairs)


def report(pairs: list[PairedCase], *, alpha: float = 0.05) -> str:
    """One line fit for a changelog. Provided -- it just calls your functions."""
    b, c = discordant_counts(pairs)
    p_value = mcnemar_exact(b, c)
    low, high = bootstrap_delta_ci(pairs)
    established = p_value < alpha and low > 0.0
    return (
        f"{mean_delta(pairs):+.1%} "
        f"(95% CI [{low:+.1%}, {high:+.1%}], b={b} c={c}, p={p_value:.3f}) "
        f"-- {'ESTABLISHED' if established else 'NOT ESTABLISHED'} "
        f"on {len(pairs)} cases x {pairs[0].repeats}"
    )


# Unused imports are load-bearing for the stubs above: `math.comb` is what
# mcnemar_exact needs and `random.Random` is what the two simulations need.
_HINTS = (math.comb, random.Random)
