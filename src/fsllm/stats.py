"""The two tests that stop a bake-off reporting noise as a winner.

Part 03 built these against a prompt comparison and they are promoted to the
library here, because Part 07 needs exactly the same discipline against a
retrieval comparison and re-deriving statistics per part is how a curriculum
ends up with three subtly different bootstraps.

Both take **paired** measurements: the same case measured under two arms. That
is not a detail. Two retrieval arms answer the *same fifty questions*, so the
question is the unit that varies when you imagine having drawn a different eval
set, and a test that treats the two arms as independent samples is answering a
question nobody asked.

The rule this exists to enforce: **a difference without an interval is not a
result.** On fifty questions, a five-point gap in recall is well inside the
noise, and a bake-off that reports "structural wins" without saying so has
picked a winner by coin toss and written it down as a finding.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Comparison:
    """One arm against another, with the uncertainty attached.

    Attributes:
        baseline: Name of the arm being compared against.
        candidate: Name of the arm under test.
        delta: Mean of ``candidate - baseline`` per case.
        low: Lower bound of the confidence interval on ``delta``.
        high: Upper bound.
        p_value: Two-sided exact McNemar p-value, when the measurements are
            binary. ``None`` when they are not.
        cases: How many paired cases went in.
    """

    baseline: str
    candidate: str
    delta: float
    low: float
    high: float
    p_value: float | None
    cases: int

    @property
    def significant(self) -> bool:
        """Whether the interval excludes zero.

        Deliberately *not* a p-value threshold. The interval says how big the
        difference might be, which is the question a person choosing a chunker
        actually has; a p-value only says whether zero is implausible.
        """
        return self.low > 0.0 or self.high < 0.0

    def summarise(self) -> str:
        verdict = "significant" if self.significant else "inside the noise"
        tail = f" p={self.p_value:.3f}" if self.p_value is not None else ""
        return (
            f"{self.candidate} - {self.baseline}: {self.delta:+.3f} "
            f"[{self.low:+.3f}, {self.high:+.3f}] {verdict}{tail}"
        )


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for ``b`` and ``c`` discordant pairs.

    Under the null the candidate is neither better nor worse, so each
    disagreement is a fair coin: given ``n = b + c`` discordant pairs, the number
    falling each way is Binomial(n, 0.5), and the p-value is twice the smaller
    tail.

    ``n`` is the number of **disagreements**, never the number of cases. A
    version that uses the case count is testing a hypothesis nobody asked about
    and will call almost anything significant.

    Returns:
        A p-value in ``(0, 1]``. Exactly ``1.0`` when there is nothing to test.

    Raises:
        ValueError: A count is negative.
    """
    if b < 0 or c < 0:
        raise ValueError("discordant counts cannot be negative")
    total = b + c
    if total == 0:
        return 1.0
    smaller = min(b, c)
    tail = sum(math.comb(total, k) for k in range(smaller + 1)) / (2**total)
    return float(min(1.0, 2.0 * tail))


def bootstrap_delta_ci(
    deltas: Sequence[float],
    *,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile confidence interval for the mean per-case delta.

    Resample **cases**, with replacement, carrying each case's two measurements
    together -- which is what ``deltas`` already does by being a per-case
    difference. Resampling the two arms' scores independently would destroy the
    pairing and widen the interval to describe an experiment nobody ran.

    Args:
        deltas: ``candidate - baseline``, one per case.
        n_resamples: Bootstrap draws. Ten thousand is enough for three decimals.
        confidence: Interval width.
        seed: Fixed, so a report is reproducible. A bootstrap with a random seed
            makes two runs of the same analysis disagree in the third decimal
            and somebody eventually reruns until it says what they wanted.

    Returns:
        ``(low, high)`` for the mean delta.

    Raises:
        ValueError: ``deltas`` is empty.
    """
    if not deltas:
        raise ValueError("no paired cases to resample")
    rng = random.Random(seed)
    count = len(deltas)
    means = sorted(
        sum(deltas[rng.randrange(count)] for _ in range(count)) / count for _ in range(n_resamples)
    )
    alpha = 1.0 - confidence
    low = means[math.floor(alpha / 2 * n_resamples)]
    high = means[min(n_resamples - 1, math.ceil((1 - alpha / 2) * n_resamples) - 1)]
    return low, high


def discordant(baseline: Sequence[float], candidate: Sequence[float]) -> tuple[int, int]:
    """Count the pairs where exactly one arm succeeded.

    Only meaningful when the measurements are binary. Returns
    ``(baseline_only, candidate_only)`` -- McNemar's ``b`` and ``c``.
    """
    if len(baseline) != len(candidate):
        raise ValueError("paired measurements must be the same length")
    b = sum(1 for x, y in zip(baseline, candidate, strict=True) if x > 0.5 >= y)
    c = sum(1 for x, y in zip(baseline, candidate, strict=True) if y > 0.5 >= x)
    return b, c


def compare(
    baseline_name: str,
    baseline: Sequence[float],
    candidate_name: str,
    candidate: Sequence[float],
    *,
    binary: bool = False,
    seed: int = 0,
) -> Comparison:
    """One arm against another, paired, with an interval and a p-value.

    Args:
        baseline_name: Appears in the report.
        baseline: Per-case scores for the baseline arm.
        candidate_name: Appears in the report.
        candidate: Per-case scores for the candidate arm, same order.
        binary: The scores are 0/1, so McNemar applies as well as the bootstrap.
        seed: Passed to the bootstrap.

    Raises:
        ValueError: The two sequences differ in length.
    """
    if len(baseline) != len(candidate):
        raise ValueError(
            f"{candidate_name} has {len(candidate)} cases and {baseline_name} has "
            f"{len(baseline)}; a paired comparison needs the same questions in the "
            "same order, which is what freezing the eval set is for"
        )
    deltas = [y - x for x, y in zip(baseline, candidate, strict=True)]
    low, high = bootstrap_delta_ci(deltas, seed=seed)
    p_value = mcnemar_exact(*discordant(baseline, candidate)) if binary else None
    return Comparison(
        baseline=baseline_name,
        candidate=candidate_name,
        delta=round(sum(deltas) / len(deltas), 6),
        low=round(low, 6),
        high=round(high, 6),
        p_value=p_value,
        cases=len(deltas),
    )


# --- agreement ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Agreement:
    """How much two assessors agree, above what chance would give them.

    Part 03 built this against two people labelling prompts; Part 11 needs it
    against a model labelling answers, which is the same question with higher
    stakes. **Report it instead of accuracy whenever the labels are skewed.**
    On a set where 80% of answers are good, an assessor that says "good" every
    time scores 0.80 accuracy and a kappa of exactly zero, and only one of
    those two numbers has noticed that it learned nothing.

    Attributes:
        observed: Share of cases the two assessors labelled the same way.
        expected: Share they would agree on by chance, from their own marginal
            rates. An assessor that uses one label often agrees by accident
            often, and this is the correction for it.
        kappa: ``(observed - expected) / (1 - expected)``. One is perfect
            agreement; zero is chance; negative is worse than chance, which
            happens and is worth seeing rather than clipping away.
        cases: How many pairs went in.
        weighted: Whether disagreements were weighted by how far apart the two
            labels are.
    """

    observed: float
    expected: float
    kappa: float
    cases: int
    weighted: bool = False

    def summarise(self) -> str:
        kind = "linear-weighted" if self.weighted else "unweighted"
        return (
            f"{kind} kappa {self.kappa:+.3f} "
            f"(observed {self.observed:.3f}, chance {self.expected:.3f}, n={self.cases})"
        )


def cohen_kappa(a: Sequence[int], b: Sequence[int], *, weighted: bool = False) -> Agreement:
    """Chance-corrected agreement between two assessors on the same cases.

    Args:
        a: One assessor's labels.
        b: The other's, same cases in the same order.
        weighted: Use linear weights, so labelling a 2 as a 1 costs less than
            labelling it a 0. **Use this whenever the scale is ordinal** -- a
            correctness rating of wrong/partial/right is ordinal, and the
            unweighted form treats a near miss and a reversal as the same
            error, which understates a usable judge and flatters a random one.

    Raises:
        ValueError: The two sequences differ in length, or are empty.
    """
    if len(a) != len(b):
        raise ValueError(
            f"agreement needs the same cases in the same order; got {len(a)} and {len(b)}"
        )
    if not a:
        raise ValueError("no cases to compare")
    labels = sorted(set(a) | set(b))
    spread = (max(labels) - min(labels)) or 1

    def distance(x: int, y: int) -> float:
        return abs(x - y) / spread if weighted else (0.0 if x == y else 1.0)

    count = len(a)
    disagreement = sum(distance(x, y) for x, y in zip(a, b, strict=True)) / count
    left = {label: sum(1 for x in a if x == label) / count for label in labels}
    right = {label: sum(1 for y in b if y == label) / count for label in labels}
    chance = sum(left[x] * right[y] * distance(x, y) for x in labels for y in labels)
    observed = 1.0 - disagreement
    expected = 1.0 - chance
    kappa = 0.0 if chance == 0.0 else 1.0 - disagreement / chance
    return Agreement(
        observed=round(observed, 6),
        expected=round(expected, 6),
        kappa=round(kappa, 6),
        cases=count,
        weighted=weighted,
    )


__all__ = [
    "Agreement",
    "Comparison",
    "bootstrap_delta_ci",
    "cohen_kappa",
    "compare",
    "discordant",
    "mcnemar_exact",
]
