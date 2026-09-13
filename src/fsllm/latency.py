"""Latency as a distribution, not a number.

Every service-level objective in the audited pool is written in percentiles --
*"under two seconds to first token, under ten seconds total"* -- and every piece
of code that measures anything reports a **mean**. The reference monitoring
module for this part is four lines of SQL ending ``AVG(response_time)``, and the
mean is the one statistic that cannot express a tail.

That is not the interesting half. The interesting half is that the percentile
people reach for instead is usually not measurable on the sample they have, and
nothing tells them:

* **A p95 needs twenty samples.** Under the nearest-rank definition the p95 of
  *n* observations is the ``ceil(0.95n)``-th smallest, and for every ``n < 20``
  that index *is* ``n`` -- so the "p95" is the maximum, the p99 is the same
  maximum, and the number has one observation behind it.
  :func:`resolvable` says so before you publish it.
* **Nine textbook definitions disagree**, and they disagree most where the
  sample is smallest -- exactly where people reach for a percentile to
  summarise a handful of runs. :func:`estimator_spread` prints the span so the
  choice is made rather than inherited from whichever library was imported.
* **Percentiles do not average.** Two shards each reporting a p95 cannot be
  combined by averaging the two p95s, and the error is not small.
  :func:`pool` computes both and reports the gap.
* **A latency table populated only on success has its tail cut off by
  construction.** The request that timed out after sixty seconds is not in the
  table, so the p99 excludes precisely the worst requests.
  :func:`censored` puts them back -- and it needs no estimate, because a
  request that hit a sixty-second timeout took sixty seconds.

The second half of the module is the decomposition. A model call is a queue, a
**prefill** over the prompt and a **decode** over the reply, and those three
scale with completely different things. It matters because the cost technique
this curriculum has taught since Part 05 -- prompt caching -- only removes
prefill. :func:`cache_saving` prices what that does to the clock, and the answer
is that a cache which halves the bill moves the *total* by a few per cent and
time-to-first-token by most of what it removed. Everybody quotes the money and
implies the clock.

Which brings the last instrument. :func:`absent` asks which of these numbers the
records this repository already produces can actually give you. Written for Part
27, the answer for ``ttft`` was **none** -- no field for it in
:class:`fsllm.types.Completion`, in :class:`fsllm.agent.ToolResult`, or in any of
the forty-one repositories. The number that decides whether a chat feels fast was
the one nobody recorded. Part 31 streamed the harness and added
``Completion.first_text_s``, which is the move from ``none`` to ``record`` that
:func:`absent` computes rather than asserts.

Authored here. Nothing in this module reaches a network, a clock or a model:
every function takes the durations it works on as an argument.
"""

from __future__ import annotations

import json
import math
import pathlib
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

# --- quantiles -----------------------------------------------------------------

METHODS = ("nearest-rank", "linear", "lower", "higher", "midpoint")
"""The five estimators this module implements, of the nine Hyndman and Fan enumerate.

``"nearest-rank"`` is the one every service-level objective is written in and the
only one that always returns an **observed** value: the p95 is a request that
really happened. ``"linear"`` is R-7, which is what ``numpy.percentile`` and
``statistics.quantiles`` give you by default, and it interpolates -- so the
number it reports may be a latency nothing ever took.
"""

DEFAULT_METHOD = "nearest-rank"

REPORTED = (0.50, 0.90, 0.95, 0.99)
"""The quantiles :class:`Summary` carries. The mean is beside them, never instead."""


def _sorted(values: Sequence[float]) -> list[float]:
    if not values:
        raise ValueError("a quantile of nothing is not a number; pass at least one observation")
    return sorted(float(v) for v in values)


def rank_of(n: int, q: float, *, method: str = DEFAULT_METHOD) -> int:
    """The 1-based index into the sorted sample that a quantile reads.

    Only meaningful for the order-statistic methods. ``"linear"`` and
    ``"midpoint"`` land between two observations, so this returns the **upper**
    of the two they read -- which is what you want when the question is *how
    many observations sit above this number*.

    Args:
        n: Sample size.
        q: Quantile in ``[0, 1]``.
        method: One of :data:`METHODS`.

    Raises:
        ValueError: ``n`` is not positive, ``q`` is outside ``[0, 1]``, or the
            method is unknown.
    """
    if n <= 0:
        raise ValueError(f"a sample of {n} has no order statistics")
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q must be in [0, 1], got {q}")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if method == "nearest-rank":
        return min(n, max(1, math.ceil(q * n)))
    position = (n - 1) * q
    low = math.floor(position)
    if method == "lower" or not position % 1:
        return low + 1
    return min(n, low + 2)


def quantile(values: Sequence[float], q: float, *, method: str = DEFAULT_METHOD) -> float:
    """One quantile of a sample, by an estimator you have to name.

    Args:
        values: Observations. Order does not matter; they are sorted here.
        q: Quantile in ``[0, 1]``.
        method: One of :data:`METHODS`. The default is nearest-rank because an
            objective written as *"p95 under two seconds"* is a statement about
            a request that happened, and interpolation invents one that did not.

    Raises:
        ValueError: Empty sample, ``q`` outside ``[0, 1]``, or unknown method.
    """
    ordered = _sorted(values)
    n = len(ordered)
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q must be in [0, 1], got {q}")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if method == "nearest-rank":
        return ordered[rank_of(n, q, method=method) - 1]
    position = (n - 1) * q
    low = math.floor(position)
    fraction = position - low
    if not fraction:
        # An exact position is an observation, and every method agrees there.
        return ordered[low]
    high = low + 1
    if method == "lower":
        return ordered[low]
    if method == "higher":
        return ordered[high]
    if method == "midpoint":
        return (ordered[low] + ordered[high]) / 2.0
    return ordered[low] + (ordered[high] - ordered[low]) * fraction


@dataclass(frozen=True, slots=True)
class Resolution:
    """Whether a sample is large enough to express the quantile asked of it.

    Attributes:
        q: The quantile requested.
        n: How many observations there are.
        rank: The 1-based order statistic nearest-rank reads.
        above: How many observations sit at or above that rank. **One** means
            the quantile is a single measurement wearing a statistic's name.
        degenerate: ``rank == n`` -- the quantile *is* the maximum, so it is
            equal to every higher quantile and moves with the single worst run.
        needed: The smallest ``n`` at which this quantile stops being the
            maximum. 20 for a p95, 100 for a p99, and it does not depend on how
            fast anything is.
    """

    q: float
    n: int
    rank: int
    above: int
    degenerate: bool
    needed: int

    def describe(self) -> str:
        verdict = (
            f"IS the maximum ({self.above} observation above it)"
            if self.degenerate
            else f"{self.above} observations at or above it"
        )
        return (
            f"p{self.q * 100:g} of n={self.n} reads rank {self.rank}: {verdict}; "
            f"needs n>={self.needed}"
        )


def smallest_n(q: float) -> int:
    """The smallest sample in which a nearest-rank quantile is not the maximum.

    ``ceil(q*n) < n``. Twenty for a p95, a hundred for a p99, ten for a p90 --
    a floor set by arithmetic, the way :func:`fsllm.instrument.detectable` sets
    one for a paired comparison. It does not move with how fast the service is
    and no amount of care in the harness lowers it.
    """
    if not 0.0 <= q < 1.0:
        raise ValueError(f"q must be in [0, 1), got {q}")
    if q <= 0.0:
        return 1
    n = 1
    while math.ceil(q * n) >= n:
        n += 1
        if n > 1_000_000:  # pragma: no cover - defensive
            raise ValueError(f"no reachable sample size for q={q}")
    return n


def resolvable(q: float, n: int) -> Resolution:
    """Can a sample of ``n`` express the quantile ``q``?

    Publish this beside any percentile computed on fewer than a hundred runs.
    A p99 over twelve trials is the slowest of twelve trials.
    """
    rank = rank_of(n, q, method="nearest-rank")
    return Resolution(
        q=q,
        n=n,
        rank=rank,
        above=n - rank + 1,
        degenerate=rank >= n,
        needed=smallest_n(q),
    )


@dataclass(frozen=True, slots=True)
class Summary:
    """A latency sample, reported the way an objective is written.

    The mean is here because leaving it out would be a different kind of
    dishonesty -- but it is last, and :attr:`tail_ratio` is the column that says
    how far it is from the number the objective actually names.
    """

    n: int
    unit: str
    p50: float
    p90: float
    p95: float
    p99: float
    maximum: float
    minimum: float
    mean: float
    method: str = DEFAULT_METHOD

    @property
    def tail_ratio(self) -> float:
        """p95 over the mean. One means the distribution has no tail worth the name."""
        return self.p95 / self.mean if self.mean else 0.0

    def quantile(self, q: float) -> float:
        """One of the reported quantiles, by value."""
        table = {0.50: self.p50, 0.90: self.p90, 0.95: self.p95, 0.99: self.p99}
        if q not in table:
            raise KeyError(f"Summary carries {tuple(table)}, not {q}")
        return table[q]

    def describe(self) -> str:
        return (
            f"n={self.n:<5d} p50 {self.p50:>9.5g} p90 {self.p90:>9.5g} p95 {self.p95:>9.5g} "
            f"p99 {self.p99:>9.5g} max {self.maximum:>9.5g} mean {self.mean:>9.5g} {self.unit} "
            f"(p95/mean {self.tail_ratio:.2f})"
        )


def summarise(
    values: Sequence[float], *, unit: str = "ms", method: str = DEFAULT_METHOD
) -> Summary:
    """Summarise a sample. Raises on an empty one rather than reporting zeros."""
    ordered = _sorted(values)
    return Summary(
        n=len(ordered),
        unit=unit,
        p50=quantile(ordered, 0.50, method=method),
        p90=quantile(ordered, 0.90, method=method),
        p95=quantile(ordered, 0.95, method=method),
        p99=quantile(ordered, 0.99, method=method),
        maximum=ordered[-1],
        minimum=ordered[0],
        mean=statistics.fmean(ordered),
        method=method,
    )


@dataclass(frozen=True, slots=True)
class Spread:
    """How much the choice of estimator moves one quantile.

    Attributes:
        q: The quantile.
        n: Sample size.
        by_method: Every value in :data:`METHODS`, keyed by name.
        low: The smallest.
        high: The largest.
        span: ``high - low``.
        span_share: ``span`` as a fraction of the nearest-rank value. On a
            large, dense sample this is a rounding error. On a small one it is
            the difference between meeting an objective and missing it.
    """

    q: float
    n: int
    by_method: Mapping[str, float]
    low: float
    high: float
    span: float
    span_share: float

    def describe(self) -> str:
        pairs = "  ".join(f"{name} {value:.4g}" for name, value in self.by_method.items())
        return (
            f"p{self.q * 100:g} n={self.n}: {pairs}  -> span {self.span:.4g} "
            f"({self.span_share:.1%} of nearest-rank)"
        )


def estimator_spread(values: Sequence[float], q: float) -> Spread:
    """Compute one quantile every way this module knows and report the disagreement.

    The point is not that one method is right. It is that a number quoted
    without its method is not reproducible, and the size of the ambiguity is a
    property of the sample rather than of the service.
    """
    ordered = _sorted(values)
    by_method = {method: quantile(ordered, q, method=method) for method in METHODS}
    values_seen = list(by_method.values())
    low, high = min(values_seen), max(values_seen)
    reference = by_method["nearest-rank"]
    return Spread(
        q=q,
        n=len(ordered),
        by_method=by_method,
        low=low,
        high=high,
        span=high - low,
        span_share=(high - low) / reference if reference else 0.0,
    )


# --- the percentile you cannot average -----------------------------------------


@dataclass(frozen=True, slots=True)
class Pooled:
    """What happens when two shards' percentiles are averaged instead of pooled.

    Attributes:
        q: The quantile.
        per_shard: Each shard's own value.
        weights: How many observations each shard contributed.
        naive: The plain mean of the shards' values -- what a dashboard that
            aggregates pre-computed percentiles reports.
        weighted: The observation-weighted mean of them, which is the fix people
            reach for second and which is also wrong.
        pooled: The quantile of every observation together. The right answer.
        error: ``naive - pooled``.
        relative_error: ``error`` over ``pooled``.
    """

    q: float
    per_shard: tuple[float, ...]
    weights: tuple[int, ...]
    naive: float
    weighted: float
    pooled: float
    error: float
    relative_error: float

    @property
    def misleading(self) -> bool:
        """Whether the naive answer is out by more than one per cent of the truth."""
        return abs(self.relative_error) > 0.01

    def describe(self) -> str:
        shards = ", ".join(f"{v:.4g}" for v in self.per_shard)
        return (
            f"p{self.q * 100:g}: shards [{shards}] -> mean {self.naive:.4g}, "
            f"weighted {self.weighted:.4g}, pooled {self.pooled:.4g} "
            f"({self.relative_error:+.1%})"
        )


def pool(shards: Sequence[Sequence[float]], q: float, *, method: str = DEFAULT_METHOD) -> Pooled:
    """Pool several samples and price the shortcut everybody takes instead.

    A percentile is not a mean, so it does not distribute over a union. Two
    workers, two p95s, and the dashboard shows their average: that number is not
    the p95 of the traffic and can sit on either side of it. Averaging is exact
    only when the shards are identical, which is the case nobody has.

    Args:
        shards: One sequence of observations per shard. Empty shards are
            refused rather than skipped, because a shard that reported nothing
            is a shard whose traffic is missing from the pooled answer too.
        q: The quantile.
        method: Passed through to :func:`quantile`, identically for every shard
            and for the pool -- so the gap this reports is the pooling, not the
            estimator.
    """
    if len(shards) < 2:
        raise ValueError("pooling needs at least two shards; one shard is its own answer")
    for index, shard in enumerate(shards):
        if not shard:
            raise ValueError(f"shard {index} is empty; a shard with no observations has no p{q}")
    per_shard = tuple(quantile(shard, q, method=method) for shard in shards)
    weights = tuple(len(shard) for shard in shards)
    everything = [value for shard in shards for value in shard]
    pooled = quantile(everything, q, method=method)
    naive = statistics.fmean(per_shard)
    weighted = sum(v * w for v, w in zip(per_shard, weights, strict=True)) / sum(weights)
    return Pooled(
        q=q,
        per_shard=per_shard,
        weights=weights,
        naive=naive,
        weighted=weighted,
        pooled=pooled,
        error=naive - pooled,
        relative_error=(naive - pooled) / pooled if pooled else 0.0,
    )


# --- the tail you deleted -------------------------------------------------------

OUTCOMES = ("ok", "error", "timeout")
"""What an attempt did. The last two are the ones a success-only table drops."""


@dataclass(frozen=True, slots=True)
class Attempt:
    """One request, including the ones that did not come back.

    Attributes:
        duration_ms: How long it took. For a timeout this is the timeout itself,
            which is a **measurement** and not an estimate -- the request really
            did occupy that much wall clock before it was abandoned.
        outcome: One of :data:`OUTCOMES`.
        label: Optional tag, used only in reports.
    """

    duration_ms: float
    outcome: str = "ok"
    label: str = ""

    def __post_init__(self) -> None:
        if self.outcome not in OUTCOMES:
            raise ValueError(f"outcome must be one of {OUTCOMES}, got {self.outcome!r}")

    @property
    def succeeded(self) -> bool:
        return self.outcome == "ok"


@dataclass(frozen=True, slots=True)
class Censoring:
    """What a success-only latency table hides, and what putting it back does.

    Attributes:
        attempts: Total requests made.
        kept: How many a success-only table would hold.
        dropped: How many it would not, by outcome.
        observed: The summary computed the way a success-only table computes it.
        complete: The same summary over every attempt.
        shift: ``complete`` minus ``observed``, per reported quantile.
    """

    attempts: int
    kept: int
    dropped: Mapping[str, int]
    observed: Summary
    complete: Summary
    shift: Mapping[float, float]

    @property
    def drop_rate(self) -> float:
        return (self.attempts - self.kept) / self.attempts if self.attempts else 0.0

    def describe(self) -> str:
        missing = ", ".join(f"{n} {name}" for name, n in self.dropped.items() if n)
        return (
            f"{self.kept}/{self.attempts} attempts survive the filter ({missing or 'none dropped'});"
            f" p95 {self.observed.p95:.4g} -> {self.complete.p95:.4g}, "
            f"p99 {self.observed.p99:.4g} -> {self.complete.p99:.4g}, "
            f"mean {self.observed.mean:.4g} -> {self.complete.mean:.4g}"
        )


def censored(attempts: Sequence[Attempt], *, unit: str = "ms") -> Censoring:
    """Price the filter that every monitoring table applies without saying so.

    A row is written when a request returns. A request that timed out does not
    return, so it is not a row, so it is not in the percentile -- and it is the
    slowest thing that happened. The correction needs no modelling: the timeout
    value *is* the duration.

    Raises:
        ValueError: There are no attempts, or none of them succeeded (in which
            case there is no success-only table to compare against).
    """
    if not attempts:
        raise ValueError("no attempts")
    kept = [a.duration_ms for a in attempts if a.succeeded]
    if not kept:
        raise ValueError("every attempt failed; there is no success-only summary to compare")
    observed = summarise(kept, unit=unit)
    complete = summarise([a.duration_ms for a in attempts], unit=unit)
    dropped = {name: sum(1 for a in attempts if a.outcome == name) for name in OUTCOMES[1:]}
    return Censoring(
        attempts=len(attempts),
        kept=len(kept),
        dropped=dropped,
        observed=observed,
        complete=complete,
        shift={q: complete.quantile(q) - observed.quantile(q) for q in REPORTED},
    )


# --- what a call is actually made of -------------------------------------------

PHASES = ("queue", "prefill", "decode")
"""The three things a model call spends time on, and they scale with different things.

``queue`` is admission and network and does not scale with anything you control.
``prefill`` is one batched pass over the prompt. ``decode`` is one sequential
pass per output token, which is why it is the slow one and why the ratio between
the two rates is large.
"""


@dataclass(frozen=True, slots=True)
class Speed:
    """A serving profile, in tokens per second.

    These are **parameters, not measurements**. Nothing in this repository can
    reach a model, and inventing a vendor's throughput would be worse than
    asking the caller for it. What the module publishes is a claim about the
    *ratio*: prefill is a batched matrix multiply over the whole prompt and
    decode is sequential and memory-bound, so ``prefill_tps`` runs from about ten
    to several hundred times ``decode_tps`` on any transformer serving stack.
    Every finding here is stated as a function of that ratio and swept over it.

    Attributes:
        prefill_tps: Prompt tokens processed per second.
        decode_tps: Output tokens generated per second.
        queue_ms: Fixed overhead before the first token of work.
        name: Label for reports.
    """

    prefill_tps: float
    decode_tps: float
    queue_ms: float = 0.0
    name: str = ""

    def __post_init__(self) -> None:
        if self.prefill_tps <= 0 or self.decode_tps <= 0:
            raise ValueError("both rates must be positive")
        if self.queue_ms < 0:
            raise ValueError("queue_ms cannot be negative")

    @property
    def ratio(self) -> float:
        """How many times faster prefill is than decode. The only number that matters."""
        return self.prefill_tps / self.decode_tps


@dataclass(frozen=True, slots=True)
class Decomposition:
    """One call's wall clock, split three ways.

    Attributes:
        queue_ms: Before any work.
        prefill_ms: Reading the prompt.
        decode_ms: Writing the reply.
        prompt_tokens: What was read.
        output_tokens: What was written.
    """

    queue_ms: float
    prefill_ms: float
    decode_ms: float
    prompt_tokens: int
    output_tokens: int

    @property
    def ttft_ms(self) -> float:
        """Time to first token: everything before generation starts."""
        return self.queue_ms + self.prefill_ms

    @property
    def total_ms(self) -> float:
        return self.queue_ms + self.prefill_ms + self.decode_ms

    @property
    def ttft_share(self) -> float:
        """What fraction of the wall clock happens before the user sees anything."""
        return self.ttft_ms / self.total_ms if self.total_ms else 0.0

    def describe(self) -> str:
        return (
            f"{self.prompt_tokens} in / {self.output_tokens} out: "
            f"queue {self.queue_ms:.0f} + prefill {self.prefill_ms:.0f} + "
            f"decode {self.decode_ms:.0f} = {self.total_ms:.0f} ms, "
            f"ttft {self.ttft_ms:.0f} ms ({self.ttft_share:.1%})"
        )


def decompose(prompt_tokens: int, output_tokens: int, *, speed: Speed) -> Decomposition:
    """Split a call's wall clock into queue, prefill and decode.

    Args:
        prompt_tokens: Everything sent, cached or not -- prefill still has to
            read what it does not have to compute, and :func:`cache_saving` is
            where the cached share is taken off.
        output_tokens: Tokens generated.
        speed: The serving profile.
    """
    if prompt_tokens < 0 or output_tokens < 0:
        raise ValueError("token counts cannot be negative")
    return Decomposition(
        queue_ms=speed.queue_ms,
        prefill_ms=1000.0 * prompt_tokens / speed.prefill_tps,
        decode_ms=1000.0 * output_tokens / speed.decode_tps,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
    )


@dataclass(frozen=True, slots=True)
class Saving:
    """What a prompt cache does to the clock, as against what it does to the bill.

    Attributes:
        read_share: The fraction of the prompt served from cache.
        cold: The call with no cache.
        warm: The same call with ``read_share`` of the prompt not re-computed.
        ttft_saved: Fraction of time-to-first-token removed.
        total_saved: Fraction of total wall clock removed.
    """

    read_share: float
    cold: Decomposition
    warm: Decomposition
    ttft_saved: float
    total_saved: float

    @property
    def lands_in_ttft(self) -> float:
        """Share of the wall-clock saving that a streaming client already hid.

        A streaming response shows the first token as soon as prefill ends, so
        the part of the saving that lands in ``ttft`` is the part the user
        notices and the part that lands in ``decode`` is zero. This is the
        fraction of the whole saving that is visible at all -- and it is
        ``1.0``, always, which is the finding: **prompt caching cannot make
        generation faster**, so on a long reply there is almost nothing for it
        to speed up.
        """
        removed = self.cold.total_ms - self.warm.total_ms
        if removed <= 0:
            return 0.0
        return (self.cold.ttft_ms - self.warm.ttft_ms) / removed

    def describe(self) -> str:
        return (
            f"{self.read_share:.0%} of the prompt cached: "
            f"ttft {self.cold.ttft_ms:.0f} -> {self.warm.ttft_ms:.0f} ms "
            f"({self.ttft_saved:.1%}), total {self.cold.total_ms:.0f} -> "
            f"{self.warm.total_ms:.0f} ms ({self.total_saved:.1%})"
        )


def cache_saving(
    prompt_tokens: int, output_tokens: int, *, speed: Speed, read_share: float
) -> Saving:
    """How much of the clock a prompt cache removes, against how much of the bill.

    A cache read skips the prefill computation for the cached prefix. It changes
    nothing about decode, because the reply still has to be generated a token at
    a time. So the saving is bounded by the prefill share of the call, and the
    prefill share falls as the reply gets longer.

    The consequence is the one nobody states: the same cache that takes a
    prompt-heavy classification call from 900 ms to 200 ms takes a
    thousand-token answer from 21 s to 20 s. The money moved identically in both
    cases. Quote the two separately.

    Args:
        prompt_tokens: Prompt size.
        output_tokens: Reply size.
        speed: Serving profile.
        read_share: Fraction of the prompt served from cache, in ``[0, 1]``.
    """
    if not 0.0 <= read_share <= 1.0:
        raise ValueError(f"read_share must be in [0, 1], got {read_share}")
    cold = decompose(prompt_tokens, output_tokens, speed=speed)
    fresh = round(prompt_tokens * (1.0 - read_share))
    warm = Decomposition(
        queue_ms=speed.queue_ms,
        prefill_ms=1000.0 * fresh / speed.prefill_tps,
        decode_ms=cold.decode_ms,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
    )
    return Saving(
        read_share=read_share,
        cold=cold,
        warm=warm,
        ttft_saved=(cold.ttft_ms - warm.ttft_ms) / cold.ttft_ms if cold.ttft_ms else 0.0,
        total_saved=(cold.total_ms - warm.total_ms) / cold.total_ms if cold.total_ms else 0.0,
    )


def break_even_output(prompt_tokens: int, *, speed: Speed, read_share: float, floor: float) -> int:
    """Reply length at which a cache's *total* latency saving falls below ``floor``.

    The question a product owner actually asks -- *"will users feel it?"* -- has
    an exact answer, and it is a length rather than a percentage. Above this
    many output tokens the cache is still halving the bill and is no longer
    visible on the clock.

    Returns:
        The smallest output length whose total saving is below ``floor``, or
        ``0`` when even a one-token reply is already below it.
    """
    if not 0.0 < floor < 1.0:
        raise ValueError(f"floor must be in (0, 1), got {floor}")
    if cache_saving(prompt_tokens, 0, speed=speed, read_share=read_share).total_saved < floor:
        return 0
    length = 1
    while cache_saving(prompt_tokens, length, speed=speed, read_share=read_share).total_saved >= (
        floor
    ):
        length *= 2
        if length > 10_000_000:  # pragma: no cover - defensive
            raise ValueError("no reachable output length")
    low, high = length // 2, length
    while low + 1 < high:
        mid = (low + high) // 2
        if (
            cache_saving(prompt_tokens, mid, speed=speed, read_share=read_share).total_saved
            >= floor
        ):
            low = mid
        else:
            high = mid
    return high


# --- objectives ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Budget:
    """A latency objective, and **which clock** it is written against.

    The field that the audited table leaves implicit is :attr:`metric`. *"Under
    two seconds"* is a completely different requirement depending on whether it
    means the first token or the last one, and a streaming client can meet the
    first while missing the second by a factor of five.

    Attributes:
        name: The request shape.
        metric: ``"ttft"`` or ``"total"``.
        p50_ms: The median objective, or ``None`` when the shape has none.
        p95_ms: The tail objective.
    """

    name: str
    metric: str
    p95_ms: float
    p50_ms: float | None = None

    def __post_init__(self) -> None:
        if self.metric not in ("ttft", "total"):
            raise ValueError(f"metric must be 'ttft' or 'total', got {self.metric!r}")
        if self.p50_ms is not None and self.p50_ms > self.p95_ms:
            raise ValueError("a p50 objective above the p95 objective is not an objective")


BUDGETS: Mapping[str, Budget] = {
    "interactive": Budget("interactive", "ttft", p95_ms=2_000.0, p50_ms=1_000.0),
    "interactive-total": Budget("interactive-total", "total", p95_ms=10_000.0),
    "task-step": Budget("task-step", "total", p95_ms=120_000.0, p50_ms=30_000.0),
    "background": Budget("background", "total", p95_ms=300_000.0),
}
"""The audited chapter's table, with the missing column filled in.

``interactive`` is *"under two seconds to first token"* and ``interactive-total``
is *"under ten seconds total"*; the source writes them as one row, and they are
two objectives against two different clocks that a single measurement cannot
check.
"""


@dataclass(frozen=True, slots=True)
class Verdict:
    """Whether a sample meets an objective, and by how much.

    Attributes:
        budget: The objective.
        summary: What was measured.
        p95_headroom_ms: Objective minus observed. Negative means a breach.
        meets: Whether every stated quantile is inside the objective.
        resolution: Whether the sample was even large enough to say.
    """

    budget: Budget
    summary: Summary
    p95_headroom_ms: float
    p50_headroom_ms: float | None
    meets: bool
    resolution: Resolution

    @property
    def decidable(self) -> bool:
        """A verdict from a sample whose p95 is its maximum is a verdict about one request."""
        return not self.resolution.degenerate

    def describe(self) -> str:
        state = "meets" if self.meets else "BREACHES"
        caveat = "" if self.decidable else "  [n too small: p95 is the maximum]"
        return (
            f"{self.budget.name:<18s} {self.budget.metric:<5s} "
            f"p95 {self.summary.p95:>9.5g} vs {self.budget.p95_ms:>9.5g} ms  "
            f"{state} by {abs(self.p95_headroom_ms):.5g} ms{caveat}"
        )


def meets(budget: Budget, summary: Summary) -> Verdict:
    """Check a measured sample against an objective, resolution included."""
    p95_headroom = budget.p95_ms - summary.p95
    p50_headroom = None if budget.p50_ms is None else budget.p50_ms - summary.p50
    ok = p95_headroom >= 0 and (p50_headroom is None or p50_headroom >= 0)
    return Verdict(
        budget=budget,
        summary=summary,
        p95_headroom_ms=p95_headroom,
        p50_headroom_ms=p50_headroom,
        meets=ok,
        resolution=resolvable(0.95, summary.n),
    )


# --- which of these numbers you can actually get -------------------------------

FIELDS = ("total", "ttft", "queue", "prefill", "decode", "retry_wait", "tool", "server")
"""The eight durations a latency investigation asks for."""

SOURCES = ("record", "derived", "none")
"""Where a number comes from. ``derived`` means computable from fields that exist."""


@dataclass(frozen=True, slots=True)
class Reach:
    """Which latency numbers a set of records can produce.

    The same instrument as :func:`fsllm.contract.absent`, :func:`fsllm.trace.slots`
    and :func:`fsllm.bakeoff.absent`, pointed at the clock. It computes the
    answer from a mapping the caller supplies rather than asserting a table, so
    a field moves from ``none`` to ``record`` the moment somebody adds it.
    """

    by_field: Mapping[str, str]

    def of(self, field_name: str) -> str:
        if field_name not in FIELDS:
            raise KeyError(f"{field_name!r} is not one of {FIELDS}")
        return self.by_field[field_name]

    @property
    def absent(self) -> tuple[str, ...]:
        return tuple(f for f in FIELDS if self.by_field[f] == "none")

    @property
    def present(self) -> tuple[str, ...]:
        return tuple(f for f in FIELDS if self.by_field[f] != "none")

    def describe(self) -> str:
        return "  ".join(f"{f}={self.by_field[f]}" for f in FIELDS)


def absent(
    available: Iterable[str], *, derivable: Mapping[str, Sequence[str]] | None = None
) -> Reach:
    """Compute which of :data:`FIELDS` a record set can give you.

    Args:
        available: Field names the records carry directly.
        derivable: Optional map from a field to the fields it can be computed
            from. A field is ``"derived"`` when every one of its inputs is
            available.

    Raises:
        KeyError: A name outside :data:`FIELDS` was offered.
    """
    have = set(available)
    unknown = have - set(FIELDS)
    if unknown:
        raise KeyError(f"not latency fields: {sorted(unknown)}")
    rules = dict(derivable or {})
    table: dict[str, str] = {}
    for name in FIELDS:
        if name in have:
            table[name] = "record"
        elif name in rules and rules[name] and all(dep in have for dep in rules[name]):
            table[name] = "derived"
        else:
            table[name] = "none"
    return Reach(by_field=table)


# --- comparing two arms ---------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Row:
    """One arm's latency, with the unit its objective is written in.

    Attributes:
        arm: What was run.
        metric: ``"ttft"`` or ``"total"`` -- the clock this row is about.
        summary: The sample.
    """

    arm: str
    metric: str
    summary: Summary

    def describe(self) -> str:
        return f"{self.arm:<22s} {self.metric:<6s} {self.summary.describe()}"


@dataclass(frozen=True, slots=True)
class LatencyLedger:
    """Rows over one workload, and a refusal when they are not comparable.

    The unit that makes two latency rows incomparable is the **clock**: a p95
    time-to-first-token and a p95 total are two numbers about two things, and
    averaging a table that mixes them is the same error as Part 14's ``tools``
    column or Part 18's ``bound``. :meth:`comparable` returns the refusal as a
    string, because the right answer is usually "compare them anyway and put
    this in the caption".
    """

    rows: tuple[Row, ...]

    def comparable(self) -> str | None:
        metrics = {row.metric for row in self.rows}
        if len(metrics) > 1:
            return (
                f"rows mix {sorted(metrics)}; a time-to-first-token and a total are "
                f"two clocks and one table cannot rank them"
            )
        methods = {row.summary.method for row in self.rows}
        if len(methods) > 1:
            return f"rows mix quantile estimators {sorted(methods)}; the gap may be the method"
        return None

    def best(self) -> Row:
        """Lowest p95. Raises when the rows are not comparable."""
        refusal = self.comparable()
        if refusal:
            raise ValueError(refusal)
        return min(self.rows, key=lambda row: row.summary.p95)

    def describe(self) -> str:
        lines = [row.describe() for row in self.rows]
        refusal = self.comparable()
        if refusal:
            lines.append(f"  REFUSED: {refusal}")
        return "\n".join(lines)


def compare_arms(rows: Sequence[Row]) -> LatencyLedger:
    """Build a ledger. Kept as a function so the ledger stays a value object."""
    return LatencyLedger(rows=tuple(rows))


# --- fixtures -------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Sample:
    """A recorded latency sample, with what produced it.

    Attributes:
        name: What was timed.
        unit: Always ``"ms"`` in this curriculum's fixtures.
        source: ``"measured"`` or ``"synthetic"``. Declared, never inferred.
        machine: Free text describing where a measured sample was taken. A
            latency number without a machine is not reproducible and this field
            is how the fixture says so.
        attempts: Every attempt, failures included.
    """

    name: str
    unit: str
    source: str
    machine: str
    attempts: tuple[Attempt, ...]

    @property
    def durations(self) -> tuple[float, ...]:
        """Successful attempts only -- deliberately, so :func:`censored` has a subject."""
        return tuple(a.duration_ms for a in self.attempts if a.succeeded)

    def summary(self, *, method: str = DEFAULT_METHOD) -> Summary:
        return summarise(self.durations, unit=self.unit, method=method)


def load_samples(path: str | pathlib.Path) -> tuple[Sample, ...]:
    """Read a recorded latency fixture.

    Refuses a sample that does not declare a ``source`` and a ``machine``, for
    the reason :func:`fsllm.rewrite.load_rewrites` refuses an undeclared file:
    a measured duration and a modelled one are different kinds of claim, and a
    duration from an unnamed machine cannot be reproduced or argued with.
    """
    payload: Any = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    rows = payload["samples"] if isinstance(payload, dict) else payload
    samples: list[Sample] = []
    for row in rows:
        if "source" not in row or "machine" not in row:
            raise KeyError(
                f"sample {row.get('name', '?')!r} declares no source/machine; a latency "
                f"fixture that does not say where it was taken is not a measurement"
            )
        if row["source"] not in ("measured", "synthetic"):
            raise ValueError(f"source must be 'measured' or 'synthetic', got {row['source']!r}")
        samples.append(
            Sample(
                name=row["name"],
                unit=row.get("unit", "ms"),
                source=row["source"],
                machine=row["machine"],
                attempts=tuple(
                    Attempt(
                        duration_ms=float(a["duration_ms"]),
                        outcome=a.get("outcome", "ok"),
                        label=a.get("label", ""),
                    )
                    for a in row["attempts"]
                ),
            )
        )
    return tuple(samples)
