"""The records, constants and two given helpers this exercise shares.

Written down once so the starter, the solution and the grader cannot drift. None
of it reaches a network, a model or the real environment: a rate card is a table
and a latency sample is a list of numbers, and both arrive as arguments.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

# --- vocabulary --------------------------------------------------------------------

LAYERS = ("identity", "tools", "context", "memory")
"""The stable prefix, in the order it renders. Least volatile first.

Pinned here rather than taken from a dict at the call site, because an unordered
iteration is one of the ways a prefix moves on its own.
"""

CAUSES = ("no-marker", "below-floor", "prefix-drift", "expired")
"""Why a prompt cache read nothing. Reported earliest-first.

Earliest means *the one whose fix makes the next one meaningful*. A prefix that
drifts is still a prefix nobody marked, and reporting the drift first sends you
to stabilise bytes that were never going to be cached.
"""

FREE = ("no-marker", "below-floor")
"""The two causes that cost nothing. The marker was never honoured, so nothing
was written and nothing was overcharged -- you simply do not save."""

WRITE_MULTIPLIER = 1.25
"""What a five-minute cache write costs, relative to a fresh input token."""

READ_MULTIPLIER = 0.1
"""What a cache read costs, relative to a fresh input token."""

PURPOSES = ("answer", "classify", "title", "summarise", "grade", "rewrite")
"""What a call in an agentic product is *for*. Splitting a bill by this is the
measurement that makes "use a cheaper model for the easy work" actionable."""


# --- the rate card -----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Rate:
    """One model's prices and its cache floor, per million tokens.

    Attributes:
        input_per_mtok: Fresh prompt tokens.
        output_per_mtok: Generated tokens.
        cache_min_tokens: The shortest prefix that will actually cache. Below it
            a marker is ignored **without an error**, and the value is not
            monotonic across a vendor's own generations -- which is the whole
            reason it is a field rather than a constant.
    """

    input_per_mtok: float
    output_per_mtok: float
    cache_min_tokens: int


RATES: Mapping[str, Rate] = {
    "deep": Rate(input_per_mtok=5.00, output_per_mtok=25.00, cache_min_tokens=512),
    "balanced": Rate(input_per_mtok=3.00, output_per_mtok=15.00, cache_min_tokens=1024),
    "fast": Rate(input_per_mtok=1.00, output_per_mtok=5.00, cache_min_tokens=4096),
}
"""Three tiers, priced. Note the third column: **the cheapest tier has the
highest cache floor**, which is a real property of a real published table and
not a trap invented for this exercise."""


# --- records -----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Counts:
    """Token accounting for one call, with the cache split kept apart.

    A record that collapses cached and uncached input into one number cannot
    express the saving it is supposed to report.
    """

    fresh: int = 0
    read: int = 0
    written: int = 0
    output: int = 0

    @property
    def prompt(self) -> int:
        """Every token that went in, cached or not."""
        return self.fresh + self.read + self.written


@dataclass(frozen=True, slots=True)
class Diagnosis:
    """Why a prompt cache will not read, decided before the request is sent.

    Attributes:
        causes: Every cause that holds, in :data:`CAUSES` order.
        multiplier: What this costs on the prefix, relative to not caching at
            all. Two of the four causes are free and two are not.
    """

    causes: tuple[str, ...]
    multiplier: float

    @property
    def cause(self) -> str | None:
        """The earliest cause, or ``None`` when the cache will read."""
        return self.causes[0] if self.causes else None


@dataclass(frozen=True, slots=True)
class Reading:
    """What a run's usage records could have proved, after the fact.

    Attributes:
        consistent_with: The causes this evidence cannot rule out. ``()`` means
            the cache is working. May contain ``"cold-start"``, which is not a
            fault -- the first request of any session writes and reads nothing.
    """

    consistent_with: tuple[str, ...]

    @property
    def healthy(self) -> bool:
        return not self.consistent_with


COLD_START = "cold-start"
"""Not a fault. Kept in the vocabulary so a reading can name it."""


@dataclass(frozen=True, slots=True)
class CallRow:
    """One model call a workload makes.

    Attributes:
        id: Stable identifier.
        purpose: One of :data:`PURPOSES`.
        t_s: When it happened, seconds from the start of the run. The cache
            model needs it -- an entry lives for a TTL, so *when* the next call
            with the same prefix arrives decides whether it reads.
        tier: Which rate card it goes to.
        prompt_tokens: Everything sent.
        output_tokens: Everything generated.
        prefix_tokens: How much of the prompt is the stable prefix.
    """

    id: str
    purpose: str
    t_s: float
    tier: str
    prompt_tokens: int
    output_tokens: int
    prefix_tokens: int


@dataclass(frozen=True, slots=True)
class RunBill:
    """A whole run, priced.

    Attributes:
        total_usd: What it cost.
        read_tokens: Prompt tokens served from cache.
        prompt_tokens: Every prompt token, cached or not.
        causes: How many calls missed the cache for each reason.
        by_purpose: Cost per purpose. Only the purposes present appear.
    """

    total_usd: float
    read_tokens: int
    prompt_tokens: int
    causes: Mapping[str, int] = field(default_factory=dict)
    by_purpose: Mapping[str, float] = field(default_factory=dict)

    @property
    def read_share(self) -> float:
        return self.read_tokens / self.prompt_tokens if self.prompt_tokens else 0.0


@dataclass(frozen=True, slots=True)
class Crossing:
    """Whether a tier's share of traffic keeps its own prefix warm.

    Attributes:
        gap_s: Mean arrival gap for this tier at this share.
        pays: Whether that gap fits inside the TTL.
        min_share: The smallest share whose gap still fits. Capped at ``1.0`` --
            a service quiet enough cannot cache a tier at any share.
    """

    gap_s: float
    pays: bool
    min_share: float


@dataclass(frozen=True, slots=True)
class Pooled:
    """Two shards' percentiles, averaged and pooled.

    Attributes:
        per_shard: Each shard's own value.
        naive: The plain mean of them -- what a dashboard that aggregates
            pre-computed percentiles reports.
        pooled: The percentile of every observation together. The right answer.
        relative_error: ``(naive - pooled) / pooled``.
    """

    per_shard: tuple[float, ...]
    naive: float
    pooled: float
    relative_error: float

    @property
    def misleading(self) -> bool:
        """Out by more than one per cent of the truth."""
        return abs(self.relative_error) > 0.01


@dataclass(frozen=True, slots=True)
class Attempt:
    """One request, including the ones that did not come back.

    ``duration_ms`` for a failure is the time it really occupied before it was
    abandoned, which is a measurement and not an estimate.
    """

    duration_ms: float
    ok: bool = True


@dataclass(frozen=True, slots=True)
class Censoring:
    """What a success-only latency table hides.

    Attributes:
        kept: How many attempts survive the filter.
        attempts: How many there were.
        observed_p95: The p95 a success-only table reports.
        complete_p95: The p95 over every attempt.
        observed_p99: Same, at p99.
        complete_p99: Same, at p99.
    """

    kept: int
    attempts: int
    observed_p95: float
    complete_p95: float
    observed_p99: float
    complete_p99: float

    @property
    def drop_rate(self) -> float:
        return (self.attempts - self.kept) / self.attempts if self.attempts else 0.0


@dataclass(frozen=True, slots=True)
class Saving:
    """What a prompt cache does to the clock, against what it does to the bill.

    Attributes:
        cold_ttft_ms: Time to first token with no cache.
        warm_ttft_ms: The same with the cached share not re-computed.
        cold_total_ms: Whole wall clock, cold.
        warm_total_ms: Whole wall clock, warm.
        ttft_saved: Fraction of time to first token removed.
        total_saved: Fraction of total wall clock removed.
    """

    cold_ttft_ms: float
    warm_ttft_ms: float
    cold_total_ms: float
    warm_total_ms: float
    ttft_saved: float
    total_saved: float


@dataclass(frozen=True, slots=True)
class Audit:
    """Whether a published speedup survives its own numbers.

    Attributes:
        observed: ``cold_ms / warm_ms``.
        supported: Whether ``observed`` falls inside the stated range.
        baseline_ratio: ``cold_ms`` over the document's own expected cold time,
            or ``None`` when it did not state one.
        baseline_suspect: Whether that ratio is below a tenth -- which means the
            "before" was already warm and the measurement compares one warm
            path against another.
        resolvable: Whether the sample is large enough to express a p95 at all.
    """

    observed: float
    supported: bool
    baseline_ratio: float | None
    baseline_suspect: bool
    resolvable: bool


# --- given helpers -------------------------------------------------------------------


def sha12(text: str) -> str:
    """Twelve hex characters of SHA-256. Given: the exercise is not the notation."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def mean(values: Sequence[float]) -> float:
    """Arithmetic mean. Given, and deliberately never the answer to a latency question."""
    return sum(values) / len(values) if values else 0.0
