"""Exercise 27 -- cut the bill without losing the answers, and say which clock.

Fifteen functions in three groups. Not one needs a model, a key, a network or a
penny: a rate card is a table, a prefix is bytes, and a latency sample is a list
of numbers. That is the point of the part rather than a limitation of it.

    make grade PART=part-27-cost-latency

**Group one -- the cache, diagnosed before you pay.** ``cache_read_input_tokens``
comes back zero for four separately-fixable reasons, and a response can separate
them into two pairs and no further. Every one of the four is decidable from the
bytes you are about to send, the model's own published floor and the clock.

**Group two -- the bill.** Price a run with the cache modelled properly: an
entry is per model, it dies a TTL after it is last touched, and a prefix below
that model's floor is never written at all. Then the arithmetic that says when
splitting traffic across tiers stops paying for each tier's prefix.

**Group three -- the clock.** A percentile has a floor under the sample it
needs, an estimator you have to name, no distributive law over shards, and a
tail that a success-only table deletes. And the one thing a prompt cache does to
wall time, which is not what everybody implies it does.

Read ``fixtures.py`` for the records these take and return. ``sha12`` and
``mean`` are given.
"""

from __future__ import annotations

import math  # noqa: F401 - the solution needs it
from collections.abc import Mapping, Sequence

from fixtures import (
    CAUSES,  # noqa: F401 - the four, earliest first
    COLD_START,  # noqa: F401 - not a fault
    FREE,  # noqa: F401 - the two that cost nothing
    LAYERS,  # noqa: F401 - the prefix, in render order
    READ_MULTIPLIER,  # noqa: F401 - a cache read is a tenth
    WRITE_MULTIPLIER,  # noqa: F401 - a cache write is 1.25x
    Attempt,
    Audit,
    CallRow,
    Censoring,
    Counts,
    Crossing,
    Diagnosis,
    Pooled,
    Rate,
    Reading,
    RunBill,
    Saving,
    mean,  # noqa: F401 - given, and never the answer
    sha12,  # noqa: F401 - given
)

# --- group one: the cache, diagnosed before you pay ---------------------------------


def render_prefix(layers: Mapping[str, str]) -> str:
    """Render the stable prefix the way the provider will see it.

    The layers concatenate in :data:`LAYERS` order with nothing between them. A
    layer the mapping does not carry renders as the empty string and **keeps its
    position**, because that is what makes adding content to it later a change
    to one layer rather than a change to everything after it.

    Iterating the mapping instead of the constant would make the cache key
    depend on insertion order, which is one of the ways a prefix moves without
    anybody editing anything.
    """
    raise NotImplementedError


def fingerprints(layers: Mapping[str, str]) -> dict[str, str]:
    """Fingerprint every layer, and the whole prefix.

    Returns a mapping with one entry per name in :data:`LAYERS` plus
    ``"prefix"`` for the rendered whole, each the ``sha12`` of that text.

    One fingerprint tells you the cache broke. One per layer tells you who broke
    it: a tools hash that moves across a deploy is an edited description, and a
    memory hash that moves *inside* a session is a background write reaching the
    running prompt. That turns "the cache stopped hitting and nothing changed"
    into one log line.
    """
    raise NotImplementedError


def moved_layers(before: Mapping[str, str], after: Mapping[str, str]) -> tuple[str, ...]:
    """Name the layers whose bytes differ, in :data:`LAYERS` order.

    Compare the text, never the length. The drift that costs the most is the one
    that changes no characters at all -- two context files read in the other
    order, a reformatter normalising quotes, a dict iterated unordered. A size
    check passes every one of them.
    """
    raise NotImplementedError


def why_no_read(
    *,
    prefix_tokens: int,
    floor: int,
    marked: bool,
    drifted: Sequence[str] = (),
    gap_s: float | None = None,
    ttl_s: float = 300.0,
) -> Diagnosis:
    """Say why the prompt cache will not read, before anything is sent.

    All four causes in :data:`CAUSES` can hold at once, so return every one that
    does, in that order:

    - ``"no-marker"`` -- ``marked`` is false. You never asked.
    - ``"below-floor"`` -- ``prefix_tokens`` is under ``floor``. You asked and it
      was ignored, with no error and no warning.
    - ``"prefix-drift"`` -- ``drifted`` is non-empty. The key moved.
    - ``"expired"`` -- ``gap_s`` is not ``None`` and exceeds ``ttl_s``. The entry
      died before the next request arrived. ``None`` means this is the first
      request of the run, which is a cold start rather than a fault.

    The multiplier is the part worth thinking about. If either cause in
    :data:`FREE` holds then nothing was written, so nothing was overcharged and
    the answer is ``1.0`` whatever else is true. Otherwise it is the largest of
    the multipliers the remaining causes carry: a marker that *was* honoured over
    a key that never matches writes a fresh entry at
    :data:`WRITE_MULTIPLIER` every single request and reads none of them, which
    costs **more** than switching caching off.

    Args:
        prefix_tokens: Content before the last breakpoint.
        floor: That model's ``cache_min_tokens``.
        marked: Whether a ``cache_control`` marker was requested.
        drifted: Layer names that moved since the previous turn.
        gap_s: Seconds since the same prefix was last touched, or ``None``.
        ttl_s: How long an entry lives after it is last touched.
    """
    raise NotImplementedError


def what_the_wire_shows(counts: Sequence[Counts]) -> Reading:
    """Say what a run's usage records can and cannot establish, after the fact.

    The point of the function is the pairs it refuses to separate.

    - **Something read.** The cache is working: return ``()``.
    - **Nothing written, nothing read.** The marker was never honoured, so it is
      one of :data:`FREE` and the two responses are byte-identical -- the API
      does not report an ignored marker.
    - **Something written, nothing read, one response.** Also indistinguishable
      from a healthy cold start, so return :data:`COLD_START` alongside the two
      write-premium causes.
    - **Something written, nothing read, more than one response.** The marker was
      honoured and the key never matched: ``"prefix-drift"`` or ``"expired"``,
      and the usage record carries no timing at all, so nothing in it can say
      which.

    Four causes; the wire carries one bit. It halves the search space and stops.

    Raises:
        ValueError: No responses. There is nothing to conclude from nothing.
    """
    raise NotImplementedError


# --- group two: the bill ------------------------------------------------------------


def price_call(counts: Counts, rate: Rate) -> float:
    """Price one call, keeping the four charge lines apart.

    Fresh prompt tokens at the input rate, cache reads at
    :data:`READ_MULTIPLIER` of it, cache writes at :data:`WRITE_MULTIPLIER` of
    it, and output at the output rate. Rates are per million tokens.

    Keeping the lines apart is what lets a later function say which line a
    technique moved: caching moves fresh into read, routing moves all four at
    once, and not calling the model removes them.
    """
    raise NotImplementedError


def bill_run(
    calls: Sequence[CallRow],
    rates: Mapping[str, Rate],
    *,
    marked: bool = True,
    ttl_s: float = 300.0,
    drifting: bool = False,
) -> RunBill:
    """Price a whole run with the prompt cache modelled the way it behaves.

    Walk the calls in the order given. For each one, look up its tier's rate and
    ask :func:`why_no_read` -- passing the gap since the **same tier** last wrote
    or read, and ``("context",)`` as the drifted layers when ``drifting``. Then:

    - The marker was not honoured (either cause in :data:`FREE`): the whole
      prompt is fresh. Nothing is written and nothing is read.
    - The marker was honoured but this tier has never written, or a cause holds:
      the prefix is **written** and the rest of the prompt is fresh. Record the
      write time against that tier.
    - Otherwise: the prefix is **read** and the rest of the prompt is fresh.
      Record the touch time too, because a read refreshes the entry.

    A cache entry is keyed on the prefix bytes *and the model*, so each tier owns
    its own entry and they do not evict each other. That is what makes the
    interaction between routing and caching computable: split traffic across
    three tiers and each tier's arrival rate is divided by its share.

    ``causes`` counts the earliest cause per missing call; a healthy cold start
    has no cause and is not counted. ``by_purpose`` holds only the purposes that
    appear.
    """
    raise NotImplementedError


def min_traffic_share(*, calls: int, window_s: float, ttl_s: float, share: float) -> Crossing:
    """When does splitting traffic across tiers stop paying for each tier's prefix?

    Give a tier a ``share`` of ``calls`` spread over ``window_s`` seconds and its
    mean arrival gap is ``window_s / (share * calls)``. If that exceeds ``ttl_s``
    the entry has expired before the next call arrives, so the tier writes a
    fresh one every time -- and the cheap model's *rate* saving is then fighting
    a write premium on its whole prefix.

    ``min_share`` is the smallest share whose gap still fits, capped at ``1.0``:
    a service quiet enough cannot keep a tier warm at any share.

    The surprise is that none of this depends on how cheap the tier is. The line
    is set by arrival rate, run length and TTL alone.

    Raises:
        ValueError: ``calls``, ``window_s`` or ``ttl_s`` is not positive, or
            ``share`` is outside ``(0, 1]``.
    """
    raise NotImplementedError


def cheapest_that_answers(
    rows: Sequence[tuple[str, float, float]], floor: float
) -> tuple[str, float, float] | None:
    """The cheapest arm that still answers at least ``floor`` of the calls.

    ``rows`` are ``(arm, usd, accuracy)``. Return the row with the smallest
    ``usd`` among those whose accuracy is at or above ``floor``, or ``None`` when
    none of them clears it.

    The brief is *cut the bill without losing the answers*, and an arm that is
    cheaper because it is wrong has not cut anything. Sorting on cost alone
    always recommends the arm that answers nothing.
    """
    raise NotImplementedError


# --- group three: the clock -----------------------------------------------------------


def nearest_rank(values: Sequence[float], q: float) -> float:
    """The quantile every service-level objective is actually written in.

    The ``ceil(q * n)``-th smallest value, one-based, clamped into the sample.
    It always returns an **observation that really happened**, which is what an
    objective like *"p95 under two seconds"* is a statement about; interpolating
    estimators return a latency nothing ever took.

    Raises:
        ValueError: Empty sample, or ``q`` outside ``[0, 1]``. A percentile of
            nothing is not zero.
    """
    raise NotImplementedError


def smallest_sample(q: float) -> int:
    """The smallest sample in which this quantile is not simply the maximum.

    Under nearest rank the quantile reads index ``ceil(q * n)``, and while that
    equals ``n`` the "p95" *is* the largest observation -- equal to the p99, the
    p99.9 and the maximum, and moving with one run. Return the smallest ``n``
    for which ``ceil(q * n) < n``.

    Twenty for a p95, a hundred for a p99, ten for a p90. A floor set by
    arithmetic: it does not move with how fast the service is, and no amount of
    care in the harness lowers it.

    Raises:
        ValueError: ``q`` is outside ``[0, 1)``.
    """
    raise NotImplementedError


def pool_percentile(shards: Sequence[Sequence[float]], q: float) -> Pooled:
    """Pool several shards, and price the shortcut a dashboard takes instead.

    Compute each shard's own quantile with :func:`nearest_rank`, the plain mean
    of those, and the quantile of every observation together. A percentile is not
    a mean, so it does not distribute over a union: the naive answer can sit on
    either side of the truth and the gap is not small.

    Averaging is exact only when the shards are identical, which is the case
    nobody has.

    Raises:
        ValueError: Fewer than two shards -- one shard is its own answer -- or
            any shard is empty. A shard that reported nothing is a shard whose
            traffic is missing from the pooled answer too, so it is refused
            rather than skipped.
    """
    raise NotImplementedError


def with_failures(attempts: Sequence[Attempt]) -> Censoring:
    """Price the filter every monitoring table applies without saying so.

    A row is written when a request returns. A request that timed out does not
    return, so it is not a row, so it is not in the percentile -- and it is the
    slowest thing that happened. Report the p95 and p99 both ways: over the
    successes only, which is what a success-only table shows, and over every
    attempt.

    The correction needs no modelling. A request abandoned at a sixty-second
    deadline really did occupy sixty seconds; the duration is a measurement.

    Raises:
        ValueError: No attempts, or none succeeded -- in which case there is no
            success-only table to compare against.
    """
    raise NotImplementedError


def cache_clock(
    prompt_tokens: int,
    output_tokens: int,
    *,
    prefill_tps: float,
    decode_tps: float,
    queue_ms: float,
    read_share: float,
) -> Saving:
    """What a prompt cache does to wall time, against what it does to the bill.

    A call is a queue, one batched **prefill** pass over the prompt, and one
    sequential **decode** pass per output token:

        prefill_ms = 1000 * prompt_tokens / prefill_tps
        decode_ms  = 1000 * output_tokens / decode_tps
        ttft_ms    = queue_ms + prefill_ms
        total_ms   = ttft_ms + decode_ms

    A cache read skips the prefill computation for the cached share -- round the
    fresh remainder to the nearest token -- and changes **nothing** about decode,
    because the reply still has to be generated a token at a time.

    So the whole wall-clock saving lands in time to first token, always, by
    construction. The same cache that takes a prompt-heavy classification call
    from nine hundred milliseconds to two hundred takes a thousand-token answer
    from twenty-one seconds to twenty. The money moved identically in both.
    Quote the two separately.

    Raises:
        ValueError: ``read_share`` is outside ``[0, 1]``.
    """
    raise NotImplementedError


def audit_speedup(
    *,
    stated: tuple[float, float],
    cold_ms: float,
    warm_ms: float,
    n_warm: int,
    expected_cold_ms: float | None = None,
) -> Audit:
    """Check a published speedup against the numbers published with it.

    Two independent checks, and the second is the one that matters.

    ``supported`` asks whether ``cold_ms / warm_ms`` falls inside the stated
    range. ``baseline_suspect`` asks whether the measured "before" is less than a
    tenth of what the same document says an uncached run takes -- because if it
    is, the baseline was already warm and the measurement compares one warm path
    against another warm path, which makes the number noise rather than a result.

    ``resolvable`` is whether ``n_warm`` reaches :func:`smallest_sample` for a
    p95. One measurement per arm cannot express anything at all.
    """
    raise NotImplementedError
