"""Exercise 29 -- make the probe able to fail, and say which column is measured.

Nineteen functions in four groups. Not one needs a model, a key, a network or a
Docker daemon: a probe is a list of dependency names, a deadline chain is four
numbers, a Dockerfile is a list of instructions, and a traffic shape is a list
of gaps. That is the point of the part rather than a limitation of it.

    make grade PART=part-29-serving

**Group one -- the probe.** A health check is a classifier over the worlds it
could be asked about. Enumerate them, map each status to a code, and find out
whether any arrangement of dependency outages produces a code a load balancer
reacts to. Then the other half: a *liveness* probe that reads a downstream
dependency turns somebody else's outage into a restart loop, and the restarts
cannot fix the cause.

**Group two -- the deadline chain.** Four timeouts and one of them fires.
Compute which, which of the others can never fire, how many requests one user
request becomes once each hop grows a retry, and which of those attempts start
after the caller has already given up.

**Group three -- the stream.** A streamed response's status code is fixed when
the handler returns the response object, not when the first byte is written --
so the only thing that tells a client a stream *finished* rather than *died* is
something the application put there. Then what a cache does to an answer's text
on the way back out, and what ``--workers 4`` does to a startup sequence.

**Group four -- the deployment.** Which build steps a source edit invalidates,
who pays a cold start and what that share is a function of, which percentile it
first shows up in, how long a target-tracking policy takes to react, and how
much of the work its metric can see.

Read ``fixtures.py`` for the records these take and return. ``mean``, ``stdev``
and ``subsets`` are given.
"""

from __future__ import annotations

import math  # noqa: F401 - the solution needs it
from collections.abc import Mapping, Sequence

from fixtures import (
    COUNTING_METRICS,  # noqa: F401 - the metrics that cannot see work
    DEFAULT_DATAPOINTS,
    DEFAULT_PERIOD_S,
    METRICS,  # noqa: F401 - what a policy can track
    POLICIES,  # noqa: F401 - how a status becomes a code
    REPORTED,
    STAGES,  # noqa: F401 - where a stream can fail
    STATUSES,  # noqa: F401 - what a probe concludes
    Amplification,
    Appearance,
    Binding,
    Budget,
    ColdShare,
    Commitment,
    Crashloop,
    Dependency,
    Divergence,
    Frame,
    Hop,
    Instruction,
    PerWorker,
    Policy,
    ProbeConfig,
    ProbeSpec,
    Reach,
    Reaction,
    Rebuild,
    Signal,
    Step,
    Target,
    Termination,
    mean,  # noqa: F401 - given
    stdev,  # noqa: F401 - given
    subsets,  # noqa: F401 - given, and the whole of group one's first half
)

# --- group one: the probe -----------------------------------------------------------


def probe_status(spec: ProbeSpec, deps: Sequence[Dependency], up: Mapping[str, bool]) -> str:
    """What this probe concludes about a stated world.

    ``ok`` when everything it checks is up. ``down`` when a **required**
    dependency is unavailable. ``degraded`` when only optional ones are. A name
    missing from ``up`` counts as up; a name in ``spec.checks`` that is not in
    ``deps`` is a bug in the probe and must raise ``KeyError``.

    ``down`` beats ``degraded``: stop at the first required dependency that is
    down rather than letting a later optional one soften the verdict.
    """
    raise NotImplementedError


def code_for(status: str, policy: str) -> int:
    """Map a status to an HTTP code under one of the three policies.

    This one function is the whole difference between a probe and a decoration.
    Raise ``ValueError`` for a status or policy that is not in the published
    tuples -- a typo here is a health check that silently stops meaning
    anything.
    """
    raise NotImplementedError


def reachable_codes(spec: ProbeSpec, deps: Sequence[Dependency]) -> Reach:
    """Enumerate every subset of this probe's dependencies and score the answers.

    Exhaustive, using the given ``subsets``, because the question is whether a
    code is *reachable* rather than how often it happens. ``removing`` counts
    the worlds whose code is outside 2xx/3xx, and ``unfailable`` is ``removing
    == 0``.

    Sort ``codes`` and ``statuses`` so two runs of the same audit compare.
    """
    raise NotImplementedError


def cascading(spec: ProbeSpec, deps: Sequence[Dependency]) -> tuple[str, ...]:
    """The downstream dependencies this probe reads that can get the container killed.

    Empty for every kind but ``liveness``, because failing a startup or
    readiness probe changes routing and nothing else. Preserve ``spec.checks``
    order; a name not in ``deps`` is treated as downstream, which is the
    cautious reading.
    """
    raise NotImplementedError


def restarts(
    config: ProbeConfig,
    deps: Sequence[Dependency],
    *,
    down: Sequence[str],
    outage_s: float,
    boot_s: float,
) -> Crashloop:
    """How many times a dependency outage restarts a container that is fine.

    The first restart happens ``period_s * failure_threshold`` after the
    dependency goes down; each one costs ``boot_s`` and then that detection
    window again before the next. Count every restart that begins at or before
    ``outage_s``.

    When nothing the probe reads is down -- or the probe is not a liveness one
    -- there are no restarts and ``curable`` is ``True``. When there are,
    ``curable`` is ``False``: the cause is in another process. Raise
    ``ValueError`` on a negative ``outage_s`` or ``boot_s``.
    """
    raise NotImplementedError


# --- group two: the deadline chain --------------------------------------------------


def binding_hop(hops: Sequence[Hop]) -> Binding:
    """The one deadline in a chain of deadlines.

    ``hops`` is outermost first. A hop can only wait as long as its own caller
    is still waiting, so the effective deadline is the running minimum. The hop
    that sets it binds; every hop whose own timeout is at or above the running
    minimum when it is reached can never fire, and belongs in ``unreachable``.

    Raise ``ValueError`` on an empty chain.
    """
    raise NotImplementedError


def amplification_factor(hops: Sequence[Hop]) -> Amplification:
    """The product of every hop's attempt count.

    ``per_hop`` carries the running product, so it reads as *how many requests
    arrive at this hop for one at the outermost*. ``retrying`` names the hops
    with a non-zero ``retries``, in order.
    """
    raise NotImplementedError


def attempt_budgets(hops: Sequence[Hop]) -> tuple[Budget, ...]:
    """Per hop, whether its attempts can happen before its caller has left.

    ``allowed_s`` is the running minimum of every **enclosing** hop's timeout,
    so the outermost hop's allowance is ``math.inf``.

    Attempt ``k`` begins at ``k * (timeout_s + backoff_s)``. It is *started* if
    that is strictly less than ``allowed_s``, and *completed* if it can also run
    to its own timeout inside it. ``wasted`` is ``attempts - started``: requests
    issued and billed whose answers nobody is left to read. ``fits`` is the
    coarser question -- does the whole budget, backoff included, run inside the
    allowance.
    """
    raise NotImplementedError


# --- group three: the stream --------------------------------------------------------


def status_after(stage: str, *, bytes_sent: int = 0, failure_status: int = 500) -> Commitment:
    """What status a streaming endpoint can still return, given where it failed.

    Measured against a real ASGI stack: the code is fixed when the handler
    **returns the response object**. Fail before that and the framework turns it
    into ``failure_status``; fail at or after it -- including on the generator's
    very first iteration, with zero bytes written -- and it is a ``200`` and
    nothing else is reachable.

    ``committed_at`` is prose. Say ``"not yet"`` for the handler stage and
    mention returning the response object for the other two. Raise
    ``ValueError`` for a stage outside ``STAGES``.
    """
    raise NotImplementedError


def end_is_decidable(frames: Sequence[Frame], *, chunk_terminated: bool) -> Termination:
    """Whether a stream's end is distinguishable from its death.

    A failed stream leaves HTTP's chunked body unterminated -- but almost no
    client library surfaces that, and a reader looping until EOF sees a complete
    body and no error. So ``decidable`` is true only when the **application**
    sent a ``done`` frame.

    ``reason`` is prose and the grader checks for a phrase: say ``"done frame"``
    when there is one, ``"chunked"`` when only the transport terminator is
    there, and ``"just stops"`` when there is neither.
    """
    raise NotImplementedError


def replay_divergence(answer: str) -> Divergence:
    """Whether a cache hit returns the same text as a cache miss.

    Re-implement the published cached-streaming path: split the answer on
    whitespace and yield each token with a single space appended. Then report
    what that destroyed.

    ``lost`` is a tuple of ``(name, count)`` pairs in this order, omitting any
    with a count of zero: ``"newline"`` for every newline in the original,
    ``"repeated-space"`` for every position where two spaces run together, and
    ``"trailing-space-added"`` (count 1) when the replay ends in a space and the
    original did not end in a space or a newline.
    """
    raise NotImplementedError


def worker_repeats(steps: Sequence[Step], workers: int) -> PerWorker:
    """Which startup steps a worker count silently multiplies.

    An ASGI lifespan runs inside **each** worker process, so a singleton step --
    one that claims a shared resource -- runs ``workers`` times. With one worker
    nothing is repeated. Otherwise ``repeated`` names every singleton step in
    order, ``duplicated`` is the number of extra executions, and ``wasted_s`` is
    the extra wall time. Raise ``ValueError`` below one worker.
    """
    raise NotImplementedError


# --- group four: the deployment -----------------------------------------------------


def rebuilt_by(instructions: Sequence[Instruction], changed: str) -> Rebuild:
    """Which build steps a change to one context path invalidates.

    A layer is rebuilt when its own input changed or when anything before it
    was. So walk the instructions in order, turn dirty at the first ``COPY`` or
    ``ADD`` whose sources cover ``changed``, and stay dirty.

    A source covers ``changed`` when they are equal or when ``changed`` sits
    under it; a source of ``"."`` or ``"./"`` covers everything. Strip a leading
    ``"./"`` and a trailing ``"/"`` from both sides before comparing.

    Label each step ``"KIND args"``. ``first`` is the label of the first dirty
    step, or ``""`` when nothing rebuilds. This is why the dependency install
    goes above the source copy.
    """
    raise NotImplementedError


def cold_start_share(target: Target, gaps: Sequence[float]) -> ColdShare:
    """The share of requests that pay a cold start, from the actual gaps.

    ``gaps[i]`` is the idle time before request ``i``, and a request is cold
    when that gap **exceeds** the idle timeout. An ``always-on`` target pays
    none; a ``per-request`` target pays one every time, by construction rather
    than by tuning. ``source`` is ``"measured"`` -- these came from real gaps.

    A share over an empty sequence is ``0.0`` rather than a division by zero.
    """
    raise NotImplementedError


def modelled_cold_share(rate_per_s: float, idle_timeout_s: float) -> float:
    """``exp(-rate * timeout)`` -- the modelled companion to the measured share.

    Right for memoryless arrivals and optimistic for everything else: real
    traffic clusters, and clustering lengthens the gaps *between* clusters, so
    the same mean rate arranged in bursts pays more cold starts than this says.
    Raise ``ValueError`` on a negative rate or timeout.
    """
    raise NotImplementedError


def first_visible_quantile(share: float, quantiles: Sequence[float] = REPORTED) -> Appearance:
    """Which of the usual percentiles would show a cold start of this size.

    One subtraction: the cold requests are the slowest ``share`` of the
    distribution, so nothing below ``1 - share`` can see them. A quantile is
    visible when it is at or above that entry point.

    Raise ``ValueError`` for a share outside ``[0, 1]``.
    """
    raise NotImplementedError


def mixture_percentile(
    warm: Sequence[float], cold: Sequence[float], share: float, q: float
) -> float:
    """The quantile of a two-population mixture, computed exactly.

    The mixture's CDF is ``(1 - share) * F_warm + share * F_cold``, so the
    answer is the smallest observed value whose mixed CDF reaches ``q``. Search
    the sorted union of both samples.

    With one population empty, fall back to the nearest-rank quantile of the
    other: index ``ceil(q * n)`` clamped into range, 1-based. Raise
    ``ValueError`` for a ``q`` or ``share`` outside ``[0, 1]``, or when both
    populations are empty.
    """
    raise NotImplementedError


def reaction_time(
    policy: Policy,
    *,
    boot_s: float,
    datapoints: int = DEFAULT_DATAPOINTS,
    period_s: float = DEFAULT_PERIOD_S,
) -> Reaction:
    """Add up the three delays between a burst arriving and capacity existing.

    The alarm has to breach for ``datapoints`` periods, the policy's scale-out
    cooldown has to have expired, and then the container has to start and load a
    model. Nobody quotes the sum. Raise ``ValueError`` on a negative ``boot_s``,
    a non-positive ``period_s`` or fewer than one datapoint.
    """
    raise NotImplementedError


def metric_signal(metric: str, work: Sequence[float]) -> Signal:
    """Measure a scaling metric's blindness on a real workload.

    ``work`` is the per-call quantity that actually occupies an instance --
    output tokens, for a model server. ``spread`` is ``max / min`` over the
    entries above zero, and ``1.0`` when there are none. ``cv`` is the
    population standard deviation over the mean.

    A metric in ``COUNTING_METRICS`` treats every call as a 1, so its
    ``observed_cv`` is ``0.0`` however much the workload varies; anything else
    observes ``cv``. Raise ``ValueError`` for an unknown metric or an empty
    workload.
    """
    raise NotImplementedError
