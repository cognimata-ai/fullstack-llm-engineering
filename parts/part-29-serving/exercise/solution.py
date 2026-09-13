"""Reference answer for exercise 29.

Generated from ``starter.py`` by substituting bodies, so the signatures and
the docstrings cannot drift from the brief the learner reads.

Original brief:

Exercise 29 -- make the probe able to fail, and say which column is measured.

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

import math
from collections.abc import Mapping, Sequence

from fixtures import (
    COUNTING_METRICS,
    DEFAULT_DATAPOINTS,
    DEFAULT_PERIOD_S,
    METRICS,
    POLICIES,
    REPORTED,
    STAGES,
    STATUSES,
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
    mean,
    stdev,
    subsets,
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
    by_name = {dep.name: dep for dep in deps}
    worst = "ok"
    for name in spec.checks:
        dep = by_name.get(name)
        if dep is None:
            raise KeyError(f"probe {spec.kind!r} checks unknown dependency {name!r}")
        if up.get(name, True):
            continue
        if dep.required:
            return "down"
        worst = "degraded"
    return worst


def code_for(status: str, policy: str) -> int:
    """Map a status to an HTTP code under one of the three policies.

    This one function is the whole difference between a probe and a decoration.
    Raise ``ValueError`` for a status or policy that is not in the published
    tuples -- a typo here is a health check that silently stops meaning
    anything.
    """
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}, got {status!r}")
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}, got {policy!r}")
    if policy == "published":
        return 200
    if policy == "degraded-503":
        return 503 if status == "down" else 200
    return 200 if status == "ok" else 503


def reachable_codes(spec: ProbeSpec, deps: Sequence[Dependency]) -> Reach:
    """Enumerate every subset of this probe's dependencies and score the answers.

    Exhaustive, using the given ``subsets``, because the question is whether a
    code is *reachable* rather than how often it happens. ``removing`` counts
    the worlds whose code is outside 2xx/3xx, and ``unfailable`` is ``removing
    == 0``.

    Sort ``codes`` and ``statuses`` so two runs of the same audit compare.
    """
    codes: set[int] = set()
    statuses: set[str] = set()
    removing = 0
    for world in subsets(spec.checks):
        status = probe_status(spec, deps, world)
        code = code_for(status, spec.policy)
        codes.add(code)
        statuses.add(status)
        if not 200 <= code < 400:
            removing += 1
    return Reach(
        kind=spec.kind,
        policy=spec.policy,
        scenarios=2 ** len(spec.checks),
        codes=tuple(sorted(codes)),
        statuses=tuple(sorted(statuses)),
        removing=removing,
        unfailable=removing == 0,
    )


def cascading(spec: ProbeSpec, deps: Sequence[Dependency]) -> tuple[str, ...]:
    """The downstream dependencies this probe reads that can get the container killed.

    Empty for every kind but ``liveness``, because failing a startup or
    readiness probe changes routing and nothing else. Preserve ``spec.checks``
    order; a name not in ``deps`` is treated as downstream, which is the
    cautious reading.
    """
    if spec.kind != "liveness":
        return ()
    by_name = {dep.name: dep for dep in deps}
    return tuple(
        name for name in spec.checks if by_name.get(name, Dependency(name=name)).downstream
    )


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
    if outage_s < 0 or boot_s < 0:
        raise ValueError("outage_s and boot_s must be non-negative")
    detect_s = config.period_s * config.failure_threshold
    triggers = tuple(name for name in cascading(config.spec, deps) if name in set(down))
    if not triggers:
        return Crashloop(
            triggered_by=(),
            detect_s=detect_s,
            restarts=0,
            curable=True,
            unavailable_s=0.0,
        )
    cycle = detect_s + boot_s
    count = 0
    elapsed = detect_s
    while elapsed <= outage_s:
        count += 1
        elapsed += cycle
    return Crashloop(
        triggered_by=triggers,
        detect_s=detect_s,
        restarts=count,
        curable=False,
        unavailable_s=round(count * boot_s, 6),
    )


# --- group two: the deadline chain --------------------------------------------------


def binding_hop(hops: Sequence[Hop]) -> Binding:
    """The one deadline in a chain of deadlines.

    ``hops`` is outermost first. A hop can only wait as long as its own caller
    is still waiting, so the effective deadline is the running minimum. The hop
    that sets it binds; every hop whose own timeout is at or above the running
    minimum when it is reached can never fire, and belongs in ``unreachable``.

    Raise ``ValueError`` on an empty chain.
    """
    if not hops:
        raise ValueError("a chain needs at least one hop")
    running = math.inf
    winner = hops[0]
    unreachable: list[str] = []
    for hop in hops:
        if hop.timeout_s < running:
            running = hop.timeout_s
            winner = hop
        else:
            unreachable.append(hop.name)
    return Binding(
        hop=winner.name,
        timeout_s=winner.timeout_s,
        unreachable=tuple(unreachable),
        effective_s=running,
    )


def amplification_factor(hops: Sequence[Hop]) -> Amplification:
    """The product of every hop's attempt count.

    ``per_hop`` carries the running product, so it reads as *how many requests
    arrive at this hop for one at the outermost*. ``retrying`` names the hops
    with a non-zero ``retries``, in order.
    """
    running = 1
    per_hop: list[tuple[str, int]] = []
    for hop in hops:
        running *= hop.attempts
        per_hop.append((hop.name, running))
    return Amplification(
        per_hop=tuple(per_hop),
        factor=running,
        retrying=tuple(hop.name for hop in hops if hop.retries),
    )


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
    out: list[Budget] = []
    allowed = math.inf
    for index, hop in enumerate(hops):
        if index:
            allowed = min(allowed, hops[index - 1].timeout_s)
        started = completed = 0
        for attempt in range(hop.attempts):
            begins = attempt * (hop.timeout_s + hop.backoff_s)
            if begins >= allowed:
                break
            started += 1
            if begins + hop.timeout_s <= allowed:
                completed += 1
        out.append(
            Budget(
                hop=hop.name,
                needs_s=round(hop.needs_s, 6),
                allowed_s=allowed,
                fits=hop.needs_s <= allowed,
                started=started,
                completed=completed,
                wasted=hop.attempts - started,
            )
        )
    return tuple(out)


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
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}, got {stage!r}")
    if stage == "handler":
        return Commitment(
            stage=stage,
            status=failure_status,
            bytes_sent=0,
            reachable=(200, failure_status),
            committed_at="not yet -- the handler has not returned",
        )
    return Commitment(
        stage=stage,
        status=200,
        bytes_sent=bytes_sent,
        reachable=(200,),
        committed_at="when the handler returned the response object",
    )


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
    has_done = any(frame.kind == "done" for frame in frames)
    if has_done:
        reason = "the application sent a done frame"
    elif chunk_terminated:
        reason = "only HTTP's chunked terminator, which most clients do not surface"
    else:
        reason = "nothing: the body just stops"
    return Termination(
        has_done=has_done,
        chunk_terminated=chunk_terminated,
        decidable=has_done,
        reason=reason,
    )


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
    replayed = "".join(token + " " for token in answer.split())
    lost: list[tuple[str, int]] = []
    newlines = answer.count("\n")
    if newlines:
        lost.append(("newline", newlines))
    runs = sum(1 for index in range(1, len(answer)) if answer[index] == answer[index - 1] == " ")
    if runs:
        lost.append(("repeated-space", runs))
    if replayed.endswith(" ") and not answer.endswith((" ", "\n")):
        lost.append(("trailing-space-added", 1))
    return Divergence(
        direct=answer,
        replayed=replayed,
        equal=answer == replayed,
        lost=tuple(lost),
    )


def worker_repeats(steps: Sequence[Step], workers: int) -> PerWorker:
    """Which startup steps a worker count silently multiplies.

    An ASGI lifespan runs inside **each** worker process, so a singleton step --
    one that claims a shared resource -- runs ``workers`` times. With one worker
    nothing is repeated. Otherwise ``repeated`` names every singleton step in
    order, ``duplicated`` is the number of extra executions, and ``wasted_s`` is
    the extra wall time. Raise ``ValueError`` below one worker.
    """
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")
    singletons = tuple(step.name for step in steps if step.singleton)
    extra = workers - 1
    wasted = sum(step.cost_s for step in steps if step.singleton) * extra
    return PerWorker(
        workers=workers,
        repeated=singletons if extra else (),
        duplicated=len(singletons) * extra,
        wasted_s=round(wasted, 6),
    )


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
    target = changed.strip().removeprefix("./").rstrip("/")
    rebuilt: list[str] = []
    cached: list[str] = []
    first = ""
    dirty = False
    for instruction in instructions:
        if not dirty:
            for source in instruction.sources:
                clean = source.strip().removeprefix("./").rstrip("/")
                if clean in ("", ".") or target == clean or target.startswith(clean + "/"):
                    dirty = True
                    break
        label = f"{instruction.kind} {instruction.args}".rstrip()
        if dirty:
            if not first:
                first = label
            rebuilt.append(label)
        else:
            cached.append(label)
    return Rebuild(
        changed=changed,
        rebuilt=tuple(rebuilt),
        cached=tuple(cached),
        first=first,
    )


def cold_start_share(target: Target, gaps: Sequence[float]) -> ColdShare:
    """The share of requests that pay a cold start, from the actual gaps.

    ``gaps[i]`` is the idle time before request ``i``, and a request is cold
    when that gap **exceeds** the idle timeout. An ``always-on`` target pays
    none; a ``per-request`` target pays one every time, by construction rather
    than by tuning. ``source`` is ``"measured"`` -- these came from real gaps.

    A share over an empty sequence is ``0.0`` rather than a division by zero.
    """
    n = len(gaps)
    if target.mode == "per-request":
        return ColdShare(mode=target.mode, n=n, cold=n, share=1.0 if n else 0.0, source="measured")
    if target.mode == "always-on":
        return ColdShare(mode=target.mode, n=n, cold=0, share=0.0, source="measured")
    cold = sum(1 for gap in gaps if gap > target.idle_timeout_s)
    return ColdShare(
        mode=target.mode,
        n=n,
        cold=cold,
        share=(cold / n) if n else 0.0,
        source="measured",
    )


def modelled_cold_share(rate_per_s: float, idle_timeout_s: float) -> float:
    """``exp(-rate * timeout)`` -- the modelled companion to the measured share.

    Right for memoryless arrivals and optimistic for everything else: real
    traffic clusters, and clustering lengthens the gaps *between* clusters, so
    the same mean rate arranged in bursts pays more cold starts than this says.
    Raise ``ValueError`` on a negative rate or timeout.
    """
    if rate_per_s < 0 or idle_timeout_s < 0:
        raise ValueError("rate and timeout must be non-negative")
    return math.exp(-rate_per_s * idle_timeout_s)


def first_visible_quantile(share: float, quantiles: Sequence[float] = REPORTED) -> Appearance:
    """Which of the usual percentiles would show a cold start of this size.

    One subtraction: the cold requests are the slowest ``share`` of the
    distribution, so nothing below ``1 - share`` can see them. A quantile is
    visible when it is at or above that entry point.

    Raise ``ValueError`` for a share outside ``[0, 1]``.
    """
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"share must be in [0, 1], got {share}")
    entry = 1.0 - share
    return Appearance(
        share=share,
        entry=entry,
        visible=tuple(q for q in quantiles if q >= entry),
        hidden=tuple(q for q in quantiles if q < entry),
    )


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
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q must be in [0, 1], got {q}")
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"share must be in [0, 1], got {share}")
    warm_sorted = sorted(warm)
    cold_sorted = sorted(cold)
    if not warm_sorted and not cold_sorted:
        raise ValueError("a mixture needs at least one population")
    if not warm_sorted or not cold_sorted:
        only = warm_sorted or cold_sorted
        rank = max(1, min(len(only), math.ceil(q * len(only))))
        return only[rank - 1]
    for value in sorted(set(warm_sorted) | set(cold_sorted)):
        f_warm = sum(1 for item in warm_sorted if item <= value) / len(warm_sorted)
        f_cold = sum(1 for item in cold_sorted if item <= value) / len(cold_sorted)
        if (1.0 - share) * f_warm + share * f_cold >= q:
            return value
    return max(warm_sorted[-1], cold_sorted[-1])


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
    if boot_s < 0 or period_s <= 0 or datapoints < 1:
        raise ValueError("boot_s >= 0, period_s > 0 and datapoints >= 1")
    alarm_s = datapoints * period_s
    return Reaction(
        alarm_s=alarm_s,
        cooldown_s=policy.scale_out_cooldown_s,
        boot_s=boot_s,
        total_s=round(alarm_s + policy.scale_out_cooldown_s + boot_s, 6),
    )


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
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")
    values = [float(item) for item in work]
    if not values:
        raise ValueError("a signal needs at least one call")
    average = mean(values)
    positive = [value for value in values if value > 0]
    spread = (max(positive) / min(positive)) if positive else 1.0
    cv = round(stdev(values) / average, 6) if average else 0.0
    blind = metric in COUNTING_METRICS
    return Signal(
        metric=metric,
        n=len(values),
        mean=round(average, 6),
        spread=round(spread, 6),
        cv=cv,
        blind=blind,
        observed_cv=0.0 if blind else cv,
    )
