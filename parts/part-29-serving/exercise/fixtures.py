"""The records, constants and three given helpers this exercise shares.

Written down once so the starter, the solution and the grader cannot drift.
Nothing here reaches a network, a daemon, a model or the real environment: a
probe is a list of dependency names, a deadline chain is four numbers, a
Dockerfile is a list of instructions, and a traffic shape is a list of gaps.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

# --- vocabulary --------------------------------------------------------------------

PROBES = ("startup", "liveness", "readiness")
"""The three questions an orchestrator asks, and they are three questions.

Failing ``startup`` delays the other two. Failing ``liveness`` **kills the
container**. Failing ``readiness`` takes the instance out of the load balancer
and changes nothing else -- which is why readiness is the only one allowed to
read a dependency.
"""

STATUSES = ("ok", "degraded", "down")
"""What a probe can conclude, worst last."""

POLICIES = ("published", "degraded-503", "strict")
"""How a status becomes an HTTP code.

``published`` returns 200 for every status -- what the audited service does.
``degraded-503`` returns 503 only when the service cannot answer at all.
``strict`` returns 503 the moment anything required is unavailable.
"""

STAGES = ("handler", "response", "generator")
"""Where a streaming endpoint can fail, which is what decides its status code.

``handler`` is before the response object exists. ``response`` is the moment it
is returned. ``generator`` is inside the body generator, and -- measured
against a real ASGI stack -- a failure there is a ``200`` even when it happens
on the first iteration and produces no bytes at all.
"""

FRAME_KINDS = ("metadata", "chunk", "done", "error")
"""What a frame on a streamed body can be."""

MODES = ("always-on", "scale-to-zero", "per-request")
"""The three lifecycles the audited sources ship between them."""

METRICS = (
    "invocations-per-instance",
    "concurrency",
    "queue-depth",
    "cpu",
    "tokens-per-instance",
)
"""What a scaling policy can track. They are not interchangeable."""

COUNTING_METRICS = frozenset({"invocations-per-instance", "cpu"})
"""The metrics that count requests rather than work, and so cannot see the spread."""

REPORTED = (0.50, 0.90, 0.95, 0.99)
"""The percentiles an objective is usually written in."""

DEFAULT_DATAPOINTS = 3
"""How many breaching periods a managed alarm needs before it fires."""

DEFAULT_PERIOD_S = 60.0
"""How long one of those periods is."""


# --- probes ------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Dependency:
    """Something the service needs, and where it lives.

    ``downstream`` means another process, so restarting this container cannot
    mend it. ``required`` means the service cannot answer a request without it;
    a cache is a dependency and is not required.
    """

    name: str
    downstream: bool = True
    required: bool = True


@dataclass(frozen=True, slots=True)
class ProbeSpec:
    """One probe: which question, which dependencies, which code mapping."""

    kind: str
    checks: tuple[str, ...] = ()
    policy: str = "published"


@dataclass(frozen=True, slots=True)
class ProbeConfig:
    """A probe plus the schedule an orchestrator runs it on."""

    spec: ProbeSpec
    period_s: float = 10.0
    failure_threshold: int = 3


@dataclass(frozen=True, slots=True)
class Reach:
    """Every world a probe could be asked about, and what it answered.

    ``scenarios`` is ``2 ** len(checks)``. ``codes`` and ``statuses`` are the
    distinct values it produced, sorted. ``removing`` counts the scenarios whose
    code takes the instance out of the pool, and ``unfailable`` is ``removing ==
    0`` -- a probe that answers the same thing when everything it names is dead.
    """

    kind: str
    policy: str
    scenarios: int
    codes: tuple[int, ...]
    statuses: tuple[str, ...]
    removing: int
    unfailable: bool


@dataclass(frozen=True, slots=True)
class Crashloop:
    """What a liveness probe does to a container during somebody else's outage.

    ``curable`` is the column a restart count on its own does not have: when the
    trigger is downstream, every one of those restarts replaces a container that
    was working with one that will fail the same probe.
    """

    triggered_by: tuple[str, ...]
    detect_s: float
    restarts: int
    curable: bool
    unavailable_s: float


# --- deadlines ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Hop:
    """One place in a request's path with its own timeout and retry rule.

    ``retries`` is how many *additional* attempts it makes, so ``attempts`` is
    one more than that.
    """

    name: str
    timeout_s: float
    retries: int = 0
    backoff_s: float = 0.0

    @property
    def attempts(self) -> int:
        return 1 + self.retries

    @property
    def needs_s(self) -> float:
        """Worst-case seconds this hop occupies its caller."""
        return self.attempts * self.timeout_s + self.retries * self.backoff_s


@dataclass(frozen=True, slots=True)
class Binding:
    """Which hop's deadline fires, and which ones never can.

    ``unreachable`` holds every hop whose own timeout is at or above the budget
    the hops *above* it impose. The outermost hop is never in it, because
    nothing constrains it; an inward-decreasing chain has none at all.
    """

    hop: str
    timeout_s: float
    unreachable: tuple[str, ...]
    effective_s: float


@dataclass(frozen=True, slots=True)
class Amplification:
    """How many requests one user request becomes, hop by hop."""

    per_hop: tuple[tuple[str, int], ...]
    factor: int
    retrying: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Budget:
    """Whether a hop's attempts fit inside the deadline above it.

    ``started`` counts attempts that begin before the caller gives up.
    ``completed`` counts the ones that can also run to their own timeout inside
    it -- fewer than ``started`` means this hop's timeout can never fire.
    ``wasted`` is ``attempts - started``: requests issued and paid for whose
    answers nobody is left to read.
    """

    hop: str
    needs_s: float
    allowed_s: float
    fits: bool
    started: int
    completed: int
    wasted: int


# --- streaming ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Frame:
    """One object on a streamed body."""

    kind: str
    data: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class Commitment:
    """When a streamed response's status code stops being changeable."""

    stage: str
    status: int
    bytes_sent: int
    reachable: tuple[int, ...]
    committed_at: str


@dataclass(frozen=True, slots=True)
class Termination:
    """Can the client tell a finished stream from a dead one?"""

    has_done: bool
    chunk_terminated: bool
    decidable: bool
    reason: str


@dataclass(frozen=True, slots=True)
class Divergence:
    """What a cache did to an answer's text on the way back out."""

    direct: str
    replayed: str
    equal: bool
    lost: tuple[tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class Step:
    """One thing a service does on startup.

    ``singleton`` means it must happen once for the whole service rather than
    once per process -- creating an index, claiming a poll loop, running a
    migration.
    """

    name: str
    singleton: bool = False
    cost_s: float = 0.0


@dataclass(frozen=True, slots=True)
class PerWorker:
    """What ``--workers N`` does to a startup sequence."""

    workers: int
    repeated: tuple[str, ...]
    duplicated: int
    wasted_s: float


# --- the image ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Instruction:
    """One Dockerfile instruction, already parsed.

    ``sources`` is empty for anything that is not a ``COPY`` or ``ADD``. A
    source of ``"."`` means the whole build context.
    """

    kind: str
    args: str
    sources: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Rebuild:
    """Which build steps a change to one context path invalidates."""

    changed: str
    rebuilt: tuple[str, ...]
    cached: tuple[str, ...]
    first: str


# --- deployment --------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Target:
    """One deployment of one service."""

    name: str
    mode: str
    boot_ms: float
    load_ms: float = 0.0
    idle_timeout_s: float = 0.0
    min_instances: int = 0


@dataclass(frozen=True, slots=True)
class ColdShare:
    """How many requests paid a cold start, and where the number came from."""

    mode: str
    n: int
    cold: int
    share: float
    source: str


@dataclass(frozen=True, slots=True)
class Appearance:
    """Which reported percentiles a cold start of this size shows up in."""

    share: float
    entry: float
    visible: tuple[float, ...]
    hidden: tuple[float, ...]


# --- autoscaling -------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Policy:
    """A target-tracking scaling policy.

    ``adjustment`` is what gets added to ``target_value`` on the way to the API.
    The audited script does ``target_value=self.target_value + 1``, so a caller
    asking for four gets a policy tracking five and the object still says four.
    """

    metric: str
    target_value: float
    min_capacity: int = 1
    max_capacity: int = 6
    scale_out_cooldown_s: float = 200.0
    scale_in_cooldown_s: float = 200.0
    adjustment: float = 0.0

    @property
    def applied_target(self) -> float:
        return self.target_value + self.adjustment


@dataclass(frozen=True, slots=True)
class Reaction:
    """How long a target-tracking policy takes to add one instance."""

    alarm_s: float
    cooldown_s: float
    boot_s: float
    total_s: float


@dataclass(frozen=True, slots=True)
class Signal:
    """How much of the work a scaling metric can see.

    ``cv`` is the variation in the workload; ``observed_cv`` is the variation
    the *policy* sees, which is zero for a metric that counts requests. The pair
    is the finding.
    """

    metric: str
    n: int
    mean: float
    spread: float
    cv: float
    blind: bool
    observed_cv: float


# --- given helpers -----------------------------------------------------------------


def mean(values: Sequence[float]) -> float:
    """Arithmetic mean. Given, and never the answer to anything here."""
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def stdev(values: Sequence[float]) -> float:
    """Population standard deviation. Given."""
    values = list(values)
    if not values:
        return 0.0
    average = mean(values)
    return math.sqrt(sum((value - average) ** 2 for value in values) / len(values))


def subsets(names: Sequence[str]) -> list[dict[str, bool]]:
    """Every world in which some subset of ``names`` is down. Given.

    ``2 ** len(names)`` dictionaries, the first with everything up. Exhaustive
    rather than sampled, because the question a probe audit asks is whether a
    code is *reachable* and not how often it happens.
    """
    out: list[dict[str, bool]] = []
    for mask in range(2 ** len(names)):
        out.append({name: not (mask >> index) & 1 for index, name in enumerate(names)})
    return out
