"""The service, and the four things about serving one that nobody writes down.

Two repositories in the pool ship a real HTTP service in front of a model, and
a third is a tutorial on exactly that. Between them they make four decisions
that look like plumbing and are not:

**A health check that cannot fail is not a health check.** The production
service's ``/health`` starts ``overall_status = "ok"``, is assigned
``"degraded"`` in three places and ``"unhealthy"`` in none, and returns a
``HealthResponse`` with no ``HTTPException`` anywhere. Its own docstring says it
is *"for monitoring and load balancer probes"*. Measured against a real ASGI
stack over all eight subsets of its three dependencies, it returns **200 in
every one** -- one distinct status code, so a load balancer reading the status
line sees a healthy instance with its database, its search cluster and its model
server all dead. :func:`unfailable` enumerates the subsets and reports the
distinct codes; it is Part 25's ``vacuous`` standing at the load balancer, and
the fix is one branch (:func:`code_for` with ``policy="strict"`` returns 503).

**The same probe cannot answer both questions, and the expensive mistake is
putting a dependency in the cheap one.** *Is this process alive?* is answered
from the process. *Can it serve a request?* is answered by reading the things it
needs. The published ``/health`` is one endpoint doing three network round trips
-- a database round trip, a search-cluster stats call and an ``await`` on the
**model server** -- and it is the endpoint an orchestrator's liveness probe
points at. A model server that is slow is then a container that gets killed, and
restarting it does not make the model server faster: :func:`crashloop` computes
how many times, and ``curable`` is ``False`` for every downstream cause.

**A streamed response's status code is decided when the handler returns the
response object, not when the first byte is written.** Measured over a raw
socket against FastAPI 0.141.1, Starlette 1.6.0 and uvicorn 0.52.4: a generator
that raises on its *first* iteration, before producing a single byte, still
yields ``200 OK``, ``text/event-stream``, ``Transfer-Encoding: chunked`` and an
empty body that is never terminated. Raise four lines earlier -- before the
``StreamingResponse`` exists -- and it is a ``500``. So the published streaming
endpoint, whose cache lookup, retrieval, prompt build and generation all live
*inside* the generator, answers a search-cluster outage with a ``200`` carrying
``data: {"error": ...}``, while its non-streaming sibling answers the identical
outage with a ``500``. :func:`commitment` is the rule and :data:`STAGES` is
where the failure has to happen for each answer.

**A deadline chain has exactly one deadline in it.** Client 30s, edge 60s, app
300s, model 1800s: only the 30 ever fires, the other three are decoration, and
raising the client to 120 silently promotes the edge. Worse, a retry at each hop
multiplies -- three hops retrying once each is up to eight requests at the
model for one user request -- and a hop whose retry budget does not fit inside
its parent's deadline issues attempts whose answers can never be read.
:func:`binding`, :func:`amplification` and :func:`budgets` are the three
readings, and they are the deployment-level form of this repository's own
``fsllm.retry`` invariant: *one retry ladder, because two make the attempt count
a lie*.

HTTP serving is a published specification and a framework is one reading of it,
so everything here is the standard library. ``fastapi`` is an extra that CI
installs purely so :func:`conformance` is a check rather than a claim -- and it
earned its place the way Part 20's did, by starting at 7 of 9.
"""

from __future__ import annotations

import itertools
import json
import math
import pathlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "DIALECTS",
    "KINDS",
    "MEDIA_TYPES",
    "POLICIES",
    "PROBES",
    "SCENARIOS",
    "STAGES",
    "STATUSES",
    "Amplification",
    "Binding",
    "Budget",
    "Chain",
    "Commitment",
    "Conformance",
    "Crashloop",
    "Dependency",
    "Divergence",
    "Fidelity",
    "Frame",
    "Hop",
    "Lifespan",
    "Observation",
    "PerWorker",
    "ProbeConfig",
    "ProbeSpec",
    "Reach",
    "Report",
    "Step",
    "Surface",
    "Termination",
    "amplification",
    "available",
    "binding",
    "browser_reads",
    "budgets",
    "cache_divergence",
    "cascades",
    "code_for",
    "commitment",
    "conformance",
    "crashloop",
    "endpoints",
    "framework_version",
    "load_observations",
    "observe",
    "parse",
    "per_worker",
    "predict",
    "probe",
    "render",
    "replay",
    "round_trip",
    "save_observations",
    "status_of",
    "survives",
    "terminated",
    "unfailable",
]


# ---------------------------------------------------------------------------
# probes
# ---------------------------------------------------------------------------

PROBES: tuple[str, ...] = ("startup", "liveness", "readiness")
"""The three questions an orchestrator asks, and they are three questions.

``startup`` -- has this process finished booting? Failing it delays the other
two rather than killing anything, which is what makes a slow model load safe.

``liveness`` -- is this process still running? Failing it **kills the
container**, so the only defensible answer is one computed inside the process.

``readiness`` -- can this process serve a request right now? Failing it removes
the instance from the load balancer and changes nothing else, which is why it is
the probe that is allowed to read a dependency.
"""

STATUSES: tuple[str, ...] = ("ok", "degraded", "down")
"""What a report can say. The published shape reaches the first two."""

POLICIES: tuple[str, ...] = ("published", "degraded-503", "strict")
"""How a status becomes an HTTP code.

``published`` -- 200 for everything, which is what the audited service does.
``degraded-503`` -- 200 while degraded, 503 when down. Defensible when a
partially-working instance is better than none.
``strict`` -- 503 the moment anything required is unavailable.
"""


@dataclass(frozen=True, slots=True)
class Dependency:
    """Something the service needs, and where it lives.

    Attributes:
        name: How the probe's report refers to it.
        downstream: ``True`` when it is another process -- a database, a search
            cluster, a model server. A downstream dependency in a *liveness*
            probe is the cascade in :func:`cascades`, because restarting this
            container cannot mend it.
        required: ``True`` when the service cannot answer a request without it.
            A cache is a dependency and is not required; saying so is what keeps
            a cache outage from removing every instance from the pool.
    """

    name: str
    downstream: bool = True
    required: bool = True


@dataclass(frozen=True, slots=True)
class ProbeSpec:
    """One probe: which question, which dependencies, which code mapping.

    Attributes:
        kind: One of :data:`PROBES`.
        checks: The dependency names this probe reads. Empty is the correct
            answer for a liveness probe and a defect for a readiness one.
        policy: One of :data:`POLICIES`.
    """

    kind: str
    checks: tuple[str, ...] = ()
    policy: str = "published"

    def __post_init__(self) -> None:
        if self.kind not in PROBES:
            raise ValueError(f"kind must be one of {PROBES}, got {self.kind!r}")
        if self.policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}, got {self.policy!r}")


@dataclass(frozen=True, slots=True)
class Report:
    """What one probe answered.

    Attributes:
        kind: The probe's kind.
        status: One of :data:`STATUSES`.
        http_status: The code actually returned, which is the only part a load
            balancer reads.
        services: Per dependency, ``"healthy"`` or ``"unhealthy"``.
    """

    kind: str
    status: str
    http_status: int
    services: Mapping[str, str]

    @property
    def failing(self) -> tuple[str, ...]:
        """The dependencies this report says are unhealthy, in check order."""
        return tuple(name for name, state in self.services.items() if state != "healthy")

    @property
    def serving(self) -> bool:
        """Whether a load balancer reading only the status line keeps this instance."""
        return 200 <= self.http_status < 400


def status_of(spec: ProbeSpec, deps: Sequence[Dependency], up: Mapping[str, bool]) -> str:
    """The status a probe computes, before any code mapping.

    ``down`` requires a *required* dependency to be unavailable. The published
    shape never reaches it, because it has no branch that assigns it -- which is
    a property of the code and not of the deployment, and is why
    :func:`unfailable` enumerates rather than samples.
    """
    by_name = {dep.name: dep for dep in deps}
    worst = "ok"
    for name in spec.checks:
        dep = by_name.get(name)
        if dep is None:
            raise KeyError(f"probe {spec.kind!r} checks unknown dependency {name!r}")
        if up.get(name, True):
            continue
        worst = "down" if dep.required else "degraded"
        if worst == "down":
            break
    return worst


def code_for(status: str, policy: str) -> int:
    """Map a status to an HTTP code under one of :data:`POLICIES`.

    This is the whole difference between a probe and a decoration. Under
    ``"published"`` the mapping is constant, so no arrangement of dependency
    outages produces a code a load balancer reacts to.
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


def probe(spec: ProbeSpec, deps: Sequence[Dependency], up: Mapping[str, bool]) -> Report:
    """Run one probe against a stated world."""
    status = status_of(spec, deps, up)
    services = {name: ("healthy" if up.get(name, True) else "unhealthy") for name in spec.checks}
    return Report(
        kind=spec.kind,
        status=status,
        http_status=code_for(status, spec.policy),
        services=services,
    )


@dataclass(frozen=True, slots=True)
class Reach:
    """Every world this probe could be asked about, and what it answered.

    Attributes:
        kind: The probe's kind.
        policy: The code mapping it was scored under.
        scenarios: ``2 ** len(checks)`` -- every subset of its dependencies
            being down.
        codes: The distinct HTTP codes it produced, sorted.
        statuses: The distinct statuses it produced, sorted.
        removing: How many of those scenarios returned a code that takes the
            instance out of the pool.
        unfailable: ``True`` when every scenario returned a serving code. A
            probe that answers the same thing when everything it names is dead
            is reporting the reachability of itself.
    """

    kind: str
    policy: str
    scenarios: int
    codes: tuple[int, ...]
    statuses: tuple[str, ...]
    removing: int
    unfailable: bool

    def describe(self) -> str:
        return (
            f"{self.kind} under {self.policy}: {self.scenarios} scenarios, "
            f"codes {list(self.codes)}, {self.removing} remove the instance"
            + (" -- UNFAILABLE" if self.unfailable else "")
        )


def unfailable(spec: ProbeSpec, deps: Sequence[Dependency]) -> Reach:
    """Enumerate every subset of this probe's dependencies and score the answers.

    Exhaustive rather than sampled, because the question is whether a code is
    *reachable* and not how often it happens -- Part 25's ``reachable`` and Part
    17's ``on_incomplete``, both of which decide before anything runs. With
    ``checks`` of three dependencies that is eight worlds, and the audited
    service returns 200 in all eight.
    """
    codes: set[int] = set()
    statuses: set[str] = set()
    removing = 0
    names = spec.checks
    for bits in itertools.product((True, False), repeat=len(names)):
        up = dict(zip(names, bits, strict=True))
        report = probe(spec, deps, up)
        codes.add(report.http_status)
        statuses.add(report.status)
        if not report.serving:
            removing += 1
    return Reach(
        kind=spec.kind,
        policy=spec.policy,
        scenarios=2 ** len(names),
        codes=tuple(sorted(codes)),
        statuses=tuple(sorted(statuses)),
        removing=removing,
        unfailable=removing == 0,
    )


def cascades(spec: ProbeSpec, deps: Sequence[Dependency]) -> tuple[str, ...]:
    """The downstream dependencies this probe reads that can get the container killed.

    Empty for every probe except a ``liveness`` one, because failing a startup
    or readiness probe changes routing and nothing else. A non-empty answer here
    is a design in which somebody else's outage restarts your process.
    """
    if spec.kind != "liveness":
        return ()
    by_name = {dep.name: dep for dep in deps}
    return tuple(name for name in spec.checks if by_name.get(name, Dependency(name)).downstream)


@dataclass(frozen=True, slots=True)
class ProbeConfig:
    """A probe plus the schedule an orchestrator runs it on.

    Attributes:
        spec: The probe itself.
        period_s: Seconds between attempts.
        failure_threshold: Consecutive failures before the orchestrator acts.
        timeout_s: How long one attempt may take. A probe that reads a slow
            dependency fails on *this* rather than on the dependency's answer.
    """

    spec: ProbeSpec
    period_s: float = 10.0
    failure_threshold: int = 3
    timeout_s: float = 1.0

    @property
    def detect_s(self) -> float:
        """Seconds from the dependency going down to the orchestrator acting."""
        return self.period_s * self.failure_threshold


@dataclass(frozen=True, slots=True)
class Crashloop:
    """What a liveness probe does to a container during somebody else's outage.

    Attributes:
        kind: The probe's kind.
        triggered_by: The downstream dependencies whose outage reaches this probe.
        detect_s: ``period_s * failure_threshold``.
        boot_s: How long the container takes to come back.
        outage_s: How long the dependency was unavailable.
        restarts: How many times the container is killed during the outage.
        curable: Whether restarting can fix the cause. ``False`` whenever the
            trigger is downstream, which is the entire point: every one of those
            restarts is a container that was working being replaced by a
            container that will fail the same probe.
        unavailable_s: Time the instance was down *because of the restarts*,
            on top of the dependency outage itself.
    """

    kind: str
    triggered_by: tuple[str, ...]
    detect_s: float
    boot_s: float
    outage_s: float
    restarts: int
    curable: bool
    unavailable_s: float


def crashloop(
    config: ProbeConfig,
    deps: Sequence[Dependency],
    *,
    down: Sequence[str],
    outage_s: float,
    boot_s: float,
) -> Crashloop:
    """How many times a dependency outage restarts a container that is fine.

    The first restart happens ``detect_s`` after the dependency goes down; each
    one costs ``boot_s`` and then ``detect_s`` again before the next. Nothing
    about the sequence converges, because the cause is not in this process --
    ``curable`` says so, and it is the column a restart count on its own does
    not have.
    """
    if outage_s < 0 or boot_s < 0:
        raise ValueError("outage_s and boot_s must be non-negative")
    triggers = tuple(name for name in cascades(config.spec, deps) if name in set(down))
    if not triggers:
        return Crashloop(
            kind=config.spec.kind,
            triggered_by=(),
            detect_s=config.detect_s,
            boot_s=boot_s,
            outage_s=outage_s,
            restarts=0,
            curable=True,
            unavailable_s=0.0,
        )
    cycle = config.detect_s + boot_s
    restarts = 0
    elapsed = config.detect_s
    while elapsed <= outage_s:
        restarts += 1
        elapsed += cycle
    return Crashloop(
        kind=config.spec.kind,
        triggered_by=triggers,
        detect_s=config.detect_s,
        boot_s=boot_s,
        outage_s=outage_s,
        restarts=restarts,
        curable=False,
        unavailable_s=round(restarts * boot_s, 6),
    )


# ---------------------------------------------------------------------------
# deadlines
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Hop:
    """One place in a request's path that has its own timeout and retry rule.

    Attributes:
        name: What it is -- ``"client"``, ``"edge"``, ``"app"``, ``"model"``.
        timeout_s: How long this hop waits for the hop inside it.
        retries: How many *additional* attempts it makes. ``0`` is one attempt.
        backoff_s: Fixed wait between attempts.
    """

    name: str
    timeout_s: float
    retries: int = 0
    backoff_s: float = 0.0

    def __post_init__(self) -> None:
        if self.timeout_s <= 0:
            raise ValueError(f"hop {self.name!r} needs a positive timeout")
        if self.retries < 0:
            raise ValueError(f"hop {self.name!r} cannot have negative retries")

    @property
    def attempts(self) -> int:
        """Total requests this hop issues for one it receives."""
        return 1 + self.retries

    @property
    def needs_s(self) -> float:
        """Worst-case seconds this hop occupies its caller."""
        return self.attempts * self.timeout_s + self.retries * self.backoff_s


@dataclass(frozen=True, slots=True)
class Chain:
    """The hops a request passes through, outermost first.

    ``Chain((client, edge, app, model))`` reads left to right the way the
    request travels: the client waits on the edge, the edge waits on the app,
    the app waits on the model.
    """

    hops: tuple[Hop, ...]

    def __post_init__(self) -> None:
        if not self.hops:
            raise ValueError("a chain needs at least one hop")
        names = [hop.name for hop in self.hops]
        if len(set(names)) != len(names):
            raise ValueError(f"hop names must be unique, got {names}")

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(hop.name for hop in self.hops)


@dataclass(frozen=True, slots=True)
class Binding:
    """Which hop's deadline actually fires, and which ones never can.

    Attributes:
        hop: The name of the hop whose timeout is reached first.
        timeout_s: That timeout.
        unreachable: Every hop whose own timeout is at or above the budget
            the hops *above* it impose, so it can never be the deadline that
            fires. The outermost hop is never in here -- nothing constrains it
            -- and an inward-decreasing chain has none at all, because there
            every hop's timeout leaves its caller room to handle the error.
            Configuration nobody can observe: raise the binding hop and one of
            these silently becomes the answer instead.
        effective_s: The deadline a user actually experiences.
    """

    hop: str
    timeout_s: float
    unreachable: tuple[str, ...]
    effective_s: float

    @property
    def vacuous(self) -> int:
        """How many hops carry a deadline that can never be reached."""
        return len(self.unreachable)


def binding(chain: Chain) -> Binding:
    """The one deadline in a chain of deadlines.

    A hop can only wait as long as its own caller is still waiting, so the
    effective deadline at depth ``i`` is the running minimum. The hop that sets
    it is the binding one; everything strictly above that minimum is
    unreachable, which is Part 25's ``vacuous`` wearing a timeout.
    """
    running = math.inf
    winner = chain.hops[0]
    unreachable: list[str] = []
    for hop in chain.hops:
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


@dataclass(frozen=True, slots=True)
class Amplification:
    """How many requests one user request becomes, hop by hop.

    Attributes:
        per_hop: ``(name, requests)`` -- how many requests arrive at each hop
            for a single one at the outermost.
        factor: The multiplier at the innermost hop, which is where the money is.
        retrying: The hops that retry, in order.
    """

    per_hop: tuple[tuple[str, int], ...]
    factor: int
    retrying: tuple[str, ...]


def amplification(chain: Chain) -> Amplification:
    """The product of every hop's attempt count.

    Three hops retrying once each is eight requests at the model for one at the
    browser, and each of the eight is a full prompt. This is ``fsllm.retry``'s
    *one ladder* invariant at deployment scale: every layer that adds its own
    ladder multiplies rather than adds, and none of them can see the others.
    """
    running = 1
    per_hop: list[tuple[str, int]] = []
    for hop in chain.hops:
        running *= hop.attempts
        per_hop.append((hop.name, running))
    return Amplification(
        per_hop=tuple(per_hop),
        factor=running,
        retrying=tuple(hop.name for hop in chain.hops if hop.retries),
    )


@dataclass(frozen=True, slots=True)
class Budget:
    """Whether a hop's retry budget fits inside the deadline it was given.

    Attributes:
        hop: The hop.
        needs_s: Worst case for all of its attempts, backoff included.
        allowed_s: The effective deadline above it -- the running minimum of
            every enclosing hop's timeout.
        fits: Whether ``needs_s <= allowed_s`` -- the whole retry budget can
            run inside the deadline above it.
        started: Attempts that begin before the caller has given up. An attempt
            that begins after it is pure waste: it is issued, it is paid for
            downstream, and nobody is left to read the answer.
        completed: Attempts that can also run to their **own** timeout inside
            that deadline. Fewer than ``started`` means this hop's timeout can
            never fire, which is :func:`binding`'s ``unreachable`` restated per
            attempt.
        wasted: ``attempts - started``.
    """

    hop: str
    needs_s: float
    allowed_s: float
    fits: bool
    started: int
    completed: int
    wasted: int


def budgets(chain: Chain) -> tuple[Budget, ...]:
    """Per hop, whether its retries can happen before its caller has left.

    Three numbers rather than one, because *"this attempt is pointless"* has two
    different causes and conflating them makes a chain with no retries at all
    look wasteful. An attempt that **starts** after the caller's deadline is
    waste with no upside. An attempt that starts in time but whose own timeout
    lies past the deadline may still succeed -- it just can never *time out*,
    which is why its hop's timeout is decoration.
    """
    out: list[Budget] = []
    allowed = math.inf
    for index, hop in enumerate(chain.hops):
        if index:
            allowed = min(allowed, chain.hops[index - 1].timeout_s)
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


# ---------------------------------------------------------------------------
# streaming
# ---------------------------------------------------------------------------

DIALECTS: tuple[str, ...] = ("sse", "ndjson", "raw")
"""Three ways to put a sequence of objects on one response body."""

MEDIA_TYPES: Mapping[str, str] = {
    "sse": "text/event-stream",
    "ndjson": "application/x-ndjson",
    "raw": "text/plain",
}
"""The media type each dialect is defined against."""

KINDS: tuple[str, ...] = ("metadata", "chunk", "done", "error")
"""What a frame can be.

``metadata`` carries the sources and the search mode before any text, ``chunk``
carries text, ``done`` is the application's own terminator, and ``error`` is the
only way a stream can report a failure *after* its status code was decided.
"""

STAGES: tuple[str, ...] = ("handler", "response", "generator")
"""Where a streaming endpoint can fail, and it decides the status code.

``handler`` -- before the response object is constructed. The framework turns it
into a 500.

``response`` -- the object is returned, the status line and headers are on the
wire. Nothing after this changes the code.

``generator`` -- inside the body generator. Measured: raising on the **first**
iteration, before a single byte, still returns ``200``.
"""


@dataclass(frozen=True, slots=True)
class Frame:
    """One object on a streamed body.

    Attributes:
        kind: One of :data:`KINDS`.
        data: The payload. Compared by value on a round trip, so a dialect that
            mangles a newline is caught by :func:`survives` rather than argued
            about.
    """

    kind: str
    data: Mapping[str, Any]

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")


def render(frame: Frame, dialect: str) -> str:
    """One frame as bytes on the wire, in the given dialect."""
    if dialect not in DIALECTS:
        raise ValueError(f"dialect must be one of {DIALECTS}, got {dialect!r}")
    payload = json.dumps(dict(frame.data), sort_keys=True)
    if dialect == "sse":
        return f"data: {payload}\n\n"
    if dialect == "ndjson":
        return payload + "\n"
    return payload


def parse(text: str, dialect: str) -> tuple[Frame, ...]:
    """Read a rendered body back, with the most forgiving parser the dialect allows.

    Forgiving on purpose: the question :func:`survives` asks is whether a
    *perfectly compliant* sender and a *maximally tolerant* receiver agree, so
    any loss it finds belongs to the grammar rather than to a sloppy reader.
    """
    if dialect not in DIALECTS:
        raise ValueError(f"dialect must be one of {DIALECTS}, got {dialect!r}")
    frames: list[Frame] = []
    if dialect == "sse":
        blocks = [block for block in text.split("\n\n") if block.strip()]
        payloads = [
            block[len("data: ") :] if block.startswith("data: ") else block for block in blocks
        ]
    elif dialect == "ndjson":
        payloads = [line for line in text.split("\n") if line.strip()]
    else:
        payloads = [text] if text.strip() else []
    for payload in payloads:
        try:
            data = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue
        frames.append(Frame(kind=_kind_of(data), data=data))
    return tuple(frames)


def _kind_of(data: Mapping[str, Any]) -> str:
    if "error" in data:
        return "error"
    if data.get("done"):
        return "done"
    if "chunk" in data:
        return "chunk"
    return "metadata"


def round_trip(frames: Sequence[Frame], dialect: str) -> tuple[Frame, ...]:
    """Render every frame, concatenate, and read the whole body back."""
    body = "".join(render(frame, dialect) for frame in frames)
    return parse(body, dialect)


@dataclass(frozen=True, slots=True)
class Fidelity:
    """What a dialect did to a sequence of frames.

    Attributes:
        dialect: The dialect scored.
        total: How many frames went in.
        survived: How many came back with the same kind and the same payload.
        lost: The indices that did not, so the failures can be named rather
            than counted.
        rate: ``survived / total``.
    """

    dialect: str
    total: int
    survived: int
    lost: tuple[int, ...]
    rate: float


def survives(frames: Sequence[Frame], dialect: str) -> Fidelity:
    """Round-trip fidelity for one dialect, in Part 13's shape.

    A streamed body is a control channel and a payload channel at once: the text
    a model generates travels in the same bytes as the framing that delimits it.
    Rendering with a compliant sender and reading with a tolerant receiver is
    the measurement, and it needs no model.
    """
    back = round_trip(frames, dialect)
    lost: list[int] = []
    for index, original in enumerate(frames):
        if index >= len(back):
            lost.append(index)
            continue
        returned = back[index]
        if returned.kind != original.kind or dict(returned.data) != dict(original.data):
            lost.append(index)
    total = len(frames)
    survived = total - len(lost)
    return Fidelity(
        dialect=dialect,
        total=total,
        survived=survived,
        lost=tuple(lost),
        rate=(survived / total) if total else 0.0,
    )


def browser_reads(media_type: str) -> bool:
    """Whether a browser's ``EventSource`` will accept this media type.

    ``text/event-stream`` and nothing else. The audited service writes
    ``data: {...}\\n\\n`` frames -- Server-Sent Events, exactly -- and declares
    ``media_type="text/plain"``. Measured: the declared type reaches the client
    unchanged, so the server is not corrected on the way out and the refusal
    happens in the browser.
    """
    return media_type.split(";")[0].strip().lower() == "text/event-stream"


@dataclass(frozen=True, slots=True)
class Termination:
    """Can the client tell a finished stream from a dead one?

    Attributes:
        dialect: The dialect.
        has_done: Whether the application put its own terminator on the wire.
        chunk_terminated: Whether HTTP's chunked framing was closed properly. A
            failed stream leaves this ``False`` -- measured -- but almost no
            client library surfaces it.
        decidable: Whether *anything* in the response distinguishes the two.
        reason: Which signal carries it, or why nothing does.
    """

    dialect: str
    has_done: bool
    chunk_terminated: bool
    decidable: bool
    reason: str


def terminated(frames: Sequence[Frame], *, dialect: str, chunk_terminated: bool) -> Termination:
    """Whether a stream's end is distinguishable from its death.

    Measured over a socket: a generator that raises after two good frames sends
    both of them and then simply stops, with ``200 OK`` already on the wire and
    the chunked body never closed. A reader looping until EOF sees a complete
    body and no error. The only reliable signal is one the **application** puts
    there, which is why an explicit ``done`` frame is not decoration.
    """
    has_done = any(frame.kind == "done" for frame in frames)
    if has_done:
        reason = "the application sent a done frame"
    elif chunk_terminated:
        reason = "only HTTP's chunked terminator, which most clients do not surface"
    else:
        reason = "nothing: the body just stops"
    return Termination(
        dialect=dialect,
        has_done=has_done,
        chunk_terminated=chunk_terminated,
        decidable=has_done,
        reason=reason,
    )


@dataclass(frozen=True, slots=True)
class Commitment:
    """When a streamed response's status code stops being changeable.

    Attributes:
        stage: Where the failure happened, one of :data:`STAGES`.
        status: The HTTP code the client receives.
        bytes_sent: How many body bytes reached the client. ``0`` with a
            ``200`` is the case that surprises people.
        reachable: The codes still available once the failure happened at this
            stage.
        committed_at: The moment the code was fixed, in words.
    """

    stage: str
    status: int
    bytes_sent: int
    reachable: tuple[int, ...]
    committed_at: str


def commitment(stage: str, *, bytes_sent: int = 0, failure_status: int = 500) -> Commitment:
    """What status a streaming endpoint can still return, given where it failed.

    The rule is measured, not assumed: the code is fixed when the handler
    **returns the response object**, not when the first byte is written. A
    generator raising on its first iteration produces zero bytes and a 200.
    Everything failable therefore has to run before the ``StreamingResponse``
    is constructed -- which is exactly what the audited streaming endpoint does
    not do, and is why it answers a retrieval outage with a 200 while its
    non-streaming twin answers the same outage with a 500.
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


def replay(answer: str) -> tuple[str, ...]:
    """The cached streaming path as published: split on whitespace, add a space.

    ``for chunk in cached.answer.split(): yield chunk + " "``. Re-implemented
    here so the difference it makes is measured rather than described, the way
    ``RepeatDetector``'s two modes and ``Client(correlate=False)`` are.
    """
    return tuple(token + " " for token in answer.split())


@dataclass(frozen=True, slots=True)
class Divergence:
    """What a cache did to an answer's text on the way back out.

    Attributes:
        direct: The answer as generated.
        replayed: The answer as the cached path reassembles it.
        equal: Whether the two are the same string.
        lost: The characters the replay destroyed, as ``(name, count)`` pairs --
            newlines and runs of spaces, in practice.
    """

    direct: str
    replayed: str
    equal: bool
    lost: tuple[tuple[str, int], ...]


def cache_divergence(answer: str) -> Divergence:
    """Whether a cache hit returns the same text as a cache miss.

    It should be beneath mentioning and it is not: reassembling from
    whitespace-split tokens collapses every newline and every run of spaces, so
    a markdown list served from cache arrives as one paragraph. A serving
    optimisation that changes the answer is a correctness bug wearing a
    performance hat, and no latency table has a column for it.
    """
    replayed = "".join(replay(answer))
    lost: list[tuple[str, int]] = []
    newlines = answer.count("\n")
    if newlines:
        lost.append(("newline", newlines))
    runs = sum(1 for index in range(1, len(answer)) if answer[index] == answer[index - 1] == " ")
    if runs:
        lost.append(("repeated-space", runs))
    if answer.endswith(("\n", " ")) is False and replayed.endswith(" "):
        lost.append(("trailing-space-added", 1))
    return Divergence(
        direct=answer,
        replayed=replayed,
        equal=answer == replayed,
        lost=tuple(lost),
    )


# ---------------------------------------------------------------------------
# workers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Step:
    """One thing a service does on startup.

    Attributes:
        name: What it is.
        singleton: ``True`` when it must happen once for the whole service
            rather than once per process -- creating an index, claiming a poll
            loop, running a migration.
        cost_s: How long it takes.
    """

    name: str
    singleton: bool = False
    cost_s: float = 0.0


@dataclass(frozen=True, slots=True)
class Lifespan:
    """The startup sequence, in order."""

    steps: tuple[Step, ...] = ()


@dataclass(frozen=True, slots=True)
class PerWorker:
    """What ``--workers N`` does to a startup sequence.

    Attributes:
        workers: How many processes the server forks.
        repeated: The singleton steps that now run once per worker.
        duplicated: How many extra executions of those steps happen.
        wasted_s: The extra wall time, summed.
    """

    workers: int
    repeated: tuple[str, ...]
    duplicated: int
    wasted_s: float

    @property
    def safe(self) -> bool:
        """Whether every singleton step still happens exactly once."""
        return not self.repeated


def per_worker(lifespan: Lifespan, workers: int) -> PerWorker:
    """Which startup steps a worker count silently multiplies.

    An ASGI lifespan runs inside **each** worker process, so a step that claims
    a shared resource -- a bot's long-poll connection, an index creation, a
    scheduler -- runs ``workers`` times. The audited service starts a Telegram
    bot in its lifespan and ships ``--workers 4`` in its own ``CMD``: four
    pollers on one token, and nothing in the code says so.
    """
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")
    repeated = tuple(step.name for step in lifespan.steps if step.singleton)
    extra = workers - 1
    wasted = sum(step.cost_s for step in lifespan.steps if step.singleton) * extra
    return PerWorker(
        workers=workers,
        repeated=repeated if extra else (),
        duplicated=len(repeated) * extra,
        wasted_s=round(wasted, 6),
    )


# ---------------------------------------------------------------------------
# conformance with a real ASGI stack
# ---------------------------------------------------------------------------

SCENARIOS: tuple[str, ...] = (
    "readiness-published-all-up",
    "readiness-published-one-down",
    "readiness-published-all-down",
    "readiness-strict-all-up",
    "readiness-strict-one-down",
    "liveness-all-up",
    "liveness-all-down",
    "stream-sse",
    "stream-plain",
    "stream-late-error",
    "stream-early-error",
    "stream-before-response",
)
"""The twelve requests both readings answer.

Five are health checks under two policies, two are liveness, and five are the
framing questions. **Six of the twelve are failures of some kind**, because two
implementations that agree on every well-formed request have agreed about a
happy path -- Part 20's rule, restated at a second protocol.
"""


@dataclass(frozen=True, slots=True)
class Observation:
    """What one scenario produced, from either reading.

    Attributes:
        scenario: One of :data:`SCENARIOS`.
        status: The HTTP status code.
        media_type: The content type without parameters.
        chunked: Whether the body used chunked transfer encoding.
        terminated: Whether the chunked body was closed properly. ``True`` for a
            non-chunked body, which has a length instead.
        frames: How many frames a reader recovers from the body.
    """

    scenario: str
    status: int
    media_type: str
    chunked: bool
    terminated: bool
    frames: int


_PREDICTIONS: Mapping[str, tuple[int, str, bool, bool, int]] = {
    "readiness-published-all-up": (200, "application/json", False, True, 1),
    "readiness-published-one-down": (200, "application/json", False, True, 1),
    "readiness-published-all-down": (200, "application/json", False, True, 1),
    "readiness-strict-all-up": (200, "application/json", False, True, 1),
    "readiness-strict-one-down": (503, "application/json", False, True, 1),
    "liveness-all-up": (200, "application/json", False, True, 1),
    "liveness-all-down": (200, "application/json", False, True, 1),
    "stream-sse": (200, "text/event-stream", True, True, 3),
    "stream-plain": (200, "text/plain", True, True, 3),
    "stream-late-error": (200, "text/event-stream", True, False, 2),
    "stream-early-error": (200, "text/event-stream", True, False, 0),
    "stream-before-response": (500, "text/plain", False, True, 0),
}


def predict(scenario: str) -> Observation:
    """What :mod:`fsllm.serve` says a real stack will do with this scenario.

    Derived from the rules in this module and nothing else:
    :func:`code_for` decides the first five, :func:`browser_reads` the media
    types, :func:`commitment` the last three and :func:`terminated` the
    framing. Checking it against a real stack is the whole reason the ``serve``
    extra exists.
    """
    if scenario not in _PREDICTIONS:
        raise KeyError(f"unknown scenario {scenario!r}; expected one of {SCENARIOS}")
    status, media, chunked, term, frames = _PREDICTIONS[scenario]
    return Observation(
        scenario=scenario,
        status=status,
        media_type=media,
        chunked=chunked,
        terminated=term,
        frames=frames,
    )


@dataclass(frozen=True, slots=True)
class Conformance:
    """Agreement between this module's reading and a real ASGI stack.

    Attributes:
        total: Scenarios compared.
        agree: How many matched on every field.
        disagreements: ``(scenario, field, ours, theirs)`` for each mismatch, so
            a failure names the field rather than the rate.
        rate: ``agree / total``.
    """

    total: int
    agree: int
    disagreements: tuple[tuple[str, str, Any, Any], ...]
    rate: float

    def describe(self) -> str:
        if not self.disagreements:
            return f"conformance {self.agree}/{self.total} ({self.rate:.3f})"
        first = "; ".join(
            f"{name}.{field_}: ours={ours!r} theirs={theirs!r}"
            for name, field_, ours, theirs in self.disagreements[:4]
        )
        return f"conformance {self.agree}/{self.total} ({self.rate:.3f}) -- {first}"


def conformance(ours: Sequence[Observation], theirs: Sequence[Observation]) -> Conformance:
    """Compare two readings scenario by scenario, field by field."""
    mine = {obs.scenario: obs for obs in ours}
    yours = {obs.scenario: obs for obs in theirs}
    shared = [name for name in SCENARIOS if name in mine and name in yours]
    disagreements: list[tuple[str, str, Any, Any]] = []
    agree = 0
    for name in shared:
        a, b = mine[name], yours[name]
        mismatches = [
            (name, attr, getattr(a, attr), getattr(b, attr))
            for attr in ("status", "media_type", "chunked", "terminated", "frames")
            if getattr(a, attr) != getattr(b, attr)
        ]
        if mismatches:
            disagreements.extend(mismatches)
        else:
            agree += 1
    total = len(shared)
    return Conformance(
        total=total,
        agree=agree,
        disagreements=tuple(disagreements),
        rate=(agree / total) if total else 0.0,
    )


def available() -> bool:
    """Whether an ASGI framework and server are importable.

    An extra CI installs, never a dependency, lazily imported -- the fourth
    runtime admitted on the reasoning that admitted ``langgraph``, ``mcp`` and
    ``opentelemetry-sdk``, and by a distance the cheapest. Measured against this
    environment, ``starlette`` and ``uvicorn`` are **already present**: the Part
    20 ``mcp`` extra pulls both in for an HTTP transport this curriculum never
    uses, so the marginal cost of ``fastapi`` is 2 distributions and 1.0 MB.
    Nothing in this module's own rules consults it; it exists so
    :func:`conformance` is a check rather than a claim.
    """
    try:
        import fastapi  # noqa: F401
        import uvicorn  # noqa: F401
    except Exception:
        return False
    return True


def framework_version() -> str:
    """The installed ``fastapi`` version, or ``""``."""
    from importlib.metadata import version

    try:
        return version("fastapi")
    except Exception:
        return ""


def save_observations(
    path: str | pathlib.Path, observations: Sequence[Observation], **meta: Any
) -> None:
    """Write observations to a recording, newest field order preserved."""
    payload = {
        **meta,
        "observations": {
            obs.scenario: {
                "status": obs.status,
                "media_type": obs.media_type,
                "chunked": obs.chunked,
                "terminated": obs.terminated,
                "frames": obs.frames,
            }
            for obs in observations
        },
    }
    pathlib.Path(path).write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


def load_observations(path: str | pathlib.Path) -> tuple[Observation, ...]:
    """Read a recording of what a real stack did.

    The recording is taken over a **raw socket** rather than through a test
    client, because the two disagree: a test client returns an empty body for a
    stream that died after two good frames, and the wire delivers both of them.
    A framing question answered through a test client is a question about the
    test client.
    """
    raw = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    body = raw.get("observations", raw)
    out: list[Observation] = []
    for scenario, row in body.items():
        out.append(
            Observation(
                scenario=scenario,
                status=int(row["status"]),
                media_type=str(row["media_type"]),
                chunked=bool(row["chunked"]),
                terminated=bool(row["terminated"]),
                frames=int(
                    row["frames"]
                    if "frames" in row
                    else _count_frames(str(row.get("body", "")), chunked=bool(row["chunked"]))
                ),
            )
        )
    return tuple(out)


def _count_frames(body: str, *, chunked: bool) -> int:
    """How many frames a reader recovers from a recorded body.

    A chunked body is de-chunked first -- tolerating one that was never closed,
    which is exactly the case worth counting -- and then read as SSE. A body
    with a length is one frame if it is a JSON object and none otherwise, so a
    framework's plain-text ``Internal Server Error`` scores zero rather than
    being mistaken for a payload.
    """
    if not body:
        return 0
    if not chunked:
        try:
            return 1 if isinstance(json.loads(body), dict) else 0
        except json.JSONDecodeError:
            return 0
    return len(parse(_dechunk(body), "sse"))


def _dechunk(body: str) -> str:
    """Undo HTTP chunked framing, tolerating a body that was never terminated."""
    out: list[str] = []
    rest = body
    while rest:
        head, sep, tail = rest.partition("\r\n")
        if not sep:
            break
        try:
            size = int(head.split(";")[0].strip() or "0", 16)
        except ValueError:
            break
        if size == 0:
            break
        out.append(tail[:size])
        rest = tail[size:].removeprefix("\r\n")
    return "".join(out)


def observe(*, port: int = 0) -> tuple[Observation, ...]:
    """Run the twelve scenarios against a real ASGI stack, over a real socket.

    Starts uvicorn on a loopback port in a daemon thread, issues each request
    with :mod:`socket`, and reads the status line, the content type and the
    chunked framing off the wire. Requires :func:`available`.
    """
    if not available():
        raise RuntimeError("the `serve` extra is not installed; see fsllm.serve.available()")
    from fsllm._serve_app import run_scenarios

    return run_scenarios(port=port)


@dataclass(frozen=True, slots=True)
class Surface:
    """The endpoints a service exposes, and which probe each one is.

    Attributes:
        routes: ``(method, path, kind)`` where ``kind`` is a probe kind or
            ``"work"``.
    """

    routes: tuple[tuple[str, str, str], ...] = field(default_factory=tuple)

    @property
    def probes(self) -> tuple[str, ...]:
        return tuple(sorted({kind for _, _, kind in self.routes if kind in PROBES}))

    @property
    def conflated(self) -> bool:
        """Whether one path is serving as more than one kind of probe."""
        by_path: dict[str, set[str]] = {}
        for _, path, kind in self.routes:
            if kind in PROBES:
                by_path.setdefault(path, set()).add(kind)
        return any(len(kinds) > 1 for kinds in by_path.values())


def endpoints(routes: Iterable[tuple[str, str, str]]) -> Surface:
    """Build a :class:`Surface` from ``(method, path, kind)`` triples."""
    return Surface(routes=tuple(routes))
