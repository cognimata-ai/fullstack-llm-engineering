"""Which artifact the gate evaluated, who sees the canary, and how long a stage takes.

A safe rollout is three claims, and the published advice makes all three without
checking any of them.

**The gate evaluated the thing that ships.** The audited MLOps chapter's CI job
runs its eval against ``prompts/customer-service/production.txt`` -- a symlink --
while the code that serves traffic reads ``os.environ.get("PROMPT_VERSION",
"v2.0")``. Those are two pointers. A pull request that adds ``v2.1.txt`` is
evaluated against whatever the symlink held, and the promotion that actually puts
``v2.1`` in front of users -- *"update CURRENT_PROMPT_VERSION"* -- is an
environment change that matches no path filter and runs no gate at all.
:func:`evaluate` decides, per change, what the gate read, what the router serves
afterwards and whether they are the same release, and :func:`replay` scores three
designs over one labelled history as classifiers -- the thirteenth in this
repository -- with the runs each one paid for.

**The canary population is the population you think it is.** The same chapter
assigns traffic with ``hash(request_id) % 100 < CANARY_TRAFFIC_PCT`` under a
comment reading *"Deterministic assignment by request_id"*. Python salts ``str``
hashing per interpreter process, and uvicorn starts its workers with
``multiprocessing``'s ``spawn`` context, so every worker, every restart and every
machine draws its own assignment. :func:`consistency` measures it from recorded
tables; :class:`SaltedDigest` is the four lines that make it true. And assignment
by *request* rather than by user puts two prompts into one conversation:
:func:`mixed_share` is ``1 - s**k - (1 - s)**k``, so at a five per cent canary two
ten-turn conversations in five see both versions.

**The stage lasted long enough to see something.** *"CANARY_TRAFFIC_PCT=5 for 24
hours"* is a claim about traffic volume nobody states. :func:`detection` turns the
two error rates into the samples a comparison needs, and the samples into hours at
a traffic rate and an observed share -- a wrong answer is visible only through
the feedback somebody bothers to leave, which is Part 26's finding about panels.
The result that surprises people falls out of the arithmetic: **at or below half
the traffic, the harm a regression does before it is detected does not depend on
the canary share.** The test needs a fixed number of canary observations, and
every one of them is a user who got the worse release. A smaller canary does not
hurt fewer people; it hurts them more slowly, and takes longer to tell you.

The last section prices the gate itself on both paths, because the chapter's own
gotcha -- *"eval gate costs money"* -- is a number this repository can compute
from :mod:`fsllm.pricing` rather than repeat.

Direction is ``rollout -> registry``, never the reverse.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import NormalDist
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

from fsllm.errors import ConfigError
from fsllm.instrument import ClassifierScore, score_classifier
from fsllm.pricing import FRONTIER_MODELS
from fsllm.registry import short

# --------------------------------------------------------------------------
# Which artifact did the gate evaluate?
# --------------------------------------------------------------------------

KINDS: tuple[str, ...] = ("pr", "deploy")
"""How a change reaches the repository or the running service.

A ``pr`` is reviewed and can trigger CI. A ``deploy`` sets something at release
time -- an environment variable, a feature flag, a config map -- and in the
audited layout that is exactly how a prompt is promoted.
"""

GATE_READS: tuple[str, ...] = ("pointer", "touched", "served")
"""What a gate evaluates when it runs.

``pointer`` -- whatever one named pointer holds after the change: the published
design, where CI resolves ``production.txt``.
``touched`` -- every release the change writes or points at: the obvious repair,
which fixes the pull request and leaves the environment promotion ungated.
``served`` -- whatever the serving path will read after the change, whenever that
differs from before: the registry design, where every move of the serving
pointer is a promotion and every promotion runs the gate.
"""

_GLOB_TOKENS = re.compile(r"\*\*/?|\*|\?|[^*?]+")


def glob_match(pattern: str, path: str) -> bool:
    """Whether a path matches a CI path filter.

    ``**`` crosses directory separators and ``*`` and ``?`` do not, which is the
    rule GitHub Actions documents for ``on.pull_request.paths``. ``fnmatch`` gets
    this wrong in the direction that matters -- its ``*`` crosses ``/`` -- so a
    filter meant for one directory quietly matches every file beneath it.
    """
    parts: list[str] = []
    for token in _GLOB_TOKENS.findall(pattern):
        if token.startswith("**"):
            parts.append("(?:.*/)?" if token.endswith("/") else ".*")
        elif token == "*":
            parts.append("[^/]*")
        elif token == "?":
            parts.append("[^/]")
        else:
            parts.append(re.escape(token))
    return re.fullmatch("".join(parts), path) is not None


def triggered(paths: Sequence[str], filters: Sequence[str]) -> bool:
    """Whether a change touching these paths starts a gate with these filters.

    No filters means every change triggers, which is how CI behaves with no
    ``paths:`` key. No paths means nothing triggers: a change made outside the
    repository -- a deploy-time variable -- has no paths to match.
    """
    if not paths:
        return False
    if not filters:
        return True
    return any(glob_match(pattern, path) for pattern in filters for path in paths)


@dataclass(frozen=True, slots=True)
class Change:
    """One change to what could be served.

    Attributes:
        id: Stable identifier.
        kind: One of :data:`KINDS`.
        paths: Files the change touches. Empty for a deploy-time change.
        writes: Version label to the release its file now holds -- adding
            ``v1.2.txt``, or editing ``v1.1.txt`` in place, which moves the
            content behind a label without moving any pointer.
        points: Pointer name to the version label it now holds.
        note: What happened, in words.
    """

    id: str
    kind: str
    paths: tuple[str, ...] = ()
    writes: Mapping[str, str] = field(default_factory=dict)
    points: Mapping[str, str] = field(default_factory=dict)
    note: str = ""

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ConfigError(f"{self.id}: kind must be one of {KINDS}; got {self.kind!r}")
        object.__setattr__(self, "writes", MappingProxyType(dict(self.writes)))
        object.__setattr__(self, "points", MappingProxyType(dict(self.points)))


@dataclass(frozen=True, slots=True)
class State:
    """Version files and the pointers into them.

    Attributes:
        files: Version label to the release that file currently holds.
        pointers: Pointer name -- a symlink, an environment variable -- to label.
    """

    files: Mapping[str, str]
    pointers: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "files", MappingProxyType(dict(self.files)))
        object.__setattr__(self, "pointers", MappingProxyType(dict(self.pointers)))

    def apply(self, change: Change) -> State:
        """The state after a change lands.

        Raises:
            ConfigError: The change points at a label no file carries.
        """
        files = dict(self.files)
        files.update(change.writes)
        pointers = dict(self.pointers)
        for pointer, label in change.points.items():
            if label not in files:
                raise ConfigError(f"{change.id}: {pointer} -> {label!r}, and no file is {label!r}")
            pointers[pointer] = label
        return State(files=files, pointers=pointers)

    def release_at(self, pointer: str) -> str:
        """The release a pointer resolves to.

        Raises:
            ConfigError: The pointer is unset, or names a label with no file.
        """
        if pointer not in self.pointers:
            raise ConfigError(f"pointer {pointer!r} is not set")
        label = self.pointers[pointer]
        if label not in self.files:
            raise ConfigError(f"{pointer} -> {label!r}, and no file is {label!r}")
        return self.files[label]


@dataclass(frozen=True, slots=True)
class Design:
    """Where the gate looks, where the router looks, and what starts the gate.

    Attributes:
        name: For a table.
        router: The pointer the serving path reads. The same for every design
            compared over one history -- the designs differ in what the gate does,
            not in what users get.
        gate: One of :data:`GATE_READS`.
        gate_pointer: The pointer a ``"pointer"`` gate resolves.
        filters: CI path filters. Ignored by a ``"served"`` gate, which runs on
            promotion rather than on push.
        gates_deploys: Whether a deploy-time change passes through the gate.
    """

    name: str
    router: str
    gate: str
    gate_pointer: str = ""
    filters: tuple[str, ...] = ()
    gates_deploys: bool = False

    def __post_init__(self) -> None:
        if self.gate not in GATE_READS:
            raise ConfigError(f"gate must be one of {GATE_READS}; got {self.gate!r}")
        if self.gate == "pointer" and not self.gate_pointer:
            raise ConfigError(f"{self.name}: a pointer gate needs a gate_pointer")


PUBLISHED = Design(
    name="published",
    router="PROMPT_VERSION",
    gate="pointer",
    gate_pointer="production.txt",
    filters=("prompts/**", "src/**"),
)
"""The audited layout: CI evaluates the symlink, traffic reads the environment."""

TOUCHED = Design(
    name="touched",
    router="PROMPT_VERSION",
    gate="touched",
    filters=("prompts/**", "src/**"),
)
"""The obvious repair: evaluate what the pull request writes. Deploys stay ungated."""

REGISTRY = Design(name="registry", router="PROMPT_VERSION", gate="served", gates_deploys=True)
"""Every move of the serving pointer is a promotion, and every promotion is gated."""

DESIGNS: tuple[Design, ...] = (PUBLISHED, TOUCHED, REGISTRY)


def _name(release: str) -> str:
    """A release id for a person: twelve characters of a digest, or a label as it is."""
    return short(release) if release.startswith("sha256:") else release


@dataclass(frozen=True, slots=True)
class Evaluation:
    """What one design's gate did with one change.

    Attributes:
        change: The change id.
        kind: Its kind.
        triggered: Whether the gate started.
        evaluated: The releases the gate ran on. Empty when it did not run.
        served_before: What users got before the change.
        served_after: What users get after it lands.
        allowed: Whether the gate let it through. A gate that did not run allows.
    """

    change: str
    kind: str
    triggered: bool
    evaluated: tuple[str, ...]
    served_before: str
    served_after: str
    allowed: bool

    @property
    def ran(self) -> bool:
        return bool(self.evaluated)

    @property
    def moved(self) -> bool:
        """Whether this change changed what users get."""
        return self.served_after != self.served_before

    @property
    def saw_served(self) -> bool:
        """Whether the gate evaluated the release that will serve traffic."""
        return self.served_after in self.evaluated

    def summarise(self) -> str:
        ran = ",".join(_name(r) for r in self.evaluated) or "-"
        mark = "allow" if self.allowed else "BLOCK"
        return (
            f"{self.change:18} {self.kind:6} {mark}  gate ran on {ran:22} "
            f"serves {_name(self.served_after)}{' (moved)' if self.moved else ''}"
        )


def evaluate(design: Design, change: Change, before: State, good: Mapping[str, bool]) -> Evaluation:
    """What a design's gate reads for one change, and whether it lets it through.

    Raises:
        ConfigError: A release with no label in ``good``. An unlabelled release is
            not a pass, and scoring it as one would flatter every design equally.
    """
    after = before.apply(change)
    served_before = before.release_at(design.router)
    served_after = after.release_at(design.router)

    if design.gate == "served":
        started = served_after != served_before
        evaluated: tuple[str, ...] = (served_after,) if started else ()
    else:
        gated = change.kind == "pr" or design.gates_deploys
        started = gated and triggered(change.paths, design.filters)
        if not started:
            evaluated = ()
        elif design.gate == "pointer":
            evaluated = (after.release_at(design.gate_pointer),)
        else:
            touched = [*change.writes.values()]
            touched.extend(after.files[label] for label in change.points.values())
            evaluated = tuple(dict.fromkeys(touched))

    for release in (*evaluated, served_after):
        if release not in good:
            raise ConfigError(f"{change.id}: release {short(release)} has no good/bad label")
    return Evaluation(
        change=change.id,
        kind=change.kind,
        triggered=started,
        evaluated=evaluated,
        served_before=served_before,
        served_after=served_after,
        allowed=all(good[release] for release in evaluated),
    )


@dataclass(frozen=True, slots=True)
class Replay:
    """One design over one history.

    Attributes:
        design: The design.
        evaluations: One per change, in order.
        score: As a classifier. The truth for a change is whether it *does not
            put a bad release in front of users*; a change that serves nothing new
            harms nobody, so a gate that blocks it is a false reject.
        truth: That label per change, kept so the two error columns can name the
            changes rather than only count them.
    """

    design: Design
    evaluations: tuple[Evaluation, ...]
    score: ClassifierScore
    truth: tuple[bool, ...] = ()

    @property
    def runs(self) -> int:
        """Gate runs paid for."""
        return sum(1 for e in self.evaluations if e.ran)

    @property
    def blind(self) -> int:
        """Runs that evaluated something other than the release that serves afterwards."""
        return sum(1 for e in self.evaluations if e.ran and not e.saw_served)

    @property
    def exposed(self) -> tuple[str, ...]:
        """Changes that put a bad release in front of users and were let through."""
        return tuple(
            e.change
            for e, ok in zip(self.evaluations, self.truth, strict=True)
            if not ok and e.allowed
        )

    @property
    def blocked_harmless(self) -> tuple[str, ...]:
        """Changes blocked although they harmed nobody."""
        return tuple(
            e.change
            for e, ok in zip(self.evaluations, self.truth, strict=True)
            if ok and not e.allowed
        )

    def summarise(self) -> str:
        return (
            f"{self.design.name:10} runs {self.runs:2d} ({self.blind} on the wrong release)  "
            f"exposed {len(self.exposed)}  blocked-harmless {len(self.blocked_harmless)}  "
            f"kappa {self.score.kappa:+.3f}"
        )


def replay(
    design: Design, initial: State, changes: Sequence[Change], good: Mapping[str, bool]
) -> Replay:
    """Run a design over a history in which every change lands.

    Every design is scored over the *same* sequence of states -- the history as
    the team made it -- so the populations are identical and the comparison is
    paired. What a design would have prevented is its false-accept column, not a
    different history.

    Raises:
        ValueError: No changes.
    """
    if not changes:
        raise ValueError(f"{design.name}: no changes to replay")
    state = initial
    evaluations: list[Evaluation] = []
    truth: list[bool] = []
    for change in changes:
        ev = evaluate(design, change, state, good)
        evaluations.append(ev)
        truth.append(not (ev.moved and not good[ev.served_after]))
        state = state.apply(change)
    score = score_classifier(design.name, truth, [e.allowed for e in evaluations])
    return Replay(design=design, evaluations=tuple(evaluations), score=score, truth=tuple(truth))


def load_history(
    path: str | Path,
) -> tuple[State, tuple[Change, ...], Mapping[str, bool], Mapping[str, Any]]:
    """Read a labelled change history.

    Returns ``(initial, changes, good, meta)``.

    Raises:
        ConfigError: No declared ``source`` for the operations or the labels, a
            duplicate change id, or a release with no label.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    sources = payload.get("source", {})
    if not isinstance(sources, dict) or not sources.get("operations") or not sources.get("labels"):
        raise ConfigError(
            f"{path} must declare a `source` for both its operations and its labels; "
            "a history somebody wrote and labels somebody derived are two different claims"
        )
    initial = State(files=payload["initial"]["files"], pointers=payload["initial"]["pointers"])
    changes = tuple(
        Change(
            id=row["id"],
            kind=row["kind"],
            paths=tuple(row.get("paths", ())),
            writes=row.get("writes", {}),
            points=row.get("points", {}),
            note=row.get("note", ""),
        )
        for row in payload["changes"]
    )
    if len({c.id for c in changes}) != len(changes):
        raise ConfigError(f"{path}: two changes share an id")
    good = {release: bool(row["good"]) for release, row in payload["releases"].items()}
    for change in changes:
        for release in change.writes.values():
            if release not in good:
                raise ConfigError(f"{path}: {change.id} writes an unlabelled release {release!r}")
    meta = {k: v for k, v in payload.items() if k not in ("initial", "changes")}
    return initial, changes, MappingProxyType(good), MappingProxyType(meta)


# --------------------------------------------------------------------------
# Assignment: who sees the canary
# --------------------------------------------------------------------------

UNITS: tuple[str, ...] = ("request", "session", "user")
"""What gets assigned to an arm.

A request is the cheapest unit and the only one that splits a conversation across
two prompts. A user is the only unit that keeps a person on one release, and it
makes their requests correlated samples -- :func:`design_effect` prices that.
"""


@runtime_checkable
class Bucketer(Protocol):
    """Maps a unit id to a bucket.

    ``name`` and ``buckets`` are properties, which is Part 21's rule: a protocol
    declaring a bare attribute demands a settable one, and every frozen dataclass
    fails it.
    """

    @property
    def name(self) -> str: ...

    @property
    def buckets(self) -> int: ...

    def bucket(self, unit: str) -> int: ...


@dataclass(frozen=True, slots=True)
class SaltedDigest:
    """``sha256(salt:unit) mod buckets`` -- the same answer in every process, forever.

    Salted per experiment, so two concurrent experiments do not put the same users
    in both canaries. The only pool source that assigns this way is
    ``rohitg00``'s production app, with ``md5`` and a per-experiment key; the
    audited MLOps chapter uses ``hash()``.

    Attributes:
        salt: The experiment's name.
        size: How many buckets.
    """

    salt: str
    size: int = 10_000

    @property
    def name(self) -> str:
        return f"sha256({self.salt}:unit) % {self.size}"

    @property
    def buckets(self) -> int:
        return self.size

    def bucket(self, unit: str) -> int:
        return int(hashlib.sha256(f"{self.salt}:{unit}".encode()).hexdigest(), 16) % self.size


@dataclass(frozen=True, slots=True)
class Recorded:
    """What ``hash(unit) % buckets`` returned in one interpreter process.

    Python's ``str`` hash is salted per process, so the only way to put that
    function in a test is to record what it did somewhere. ``data/measure.py``
    records it across ``PYTHONHASHSEED`` values and across uvicorn workers.

    Attributes:
        process: Which process the table came from.
        table: Unit id to bucket.
        size: The modulus it was taken under.
    """

    process: str
    table: Mapping[str, int]
    size: int = 100

    @property
    def name(self) -> str:
        return f"hash() in {self.process}"

    @property
    def buckets(self) -> int:
        return self.size

    def bucket(self, unit: str) -> int:
        """The recorded bucket.

        Raises:
            ConfigError: The unit was not recorded. A recording covers what it
                recorded, and inventing a bucket for anything else would be a
                silently different function.
        """
        if unit not in self.table:
            raise ConfigError(f"{unit!r} was not recorded in {self.process}")
        return self.table[unit]


def in_canary(bucketer: Bucketer, unit: str, share: float) -> bool:
    """Whether a unit lands in the canary at this share of traffic.

    Raises:
        ValueError: A share outside ``[0, 1]``.
    """
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"a traffic share is in [0, 1]; got {share}")
    return bucketer.bucket(unit) < share * bucketer.buckets


@dataclass(frozen=True, slots=True)
class Consistency:
    """Whether several processes put the same units in the same arm.

    Attributes:
        share: The canary share.
        processes: How many assignment functions were compared.
        units: How many units.
        consistent: Units given the same arm by every process.
        ever: Units put in the canary by at least one process.
        always: Units put in the canary by every process.
    """

    share: float
    processes: int
    units: int
    consistent: int
    ever: int
    always: int

    @property
    def consistent_rate(self) -> float:
        """Looks reassuring and is dominated by the control arm."""
        return round(self.consistent / self.units, 4) if self.units else 0.0

    @property
    def canary_agreement(self) -> float:
        """Of units that ever saw the canary, the share that always did. The number to read."""
        return round(self.always / self.ever, 4) if self.ever else 0.0

    @property
    def expected_agreement(self) -> float:
        """``canary_agreement`` if every process drew independently: ``s**P / (1 - (1 - s)**P)``."""
        s, p = self.share, self.processes
        denominator = 1.0 - (1.0 - s) ** p
        return round(s**p / denominator, 4) if denominator else 0.0

    def summarise(self) -> str:
        return (
            f"{self.processes} processes at {self.share:.0%}: {self.consistent}/{self.units} units "
            f"({self.consistent_rate:.3f}) agree on an arm, but of the {self.ever} that ever saw "
            f"the canary {self.always} always did ({self.canary_agreement:.3f})"
        )


def consistency(bucketers: Sequence[Bucketer], units: Sequence[str], share: float) -> Consistency:
    """Compare several assignment functions over the same units.

    ``consistent_rate`` is the figure a dashboard would show and it is the wrong
    one: at a five per cent canary, ninety-five per cent of units are control in
    every process by chance alone, so four independent coin tosses still "agree"
    on four units in five. ``canary_agreement`` asks the question a canary
    depends on -- is somebody who got the new release going to keep getting it?

    Raises:
        ValueError: Fewer than two bucketers, or no units.
    """
    if len(bucketers) < 2:
        raise ValueError("consistency needs at least two assignment functions to compare")
    if not units:
        raise ValueError("no units to assign")
    consistent = ever = always = 0
    for unit in units:
        arms = [in_canary(b, unit, share) for b in bucketers]
        consistent += all(arms) or not any(arms)
        ever += any(arms)
        always += all(arms)
    return Consistency(
        share=share,
        processes=len(bucketers),
        units=len(units),
        consistent=consistent,
        ever=ever,
        always=always,
    )


def mixed_share(share: float, turns: int) -> float:
    """The share of ``turns``-request conversations that see both arms, under request assignment.

    ``1 - s**k - (1 - s)**k``: each request draws independently, so a conversation
    stays in one arm only if every draw agrees. At a five per cent canary and ten
    turns it is 0.401 -- two conversations in five get both prompts, and the later
    turns are answered by a release that did not write the history in front of it.

    Raises:
        ValueError: A share outside ``[0, 1]``, or fewer than one turn.
    """
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"a traffic share is in [0, 1]; got {share}")
    if turns < 1:
        raise ValueError("a conversation has at least one turn")
    return round(1.0 - share**turns - (1.0 - share) ** turns, 4)


def switches(share: float, turns: int) -> float:
    """Expected arm changes inside one conversation: ``(turns - 1) * 2s(1 - s)``.

    Each switch is a prompt-cache miss as well as a change of behaviour, because
    the system prompt is the front of the prefix -- Part 27 priced a moving prefix
    at 1.16x of not caching at all.

    Raises:
        ValueError: A share outside ``[0, 1]``, or fewer than one turn.
    """
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"a traffic share is in [0, 1]; got {share}")
    if turns < 1:
        raise ValueError("a conversation has at least one turn")
    return round((turns - 1) * 2 * share * (1.0 - share), 4)


def mixed_sessions(
    bucketer: Bucketer, sessions: Mapping[str, Sequence[str]], share: float
) -> float:
    """The measured share of sessions that see both arms, given real request ids.

    The companion to :func:`mixed_share`: a closed form assumes independent draws,
    and this counts what one assignment function actually did.

    Raises:
        ValueError: No sessions.
    """
    if not sessions:
        raise ValueError("no sessions to check")
    mixed = 0
    for requests in sessions.values():
        arms = {in_canary(bucketer, request, share) for request in requests}
        mixed += len(arms) > 1
    return round(mixed / len(sessions), 4)


def design_effect(per_unit: float, icc: float) -> float:
    """``1 + (m - 1) * icc`` -- how many requests it takes to make one sample.

    Assigning by user keeps a person on one release and makes their requests
    correlated: if the same user tends to get the same outcome, ten requests from
    one user are worth fewer than ten independent observations. Divide the
    observed samples by this before reading a power calculation, which is why the
    statistically cheapest unit and the behaviourally correct one are not the same
    unit -- and why :meth:`RolloutLedger.comparable` refuses to average across it.

    Raises:
        ValueError: Fewer than one request per unit, or an ``icc`` outside ``[0, 1]``.
    """
    if per_unit < 1:
        raise ValueError(f"a unit makes at least one request; got {per_unit}")
    if not 0.0 <= icc <= 1.0:
        raise ValueError(f"an intra-class correlation is in [0, 1]; got {icc}")
    return round(1.0 + (per_unit - 1.0) * icc, 4)


# --------------------------------------------------------------------------
# How long a stage takes, and who pays for it
# --------------------------------------------------------------------------

_Z = NormalDist()


def samples_needed(p0: float, p1: float, *, alpha: float = 0.05, power: float = 0.8) -> int:
    """Observations **per arm** to tell a failure rate of ``p1`` from ``p0``.

    The standard one-sided two-proportion sample size. On a four-per-cent base
    rate, catching a doubling to eight per cent takes 435 observed outcomes in
    each arm -- and "observed" is the word that decides everything downstream,
    because a wrong answer is only visible through feedback somebody leaves.

    Raises:
        ValueError: Rates outside ``(0, 1)``, ``p1`` not above ``p0``, or an
            alpha or power outside ``(0, 1)``.
    """
    if not 0.0 < p0 < 1.0 or not 0.0 < p1 < 1.0:
        raise ValueError(f"failure rates are in (0, 1); got {p0} and {p1}")
    if p1 <= p0:
        raise ValueError(
            f"p1 ({p1}) must be worse than p0 ({p0}); a canary test is one-sided on purpose"
        )
    if not 0.0 < alpha < 1.0 or not 0.0 < power < 1.0:
        raise ValueError("alpha and power are in (0, 1)")
    za, zb = _Z.inv_cdf(1.0 - alpha), _Z.inv_cdf(power)
    pooled = (p0 + p1) / 2.0
    numerator = (
        za * math.sqrt(2.0 * pooled * (1.0 - pooled))
        + zb * math.sqrt(p0 * (1.0 - p0) + p1 * (1.0 - p1))
    ) ** 2
    return math.ceil(numerator / (p1 - p0) ** 2)


def power_at(n: float, p0: float, p1: float, *, alpha: float = 0.05) -> float:
    """The chance a stage with ``n`` observed outcomes per arm notices the regression.

    Raises:
        ValueError: A non-positive ``n``, or anything :func:`samples_needed` refuses.
    """
    if n <= 0:
        raise ValueError("a stage with no observations has no power")
    if not 0.0 < p0 < 1.0 or not 0.0 < p1 < 1.0 or p1 <= p0:
        raise ValueError(f"need 0 < p0 < p1 < 1; got {p0} and {p1}")
    za = _Z.inv_cdf(1.0 - alpha)
    pooled = (p0 + p1) / 2.0
    se_null = math.sqrt(2.0 * pooled * (1.0 - pooled) / n)
    se_alt = math.sqrt((p0 * (1.0 - p0) + p1 * (1.0 - p1)) / n)
    return round(1.0 - _Z.cdf((za * se_null - (p1 - p0)) / se_alt), 4)


@dataclass(frozen=True, slots=True)
class Traffic:
    """What reaches the service, and how much of it can be scored.

    Attributes:
        per_hour: Requests per hour, across both arms.
        observed: Share of requests whose outcome is observable at all -- a
            thumbs-down rate is a feedback rate, not an error rate. Part 26
            found that one of six dashboard panels moves on a wrong answer;
            this is that finding as a divisor.
        per_unit: Requests per assignment unit. One for request assignment.
        icc: How correlated one unit's outcomes are.
    """

    per_hour: float
    observed: float = 1.0
    per_unit: float = 1.0
    icc: float = 0.0

    def __post_init__(self) -> None:
        if self.per_hour <= 0:
            raise ValueError("traffic is positive")
        if not 0.0 < self.observed <= 1.0:
            raise ValueError(f"an observed share is in (0, 1]; got {self.observed}")

    @property
    def deff(self) -> float:
        return design_effect(self.per_unit, self.icc)


@dataclass(frozen=True, slots=True)
class Detection:
    """What a canary stage costs in time and in harm before it can conclude.

    Attributes:
        share: Traffic in the canary.
        samples: Observed outcomes needed per arm.
        hours: How long that takes.
        canary_requests: Requests served by the new release in that time.
        excess: Extra failures the regression caused in the canary -- the harm
            the stage pays to learn what it learns.
        bottleneck: Which arm runs out of observations first.
    """

    share: float
    samples: int
    hours: float
    canary_requests: float
    excess: float
    bottleneck: str

    def summarise(self) -> str:
        return (
            f"{self.share:>5.1%} canary: {self.samples} observed outcomes per arm, "
            f"{self.hours:8.1f} h, {self.canary_requests:9.0f} canary requests, "
            f"{self.excess:7.1f} extra failures ({self.bottleneck}-limited)"
        )


def detection(
    traffic: Traffic,
    share: float,
    p0: float,
    p1: float,
    *,
    alpha: float = 0.05,
    power: float = 0.8,
) -> Detection:
    """How long a canary at this share needs, and what it costs to find out.

    The arithmetic nobody publishes beside *"5% for 24 hours"*. Both arms need
    ``samples_needed`` observed outcomes, so the smaller arm sets the clock, and
    the canary's requests are ``share`` of traffic for that long.

    The consequence is worth stating as a rule: **at or below half the traffic,
    ``excess`` does not depend on ``share``.** The hours scale as ``1/share`` and
    the canary's request rate scales as ``share``, so the product -- the users who
    got the worse release before anybody could tell -- is fixed by the sample size
    the test needs. A one per cent canary is not gentler than a five per cent one;
    it is five times slower at the same total harm. What a small share does buy is
    a smaller *rate* of harm, which matters when the stage ends on a clock rather
    than on a sample count.

    Raises:
        ValueError: A share outside ``(0, 1)``, or anything
            :func:`samples_needed` refuses.
    """
    if not 0.0 < share < 1.0:
        raise ValueError(f"a canary share is in (0, 1); got {share}")
    samples = samples_needed(p0, p1, alpha=alpha, power=power)
    smaller = min(share, 1.0 - share)
    observed_per_hour = traffic.per_hour * traffic.observed * smaller / traffic.deff
    hours = samples / observed_per_hour
    canary_requests = traffic.per_hour * share * hours
    return Detection(
        share=share,
        samples=samples,
        hours=round(hours, 4),
        canary_requests=round(canary_requests, 2),
        excess=round(canary_requests * (p1 - p0), 2),
        bottleneck="canary" if share <= 0.5 else "control",
    )


def stage_power(
    traffic: Traffic, share: float, hours: float, p0: float, p1: float, *, alpha: float = 0.05
) -> float:
    """The power of a stage that ends on a clock rather than on a sample count.

    *"Deploy with CANARY_TRAFFIC_PCT=5 for 24 hours, then check the metrics"* is
    this function with the traffic rate left out. At a five per cent feedback
    rate it reaches 0.087 on a hundred requests an hour, 0.234 on a thousand and
    0.899 on ten thousand -- so the same written procedure is a real check, a
    coin toss or a formality depending on a number the document never mentions.

    Raises:
        ValueError: A share outside ``(0, 1)``, non-positive hours, or rates
            :func:`power_at` refuses.
    """
    if not 0.0 < share < 1.0:
        raise ValueError(f"a canary share is in (0, 1); got {share}")
    if hours <= 0:
        raise ValueError("a stage lasts a positive number of hours")
    smaller = min(share, 1.0 - share)
    n = traffic.per_hour * traffic.observed * hours * smaller / traffic.deff
    if n <= 0:
        raise ValueError("this stage observes nothing")
    return power_at(n, p0, p1, alpha=alpha)


@dataclass(frozen=True, slots=True)
class Peeking:
    """What checking the canary repeatedly does to the false-alarm rate.

    Attributes:
        looks: How many times the dashboard was checked.
        per_look: Observations per arm added between looks.
        alpha: The per-look significance level.
        trials: Simulated releases, all of them healthy.
        alarms: Trials that fired at least once.
    """

    looks: int
    per_look: int
    alpha: float
    trials: int
    alarms: int

    @property
    def rate(self) -> float:
        """Share of healthy releases rolled back. Compare with ``alpha``."""
        return round(self.alarms / self.trials, 4)

    @property
    def inflation(self) -> float:
        return round(self.rate / self.alpha, 4) if self.alpha else 0.0

    def summarise(self) -> str:
        return (
            f"{self.looks} looks at alpha {self.alpha}: {self.rate:.3f} of healthy releases "
            f"roll back ({self.inflation:.1f}x the per-look rate)"
        )


def peeking(
    looks: int,
    per_look: int,
    p0: float,
    *,
    alpha: float = 0.05,
    trials: int = 2000,
    seed: int = 0,
) -> Peeking:
    """Simulate a healthy release watched repeatedly, and count the false rollbacks.

    A canary "monitored continuously" is a fixed-sample test read many times, so
    its false-alarm rate is not the alpha written in the runbook. Seeded, so the
    number is the same every run; the property to check it against is that one
    look returns approximately ``alpha``.

    Raises:
        ValueError: Fewer than one look, a non-positive ``per_look``, a rate
            outside ``(0, 1)``, or fewer than one trial.
    """
    if looks < 1:
        raise ValueError("a stage is looked at at least once")
    if per_look < 1:
        raise ValueError("each look adds at least one observation")
    if not 0.0 < p0 < 1.0:
        raise ValueError(f"a failure rate is in (0, 1); got {p0}")
    if trials < 1:
        raise ValueError("simulate at least one release")
    rng = random.Random(seed)
    critical = _Z.inv_cdf(1.0 - alpha)
    alarms = 0
    for _ in range(trials):
        control = canary = 0
        for look in range(1, looks + 1):
            control += rng.binomialvariate(per_look, p0)
            canary += rng.binomialvariate(per_look, p0)
            n = look * per_look
            pooled = (control + canary) / (2.0 * n)
            if pooled <= 0.0 or pooled >= 1.0:
                continue
            se = math.sqrt(2.0 * pooled * (1.0 - pooled) / n)
            if se > 0 and ((canary - control) / n) / se > critical:
                alarms += 1
                break
    return Peeking(looks=looks, per_look=per_look, alpha=alpha, trials=trials, alarms=alarms)


# --------------------------------------------------------------------------
# What the gate costs, on both paths
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Suite:
    """An eval suite, as a bill rather than as a score.

    Attributes:
        cases: Cases in the golden set.
        calls_per_case: Model calls each case makes -- an answer and a judge is
            two, and a judge that grades two dimensions separately is three.
        input_tokens: Mean input tokens per call.
        output_tokens: Mean output tokens per call.
    """

    cases: int
    calls_per_case: float = 2.0
    input_tokens: int = 0
    output_tokens: int = 0

    def __post_init__(self) -> None:
        if self.cases < 1:
            raise ValueError("a suite has at least one case")
        if self.calls_per_case <= 0:
            raise ValueError("a case that makes no model call costs nothing to run")

    @property
    def calls(self) -> float:
        return round(self.cases * self.calls_per_case, 4)


@dataclass(frozen=True, slots=True)
class GateBill:
    """What running the gate costs, and how often.

    Attributes:
        model: The model the suite calls.
        path: ``"frontier"`` or ``"local"``.
        per_run_usd: One run of the suite.
        runs: Runs in the period being priced.
        total_usd: The product.
    """

    model: str
    path: str
    per_run_usd: float
    runs: int
    total_usd: float

    def summarise(self) -> str:
        return (
            f"{self.model:26} {self.path:8} ${self.per_run_usd:8.4f} per run "
            f"x {self.runs:3d} runs = ${self.total_usd:9.4f}"
        )


def gate_bill(suite: Suite, *, model: str, runs: int, path: str = "frontier") -> GateBill:
    """Price a suite on either path.

    The free path is free and the number is not the point: the same suite on the
    local path costs nothing per run and still costs wall-clock in CI, which is
    why the deterministic half of a gate belongs per pull request and the judged
    half belongs where somebody has decided to pay for it.

    Raises:
        ConfigError: An unknown frontier model. Part 01's rule -- quoting
            ``$0.00`` for a model nobody priced is worse than refusing.
        ValueError: A negative run count, or an unknown path.
    """
    if path not in ("frontier", "local"):
        raise ValueError(f"path is 'frontier' or 'local'; got {path!r}")
    if runs < 0:
        raise ValueError("a run count is not negative")
    if path == "local":
        return GateBill(model=model, path=path, per_run_usd=0.0, runs=runs, total_usd=0.0)
    spec = FRONTIER_MODELS.get(model)
    if spec is None:
        raise ConfigError(f"no price for {model!r}; add it to fsllm.pricing rather than assume one")
    per_call = (
        suite.input_tokens * spec.input_per_mtok + suite.output_tokens * spec.output_per_mtok
    ) / 1_000_000
    per_run = per_call * suite.calls
    return GateBill(
        model=model,
        path=path,
        per_run_usd=round(per_run, 6),
        runs=runs,
        total_usd=round(per_run * runs, 6),
    )


def price_ratio(dear: str, cheap: str) -> tuple[float, float]:
    """``(input, output)`` price ratios between two frontier models.

    The audited chapter's *"Haiku is 10x cheaper than Opus for judge calls"* is
    checkable rather than arguable: against this repository's price table it is
    5x on both input and output.

    Raises:
        ConfigError: Either model is unpriced.
    """
    specs = []
    for name in (dear, cheap):
        spec = FRONTIER_MODELS.get(name)
        if spec is None:
            raise ConfigError(f"no price for {name!r}")
        specs.append(spec)
    return (
        round(specs[0].input_per_mtok / specs[1].input_per_mtok, 4),
        round(specs[0].output_per_mtok / specs[1].output_per_mtok, 4),
    )


# --------------------------------------------------------------------------
# The ledger
# --------------------------------------------------------------------------

CLASSES: tuple[str, ...] = ("arithmetic", "measured", "fixture")
"""What kind of number a rollout column holds.

``arithmetic`` -- a closed form: hours, harm, mixed sessions.
``measured`` -- a clock, a daemon or a recording of an interpreter.
``fixture`` -- a fact about a labelled history somebody wrote.
"""


@dataclass(frozen=True, slots=True)
class RolloutRow:
    """One rollout strategy's row.

    Attributes:
        strategy: The name.
        unit: One of :data:`UNITS`. The column a ledger refuses to average across.
        share: Canary share.
        detection: What the stage costs in time and harm.
        mixed: Share of conversations that see both arms.
        mixed_source: ``"arithmetic"`` or ``"measured"``.
        deff: The design effect the samples were divided by.
    """

    strategy: str
    unit: str
    share: float
    detection: Detection
    mixed: float
    mixed_source: str = "arithmetic"
    deff: float = 1.0

    def __post_init__(self) -> None:
        if self.unit not in UNITS:
            raise ConfigError(f"unit must be one of {UNITS}; got {self.unit!r}")
        if self.mixed_source not in CLASSES:
            raise ConfigError(f"mixed_source must be one of {CLASSES}")

    @property
    def classes(self) -> Mapping[str, str]:
        return MappingProxyType(
            {
                "hours": "arithmetic",
                "excess": "arithmetic",
                "mixed": self.mixed_source,
                "deff": "arithmetic",
            }
        )


@dataclass(frozen=True, slots=True)
class RolloutLedger:
    """Rows for several strategies, and the comparison it refuses to make.

    Attributes:
        rows: One per strategy.
    """

    rows: tuple[RolloutRow, ...]

    def comparable(self) -> str:
        """Whether these rows belong in one summary, as a sentence.

        The **seventh** unit a ledger in this curriculum refuses to average
        across, after Part 14's ``tools``, Part 18's ``bound``, Part 19's
        ``budget``, Parts 22 and 23's cost ``basis``, Part 28's control ``kind``
        and Part 29's cold-start provenance. Here it is the unit of assignment:
        a detection time computed over independent requests and one computed over
        a user's correlated requests are answers to different questions, and the
        request-level row will always look faster because its samples are cheaper.

        Returned as a string, not raised, because the right answer is usually to
        publish both rows with this sentence in the caption.
        """
        units = {row.unit for row in self.rows}
        if len(units) <= 1:
            return ""
        return (
            "rows mix assignment units ("
            + ", ".join(sorted(units))
            + "); a user-level canary needs more requests for the same samples, so publish "
            "them side by side rather than averaging"
        )

    def table(self) -> str:
        """The rollout table, with a column-class line under it."""
        if not self.rows:
            return "columns: -"
        width = max(12, max(len(row.strategy) for row in self.rows))
        header = (
            f"{'strategy':{width}s} {'unit':8s} {'share':>6s} {'hours':>9s} "
            f"{'excess':>8s} {'mixed':>6s} {'deff':>5s}"
        )
        lines = [header, "-" * len(header)]
        for row in self.rows:
            lines.append(
                f"{row.strategy:{width}s} {row.unit:8s} {row.share:6.2%} "
                f"{row.detection.hours:9.1f} {row.detection.excess:8.1f} "
                f"{row.mixed:6.3f} {row.deff:5.2f}"
            )
        seen: dict[str, list[str]] = {}
        for row in self.rows:
            for name, kind in row.classes.items():
                if kind not in seen.setdefault(name, []):
                    seen[name].append(kind)
        lines.append(
            "columns: " + ", ".join(f"{name}={'|'.join(kinds)}" for name, kinds in seen.items())
        )
        refusal = self.comparable()
        if refusal:
            lines.append(f"note: {refusal}")
        return "\n".join(lines)


def compare_strategies(rows: Sequence[RolloutRow]) -> RolloutLedger:
    """Build the ledger."""
    return RolloutLedger(rows=tuple(rows))
