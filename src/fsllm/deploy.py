"""Three ways to ship one service, and the arithmetic that separates them.

The two audited deployments of a model behind an API are the same program
twice. One loads the model in a container-enter hook and keeps the container;
the other loads it **inside the request**, so every call pays a multi-gigabyte
download, a four-bit quantisation and an adapter merge in order to generate five
tokens. Between them sits a single constant, ``MIN_CONTAINERS = 0``, with a
comment saying the container goes cold after two minutes. Nobody prices any of
it, and the price is a closed form:

**The share of requests that pay a cold start is a property of the gaps between
them, not of the rate.** With an idle timeout ``T``, a request is cold exactly
when the previous gap exceeded ``T``. For smooth Poisson traffic that is
``exp(-rate * T)`` -- :func:`poisson_cold_share` -- but the same mean rate
arranged in bursts has longer gaps and a *higher* cold share, which is why
:func:`cold_share` takes the gaps and the modelled companion is a separate
function that says so in its name.

**A cold start is invisible at p95 and dominant at p99, and the boundary is one
subtraction.** The cold population occupies the top ``share`` of the
distribution, so it first appears at quantile ``1 - share``.
:func:`enters_at` does the subtraction and :func:`appears_in` says which of the
reported percentiles see it. At a two-minute idle timeout and a request every
forty seconds the share is 0.0498 and the cold start enters at **p95.02** --
above the percentile most objectives are written in and below the one almost
nobody has the hundred observations to resolve.

**A target-tracking policy reacts in minutes and is sold as reacting to
traffic.** Three CloudWatch datapoints at sixty seconds, plus the audited
script's two-hundred-second cooldown, plus a container that boots and loads a
model: :func:`reacts_in` adds them up, and :func:`serves` asks whether a burst
outlasts the sum. It usually does not.

**And the metric it tracks cannot see the work.** ``InvocationsPerCopy`` counts
requests. A request that generates twenty tokens and one that generates two
thousand are one invocation each, so a policy holding four invocations per
instance is holding a number whose work content varies by two orders of
magnitude. :func:`signal` measures the spread on a real workload and names what
the metric is blind to.

The image side is measured rather than argued: :func:`parse_dockerfile`,
:func:`carried` and :func:`invalidates` are a static reading of a Dockerfile,
and ``builds.json`` is what ``docker build`` actually produced for the three in
``dockerfiles/``. The headline there is a subtraction too -- the second stage is
worth 952 MB and the discipline inside it is worth 27 KB.

Direction is one-way: :mod:`fsllm.deploy` reads :mod:`fsllm.serve` and
:mod:`fsllm.latency`, never the reverse.
"""

from __future__ import annotations

import json
import math
import pathlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from fsllm.latency import quantile, smallest_n
from fsllm.serve import ProbeConfig

__all__ = [
    "CLASSES",
    "METRICS",
    "MODES",
    "REPORTED",
    "Appearance",
    "Boot",
    "Build",
    "Carry",
    "ColdShare",
    "DeployLedger",
    "DeployRow",
    "Dockerfile",
    "Drift",
    "Hardening",
    "Instruction",
    "Invalidation",
    "Keep",
    "Mixture",
    "Policy",
    "Reaction",
    "Signal",
    "Simulation",
    "Stage",
    "Target",
    "Tick",
    "appears_in",
    "boots_before",
    "carried",
    "cold_share",
    "compare_targets",
    "earns_its_keep",
    "enters_at",
    "floor_is_start",
    "hardening",
    "invalidates",
    "load_builds",
    "mixture_quantile",
    "parse_dockerfile",
    "poisson_cold_share",
    "reacts_in",
    "read_back",
    "serves",
    "ships_builder",
    "signal",
    "simulate",
    "symmetric",
    "thrash",
]


# ---------------------------------------------------------------------------
# the image
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Instruction:
    """One Dockerfile instruction, with the stage it belongs to.

    Attributes:
        kind: ``FROM``, ``RUN``, ``COPY`` and so on, upper-cased.
        args: Everything after the keyword, with continuations joined.
        stage: Index of the stage it appears in.
        line: 1-based line number of the first physical line.
    """

    kind: str
    args: str
    stage: int
    line: int

    @property
    def sources(self) -> tuple[str, ...]:
        """For a ``COPY``/``ADD``, the build-context paths it reads."""
        if self.kind not in ("COPY", "ADD"):
            return ()
        parts = [part for part in self.args.split() if not part.startswith("--")]
        return tuple(parts[:-1]) if len(parts) > 1 else ()

    @property
    def from_stage(self) -> str | None:
        """For a ``COPY --from=X``, the stage or image named."""
        for part in self.args.split():
            if part.startswith("--from="):
                return part.split("=", 1)[1]
        return None


@dataclass(frozen=True, slots=True)
class Stage:
    """One ``FROM`` block.

    Attributes:
        index: Position in the file.
        name: The ``AS`` alias, or ``""``.
        base: The image it starts from.
        instructions: Everything in it, the ``FROM`` included.
    """

    index: int
    name: str
    base: str
    instructions: tuple[Instruction, ...]

    @property
    def pinned(self) -> bool:
        """Whether the base names a tag or digest rather than floating."""
        tail = self.base.rsplit("/", 1)[-1]
        return "@" in tail or (":" in tail and not tail.endswith(":latest"))


@dataclass(frozen=True, slots=True)
class Dockerfile:
    """A parsed Dockerfile.

    Attributes:
        stages: In file order. The last one is what ships.
    """

    stages: tuple[Stage, ...]

    @property
    def final(self) -> Stage:
        return self.stages[-1]

    def stage_named(self, name: str) -> Stage | None:
        for stage in self.stages:
            if stage.name == name:
                return stage
        return None


_KEYWORDS = frozenset(
    (
        "FROM",
        "RUN",
        "CMD",
        "LABEL",
        "EXPOSE",
        "ENV",
        "ADD",
        "COPY",
        "ENTRYPOINT",
        "VOLUME",
        "USER",
        "WORKDIR",
        "ARG",
        "ONBUILD",
        "STOPSIGNAL",
        "HEALTHCHECK",
        "SHELL",
    )
)


def parse_dockerfile(text: str) -> Dockerfile:
    """Read a Dockerfile into stages and instructions.

    Enough of the grammar to answer the three questions this part asks -- what
    a stage copies from another stage, what a source edit invalidates, and what
    the final stage declares. Comments, blank lines and backslash continuations
    are handled; parser directives and heredocs are not, because none of the
    three published Dockerfiles uses them.
    """
    joined: list[tuple[str, int]] = []
    buffer = ""
    start = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.rstrip()
        stripped = line.strip()
        if not buffer and (not stripped or stripped.startswith("#")):
            continue
        if not buffer:
            start = number
        if line.endswith("\\"):
            buffer += line[:-1].strip() + " "
            continue
        buffer += stripped
        joined.append((buffer.strip(), start))
        buffer = ""
    if buffer.strip():
        joined.append((buffer.strip(), start))

    stages: list[Stage] = []
    current: list[Instruction] = []
    name = base = ""
    index = -1
    for content, number in joined:
        keyword, _, rest = content.partition(" ")
        kind = keyword.upper()
        if kind not in _KEYWORDS:
            continue
        if kind == "FROM":
            if index >= 0:
                stages.append(Stage(index=index, name=name, base=base, instructions=tuple(current)))
            index += 1
            current = []
            words = rest.split()
            base = words[0] if words else ""
            name = words[2] if len(words) >= 3 and words[1].upper() == "AS" else ""
        current.append(Instruction(kind=kind, args=rest.strip(), stage=max(index, 0), line=number))
    if index >= 0:
        stages.append(Stage(index=index, name=name, base=base, instructions=tuple(current)))
    if not stages:
        raise ValueError("a Dockerfile needs at least one FROM")
    return Dockerfile(stages=tuple(stages))


@dataclass(frozen=True, slots=True)
class Carry:
    """One ``COPY --from`` and what it brings across a stage boundary.

    Attributes:
        from_stage: The stage or image copied out of.
        source: The path inside it.
        dest: Where it lands.
        whole_stage: Whether ``source`` is the builder's whole working tree
            rather than the part that runs. The audited Dockerfile copies
            ``/app`` when ``/app/.venv`` and ``/app/src`` are what it needs --
            and measured, that costs 27 KB of a 143 MB image, which is the
            opposite of what everybody argues about.
    """

    from_stage: str
    source: str
    dest: str
    whole_stage: bool


def carried(dockerfile: Dockerfile, *, workdir: str = "/app") -> tuple[Carry, ...]:
    """Every cross-stage copy in the final stage, and how coarse it is."""
    out: list[Carry] = []
    for instruction in dockerfile.final.instructions:
        origin = instruction.from_stage
        if origin is None:
            continue
        parts = [part for part in instruction.args.split() if not part.startswith("--")]
        if len(parts) < 2:
            continue
        source, dest = parts[0], parts[-1]
        out.append(
            Carry(
                from_stage=origin,
                source=source,
                dest=dest,
                whole_stage=source.rstrip("/") == workdir.rstrip("/"),
            )
        )
    return tuple(out)


def ships_builder(dockerfile: Dockerfile) -> bool:
    """Whether the image that ships is the one the build ran in.

    A single-stage build does, and it is where the 952 MB goes: the ``uv``
    binary alone is 52.5 MB and the Debian base under it is most of the rest.
    """
    if len(dockerfile.stages) == 1:
        return True
    final = dockerfile.final.base.lower()
    return any(marker in final for marker in ("uv:", "builder", "devel", "sdk", "-dev"))


@dataclass(frozen=True, slots=True)
class Hardening:
    """The four declarations a final stage either makes or does not.

    Attributes:
        user: The ``USER`` the process runs as, or ``"root"``.
        healthcheck: Whether a ``HEALTHCHECK`` was declared.
        unpinned: Bases that float -- no tag, or ``:latest``.
        build_args: ``ARG`` names in the final stage that have a default. A
            default is what makes an unset build argument silent: the audited
            image reports version ``0.1.0`` on every build ever made from it,
            because nobody passes ``--build-arg`` and nothing complains.
        ships_builder: Whether the build tooling is in the shipping image.
    """

    user: str
    healthcheck: bool
    unpinned: tuple[str, ...]
    build_args: tuple[str, ...]
    ships_builder: bool

    @property
    def clean(self) -> bool:
        return (
            self.user != "root"
            and self.healthcheck
            and not self.unpinned
            and not self.ships_builder
        )


def hardening(dockerfile: Dockerfile) -> Hardening:
    """What the shipping stage declares about how it runs."""
    user = "root"
    healthcheck = False
    args: list[str] = []
    for instruction in dockerfile.final.instructions:
        if instruction.kind == "USER":
            user = instruction.args.split()[0] if instruction.args else "root"
        elif instruction.kind == "HEALTHCHECK":
            healthcheck = not instruction.args.upper().startswith("NONE")
        elif instruction.kind == "ARG" and "=" in instruction.args:
            args.append(instruction.args.split("=", 1)[0].strip())
    return Hardening(
        user=user,
        healthcheck=healthcheck,
        unpinned=tuple(stage.base for stage in dockerfile.stages if not stage.pinned),
        build_args=tuple(args),
        ships_builder=ships_builder(dockerfile),
    )


@dataclass(frozen=True, slots=True)
class Invalidation:
    """Which build steps a change to one path rebuilds.

    Attributes:
        changed: The context path that changed.
        rebuilt: The instructions that must run again, in file order, as
            ``"STAGE:KIND args"``.
        cached: The instructions that survive.
        first: The instruction that first sees the change, or ``""``.
    """

    changed: str
    rebuilt: tuple[str, ...]
    cached: tuple[str, ...]
    first: str

    @property
    def ratio(self) -> float:
        total = len(self.rebuilt) + len(self.cached)
        return len(self.rebuilt) / total if total else 0.0


def _label(instruction: Instruction, dockerfile: Dockerfile) -> str:
    stage = dockerfile.stages[instruction.stage]
    tag = stage.name or f"stage{stage.index}"
    return f"{tag}:{instruction.kind} {instruction.args}".rstrip()


def invalidates(dockerfile: Dockerfile, changed: str) -> Invalidation:
    """Static cache analysis: what a source edit costs, before building anything.

    A layer is rebuilt when its own input changed or when anything before it in
    the same stage was, and a stage is dirty from its first ``COPY --from`` of a
    dirty stage. That is the whole rule, and it is why the dependency install
    goes **above** the source copy: measured on the hardened Dockerfile, editing
    a source file leaves ``uv sync`` cached and editing the lockfile rebuilds it
    and everything after it.
    """
    target = changed.strip().lstrip("./")
    dirty_stage: dict[int, bool] = {}
    rebuilt: list[str] = []
    cached: list[str] = []
    first = ""
    for stage in dockerfile.stages:
        dirty = False
        for instruction in stage.instructions:
            if not dirty:
                if instruction.from_stage is not None:
                    origin = dockerfile.stage_named(instruction.from_stage)
                    if origin is not None and dirty_stage.get(origin.index, False):
                        dirty = True
                else:
                    for source in instruction.sources:
                        clean = source.strip().lstrip("./").rstrip("/")
                        if clean in ("", ".") or target == clean or target.startswith(clean + "/"):
                            dirty = True
                            break
            if dirty:
                label = _label(instruction, dockerfile)
                if not first:
                    first = label
                rebuilt.append(label)
            else:
                cached.append(_label(instruction, dockerfile))
        dirty_stage[stage.index] = dirty
    return Invalidation(
        changed=changed,
        rebuilt=tuple(rebuilt),
        cached=tuple(cached),
        first=first,
    )


@dataclass(frozen=True, slots=True)
class Build:
    """What ``docker build`` produced for one Dockerfile.

    Attributes:
        name: The variant.
        bytes: Image size as the daemon reports it.
        layers: Distinct filesystem layers.
        user: The user the process runs as.
        healthcheck: Whether the image declares one.
    """

    name: str
    bytes: int
    layers: int
    user: str
    healthcheck: bool

    @property
    def megabytes(self) -> float:
        return round(self.bytes / 1_000_000, 3)


def load_builds(path: str | pathlib.Path) -> tuple[Mapping[str, Any], Mapping[str, Build]]:
    """Read ``builds.json``: the recording's own metadata, then the variants.

    The metadata comes back separately and on purpose. A measurement of a
    daemon on one machine is not re-derivable, so it carries the date, the
    machine and the Docker version the way Part 21's registry census does, and
    a reader who wants the numbers has to pass the provenance along with them.
    """
    raw = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    meta = {key: value for key, value in raw.items() if key != "variants"}
    builds = {
        name: Build(
            name=name,
            bytes=int(row["bytes"]),
            layers=int(row["layers"]),
            user=str(row["user"]),
            healthcheck=bool(row["healthcheck"]),
        )
        for name, row in raw["variants"].items()
    }
    return meta, builds


@dataclass(frozen=True, slots=True)
class Keep:
    """Whether one image shape paid for itself against another.

    Attributes:
        baseline: The image compared against.
        candidate: The image being judged.
        saved_bytes: ``baseline - candidate``. Negative means it cost.
        factor: ``baseline / candidate``.
        share: Saved bytes as a fraction of the baseline.
        verdict: One sentence.
    """

    baseline: str
    candidate: str
    saved_bytes: int
    factor: float
    share: float
    verdict: str


def earns_its_keep(baseline: Build, candidate: Build) -> Keep:
    """Price one image shape against another in bytes, not in opinions.

    Pointed at the three this part builds it says two different things, and
    the pair of them is the finding: a second stage is worth 7.7x, and tidying
    up *inside* the second stage is worth 0.019% of what is left.
    """
    saved = baseline.bytes - candidate.bytes
    factor = baseline.bytes / candidate.bytes if candidate.bytes else math.inf
    share = saved / baseline.bytes if baseline.bytes else 0.0
    if share >= 0.5:
        verdict = f"{candidate.name} is {factor:.2f}x smaller than {baseline.name}"
    elif abs(share) < 0.01:
        verdict = (
            f"{candidate.name} and {baseline.name} are the same size to within "
            f"{abs(share) * 100:.3f}% -- whatever separates them, it is not bytes"
        )
    elif saved > 0:
        verdict = f"{candidate.name} saves {share * 100:.1f}% of {baseline.name}"
    else:
        verdict = f"{candidate.name} costs {abs(share) * 100:.1f}% more than {baseline.name}"
    return Keep(
        baseline=baseline.name,
        candidate=candidate.name,
        saved_bytes=saved,
        factor=round(factor, 4),
        share=round(share, 6),
        verdict=verdict,
    )


# ---------------------------------------------------------------------------
# modes, cold starts, and the mixture
# ---------------------------------------------------------------------------

MODES: tuple[str, ...] = ("always-on", "scale-to-zero", "per-request")
"""The three lifecycles the audited sources ship between them.

``always-on`` -- a minimum of one instance. No cold start and a bill that does
not sleep.

``scale-to-zero`` -- ``MIN_CONTAINERS = 0`` with an idle timeout. The cold start
is paid by whichever request arrives after a long enough gap.

``per-request`` -- the model load is *inside* the handler, so every call pays
it. Not a tuning choice: it is what ``@app.function`` does instead of
``@app.cls`` with an enter hook, and it is four lines apart in the sources.
"""

REPORTED: tuple[float, ...] = (0.50, 0.90, 0.95, 0.99)
"""The percentiles an objective is usually written in."""


@dataclass(frozen=True, slots=True)
class Target:
    """One deployment of one service.

    Attributes:
        name: What to call it in a table.
        mode: One of :data:`MODES`.
        boot_ms: Process start to first served request, measured.
        load_ms: Model load, which is the term that dwarfs the boot on a real
            endpoint and is *modelled* here rather than measured.
        idle_timeout_s: How long an idle instance survives. Meaningless for
            ``always-on`` and for ``per-request``.
        min_instances: The floor.
    """

    name: str
    mode: str
    boot_ms: float
    load_ms: float = 0.0
    idle_timeout_s: float = 0.0
    min_instances: int = 0

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.mode == "always-on" and self.min_instances < 1:
            raise ValueError("an always-on target needs min_instances >= 1")
        if self.mode == "scale-to-zero" and self.idle_timeout_s <= 0:
            raise ValueError("a scale-to-zero target needs a positive idle_timeout_s")

    @property
    def cold_ms(self) -> float:
        """What a cold request pays on top of a warm one."""
        return self.boot_ms + self.load_ms


@dataclass(frozen=True, slots=True)
class ColdShare:
    """How many requests paid a cold start, and where the number came from.

    Attributes:
        mode: The target's mode.
        n: How many requests were considered.
        cold: How many were cold.
        share: ``cold / n``.
        source: ``"measured"`` when computed from real gaps, ``"modelled"``
            when computed from a rate. Keeping the two apart is the whole
            reason this carries a field for it.
    """

    mode: str
    n: int
    cold: int
    share: float
    source: str


def cold_share(target: Target, gaps: Sequence[float]) -> ColdShare:
    """The share of requests that pay a cold start, from the actual gaps.

    ``gaps[i]`` is the idle time before request ``i``. A request is cold when
    that gap exceeds the idle timeout -- so this is a statement about the
    *arrangement* of the traffic and not about its rate, which is exactly what
    a rate-based estimate cannot see.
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


def poisson_cold_share(rate_per_s: float, idle_timeout_s: float) -> float:
    """``exp(-rate * timeout)`` -- the modelled companion to :func:`cold_share`.

    Right for memoryless arrivals and optimistic for everything else. Real
    traffic clusters, and clustering lengthens the gaps between clusters, so
    the same mean rate arranged in bursts pays *more* cold starts than this
    says. Publish it beside the measured share, never instead of it.
    """
    if rate_per_s < 0 or idle_timeout_s < 0:
        raise ValueError("rate and timeout must be non-negative")
    return math.exp(-rate_per_s * idle_timeout_s)


@dataclass(frozen=True, slots=True)
class Mixture:
    """Two populations behind one latency number.

    Attributes:
        warm: Warm-path observations.
        cold: Cold-path observations.
        share: The fraction of requests drawn from ``cold``.
    """

    warm: tuple[float, ...]
    cold: tuple[float, ...]
    share: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.share <= 1.0:
            raise ValueError(f"share must be in [0, 1], got {self.share}")
        if not self.warm and not self.cold:
            raise ValueError("a mixture needs at least one population")


def mixture_quantile(mixture: Mixture, q: float) -> float:
    """The quantile of the mixture, computed exactly rather than by sampling.

    The mixture's CDF is ``(1 - share) * F_warm + share * F_cold``, so the
    answer is the smallest observed value whose mixed CDF reaches ``q``. Doing
    it exactly matters because the interesting case is a share of a few per
    cent, where any sample small enough to draw would contain one or two cold
    observations and a resampled percentile would be mostly noise.
    """
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q must be in [0, 1], got {q}")
    warm = sorted(mixture.warm)
    cold = sorted(mixture.cold)
    if not warm:
        return quantile(cold, q)
    if not cold:
        return quantile(warm, q)
    candidates = sorted(set(warm) | set(cold))
    weight = mixture.share
    for value in candidates:
        f_warm = sum(1 for item in warm if item <= value) / len(warm)
        f_cold = sum(1 for item in cold if item <= value) / len(cold)
        if (1.0 - weight) * f_warm + weight * f_cold >= q:
            return value
    return candidates[-1]


def enters_at(share: float) -> float:
    """The quantile at which a cold population first appears.

    One subtraction: the cold requests are the slowest ``share`` of the
    distribution, so nothing below ``1 - share`` can see them. A 5% cold share
    enters at p95, which is where most objectives stop looking.
    """
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"share must be in [0, 1], got {share}")
    return 1.0 - share


@dataclass(frozen=True, slots=True)
class Appearance:
    """Which reported percentiles a cold start shows up in.

    Attributes:
        share: The cold share.
        entry: ``1 - share``.
        visible: The reported quantiles at or above ``entry``.
        hidden: The reported quantiles below it.
        needed: For each visible quantile, the sample size it needs before it
            stops being the maximum -- because a percentile that can see the
            cold start and has twenty observations is showing you one request.
    """

    share: float
    entry: float
    visible: tuple[float, ...]
    hidden: tuple[float, ...]
    needed: Mapping[float, int]

    def describe(self) -> str:
        entry = f"p{self.entry * 100:.2f}"
        seen = ", ".join(f"p{q * 100:g}" for q in self.visible) or "none"
        return f"cold share {self.share:.4f} enters at {entry}; visible to {seen}"


def appears_in(share: float, quantiles: Sequence[float] = REPORTED) -> Appearance:
    """Which of the usual percentiles would show a cold start of this size."""
    entry = enters_at(share)
    visible = tuple(q for q in quantiles if q >= entry)
    hidden = tuple(q for q in quantiles if q < entry)
    return Appearance(
        share=share,
        entry=entry,
        visible=visible,
        hidden=hidden,
        needed={q: smallest_n(q) for q in visible},
    )


@dataclass(frozen=True, slots=True)
class Boot:
    """Whether a startup probe gives the container long enough to boot.

    Attributes:
        detect_s: ``period_s * failure_threshold`` for the probe.
        boot_s: What booting actually costs.
        survives: Whether the container reaches its first successful probe.
        margin_s: ``detect_s - boot_s``. Negative is a container the
            orchestrator kills mid-boot, forever, in a loop that looks like a
            crashing application.
    """

    detect_s: float
    boot_s: float
    survives: bool
    margin_s: float


def boots_before(config: ProbeConfig, boot_ms: float) -> Boot:
    """Does this probe schedule outlast the boot it is watching?

    The join between the two halves of this part. A model that takes ninety
    seconds to load behind a liveness probe with a ten-second period and three
    failures is killed at thirty seconds, every time, and the symptom is a
    crash loop with no stack trace in it. A **startup** probe exists precisely
    so the answer can be yes without making the liveness probe lax.
    """
    detect = config.detect_s
    boot_s = boot_ms / 1000.0
    return Boot(
        detect_s=detect,
        boot_s=boot_s,
        survives=detect > boot_s,
        margin_s=round(detect - boot_s, 6),
    )


# ---------------------------------------------------------------------------
# autoscaling
# ---------------------------------------------------------------------------

METRICS: tuple[str, ...] = (
    "invocations-per-instance",
    "concurrency",
    "queue-depth",
    "cpu",
    "tokens-per-instance",
)
"""What a policy can track, and they are not interchangeable.

``invocations-per-instance`` is what the audited script uses and what the
managed service offers as a predefined metric. It counts requests.

``concurrency`` and ``queue-depth`` count occupancy, which is what a model
server actually runs out of.

``cpu`` is the default everywhere and is close to useless in front of a model:
the process is waiting on a device or a socket, not on a core.

``tokens-per-instance`` is the one that tracks the work and the one no managed
service publishes, because only the application knows it.
"""


@dataclass(frozen=True, slots=True)
class Policy:
    """A target-tracking scaling policy.

    Attributes:
        metric: One of :data:`METRICS`.
        target_value: The value the policy holds the metric at.
        min_capacity: The floor.
        max_capacity: The ceiling.
        scale_out_cooldown_s: Seconds after adding capacity before adding more.
        scale_in_cooldown_s: Seconds after removing capacity before removing
            more.
        adjustment: What gets added to ``target_value`` on the way to the API.
            The audited script does ``target_value=self.target_value + 1`` with
            a comment calling it an example, so a caller asking for 4 gets a
            policy tracking 5 and the object still says 4.
    """

    metric: str
    target_value: float
    min_capacity: int = 1
    max_capacity: int = 6
    scale_out_cooldown_s: float = 200.0
    scale_in_cooldown_s: float = 200.0
    adjustment: float = 0.0

    def __post_init__(self) -> None:
        if self.metric not in METRICS:
            raise ValueError(f"metric must be one of {METRICS}, got {self.metric!r}")
        if self.target_value <= 0:
            raise ValueError("target_value must be positive")
        if self.min_capacity < 0 or self.max_capacity < self.min_capacity:
            raise ValueError("capacity bounds must satisfy 0 <= min <= max")

    @property
    def applied_target(self) -> float:
        """What the API is actually asked to hold."""
        return self.target_value + self.adjustment


@dataclass(frozen=True, slots=True)
class Drift:
    """One field where what was configured and what was applied disagree.

    Attributes:
        field: The field name.
        configured: What the caller asked for.
        applied: What the service reports back.
        agrees: Whether they match.
    """

    field: str
    configured: Any
    applied: Any
    agrees: bool


def read_back(policy: Policy, described: Mapping[str, Any]) -> tuple[Drift, ...]:
    """Compare a policy against what the service says it holds.

    Two lines the audited script never writes, though its own interface
    declares ``describe_scaling_policies`` and ``describe_scalable_targets``
    for exactly this. Nothing reads either, which is how a silent ``+ 1``
    survives: the object says 4, the cloud says 5, and no code path ever puts
    the two in the same place.
    """
    fields = {
        "target_value": policy.applied_target,
        "min_capacity": policy.min_capacity,
        "max_capacity": policy.max_capacity,
        "scale_out_cooldown_s": policy.scale_out_cooldown_s,
        "scale_in_cooldown_s": policy.scale_in_cooldown_s,
    }
    out: list[Drift] = []
    for name, applied in fields.items():
        if name not in described:
            continue
        configured = getattr(policy, name)
        out.append(
            Drift(
                field=name,
                configured=configured,
                applied=described[name],
                agrees=described[name] == configured,
            )
        )
        del applied
    return tuple(out)


def symmetric(policy: Policy) -> bool:
    """Whether the two cooldowns are equal.

    They should not be. Scaling out late drops requests; scaling in late costs
    money. Equal cooldowns are a bet that those two errors are worth the same,
    and the audited script makes that bet by hardcoding ``200`` twice -- in a
    class whose own constructor exposes neither.
    """
    return policy.scale_out_cooldown_s == policy.scale_in_cooldown_s


def floor_is_start(policy: Policy, initial: int) -> bool:
    """Whether the minimum capacity was set from the *initial* capacity.

    Two different numbers wearing one name. Where you start is a deployment
    decision; the floor is a cost decision, and using the first as the second
    means the endpoint can never scale below the size it happened to launch at
    -- which for the audited default of 1 means it never scales to zero and the
    idle bill is unreachable.
    """
    return policy.min_capacity == initial


@dataclass(frozen=True, slots=True)
class Reaction:
    """How long a target-tracking policy takes to add one instance.

    Attributes:
        alarm_s: ``datapoints * period_s`` -- the alarm has to breach before
            anything happens.
        cooldown_s: The policy's own scale-out cooldown.
        boot_s: Container start plus model load.
        total_s: The sum, which is the number nobody quotes.
    """

    alarm_s: float
    cooldown_s: float
    boot_s: float
    total_s: float

    def describe(self) -> str:
        return (
            f"{self.total_s:.0f}s to add one instance "
            f"({self.alarm_s:.0f}s alarm + {self.cooldown_s:.0f}s cooldown + "
            f"{self.boot_s:.0f}s boot)"
        )


def reacts_in(
    policy: Policy, *, boot_s: float, datapoints: int = 3, period_s: float = 60.0
) -> Reaction:
    """Add up the three delays between a burst arriving and capacity existing.

    The alarm has to breach for ``datapoints`` periods, the policy's cooldown
    has to have expired, and then the container has to start and load a model.
    Defaults are the managed service's own: three datapoints at sixty seconds.
    """
    if boot_s < 0 or period_s <= 0 or datapoints < 1:
        raise ValueError("boot_s >= 0, period_s > 0 and datapoints >= 1")
    alarm = datapoints * period_s
    total = alarm + policy.scale_out_cooldown_s + boot_s
    return Reaction(
        alarm_s=alarm,
        cooldown_s=policy.scale_out_cooldown_s,
        boot_s=boot_s,
        total_s=round(total, 6),
    )


def serves(reaction: Reaction, burst_s: float) -> bool:
    """Whether a burst lasts long enough for the policy to be any use.

    A burst that is over before ``total_s`` is served entirely by the capacity
    that already existed, and the instances the policy adds arrive in time to
    be scaled back in. Autoscaling did not help; it billed.
    """
    return burst_s >= reaction.total_s


@dataclass(frozen=True, slots=True)
class Signal:
    """How much of the work a scaling metric can see.

    Attributes:
        metric: The metric.
        n: How many calls were examined.
        mean: Mean work per call, in the workload's own unit.
        spread: ``max / min`` over calls with any work at all.
        cv: Coefficient of variation -- standard deviation over mean.
        blind: ``True`` when the metric counts calls rather than work, so all
            of that spread is invisible to it.
        observed_cv: The variation the **policy** sees. Zero for a counting
            metric, because every request is a 1 to it however much work it is.
            The pair ``(cv, observed_cv)`` is the finding: the workload varies
            and the signal does not.
    """

    metric: str
    n: int
    mean: float
    spread: float
    cv: float
    blind: bool
    observed_cv: float

    def describe(self) -> str:
        seen = "blind to" if self.blind else "tracking"
        return (
            f"{self.metric} is {seen} the work: {self.n} calls, "
            f"mean {self.mean:.1f}, spread {self.spread:.1f}x, "
            f"cv {self.cv:.2f}, observed cv {self.observed_cv:.2f}"
        )


_COUNTING = frozenset({"invocations-per-instance", "cpu"})


def signal(metric: str, work: Sequence[float]) -> Signal:
    """Measure a metric's blindness on a real workload.

    ``work`` is the per-call quantity that actually occupies an instance --
    output tokens, for a model server. A metric that counts invocations treats
    every entry as 1, so the whole spread in this sequence is a spread the
    policy cannot observe: it will hold four requests per instance whether each
    is twenty tokens or two thousand.
    """
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")
    values = [float(item) for item in work]
    if not values:
        raise ValueError("signal needs at least one call")
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    positive = [value for value in values if value > 0]
    spread = (max(positive) / min(positive)) if positive else 1.0
    blind = metric in _COUNTING
    cv = round(math.sqrt(variance) / mean, 6) if mean else 0.0
    return Signal(
        metric=metric,
        n=len(values),
        mean=round(mean, 6),
        spread=round(spread, 6),
        cv=cv,
        blind=blind,
        observed_cv=0.0 if blind else cv,
    )


@dataclass(frozen=True, slots=True)
class Tick:
    """One step of a scaling simulation.

    Attributes:
        t: Seconds since the start.
        arrivals: Requests that arrived in this step.
        capacity: Instances serving right now.
        booting: Instances started and not yet serving.
        queued: Requests waiting.
        served: Requests completed in this step.
        shed: Requests abandoned because they waited past the deadline.
        desired: What the policy asked for.
    """

    t: float
    arrivals: int
    capacity: int
    booting: int
    queued: int
    served: int
    shed: int
    desired: int


@dataclass(frozen=True, slots=True)
class Simulation:
    """What a policy did to a burst.

    Attributes:
        ticks: Every step.
        shed: Total requests abandoned.
        served: Total requests completed.
        peak_queue: The deepest the queue got.
        peak_capacity: The most instances that ever served.
        first_scale_s: When capacity first increased, or ``None``.
        changes: How many times capacity changed.
    """

    ticks: tuple[Tick, ...]
    shed: int
    served: int
    peak_queue: int
    peak_capacity: int
    first_scale_s: float | None
    changes: int


def simulate(
    policy: Policy,
    arrivals: Sequence[int],
    *,
    service_s: float,
    boot_s: float,
    step_s: float = 10.0,
    datapoints: int = 3,
    period_s: float = 60.0,
    deadline_s: float = 30.0,
) -> Simulation:
    """Run a target-tracking policy against an arrival sequence, step by step.

    Deterministic and deliberately crude: a fixed service time, a FIFO queue,
    instances that appear ``boot_s`` after they are asked for, and a metric
    averaged over the alarm window. It is not a queueing model and does not
    pretend to be -- what it is for is showing that the capacity arrives after
    the burst, which is a statement about the delays in :func:`reacts_in` and
    survives any amount of refinement in the rest.
    """
    if service_s <= 0 or step_s <= 0:
        raise ValueError("service_s and step_s must be positive")
    window = max(1, round(datapoints * period_s / step_s))
    capacity = max(policy.min_capacity, 1)
    booting: list[float] = []
    queue: list[float] = []
    history: list[float] = []
    ticks: list[Tick] = []
    last_out = -math.inf
    last_in = -math.inf
    shed_total = served_total = changes = 0
    first_scale: float | None = None

    for index, count in enumerate(arrivals):
        now = index * step_s
        ready = [start for start in booting if start <= now]
        if ready:
            capacity += len(ready)
            booting = [start for start in booting if start > now]
            if first_scale is None:
                first_scale = now

        queue.extend([now] * int(count))
        can_serve = int(capacity * step_s / service_s)
        served = min(can_serve, len(queue))
        queue = queue[served:]
        served_total += served

        keep = [arrived for arrived in queue if now - arrived <= deadline_s]
        shed = len(queue) - len(keep)
        queue = keep
        shed_total += shed

        observed = (len(queue) + served) / max(capacity, 1)
        history.append(observed)
        recent = history[-window:]
        average = sum(recent) / len(recent)

        desired = capacity
        if len(history) >= window and policy.applied_target > 0:
            raw = math.ceil(capacity * average / policy.applied_target)
            desired = max(policy.min_capacity, min(policy.max_capacity, raw))

        if desired > capacity + len(booting) and now - last_out >= policy.scale_out_cooldown_s:
            wanted = desired - capacity - len(booting)
            booting.extend([now + boot_s] * wanted)
            last_out = now
            changes += 1
        elif desired < capacity and now - last_in >= policy.scale_in_cooldown_s:
            capacity = max(desired, policy.min_capacity, 1)
            last_in = now
            changes += 1

        ticks.append(
            Tick(
                t=now,
                arrivals=int(count),
                capacity=capacity,
                booting=len(booting),
                queued=len(queue),
                served=served,
                shed=shed,
                desired=desired,
            )
        )

    return Simulation(
        ticks=tuple(ticks),
        shed=shed_total,
        served=served_total,
        peak_queue=max((tick.queued for tick in ticks), default=0),
        peak_capacity=max((tick.capacity for tick in ticks), default=0),
        first_scale_s=first_scale,
        changes=changes,
    )


def thrash(simulation: Simulation) -> int:
    """How many times capacity reversed direction.

    A scale-in followed by a scale-out is capacity paid for twice and a cold
    start in between. It is the failure mode symmetric cooldowns invite, and
    counting it is the only way to tell a policy that is tracking from one that
    is oscillating.
    """
    direction = 0
    reversals = 0
    previous = simulation.ticks[0].capacity if simulation.ticks else 0
    for tick in simulation.ticks:
        if tick.capacity == previous:
            continue
        step = 1 if tick.capacity > previous else -1
        if direction and step != direction:
            reversals += 1
        direction = step
        previous = tick.capacity
    return reversals


# ---------------------------------------------------------------------------
# the table
# ---------------------------------------------------------------------------

CLASSES: tuple[str, ...] = ("arithmetic", "measured", "modelled")
"""What kind of number a column holds, which every deployment table needs.

``arithmetic`` -- a closed form, computed before anything ran.
``measured`` -- a clock or a daemon on a named machine.
``modelled`` -- a parameter somebody chose.

A table mixing a measured local number with a modelled cloud one and not saying
which is the failure mode this part exists to avoid.
"""


@dataclass(frozen=True, slots=True)
class DeployRow:
    """One target's row in the latency table.

    Attributes:
        target: The name.
        mode: One of :data:`MODES`.
        serve_ms: Warm per-request cost, measured.
        boot_ms: Process start to first served request, measured.
        load_ms: Model load, modelled.
        cold: The cold share and where it came from.
        n: Observations behind ``serve_ms``.
    """

    target: str
    mode: str
    serve_ms: float
    boot_ms: float
    load_ms: float
    cold: ColdShare
    n: int

    @property
    def classes(self) -> Mapping[str, str]:
        """Which of :data:`CLASSES` each column is."""
        return {
            "serve_ms": "measured",
            "boot_ms": "measured",
            "load_ms": "modelled",
            "cold_share": self.cold.source,
            "cold_ms": "modelled" if self.load_ms else "measured",
        }

    @property
    def cold_ms(self) -> float:
        return round(self.boot_ms + self.load_ms, 4)

    @property
    def expected_ms(self) -> float:
        """Mean cost per request, cold starts amortised over the share."""
        return round(self.serve_ms + self.cold.share * self.cold_ms, 4)


@dataclass(frozen=True, slots=True)
class DeployLedger:
    """Rows for several targets, and the comparison it refuses to make.

    Attributes:
        rows: One per target.
    """

    rows: tuple[DeployRow, ...]

    def comparable(self) -> str:
        """Whether these rows belong in one summary, as a sentence.

        The sixth unit a ledger in this curriculum refuses to average across,
        after Part 14's ``tools``, Part 18's ``bound``, Part 19's ``budget``,
        Parts 22 and 23's cost ``basis`` and Part 28's control ``kind``. Here it
        is the **provenance** of the cold share: a row whose share was measured
        from real gaps and a row whose share came from a rate are two different
        kinds of claim, and a mean over them is a number with no meaning.

        As in every previous ledger the refusal is returned as a string rather
        than raised, because the right answer is usually to publish them side
        by side with this sentence in the caption.
        """
        sources = {row.cold.source for row in self.rows}
        if len(sources) <= 1:
            return ""
        return (
            "rows mix cold-start shares from "
            + " and ".join(sorted(sources))
            + " sources; report them side by side and say which is which, "
            "do not average them"
        )

    def table(self) -> str:
        """The latency table, with a column-class line under it.

        The class line is a union across the rows rather than a copy of the
        first one's: a table whose cold-start column is measured in four rows
        and modelled in the fifth has to say so, and reading the class off row
        zero is exactly how a mixed table gets published as a uniform one.
        """
        if not self.rows:
            return "columns: -"
        width = max(22, max(len(row.target) for row in self.rows))
        header = (
            f"{'target':{width}s} {'mode':14s} {'serve':>9s} "
            f"{'cold':>10s} {'share':>7s} {'E[ms]':>11s}"
        )
        lines = [header, "-" * len(header)]
        for row in self.rows:
            lines.append(
                f"{row.target:{width}s} {row.mode:14s} {row.serve_ms:9.4f} "
                f"{row.cold_ms:10.1f} {row.cold.share:7.3f} {row.expected_ms:11.3f}"
            )
        seen: dict[str, list[str]] = {}
        for row in self.rows:
            for name, kind in row.classes.items():
                if kind not in seen.setdefault(name, []):
                    seen[name].append(kind)
        classes = ", ".join(f"{name}={'|'.join(kinds)}" for name, kinds in seen.items())
        lines.append(f"columns: {classes}")
        refusal = self.comparable()
        if refusal:
            lines.append(f"note: {refusal}")
        return "\n".join(lines)


def compare_targets(rows: Sequence[DeployRow]) -> DeployLedger:
    """Build the ledger."""
    return DeployLedger(rows=tuple(rows))
