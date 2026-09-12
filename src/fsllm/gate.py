"""The CI regression gate: a classifier over releases, and the arithmetic nobody runs.

The published advice is one sentence and it is wrong by about a factor of
fifteen: *"Hard fail: any regression case that previously passed. Period."*
Applied to that same document's own eval plan -- sixty regression cases,
twenty-five tool-call, twenty memory, thirty safety, a hundred and thirty-five
in total -- and a per-case flake rate of one per cent, :func:`false_block`
returns **0.743**. Three clean releases in four are blocked by a suite that is
working exactly as specified. Turn it round with :func:`tolerable_flake`: to
keep false blocks under five per cent across a hundred and thirty-five cases,
each case must flake less than once in twenty-six hundred runs. No suite with a
model in the loop is within two orders of magnitude of that.

That is not an argument against zero tolerance. It is an argument that **zero
tolerance is only sound over deterministic assertions**, which is the case
:mod:`fsllm.trajectory` builds and is not the case for the LLM-judge suite the
same plan runs nightly. The two halves of Part 25 lock together here, and the
join is one line of arithmetic rather than a preference.

Three more things a gate needs that no audited implementation has:

* **A third verdict.** ``ship``, ``block``, ``undecided`` -- see
  :data:`DECISIONS`. A suite too small to resolve the change it was run to
  measure, a suite whose assertions have gone vacuous, a suite whose items leak
  into the training data: each is a gate that *cannot decide*, and every
  implementation collapses that into ``ship``. :class:`Gate` takes
  ``on_undecided`` explicitly, because the default is the decision.
* **A threshold the suite can express.** ``>= 95%`` of twenty-five cases is
  23.75, so the realised threshold is twenty-four out of twenty-five -- ninety-
  six per cent. Two of the five suites in the published plan are held to a
  number their own size cannot represent. :func:`realised_threshold` computes
  it; the gap is what the release is actually judged against.
* **A baseline that does not ratchet.** Comparing against *last release* forgives
  every regression after exactly one block, so a suite can lose a case per
  release forever and never fail twice. Comparing against a pinned release
  blocks until somebody fixes it. :func:`ratchet` runs both over a release
  sequence and counts.

And a gate is a classifier -- **the eleventh** in this repository, after a
retrieval gate (09), a judge (11), a router (12), a stop rule (14), a doom-loop
detector (15), a relevance grader (19), a catalogue selector (21), a memory
grader (22), a benchmark scorer (23) and Part 24's judge. Its two error rates
are *revert a good release* and *ship a bad one*; :func:`score_gate` hands them
to :func:`~fsllm.instrument.score_classifier` so the eleventh does not write its
own.

Direction is ``gate -> trajectory``, never the reverse.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Protocol, runtime_checkable

from fsllm.errors import ConfigError
from fsllm.instrument import ClassifierScore, Power, detectable, score_classifier
from fsllm.trajectory import Call, Coverage, Outcome, Result, Run

DECISIONS: tuple[str, ...] = ("ship", "block", "undecided")
"""Three verdicts. The third is the one every audited gate turns into the first."""

ON_UNDECIDED: tuple[str, ...] = ("ship", "block", "raise")
"""What to do when the gate cannot decide, stated rather than defaulted."""


# --------------------------------------------------------------------------
# A suite run, and something to compare it against
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SuiteRun:
    """One suite, run once, against one release.

    Attributes:
        release: Which build produced these results.
        suite: Which suite -- a gate blocks per suite, and the published plan
            gives each one a different threshold and a different blocking rule.
        results: One per case, from :func:`fsllm.trajectory.run_suite`.
    """

    release: str
    suite: str
    results: tuple[Result, ...] = ()

    @property
    def outcomes(self) -> Mapping[str, Outcome]:
        return MappingProxyType({r.case_id: r.outcome for r in self.results})

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.outcome == "pass")

    @property
    def failed(self) -> int:
        return sum(1 for r in self.results if r.outcome == "fail")

    @property
    def inapplicable(self) -> int:
        return sum(1 for r in self.results if r.outcome == "inapplicable")

    @property
    def decided(self) -> int:
        """Cases that actually said something. The denominator that is not ``total``."""
        return self.passed + self.failed

    @property
    def rate(self) -> float:
        """Pass rate over the cases that were exercised.

        Over ``total`` instead, a suite that goes entirely inapplicable reports
        zero per cent and reads as a catastrophic regression; over ``decided``
        it reports nothing, which is true. Part 24's rule that an abstention is
        not a negative, at the suite level.
        """
        return round(self.passed / self.decided, 4) if self.decided else 0.0

    def summarise(self) -> str:
        return (
            f"{self.release:12} {self.suite:12} {self.passed}/{self.decided} decided "
            f"({self.rate:.3f}), {self.inapplicable} inapplicable"
        )


@dataclass(frozen=True, slots=True)
class Baseline:
    """What the suite said last time, pinned.

    Attributes:
        release: The release these outcomes came from.
        suite: Which suite.
        outcomes: Case id to outcome.
    """

    release: str
    suite: str
    outcomes: Mapping[str, Outcome] = field(default_factory=dict)

    @classmethod
    def from_run(cls, run: SuiteRun) -> Baseline:
        return cls(release=run.release, suite=run.suite, outcomes=run.outcomes)

    @property
    def passing(self) -> frozenset[str]:
        """The cases this baseline claims as won. The set a regression gate defends."""
        return frozenset(case for case, outcome in self.outcomes.items() if outcome == "pass")


@dataclass(frozen=True, slots=True)
class Decision:
    """What the gate concluded, and everything a person needs to argue with it.

    Attributes:
        verdict: One of :data:`DECISIONS`.
        why: One line.
        blocking: Case ids that caused a block, in suite order.
        gained: Cases that went from failing to passing. Reported because a gate
            that only counts losses cannot tell a mixed release from a clean one.
        undecided_because: Preconditions that did not hold. Empty on a decided
            verdict.
    """

    verdict: str
    why: str = ""
    blocking: tuple[str, ...] = ()
    gained: tuple[str, ...] = ()
    undecided_because: tuple[str, ...] = ()

    @property
    def ships(self) -> bool:
        return self.verdict == "ship"

    @property
    def blocks(self) -> bool:
        return self.verdict == "block"

    def summarise(self) -> str:
        tail = f" [{', '.join(self.blocking)}]" if self.blocking else ""
        return f"{self.verdict:10} {self.why}{tail}"


# --------------------------------------------------------------------------
# Policies
# --------------------------------------------------------------------------


@runtime_checkable
class Policy(Protocol):
    """How a suite result becomes a verdict.

    Separated from :class:`Gate` because the *preconditions* -- can this suite
    resolve anything, are its assertions live, do its items leak -- are the same
    whatever the pass rule, and every audited implementation entangles them.

    ``name`` is a ``@property`` rather than a bare annotation, which is Part
    21's rule and is not a style choice: a ``Protocol`` declaring ``name: str``
    demands a *settable* attribute, and every frozen dataclass here fails it.
    The error surfaces only where an implementation is passed **as** the
    protocol, so this module can be ``mypy --strict`` clean while the capstone
    that calls it is not. It was, until the capstone was type-checked.
    """

    @property
    def name(self) -> str: ...

    def decide(self, baseline: Baseline, current: SuiteRun) -> Decision: ...


def _delta(baseline: Baseline, current: SuiteRun) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """``(lost, gained)`` -- cases that changed hands, in case order."""
    outcomes = current.outcomes
    lost = tuple(case for case in outcomes if case in baseline.passing and outcomes[case] == "fail")
    gained = tuple(
        case
        for case, outcome in outcomes.items()
        if outcome == "pass" and baseline.outcomes.get(case) == "fail"
    )
    return lost, gained


@dataclass(frozen=True, slots=True)
class ZeroTolerance:
    """*"Hard fail: any regression case that previously passed. Period."*

    Correct over deterministic assertions and catastrophic over anything with a
    model in it: :func:`false_block` prices the published plan's own hundred and
    thirty-five cases at a 74% false-block rate for a one-per-cent flake.
    """

    name: str = "zero-tolerance"

    def decide(self, baseline: Baseline, current: SuiteRun) -> Decision:
        lost, gained = _delta(baseline, current)
        if lost:
            return Decision(
                "block",
                f"{len(lost)} case(s) that passed on {baseline.release} now fail",
                blocking=lost,
                gained=gained,
            )
        return Decision("ship", "no case that passed has stopped passing", gained=gained)


@dataclass(frozen=True, slots=True)
class PassRate:
    """A percentage threshold, with the number the suite can actually express.

    Attributes:
        rate: What the plan writes down.
        name: For a table.
    """

    rate: float
    name: str = "pass-rate"

    def decide(self, baseline: Baseline, current: SuiteRun) -> Decision:
        _, gained = _delta(baseline, current)
        if not current.decided:
            return Decision(
                "undecided",
                "no case in this suite was exercised",
                undecided_because=("nothing decided",),
            )
        quant = realised_threshold(current.decided, self.rate)
        if current.passed >= quant.needed:
            return Decision(
                "ship",
                f"{current.passed}/{current.decided} clears {quant.needed} "
                f"(written {self.rate:.3f}, realised {quant.realised:.3f})",
                gained=gained,
            )
        failing = tuple(case for case, o in current.outcomes.items() if o == "fail")
        return Decision(
            "block",
            f"{current.passed}/{current.decided} is under {quant.needed} "
            f"(written {self.rate:.3f}, realised {quant.realised:.3f})",
            blocking=failing,
            gained=gained,
        )


@dataclass(frozen=True, slots=True)
class MaxDrop:
    """Allow ``k`` newly-failing cases before blocking -- the soft-fail row.

    Not a softer zero tolerance: it is the only policy here whose false-block
    rate can be tuned without touching the suite, and :func:`false_block` with
    ``allow=k`` prices what that buys.
    """

    allow: int = 1
    name: str = "max-drop"

    def decide(self, baseline: Baseline, current: SuiteRun) -> Decision:
        lost, gained = _delta(baseline, current)
        if len(lost) > self.allow:
            return Decision(
                "block",
                f"{len(lost)} regressions, over the {self.allow} allowed",
                blocking=lost,
                gained=gained,
            )
        if lost:
            return Decision(
                "ship",
                f"{len(lost)} regression(s), inside the {self.allow} allowed",
                gained=gained,
            )
        return Decision("ship", "no regression", gained=gained)


# --------------------------------------------------------------------------
# The arithmetic
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Quantisation:
    """What a percentage threshold becomes once a suite has a finite size.

    Attributes:
        cases: Cases the threshold applies to.
        written: The rate the plan states.
        realised: ``needed / cases`` -- the rate the suite is actually held to.
        needed: Cases that must pass.
    """

    cases: int
    written: float
    realised: float
    needed: int

    @property
    def gap(self) -> float:
        """How much stricter the suite is than its own plan says."""
        return round(self.realised - self.written, 4)

    @property
    def expressible(self) -> bool:
        return self.gap == 0.0

    def summarise(self) -> str:
        return (
            f"n={self.cases}: {self.written:.3f} written, {self.needed}/{self.cases} "
            f"= {self.realised:.3f} realised ({self.gap:+.3f})"
        )


def realised_threshold(cases: int, rate: float) -> Quantisation:
    """The threshold a suite of this size can express.

    Raises:
        ValueError: Fewer than one case, or a rate outside ``[0, 1]``.
    """
    if cases < 1:
        raise ValueError("a threshold needs at least one case")
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f"a pass rate is in [0, 1]; got {rate}")
    needed = math.ceil(cases * rate - 1e-9)
    return Quantisation(
        cases=cases,
        written=rate,
        realised=round(needed / cases, 4),
        needed=needed,
    )


@dataclass(frozen=True, slots=True)
class FalseBlock:
    """What a zero-tolerance gate costs on a suite that is not deterministic.

    Attributes:
        cases: Cases in the suite.
        flake: Per-case probability that a passing case fails for no reason.
        allow: Regressions tolerated before blocking.
        rate: Probability a clean release is blocked anyway.
        expected: Expected number of spurious failures per run.
    """

    cases: int
    flake: float
    allow: int
    rate: float
    expected: float

    def summarise(self) -> str:
        return (
            f"{self.cases} cases at {self.flake:.4f} flake, allowing {self.allow}: "
            f"{self.rate:.3f} of clean releases blocked ({self.expected:.2f} spurious "
            "failures per run)"
        )


def false_block(cases: int, flake: float, *, allow: int = 0) -> FalseBlock:
    """The probability a clean release is blocked, from the binomial.

    With ``allow=0`` this is ``1 - (1 - flake) ** cases`` and it is the whole
    argument: the rate rises with the size of the suite, so **growing the suite
    makes the gate worse** until the cases are deterministic. A team that adds a
    case per fixed bug, as every source recommends, is walking up this curve.

    Raises:
        ValueError: Fewer than one case, a flake rate outside ``[0, 1]``, or a
            negative allowance.
    """
    if cases < 1:
        raise ValueError("a suite needs at least one case")
    if not 0.0 <= flake <= 1.0:
        raise ValueError(f"a flake rate is in [0, 1]; got {flake}")
    if allow < 0:
        raise ValueError("cannot allow a negative number of regressions")
    survive = 0.0
    for k in range(0, min(allow, cases) + 1):
        survive += math.comb(cases, k) * flake**k * (1 - flake) ** (cases - k)
    return FalseBlock(
        cases=cases,
        flake=flake,
        allow=allow,
        rate=round(1.0 - survive, 4),
        expected=round(cases * flake, 4),
    )


def tolerable_flake(cases: int, target: float) -> float:
    """The per-case flake a zero-tolerance gate can carry at a given false-block budget.

    ``1 - (1 - target) ** (1 / cases)``. On the published plan's hundred and
    thirty-five cases at a five-per-cent budget it is 0.00038 -- one flake in
    twenty-six hundred runs, per case. Quote it whenever somebody proposes a
    hard gate over a suite with a model in it.

    Raises:
        ValueError: Fewer than one case, or a target outside ``(0, 1)``.
    """
    if cases < 1:
        raise ValueError("a suite needs at least one case")
    if not 0.0 < target < 1.0:
        raise ValueError(f"a false-block budget is in (0, 1); got {target}")
    return float(round(1.0 - (1.0 - target) ** (1.0 / cases), 6))


@dataclass(frozen=True, slots=True)
class Rerun:
    """Re-running a failed case to tell flake from regression, priced.

    Attributes:
        flake: Per-case flake rate.
        alpha: Residual probability of calling flake a regression.
        attempts: Consecutive failures required.
        residual: ``flake ** attempts`` -- what is left over.
        suite_multiple: How many extra suite runs this costs in the worst case,
            as a share of one suite run over the failing case only.
    """

    flake: float
    alpha: float
    attempts: int
    residual: float
    suite_multiple: float

    def summarise(self) -> str:
        return (
            f"flake {self.flake:.3f}: {self.attempts} consecutive failures needed "
            f"(residual {self.residual:.4f})"
        )


def reruns_needed(flake: float, *, alpha: float = 0.05, failing: int = 1) -> Rerun:
    """How many times a failing case must fail again before the gate believes it.

    Under the flake hypothesis ``k`` consecutive failures have probability
    ``flake ** k``, so ``k >= log(alpha) / log(flake)``. This is the only honest
    answer to "the suite is red, is it real?" and it costs ``k - 1`` extra runs
    of the failing cases -- which is why it is affordable for a deterministic
    assertion suite and not for a judge.

    Raises:
        ValueError: A flake rate outside ``(0, 1)``, or alpha outside ``(0, 1)``.
    """
    if not 0.0 < flake < 1.0:
        raise ValueError(f"a flake rate is in (0, 1) for this to be decidable; got {flake}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1); got {alpha}")
    attempts = max(1, math.ceil(math.log(alpha) / math.log(flake)))
    return Rerun(
        flake=flake,
        alpha=alpha,
        attempts=attempts,
        residual=round(flake**attempts, 6),
        suite_multiple=round((attempts - 1) * failing, 4),
    )


# --------------------------------------------------------------------------
# Preconditions: what a gate is allowed to refuse on
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Precondition:
    """One thing that has to be true before a verdict means anything.

    Attributes:
        name: Short label, for the CI output.
        holds: Whether it is satisfied.
        why: One line either way -- a precondition that only speaks when it
            fails cannot be audited, which is Part 15's rule about reporting the
            zeros.
    """

    name: str
    holds: bool
    why: str = ""


def resolves(cases: int, *, alpha: float = 0.05) -> Precondition:
    """Whether a suite of this size can show any difference at all.

    Part 24's :func:`~fsllm.instrument.detectable`: six items must change hands
    before McNemar's exact test clears 0.05, at every suite size. A gate over
    five cases cannot report a result; a gate over forty cannot see anything
    smaller than fifteen per cent of itself.
    """
    power: Power = detectable(cases, alpha=alpha)
    return Precondition(
        name="resolves",
        holds=power.reachable,
        why=power.summarise(),
    )


def live_enough(cover: Coverage, *, floor: float = 0.5) -> Precondition:
    """Whether enough of the suite's assertions can actually fail.

    An impossible assertion is worse than a vacuous one and is treated as such:
    a suite carrying any impossible assertion has rotted against the harness --
    somebody renamed a tool -- and blocking the release for that is blaming the
    wrong artefact.
    """
    if cover.impossible:
        return Precondition(
            name="live-enough",
            holds=False,
            why=(
                f"{cover.impossible} assertion(s) can never pass under this harness "
                f"({len(cover.broken_cases)} case(s)); the suite has rotted, not the agent"
            ),
        )
    holds = cover.live_rate >= floor
    return Precondition(
        name="live-enough",
        holds=holds,
        why=(
            f"{cover.live}/{cover.assertions} assertions can fail "
            f"({cover.live_rate:.3f} against a floor of {floor:.2f})"
        ),
    )


def uncontaminated(leaked: int, total: int, *, floor: int = 0) -> Precondition:
    """Whether the suite's own items leak into what is being evaluated.

    Part 24 pointed a thirteen-gram answer-scope check at this repository's own
    frozen fifty and found fifty of fifty contaminated, because gold is a span
    in a document and a gold answer is therefore corpus text by construction. A
    gate over a leaking suite measures memorisation and reports quality.
    """
    if total < 1:
        raise ValueError("a contamination precondition needs a suite")
    holds = leaked <= floor
    return Precondition(
        name="uncontaminated",
        holds=holds,
        why=f"{leaked}/{total} items leak (floor {floor})",
    )


def calibrated(kappa: float, *, floor: float = 0.6) -> Precondition:
    """Whether the judge deciding these cases agrees with a person well enough.

    Only meaningful on a suite with a judge in it. A deterministic assertion
    suite has no judge and no need of this precondition, which is most of the
    argument for building one.
    """
    return Precondition(
        name="calibrated",
        holds=kappa >= floor,
        why=f"judge kappa {kappa:+.3f} against a floor of {floor:+.2f}",
    )


# --------------------------------------------------------------------------
# The gate
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Gate:
    """A pass policy, its preconditions, and what to do when it cannot decide.

    Attributes:
        policy: How a suite result becomes a verdict.
        preconditions: Checked **before** the policy, because a policy applied
            to a suite that cannot resolve anything produces a confident verdict
            from noise.
        on_undecided: ``"ship"``, ``"block"`` or ``"raise"``. There is no safe
            default and this field exists so the choice is in the repository
            rather than in somebody's head: ``"ship"`` makes the gate decorative
            exactly when it matters, ``"block"`` stops releases for reasons the
            release did not cause, and ``"raise"`` puts a person in the loop.
    """

    policy: Policy
    preconditions: tuple[Precondition, ...] = ()
    on_undecided: str = "block"

    def __post_init__(self) -> None:
        if self.on_undecided not in ON_UNDECIDED:
            raise ConfigError(
                f"on_undecided must be one of {ON_UNDECIDED}; got {self.on_undecided!r}"
            )

    def decide(self, baseline: Baseline, current: SuiteRun) -> Decision:
        """Preconditions first, then the policy.

        Raises:
            ConfigError: The baseline and the run are for different suites, or
                ``on_undecided`` is ``"raise"`` and a precondition failed.
        """
        if baseline.suite and baseline.suite != current.suite:
            raise ConfigError(
                f"baseline is for suite {baseline.suite!r} and the run is "
                f"{current.suite!r}; a gate that compares two suites reports a "
                "regression every time either changes"
            )
        broken = tuple(p.name for p in self.preconditions if not p.holds)
        if broken:
            why = "; ".join(p.why for p in self.preconditions if not p.holds)
            if self.on_undecided == "raise":
                raise ConfigError(f"gate cannot decide: {why}")
            return Decision(
                verdict=self.on_undecided,
                why=f"cannot decide ({why})",
                undecided_because=broken,
            )
        return self.policy.decide(baseline, current)


# --------------------------------------------------------------------------
# Scoring the gate
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Release:
    """A build, and whether it should have shipped.

    Attributes:
        id: Stable identifier.
        good: The truth a gate is scored against. Derived where it can be --
            Part 25's fixture labels a release by whether the evidence its tools
            returned still contains the answer, which is a set-membership
            question and needs no model.
        why: One line justifying the label.
        change: What the release did, in words.
    """

    id: str
    good: bool
    why: str = ""
    change: str = ""


def load_releases(path: str | Path) -> tuple[tuple[Release, tuple[Run, ...]], ...]:
    """Read a labelled release sequence and the runs each one produced.

    Raises:
        ConfigError: No ``source``, a duplicate id, a release carrying no runs,
            or two releases whose run ids differ -- a gate that compares two
            different question sets reports a regression every time the set
            changes, which is the quietest way a suite lies.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not payload.get("source"):
        raise ConfigError(
            f"{path} declares no `source`. A release label is either derived or "
            "somebody's judgment, and both error rates below are a fact about which."
        )
    out: list[tuple[Release, tuple[Run, ...]]] = []
    shape: frozenset[str] | None = None
    for row in payload.get("releases", []):
        runs = tuple(
            Run(
                id=r["id"],
                question=r.get("question", ""),
                answer=r.get("answer", ""),
                calls=tuple(
                    Call(
                        name=c["name"],
                        arguments=dict(c.get("arguments", {})),
                        ok=bool(c.get("ok", True)),
                    )
                    for c in r.get("calls", [])
                ),
                steps=int(r.get("steps", 0)),
                cost_usd=float(r.get("cost_usd", 0.0)),
                evidence=r.get("evidence", ""),
                layer=r.get("layer", "derived"),
                release=row["id"],
            )
            for r in row.get("runs", [])
        )
        if not runs:
            raise ConfigError(f"{path}: release {row['id']!r} produced no runs")
        ids = frozenset(run.id for run in runs)
        if shape is None:
            shape = ids
        elif ids != shape:
            raise ConfigError(
                f"{path}: release {row['id']!r} ran a different set of questions than "
                "the releases before it; a gate cannot compare those"
            )
        out.append(
            (
                Release(
                    id=row["id"],
                    good=bool(row["good"]),
                    why=row.get("why", ""),
                    change=row.get("change", ""),
                ),
                runs,
            )
        )
    if len({release.id for release, _ in out}) != len(out):
        raise ConfigError(f"{path}: two releases share an id")
    return tuple(out)


def score_gate(
    gate: Gate,
    baseline: Baseline,
    releases: Sequence[tuple[Release, SuiteRun]],
    *,
    name: str = "gate",
) -> ClassifierScore:
    """Both error rates, on their own populations, over labelled releases.

    A *false reject* reverts a good release; a *false accept* ships a bad one.
    They are not symmetric, they are not paid for by the same people, and an
    accuracy figure contains neither -- which is the sentence this repository
    has now written eleven times.

    Raises:
        ValueError: No releases.
    """
    if not releases:
        raise ValueError(f"{name}: no labelled releases")
    truth = [release.good for release, _ in releases]
    called = [gate.decide(baseline, run).verdict != "block" for _, run in releases]
    return score_classifier(name, truth, called)


@dataclass(frozen=True, slots=True)
class Ratchet:
    """What a baseline policy does over a sequence of releases.

    Attributes:
        mode: ``"pinned"`` or ``"rolling"``.
        blocked: Release ids the gate stopped.
        forgiven: Cases that failed, were blocked once, and then became the new
            normal. Always empty under ``"pinned"``.
        final_passing: Cases still passing at the end.
    """

    mode: str
    blocked: tuple[str, ...]
    forgiven: tuple[str, ...]
    final_passing: int

    def summarise(self) -> str:
        return (
            f"{self.mode:8} blocked {len(self.blocked)} release(s), forgave "
            f"{len(self.forgiven)} case(s), {self.final_passing} still passing"
        )


def ratchet(policy: Policy, runs: Sequence[SuiteRun], *, mode: str = "pinned") -> Ratchet:
    """Replay a release sequence under one baseline policy.

    ``"pinned"`` keeps the first release as the baseline forever, so a broken
    case blocks every release until it is fixed. ``"rolling"`` takes the previous
    release, so a broken case blocks **exactly once** and is then forgiven --
    which is how a suite loses a case a release and never fails twice for the
    same reason. Both are shipped in the wild and the documents that recommend
    one rarely say which.

    Raises:
        ValueError: Fewer than two runs, or an unknown mode.
    """
    if mode not in ("pinned", "rolling"):
        raise ValueError(f"mode is 'pinned' or 'rolling'; got {mode!r}")
    if len(runs) < 2:
        raise ValueError("a ratchet needs a baseline and at least one release after it")
    base = Baseline.from_run(runs[0])
    blocked: list[str] = []
    forgiven: list[str] = []
    for current in runs[1:]:
        decision = policy.decide(base, current)
        if decision.blocks:
            blocked.append(current.release)
        if mode == "rolling":
            newly = [c for c in decision.blocking if base.outcomes.get(c) == "pass"]
            forgiven.extend(newly)
            base = Baseline.from_run(current)
    return Ratchet(
        mode=mode,
        blocked=tuple(blocked),
        forgiven=tuple(dict.fromkeys(forgiven)),
        final_passing=len(Baseline.from_run(runs[-1]).passing),
    )


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Report:
    """A release decision, with everything it rested on.

    Attributes:
        release: The build.
        decision: What the gate said.
        run: The suite result it read.
        preconditions: Every precondition, held or not -- reporting only the
            failures is how a stack nobody can audit gets built.
    """

    release: str
    decision: Decision
    run: SuiteRun
    preconditions: tuple[Precondition, ...] = ()

    def render(self) -> str:
        lines = [
            f"release {self.release}: {self.decision.verdict.upper()}",
            f"  {self.run.summarise()}",
            f"  {self.decision.why}",
        ]
        for pre in self.preconditions:
            mark = "ok  " if pre.holds else "FAIL"
            lines.append(f"  [{mark}] {pre.name}: {pre.why}")
        if self.decision.blocking:
            lines.append(f"  blocking: {', '.join(self.decision.blocking)}")
        if self.decision.gained:
            lines.append(f"  newly passing: {', '.join(self.decision.gained)}")
        return "\n".join(lines)


def report(gate: Gate, baseline: Baseline, current: SuiteRun) -> Report:
    """Decide, and keep the evidence."""
    return Report(
        release=current.release,
        decision=gate.decide(baseline, current),
        run=current,
        preconditions=gate.preconditions,
    )
