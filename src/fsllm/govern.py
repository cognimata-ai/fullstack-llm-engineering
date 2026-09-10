"""What stops a run, and which of the things you added to stop it earned its place.

Part 13 built :class:`fsllm.agent.Limits`: five axes, checked before the call,
returning a partial :class:`~fsllm.agent.AgentRun` rather than an exception. This
module is what a *stack* of those looks like when several of them are live at
once, and it exists because the one implementation in the audited pool that
builds such a stack demonstrates the opposite of what it claims.

``rohitg00``'s ``13-cost-governors/code/main.py`` layers five caps -- per request,
per iteration, session dollars, a rolling velocity limit and a monthly cap -- and
prints three configurations. Run verbatim, it prints this::

    no caps (iter 10k sim)   turns=10000  tokens=79,840,500  dollars=$239.52  stopped_by=max_turns
    monthly cap only         turns=10000  tokens=79,840,500  dollars=$239.52  stopped_by=ran out of simulated turns
    layered stack            turns=  200  tokens=1,440,500   dollars=$  4.32  stopped_by=max_turns

Read the columns rather than the headline:

* The per-request cap is 10,000 tokens against a runaway turn of 8,000, so it
  **never clips**. The velocity limit is $5/min against a loop burning
  $0.048/min, so it **never trips**. The monthly cap is $500 against a run that
  reaches $239.52 in the turns the simulator allows, so it **never fires**.
  Three of the five layers do nothing, and every configuration that stops at all
  stops on ``max_turns`` -- the plain iteration cap.
* Rows one and two are the *same run*: identical turns, tokens and dollars. Only
  ``stopped_by`` differs, and it differs because the iteration cap was re-enabled
  by hand two lines above.
* The headline says *"monthly cap fires late: the wallet is already half-gone"*.
  The wallet is half-gone precisely because the cap never fired.
* Its per-request cap is ``if tok > cap: tok = cap`` followed by
  ``run.tokens += tok``. It **truncates the accounting**, so the run looks
  cheaper without anything about it changing -- the same shape as Part 14's step
  cap truncating a plan rather than bounding it.

And structurally: every cap in that file is consulted *after* the turn has been
billed. So this module keeps two invariants the source does not.

**A cap is consulted before the spend, not after it.** :meth:`Governor.admit`
takes the run so far **and the projected cost of the step about to be taken**,
which is the same discipline :meth:`fsllm.meter.CostMeter.reserve` already keeps
for a single call. A gate that fires after the money moved is a report.

**A layer that never fires is not a layer.** :func:`attribution` prints, for
each cap, how many runs it bound and how many it bound that **no other cap
would have**. It is :func:`fsllm.rerank.rescued` and
:func:`fsllm.patterns.contributions` in a third costume, and pointed at
``rohitg00``'s own configuration it prints three zeros.

The second half of the module is the other thing the pool counts wrong:

**One counter over two populations.** ``Limits.max_tool_errors`` gives every
failed tool call the same three attempts. A rate limit deserves three; a missing
credential deserves none, because it will fail identically forever --
Part 13's own docstring calls it the most common infinite agent in production.
:func:`classify_fault` splits them, and it reads
:attr:`fsllm.agent.ToolResult.error`, which the registry already sets to one of
four distinguishable values. ``WenyuChiou``'s loop computes exactly this
classification and then discards it: ``args, obs, _ = execute_tool(...)``.

    >>> from fsllm.govern import Governor, StepCap, SpendCap, Trace
    >>> gov = Governor((StepCap(8), SpendCap(0.50)))
    >>> gov.admit(Trace(next_usd=0.02)).allowed                # doctest: +SKIP
    True

Authored here.
"""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Literal, Protocol, runtime_checkable

from fsllm.agent import Intervention, RunState, StopReason, ToolResult
from fsllm.errors import ConfigError
from fsllm.stuck import Detector

__all__ = [
    "Admission",
    "Cap",
    "DetectorCap",
    "FaultCap",
    "Governor",
    "GraceCall",
    "Guard",
    "LayerReport",
    "Profile",
    "RequestCap",
    "Simulation",
    "SpendCap",
    "StepCap",
    "TokenCap",
    "Trace",
    "VelocityCap",
    "attribution",
    "classify_fault",
    "faults",
    "simulate",
]

Fault = Literal["ok", "transient", "permanent"]
"""What kind of failure a tool result is, and therefore what to do about it.

Three values, because two of them route to opposite actions. A transient fault
is worth another attempt; a permanent one is worth **zero**, and giving it the
same budget as a transient one is how a missing API key becomes an agent that
runs until a step cap saves it.
"""

PERMANENT_ERRORS = frozenset(
    {
        "unknown tool",
        "invalid arguments",
        "undecodable arguments",
        "permissionerror",
        "filenotfounderror",
        "keyerror",
        "valueerror",
        "typeerror",
        "notimplementederror",
        "zerodivisionerror",
    }
)
"""Failures that will fail identically on the next attempt.

The first three are exactly what :meth:`fsllm.agent.ToolRegistry.run` sets when
a call does not match the contract, so the classification is reading a field the
registry already fills rather than pattern-matching prose. The rest are Python
exception type names, matched case-insensitively.
"""

TRANSIENT_ERRORS = frozenset(
    {
        "timeouterror",
        "connectionerror",
        "connectionreseterror",
        "brokenpipeerror",
        "oserror",
        "ratelimit",
        "ratelimiterror",
        "serviceunavailable",
        "transienterror",
    }
)
"""Failures worth another attempt, matched against ``ToolResult.error``."""


def classify_fault(
    result: ToolResult,
    *,
    transient: frozenset[str] = TRANSIENT_ERRORS,
    permanent: frozenset[str] = PERMANENT_ERRORS,
) -> Fault:
    """Which of the two failure classes this result is, if it is one at all.

    ``bryanyzhu``'s Ch.02 asks for ``classify_error(err) -> action`` in the loop
    and implements none of it. ``WenyuChiou``'s loop *computes* the boolean and
    throws it away at the call site, into an underscore.

    An **unrecognised** failure is classified permanent, which is the same rule
    :mod:`fsllm.retry` already keeps one layer down: only a classified transient
    is retried, and anything else propagates on attempt one. The alternative --
    treating the unknown as transient -- is what turns one misconfigured tool
    into a run that ends at the step cap.

    Args:
        result: The tool result to classify.
        transient: Markers, lowercase, matched as substrings of ``error``.
        permanent: The same, for the class that must not be retried.
    """
    if result.ok:
        return "ok"
    marker = (result.error or "").lower()
    if any(needle in marker for needle in transient):
        return "transient"
    if any(needle in marker for needle in permanent):
        return "permanent"
    return "permanent"


def faults(results: Sequence[ToolResult]) -> Counter[Fault]:
    """How many of each class a trajectory holds.

    The breakdown ``AgentRun.tool_errors`` collapses into one integer. A run with
    three transient faults recovered from and a run with three permanent ones
    ahead of it report the same number there and need opposite responses.
    """
    return Counter(classify_fault(result) for result in results)


# --- what a cap is allowed to know ---------------------------------------------


@dataclass(frozen=True, slots=True)
class Trace:
    """The run so far, plus the price of the step about to be taken.

    Everything a cap may read, passed as a value rather than reached for, so a
    bounding rule is a function of facts and is testable without running an
    agent -- the discipline :class:`fsllm.agent.RunState` already set and every
    graded check in this curriculum follows.

    The ``next_*`` fields are what makes this a **gate** rather than a report.
    ``rohitg00``'s simulator adds the turn's tokens and dollars to the run and
    *then* asks whether the run is over budget, so every one of its caps fires
    one turn late. Here the projected step is on the table when the decision is
    made.

    Attributes:
        state: Part 13's facts about the run.
        results: Every tool result so far, for the fault caps and the detectors.
        spend: ``(minute, cumulative dollars)`` samples, oldest first, for
            :class:`VelocityCap`.
        next_tokens: What the pending step is expected to cost in tokens.
        next_usd: What the pending step is expected to cost in dollars. Take it
            from :meth:`fsllm.meter.CostMeter.reserve`'s worst case, not from an
            average -- a gate calibrated on the mean is a gate that lets the
            expensive case through.
        at_minute: Wall clock, for velocity.
    """

    state: RunState = field(default_factory=RunState)
    results: tuple[ToolResult, ...] = ()
    spend: tuple[tuple[float, float], ...] = ()
    next_tokens: int = 0
    next_usd: float = 0.0
    at_minute: float = 0.0

    @property
    def projected_tokens(self) -> int:
        return self.state.tokens + self.next_tokens

    @property
    def projected_usd(self) -> float:
        return self.state.cost_usd + self.next_usd


@dataclass(frozen=True, slots=True)
class Admission:
    """Whether the next step may happen, and which layer said otherwise.

    Attributes:
        allowed: Take the step.
        cap: Name of the cap that refused, empty when allowed.
        detail: One line, fit for :attr:`fsllm.agent.AgentRun.detail`.
        stop: The :data:`fsllm.agent.StopReason` a refusal maps to, so a caller
            never has to invent one and two caps of the same kind cannot end a
            run under two different names.
    """

    allowed: bool
    cap: str = ""
    detail: str = ""
    stop: StopReason = "governed"


@runtime_checkable
class Cap(Protocol):
    """One named bound, consulted before the step it would prevent."""

    @property
    def name(self) -> str: ...

    @property
    def stop(self) -> StopReason:
        """What a run this cap ends is called."""
        ...

    def check(self, trace: Trace) -> str | None:
        """Why the next step must not happen, or ``None``."""
        ...


@dataclass(frozen=True, slots=True)
class StepCap:
    """A ceiling on model calls. The bound that works when nothing is measurable.

    Also the weakest, and Part 13 said why: **a step is not a unit of anything.**
    One step that retrieves eight passages costs more than ten steps of
    arithmetic, and a loop re-sends its whole conversation, so the bill is
    quadratic in the step count while this cap is linear in it.
    """

    max_steps: int = 8
    stop: StopReason = "step_limit"

    @property
    def name(self) -> str:
        return f"steps<{self.max_steps}"

    def check(self, trace: Trace) -> str | None:
        if trace.state.steps >= self.max_steps:
            return f"reached the {self.max_steps}-step ceiling"
        return None


@dataclass(frozen=True, slots=True)
class RequestCap:
    """A ceiling on one step, rather than on the run.

    ``rohitg00``'s version of this is ``if tok > cap: tok = cap`` followed by
    ``run.tokens += tok``, which clips the **number** and not the request: the
    turn happens, the tokens are spent, and the ledger records the cap instead
    of the truth. Part 14 found the same shape in a step cap that truncated a
    plan rather than bounding it. A cap that edits the accounting is a cap that
    makes the graph look better.

    Here the oversized step does not happen.
    """

    max_tokens: int
    stop: StopReason = "token_limit"

    @property
    def name(self) -> str:
        return f"request<{self.max_tokens}"

    def check(self, trace: Trace) -> str | None:
        if trace.next_tokens > self.max_tokens:
            return (
                f"the next step alone would send {trace.next_tokens} tokens, "
                f"past the {self.max_tokens} allowed for one request"
            )
        return None


@dataclass(frozen=True, slots=True)
class TokenCap:
    """A ceiling on cumulative tokens, priced with the pending step included."""

    max_tokens: int
    stop: StopReason = "token_limit"

    @property
    def name(self) -> str:
        return f"tokens<{self.max_tokens}"

    def check(self, trace: Trace) -> str | None:
        if trace.projected_tokens > self.max_tokens:
            return (
                f"the next step would take the run to {trace.projected_tokens} "
                f"of {self.max_tokens} tokens"
            )
        return None


@dataclass(frozen=True, slots=True)
class SpendCap:
    """A ceiling on cumulative dollars, priced with the pending step included.

    The cap most people reach for and the one most often written as a report.
    Checked here against ``projected_usd``, so a run stops *before* the call that
    would breach it -- which is the only version of this cap that bounds
    anything, because the alternative discovers the breach from the invoice.
    """

    max_usd: float
    stop: StopReason = "cost_limit"

    @property
    def name(self) -> str:
        return f"spend<${self.max_usd:g}"

    def check(self, trace: Trace) -> str | None:
        if trace.projected_usd > self.max_usd:
            return (
                f"the next step would take the run to ${trace.projected_usd:.4f} "
                f"of ${self.max_usd:.4f}"
            )
        return None


@dataclass(frozen=True, slots=True)
class FaultCap:
    """Separate budgets for the two failure classes.

    ``Limits.max_tool_errors`` is one counter over both populations, so a
    permanent fault gets the three attempts a transient one deserves. The
    default here gives it **none**: a call that failed because there is no such
    tool, or because the arguments do not match the schema, fails identically
    however many times it is repeated.

    Attributes:
        max_permanent: How many unrecoverable faults to tolerate. Zero.
        max_transient: How many recoverable ones. Three, which is the ladder
            :mod:`fsllm.retry` already uses one layer down.
    """

    max_permanent: int = 0
    max_transient: int = 3
    stop: StopReason = "tool_errors"

    @property
    def name(self) -> str:
        return f"faults<{self.max_permanent}p/{self.max_transient}t"

    def check(self, trace: Trace) -> str | None:
        seen = faults(trace.results)
        if seen["permanent"] > self.max_permanent:
            return (
                f"{seen['permanent']} permanent tool fault(s); retrying one is "
                "spending money to get the same error"
            )
        if seen["transient"] > self.max_transient:
            return (
                f"{seen['transient']} transient tool faults, past the {self.max_transient} allowed"
            )
        return None


@dataclass(frozen=True, slots=True)
class VelocityCap:
    """A ceiling on the *rate* of spend over a rolling window.

    The layer that catches a runaway before a session cap would, because a
    session cap is a distance and this is a speed. ``rohitg00`` gets one detail
    right and it is worth keeping: divide by the **elapsed** time inside the
    window rather than the nominal window width, or a run three minutes into a
    ten-minute window has its rate under-reported by a factor of three and the
    cap does not fire during exactly the period it exists for.

    Attributes:
        usd_per_min: The rate that ends the run.
        window_min: How far back to measure.
    """

    usd_per_min: float
    window_min: float = 10.0
    stop: StopReason = "cost_limit"

    def __post_init__(self) -> None:
        if self.usd_per_min <= 0 or self.window_min <= 0:
            raise ConfigError("a velocity cap needs a positive rate and a positive window")

    @property
    def name(self) -> str:
        return f"velocity<${self.usd_per_min:g}/min"

    def rate(self, trace: Trace) -> float:
        """Dollars per minute over the window ending at ``trace.at_minute``."""
        window = [
            (minute, spent)
            for minute, spent in trace.spend
            if minute >= trace.at_minute - self.window_min
        ]
        if not window:
            return 0.0
        start_minute, start_spent = window[0]
        elapsed = max(trace.at_minute - start_minute, 1e-9)
        return (trace.projected_usd - start_spent) / elapsed

    def check(self, trace: Trace) -> str | None:
        rate = self.rate(trace)
        if rate > self.usd_per_min:
            return (
                f"spending ${rate:.2f}/min over the last {self.window_min:g} min, "
                f"past ${self.usd_per_min:g}/min"
            )
        return None


@dataclass(frozen=True, slots=True)
class DetectorCap:
    """A :mod:`fsllm.stuck` detector, wearing a cap's interface.

    This is where the two halves of Part 15 meet, and it is worth being explicit
    about what changes when a detector becomes a cap: a detector reports, and a
    cap **ends a run**. So the cheap error rate stops being cheap. A detector
    with a 0.10 false-positive rate that only logs is an interesting instrument;
    the same detector wired here refuses one working run in ten, and a user who
    gets no answer is worse off than one who got an expensive one.

    Score it before you wire it. :func:`fsllm.stuck.score_detector` is the
    function, and both rates are the output.
    """

    detector: Detector
    stop: StopReason = "stuck"

    @property
    def name(self) -> str:
        return self.detector.name

    def check(self, trace: Trace) -> str | None:
        hit = self.detector.check(trace.results)
        return hit.summarise() if hit is not None else None


# --- the stack -----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Governor:
    """A stack of caps, consulted in order, before the spend.

    Order decides only the *message*: the first refusal wins, so put the cap
    whose name you would rather read first. Which caps are *worth* having is a
    different question and :func:`attribution` is the only honest answer to it.
    """

    caps: tuple[Cap, ...]

    def __post_init__(self) -> None:
        if not self.caps:
            raise ConfigError(
                "a governor with no caps admits everything. If that is what you "
                "want, do not build one -- an empty stack in a code review reads "
                "as a bound that is present."
            )
        names = [cap.name for cap in self.caps]
        if len(set(names)) != len(names):
            raise ConfigError(f"two caps share a name: {names}")

    def admit(self, trace: Trace) -> Admission:
        """May the next step happen?"""
        for cap in self.caps:
            reason = cap.check(trace)
            if reason is not None:
                return Admission(False, cap=cap.name, detail=reason, stop=cap.stop)
        return Admission(True)

    def verdicts(self, trace: Trace) -> tuple[tuple[str, str | None], ...]:
        """Every cap's independent answer, not just the first refusal.

        What :meth:`admit` cannot tell you: whether the four caps behind the one
        that fired would have fired too. :func:`attribution` needs it, and so
        does anyone deciding whether to keep paying for a layer.
        """
        return tuple((cap.name, cap.check(trace)) for cap in self.caps)


@dataclass(frozen=True, slots=True)
class LayerReport:
    """One cap's contribution to a stack, over a set of runs.

    Attributes:
        name: The cap.
        fired: Runs it would have refused, judged on its own.
        first: Runs where it was the one that actually stopped the run, given
            the stack's order.
        marginal: Runs it refused that **no other cap would have refused.** The
            column that says whether the layer is doing anything. A cap with
            ``fired`` in the dozens and ``marginal`` at zero is a cap you could
            delete without changing a single outcome, and every stack acquires
            one.
        cases: How many runs went in.
    """

    name: str
    fired: int
    first: int
    marginal: int
    cases: int

    @property
    def share(self) -> float:
        return self.fired / self.cases if self.cases else 0.0

    def summarise(self) -> str:
        note = (
            "  <- never fires"
            if self.fired == 0
            else ("  <- no marginal value" if self.marginal == 0 else "")
        )
        return (
            f"{self.name:<26} fired {self.fired:>4}/{self.cases:<4} "
            f"first {self.first:>4}  marginal {self.marginal:>4}{note}"
        )


def attribution(governor: Governor, traces: Sequence[Trace]) -> tuple[LayerReport, ...]:
    """For each cap: what it caught, and what only it caught.

    The instrument ``rohitg00``'s demonstration needs and does not have. Its
    five-layer stack, pointed at its own runaway profile, has three caps that
    never fire once -- and the headline under the table explains what each of
    the five is for.

    Same reasoning as Part 11's positive control: an instrument that has never
    fired is an assertion, not a measurement. A cap you cannot show firing is a
    line in a config file that a reviewer will read as a bound.
    """
    reports: list[LayerReport] = []
    grid = [governor.verdicts(trace) for trace in traces]
    for index, cap in enumerate(governor.caps):
        fired = sum(1 for row in grid if row[index][1] is not None)
        first = sum(
            1
            for row in grid
            if row[index][1] is not None and all(other[1] is None for other in row[:index])
        )
        marginal = sum(
            1
            for row in grid
            if row[index][1] is not None
            and all(other[1] is None for j, other in enumerate(row) if j != index)
        )
        reports.append(LayerReport(cap.name, fired, first, marginal, len(traces)))
    return tuple(reports)


# --- the runaway, reproduced ----------------------------------------------------


@dataclass(frozen=True, slots=True)
class Profile:
    """A synthetic run that drifts into a polling loop, for pricing a stack.

    ``rohitg00``'s simulated shape, kept because the shape is right: an agent
    behaves for a while and then starts spending three times as much per turn
    forever. What is not kept is the accounting -- see the module docstring.

    Attributes:
        normal_tokens: Tokens in a healthy turn.
        loop_tokens: Tokens in a turn once the loop starts.
        loop_at: The turn the loop begins.
        usd_per_ktok: Blended rate. A stand-in; the real number is on
            :class:`fsllm.pricing.ModelSpec` and differs by direction.
        minutes_per_turn: Wall clock per turn, for velocity.
        horizon: How many turns the simulation will run if nothing stops it.
            **Not a cap** -- it is the edge of the simulation, and reporting it
            as ``stopped_by`` is how the source's second configuration came to
            look like a governed run.
    """

    normal_tokens: int = 2_500
    loop_tokens: int = 8_000
    loop_at: int = 30
    usd_per_ktok: float = 0.003
    minutes_per_turn: float = 0.5
    horizon: int = 10_000

    def tokens_at(self, turn: int) -> int:
        return self.loop_tokens if turn >= self.loop_at else self.normal_tokens


@dataclass(frozen=True, slots=True)
class Simulation:
    """What a governed run of a :class:`Profile` cost, and what ended it.

    Attributes:
        turns: Turns actually taken.
        tokens: Tokens actually spent -- not clipped to a cap, because clipping
            the number is not clipping the spend.
        usd: Dollars actually spent.
        stopped_by: The cap that refused, or ``"horizon"`` when the simulation
            simply ran out. **Those are different endings** and giving them one
            name is what made the source's untouched run look bounded.
        admission: The refusal, in full.
        traces: Every decision point, in order, including the refused one. What
            :func:`attribution` reads: a stack whose fifth layer never fires on
            any of these is a stack with four layers and a comment.
    """

    turns: int
    tokens: int
    usd: float
    stopped_by: str
    admission: Admission | None = None
    traces: tuple[Trace, ...] = ()

    @property
    def bounded(self) -> bool:
        return self.stopped_by != "horizon"

    def summarise(self) -> str:
        return (
            f"turns={self.turns:>5}  tokens={self.tokens:>10,}  "
            f"${self.usd:>8.2f}  stopped_by={self.stopped_by}"
        )


def simulate(profile: Profile, governor: Governor) -> Simulation:
    """Run ``profile`` under ``governor``, asking before each turn is billed.

    The one structural change from the source, and it is the whole point: the
    cap is consulted with the pending turn priced and *not yet spent*. A turn
    that would breach a cap does not happen, so the numbers reported are what
    was spent rather than what was spent minus what the cap pretended to save.
    """
    tokens = 0
    usd = 0.0
    spend: list[tuple[float, float]] = []
    seen: list[Trace] = []
    minute = 0.0
    for turn in itertools.count():
        if turn >= profile.horizon:
            return Simulation(turn, tokens, usd, "horizon", traces=tuple(seen))
        next_tokens = profile.tokens_at(turn)
        next_usd = (next_tokens / 1000.0) * profile.usd_per_ktok
        trace = Trace(
            state=RunState(steps=turn, tokens=tokens, cost_usd=usd),
            spend=tuple(spend),
            next_tokens=next_tokens,
            next_usd=next_usd,
            at_minute=minute + profile.minutes_per_turn,
        )
        seen.append(trace)
        admission = governor.admit(trace)
        if not admission.allowed:
            return Simulation(turn, tokens, usd, admission.cap, admission, tuple(seen))
        tokens += next_tokens
        usd += next_usd
        minute += profile.minutes_per_turn
        spend.append((minute, usd))
    raise AssertionError("unreachable")  # pragma: no cover


# --- wiring it into a loop -----------------------------------------------------


@dataclass
class Guard:
    """A :class:`fsllm.agent.Supervisor` built from a governor and a grace call.

    Part 13's loop stops on :class:`~fsllm.agent.Limits` and counts
    ``repeats`` without acting. This is the thing that acts, and it attaches at
    the step boundary -- ``bryanyzhu``'s Ch.02 observation that the transition
    between Act and Reflect is where every production capability hangs, which is
    the one design idea from that chapter this part takes wholesale.

    **A guard is per-run state**, like :class:`fsllm.agent.AbortToken`: it
    accumulates a record and a grace call fires once. Build one per run, or call
    :meth:`reset` between them, or the second run silently gets no grace call
    and a record with the first run's interventions in it.

    One limit stated rather than hidden. The ``next_*`` fields of :class:`Trace`
    are **zero** here, because at the step boundary the size of the next call is
    not known -- it depends on a reply that has not arrived.
    :attr:`fsllm.agent.Limits` has the same property and Part 13 said so. So a
    :class:`TokenCap` or :class:`SpendCap` inside a guard bounds the run *up to*
    the pending step rather than including it. That is not the hole it looks
    like: the money is already gated worst-case by
    :meth:`fsllm.meter.CostMeter.reserve` inside :func:`fsllm.llm_call`, one
    layer down and before any network traffic. Pass a projection through
    :meth:`Governor.admit` directly when you have one -- :func:`simulate` does.

    Attributes:
        governor: The caps.
        grace: Give the model one final call when a step cap is one short,
            telling it to answer from what it has. Off by default because it
            costs a call.
        record: Every refusal and nudge, in order, for a report.
    """

    governor: Governor
    grace: GraceCall | None = None
    record: list[Intervention] = field(default_factory=list)

    def reset(self) -> None:
        """Forget the last run. Call between runs, or build a new guard."""
        self.record.clear()
        if self.grace is not None:
            self.grace.used = False

    def review(self, state: RunState, results: Sequence[ToolResult]) -> Intervention | None:
        trace = Trace(state=state, results=tuple(results))
        admission = self.governor.admit(trace)
        if not admission.allowed:
            if self.grace is not None:
                nudge = self.grace.nudge_for(admission)
                if nudge is not None:
                    self.record.append(nudge)
                    return nudge
            action = Intervention(
                stop=admission.stop, detail=f"{admission.cap}: {admission.detail}"
            )
            self.record.append(action)
            return action
        return None

    def fired(self) -> tuple[str, ...]:
        return tuple(action.detail for action in self.record)


@dataclass
class GraceCall:
    """One more call before the hard stop, spent asking for an answer.

    ``bryanyzhu`` credits OpenClaw with it and nobody in the pool implements it:
    when the budget is one short, tell the model to answer from what it has
    rather than cutting it off mid-investigation. Part 13's loop ends a
    step-capped run with ``stop="step_limit"`` and **no answer at all**, which
    is the worst possible outcome for a run that already paid for eight steps of
    evidence.

    It is not free and it is not magic. It costs exactly one call, it fires once
    per run, and what comes back is the model's business -- so the honest claim
    is that it converts a run that ends with nothing into a run that ends with a
    best effort, not that the best effort is right.

    Attributes:
        message: What to say. Plain, because a nudge that argues with the model
            about why it is being stopped is more tokens on the pending call.
        applies_to: Which stop reasons deserve a grace call. Not
            ``"tool_errors"`` -- a run whose tools are broken has nothing to
            summarise -- and never ``"aborted"``, where a person asked to stop.
    """

    message: str = (
        "You are out of budget. Answer the question now from what you already "
        "know, and say plainly what you were unable to check."
    )
    applies_to: frozenset[StopReason] = frozenset({"step_limit", "token_limit", "stuck"})
    used: bool = False

    def nudge_for(self, admission: Admission) -> Intervention | None:
        if self.used or admission.stop not in self.applies_to:
            return None
        self.used = True
        return Intervention(
            stop=None,
            detail=f"grace call after {admission.cap}: {admission.detail}",
            nudge=self.message,
        )


def relax(governor: Governor, cap: str, **changes: object) -> Governor:
    """A copy of ``governor`` with one cap's settings changed, for an ablation.

    An ablation is how a layer's marginal value gets measured rather than
    asserted; this makes the "same stack minus one setting" comparison a line
    rather than a rebuild.

    Raises:
        ConfigError: No cap of that name.
    """
    for index, existing in enumerate(governor.caps):
        if existing.name == cap:
            updated = replace(existing, **changes)  # type: ignore[type-var]
            return Governor((*governor.caps[:index], updated, *governor.caps[index + 1 :]))
    raise ConfigError(f"no cap named {cap!r}; the stack has {[c.name for c in governor.caps]}")
