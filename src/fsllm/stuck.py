"""Is this run making progress, or is it just moving?

Part 13's loop counts :attr:`fsllm.agent.AgentRun.repeats` and deliberately does
nothing about it, because *what a repeat means* is not obvious: an agent calling
``read(config.toml)`` twice is stuck, unless it wrote to the file in between, in
which case it is correct. This module is the decision Part 13 declined to make.

Three sources in the audited pool describe doom-loop detection and **none of
them implements it**. ``bryanyzhu``'s Ch.02 states the usual rule --

    *"if the last three tool calls have identical names and identical
    arguments, pause and ask for permission to continue"*

-- names the case it misses (``read(f, offset=0)`` -> ``read(f, offset=100)`` ->
``read(f, offset=200)``, where the shape changes and nothing is found), lists
*"the loop is stuck but the doom-loop filter never trips"* among its failure
cases, and then leaves both halves as a prompt to give your assistant.

So the code is ours. Three detectors, and the reason there are three is that
**they lose disjoint cases**:

* :class:`RepeatDetector` -- byte-for-byte equality on a ring buffer. Nearly
  free and nearly precise: an identical call returns an identical result, so no
  information was gained. It cannot see a walk, because a walk is never
  identical.
* :class:`WalkDetector` -- the *shape* half. Same tool, same argument keys, one
  argument marching monotonically. It catches the offset walk whose pages are
  genuinely new, which is exactly the case novelty cannot see.
* :class:`StallDetector` -- the *result* half. How much of what came back had
  not come back before, with no model involved. It catches a loop that varies
  its queries and gets the same passage every time, which is exactly the case
  equality cannot see.

Every detector is a pure function of a sequence of :class:`fsllm.agent.ToolResult`,
so all of this is measurable with no model, no loop and no network -- the same
move Part 13 made when it measured a text grammar by round-tripping it.

    >>> from fsllm.stuck import RepeatDetector, results_of
    >>> RepeatDetector().check(results_of(run))          # doctest: +SKIP
    Suspicion(kind='repeat', at=4, ...)

And the rule the rest of this module exists to enforce: **a detector is a
classifier.** This repository has already said that about a retrieval gate
(Part 09), an LLM judge (Part 11), a router (Part 12) and a stop rule
(Part 14). It ships both error rates against a labelled set, per declared layer,
and the *expensive* direction is not the obvious one. Missing a stuck run costs
the tail of a bill that :func:`fsllm.agent.price_loop` already showed is
quadratic in the step count. Firing on a run that was working costs the answer.

Authored here.
"""

from __future__ import annotations

import itertools
import json
import pathlib
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from fsllm.agent import AgentRun, ToolResult
from fsllm.errors import ConfigError
from fsllm.stats import Agreement, cohen_kappa

__all__ = [
    "AnyOf",
    "Detector",
    "DetectorScore",
    "Label",
    "RepeatDetector",
    "StallDetector",
    "Suspicion",
    "Trajectory",
    "WalkDetector",
    "disagreements",
    "load_trajectories",
    "marching",
    "novelty",
    "report",
    "results_of",
    "score_detector",
    "signature",
]

Label = Literal["stuck", "healthy"]
"""What a person decided about a trajectory, reading it.

Two values, and they are a *judgment about the run*, not the output of any
detector in this module. A set whose labels came from a detector measures that
detector's self-consistency and nothing else -- the same trap Part 11 named when
a judge reporting 0.98 turned out to have been tuned on the labels.
"""

_WORD = re.compile(r"[a-z0-9]+")


def signature(name: str, arguments: Mapping[str, Any]) -> str:
    """``(name, arguments)`` as one stable string.

    The same rule :attr:`fsllm.agent.ToolResult.signature` uses, exposed as a
    function so a detector can be pointed at something that is not a
    ``ToolResult`` yet -- a pending call the loop is about to make, for
    instance. Keys are sorted, because ``{"a": 1, "b": 2}`` and
    ``{"b": 2, "a": 1}`` are one call and a byte comparison of the two dicts as
    rendered would say otherwise.
    """
    return json.dumps([name, dict(arguments)], sort_keys=True, default=str)


def results_of(run: AgentRun) -> tuple[ToolResult, ...]:
    """Every tool result in a run, flattened, in the order they happened.

    A step can hold several parallel calls, and to a detector they are still a
    sequence: two identical calls issued in one step are as stuck as two issued
    in two.
    """
    return tuple(result for step in run.steps for result in step.results)


# --- what a detector says ------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Suspicion:
    """A detector fired, and this is where and why.

    Attributes:
        kind: Which detector. ``"repeat"``, ``"walk"``, ``"stall"``.
        at: Index into the result sequence of the **earliest** point at which
            this detector would have fired. Not the end of the run: a detector
            runs at every step boundary, so the honest report is the first
            prefix it fires on, and everything after that index is spend the
            detector would have prevented.
        detail: One line fit for a log or a stop reason.
        evidence: The values that made it fire, so a person can disagree.
    """

    kind: str
    at: int
    detail: str = ""
    evidence: tuple[str, ...] = ()

    def summarise(self) -> str:
        return f"{self.kind} at result {self.at}: {self.detail}"


@runtime_checkable
class Detector(Protocol):
    """Something that reads a trajectory and says whether it is going nowhere.

    Structural, and the whole interface is one method, because the point of the
    protocol is that :func:`score_detector` cannot tell the three apart. A
    detector that needed a model, a network or the loop's internals could not
    be scored offline, and then its error rates would be unknown -- which is
    the state every implementation in the pool ships in.
    """

    @property
    def name(self) -> str:
        """How this detector is named in a report."""
        ...

    def check(self, results: Sequence[ToolResult]) -> Suspicion | None:
        """The earliest point this fires on ``results``, or ``None``."""
        ...


def _scan(
    results: Sequence[ToolResult],
    fires: Any,
) -> Suspicion | None:
    """Run ``fires`` over every prefix and return the first hit.

    A detector is asked at each step boundary, so "does it fire on this run" and
    "when would it have fired" are the same question asked once. Reporting only
    the end of the run would make a detector that fires on the final call look
    identical to one that fired on the fourth, and only one of those saved
    anything.
    """
    for end in range(1, len(results) + 1):
        hit = fires(results[:end])
        if hit is not None:
            return hit  # type: ignore[no-any-return]
    return None


# --- byte-for-byte equality ----------------------------------------------------


@dataclass(frozen=True, slots=True)
class RepeatDetector:
    """The same call, again. The check every source describes and none writes.

    Two modes, one line apart, and they are not the same classifier:

    ``mode="consecutive"``
        The last ``threshold`` calls are byte-identical. This is the rule
        ``bryanyzhu`` states -- *"the last three tool calls have identical names
        and identical arguments"* -- and an oscillation never satisfies it.
        ``A -> B -> A -> B -> A -> B`` has no three consecutive identical calls
        at any length, so this mode never fires on it, however long it runs.

    ``mode="window"``
        Some call appears ``threshold`` times inside the trailing ``window``.
        This is Part 13's ring buffer given a threshold, and it does catch the
        oscillation -- **but only if the window is wide enough.** Three
        occurrences of a period-two cycle span five calls, so a window of four
        misses it by one. :attr:`fsllm.agent.Limits.repeat_window` defaults to
        4, which counts the repeats correctly and is exactly one short of being
        able to act on them. The default here is 6.

    Attributes:
        threshold: How many occurrences make it a loop. Two is a coincidence;
            three is the number every description in the pool uses.
        window: How far back ``mode="window"`` looks. Must be at least
            ``threshold``, and in practice must exceed ``threshold`` times the
            length of the cycle you want to catch.
        mode: Which of the two rules above.
        ignore_failures: Skip results whose ``ok`` is false. Off by default: a
            tool that fails identically forever is the single most common
            runaway agent in production, and it is a repeat.
    """

    threshold: int = 3
    window: int = 6
    mode: Literal["consecutive", "window"] = "window"
    ignore_failures: bool = False

    def __post_init__(self) -> None:
        if self.threshold < 2:
            raise ConfigError("a repeat needs at least two occurrences to be a repeat")
        if self.window < self.threshold:
            raise ConfigError(
                f"a window of {self.window} cannot hold {self.threshold} occurrences; "
                "widen the window or lower the threshold"
            )

    @property
    def name(self) -> str:
        return f"repeat[{self.mode},k={self.threshold},w={self.window}]"

    def _fires(self, prefix: Sequence[ToolResult]) -> Suspicion | None:
        seen = [r for r in prefix if not (self.ignore_failures and not r.ok)]
        if len(seen) < self.threshold:
            return None
        if self.mode == "consecutive":
            tail = [r.signature for r in seen[-self.threshold :]]
            if len(set(tail)) != 1:
                return None
            hits = self.threshold
            sig = tail[0]
        else:
            tail = [r.signature for r in seen[-self.window :]]
            sig, hits = Counter(tail).most_common(1)[0]
            if hits < self.threshold:
                return None
        name = json.loads(sig)[0]
        return Suspicion(
            kind="repeat",
            at=len(prefix) - 1,
            detail=(
                f"{name} called with identical arguments {hits} times "
                f"({'consecutively' if self.mode == 'consecutive' else f'in the last {len(tail)}'})"
            ),
            evidence=(sig,),
        )

    def check(self, results: Sequence[ToolResult]) -> Suspicion | None:
        return _scan(results, self._fires)


# --- the shape of a walk -------------------------------------------------------


def _as_number(value: object) -> float | None:
    """``value`` as a number, but only if the **whole** value is one.

    ``200`` and ``"200"`` are numbers. ``"SKU-0907"`` is not, and the temptation
    to pull ``907`` out of it is a false positive waiting to happen: looking up
    three different SKUs in ascending order is healthy work that an
    embedded-digit rule reports as a walk. Refusing to dig means
    :class:`WalkDetector` cannot see an offset that arrived as part of a string
    -- which is what a one-slot text dialect does to every argument it carries
    (Part 13), and is one more reason the bracket grammar costs more than it
    looks.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def marching(values: Sequence[object]) -> bool:
    """Whether ``values`` is a strictly monotone numeric progression.

    Monotone rather than evenly spaced: ``0, 100, 200`` is the textbook offset
    walk and ``0, 100, 250`` is the same failure with a variable page size.
    Requires at least three values, because two of anything are a line.
    """
    numbers = [_as_number(v) for v in values]
    if len(numbers) < 3 or any(n is None for n in numbers):
        return False
    clean = [n for n in numbers if n is not None]
    steps = list(itertools.pairwise(clean))
    return all(b > a for a, b in steps) or all(b < a for a, b in steps)


@dataclass(frozen=True, slots=True)
class WalkDetector:
    """One argument marching, and nothing else changing.

    The case byte-for-byte equality cannot reach, named in ``bryanyzhu``'s Ch.02
    and implemented nowhere: ``read(f, offset=0)`` -> ``read(f, offset=100)`` ->
    ``read(f, offset=200)``, where the model keeps looking and never finds.
    Every call is different, so a ring buffer sees a busy, healthy agent.

    What this cannot know is whether the walk is going to *arrive*. A legitimate
    page-through of a document has exactly this shape until the page that holds
    the answer, and :func:`score_detector` is where that shows up as a false
    positive rather than as a footnote. ``data/trajectories.json`` carries both
    a walk that finds its target and one that cannot, generated from the same
    document by the same code, and the only difference is whether the string
    being looked for is in the file.

    Attributes:
        window: How many consecutive calls make a walk. Three is the minimum
            that can establish a direction.
    """

    window: int = 3

    def __post_init__(self) -> None:
        if self.window < 3:
            raise ConfigError("a walk needs at least three calls to have a direction")

    @property
    def name(self) -> str:
        return f"walk[w={self.window}]"

    def _fires(self, prefix: Sequence[ToolResult]) -> Suspicion | None:
        if len(prefix) < self.window:
            return None
        tail = list(prefix[-self.window :])
        if len({r.name for r in tail}) != 1:
            return None
        keys = {frozenset(r.arguments) for r in tail}
        if len(keys) != 1:
            return None
        moving = [k for k in sorted(next(iter(keys))) if len({r.arguments[k] for r in tail}) > 1]
        if len(moving) != 1:
            return None
        key = moving[0]
        values = [r.arguments[key] for r in tail]
        if not marching(values):
            return None
        return Suspicion(
            kind="walk",
            at=len(prefix) - 1,
            detail=(
                f"{tail[0].name} called {self.window} times with only {key!r} moving: "
                + " -> ".join(str(v) for v in values)
            ),
            evidence=tuple(str(v) for v in values),
        )

    def check(self, results: Sequence[ToolResult]) -> Suspicion | None:
        return _scan(results, self._fires)


# --- no progress in what came back ---------------------------------------------


def novelty(results: Sequence[ToolResult]) -> tuple[float, ...]:
    """Per result, the share of its words that no earlier result contained.

    The no-progress heuristic, and it needs no model: a run that is learning
    something has results carrying words it has not seen; a run that is stuck
    gets ``{"hits": []}`` back four times, or the same passage under four
    phrasings.

    The first result is 1.0 by definition -- everything is new when nothing has
    been seen -- and an empty result scores 0.0, because a tool that returned
    nothing added nothing.

    Word sets rather than character overlap, because a JSON envelope
    (``{"error": ..., "retry_hint": ...}``) repeats the same punctuation in
    every result and would drag every score toward zero regardless of content.
    """
    seen: set[str] = set()
    out: list[float] = []
    for result in results:
        words = set(_WORD.findall(result.content.lower()))
        if not words:
            out.append(0.0)
            continue
        fresh = words - seen
        out.append(len(fresh) / len(words))
        seen |= words
    return tuple(out)


@dataclass(frozen=True, slots=True)
class StallDetector:
    """Several results in a row that added nothing new.

    The half equality cannot see: a model that rewords its query every time and
    gets the same top passage every time is issuing calls that are never
    identical and learning nothing. It is also the half that *rescues* a legit
    walk -- pages of a document that are genuinely new score high here, so a
    conjunction with :class:`WalkDetector` would refuse to fire on the doomed
    walk as well, which is why the two are combined with :class:`AnyOf` and not
    with ``and``.

    Attributes:
        window: How many consecutive low-novelty results make a stall. Three,
            so the first result -- which is novel by definition -- cannot be
            part of the evidence unless the run is at least four long.
        floor: At or below this share of new words, a result counts as adding
            nothing. 0.10 rather than 0.0 so a result differing only in a
            timestamp or a request id still counts as no progress.
    """

    window: int = 3
    floor: float = 0.10

    def __post_init__(self) -> None:
        if self.window < 2:
            raise ConfigError("a stall needs at least two results to stall between")
        if not 0.0 <= self.floor < 1.0:
            raise ConfigError("floor is a share of new words, so it lies in [0, 1)")

    @property
    def name(self) -> str:
        return f"stall[w={self.window},f={self.floor:g}]"

    def _fires(self, prefix: Sequence[ToolResult]) -> Suspicion | None:
        if len(prefix) < self.window:
            return None
        scores = novelty(prefix)[-self.window :]
        if any(score > self.floor for score in scores):
            return None
        return Suspicion(
            kind="stall",
            at=len(prefix) - 1,
            detail=(
                f"{self.window} results in a row added at most {self.floor:.0%} new words "
                f"({', '.join(f'{s:.2f}' for s in scores)})"
            ),
            evidence=tuple(f"{s:.3f}" for s in scores),
        )

    def check(self, results: Sequence[ToolResult]) -> Suspicion | None:
        return _scan(results, self._fires)


# --- the union -----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AnyOf:
    """Fire when any member fires, and say which one did.

    A union rather than a vote, because the three lose **disjoint** cases: the
    equality check cannot see a walk, the walk check cannot see a reworded
    query, and the novelty check cannot see a walk whose pages are real. Part 13
    reached the same shape measuring two text dialects that scored an identical
    0.800 and lost different cases, and the reporting rule is the one it
    settled: publish the members, never only the blend.

    The union's recall is the union of its members' and its false positives are
    the union too. :func:`score_detector` prints both, which is the whole
    argument for the class existing rather than being a comment.
    """

    detectors: tuple[Detector, ...]

    def __init__(self, *detectors: Detector) -> None:
        if not detectors:
            raise ConfigError("a union of no detectors never fires")
        object.__setattr__(self, "detectors", tuple(detectors))

    @property
    def name(self) -> str:
        # Member kinds rather than full parameterised names: a union of three
        # prints on one line of a table, and `report` puts each member on its
        # own row anyway.
        return "any-of[" + ", ".join(d.name.split("[")[0] for d in self.detectors) + "]"

    def check(self, results: Sequence[ToolResult]) -> Suspicion | None:
        hits = [hit for hit in (d.check(results) for d in self.detectors) if hit is not None]
        if not hits:
            return None
        return min(hits, key=lambda hit: hit.at)


# --- the labelled set ----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Trajectory:
    """One run, and a person's reading of whether it was going anywhere.

    Attributes:
        id: Stable identifier.
        label: ``"stuck"`` or ``"healthy"``. A judgment, not a detector's
            output.
        at: For a stuck run, the result index by which a person considers it
            already stuck. ``None`` on a healthy one. Used to say whether a
            detector fired *before* the run had gone wrong, which precision
            cannot express.
        kind: What sort of trajectory it is, for grouping a report.
        layer: ``"derived"`` or ``"authored"``. Reported separately, never
            blended -- Part 13's rule, from a set whose two layers scored 1.000
            and 0.800.
        why: The one line that justifies the label.
        question: What was asked.
        results: The trajectory itself.
    """

    id: str
    label: Label
    at: int | None = None
    kind: str = ""
    layer: str = "authored"
    why: str = ""
    question: str = ""
    results: tuple[ToolResult, ...] = ()

    @property
    def stuck(self) -> bool:
        return self.label == "stuck"


def load_trajectories(path: str | pathlib.Path) -> tuple[Trajectory, ...]:
    """Read a labelled trajectory file, refusing one that does not say where it came from.

    Every rate in this part is a fact about this file, so the file has to
    declare itself. The rule was settled on ``rewrites.json`` in Part 10 and has
    held for scenarios, judgments, answers and behaviours since.

    Raises:
        ConfigError: The file declares no ``source``, or a row carries a label
            outside ``{"stuck", "healthy"}``, or a stuck row gives no ``at``.
    """
    payload = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if not payload.get("source"):
        raise ConfigError(
            f"{path} declares no `source`. A labelled trajectory is a person's "
            "judgment, so the file has to say so -- every error rate derived "
            "from it is a fact about the fixture."
        )
    out: list[Trajectory] = []
    for row in payload.get("trajectories", []):
        label = row.get("label")
        if label not in ("stuck", "healthy"):
            raise ConfigError(
                f"{path}: trajectory {row.get('id')!r} is labelled {label!r}; "
                "a trajectory is 'stuck' or 'healthy'"
            )
        at = row.get("at")
        if label == "stuck" and at is None:
            raise ConfigError(
                f"{path}: {row.get('id')!r} is stuck but says nothing about when. "
                "Without an onset a detector that fires on the last call scores "
                "the same as one that fired on the fourth."
            )
        out.append(
            Trajectory(
                id=row["id"],
                label=label,
                at=at,
                kind=row.get("kind", ""),
                layer=row.get("layer", "authored"),
                why=row.get("why", ""),
                question=row.get("question", ""),
                results=tuple(
                    ToolResult(
                        name=call["name"],
                        arguments=dict(call.get("arguments", {})),
                        content=call.get("content", ""),
                        ok=call.get("ok", True),
                        error=call.get("error"),
                    )
                    for call in row.get("calls", [])
                ),
            )
        )
    if len({t.id for t in out}) != len(out):
        raise ConfigError(f"{path}: two trajectories share an id")
    return tuple(out)


# --- scoring a detector --------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DetectorScore:
    """A detector's two error rates, and the two things they leave out.

    Attributes:
        detector: Which detector, by name.
        layer: Which layer of the fixture, or ``"all"``.
        cases: How many trajectories.
        tp: Stuck runs it fired on.
        fp: **Healthy runs it fired on.** The expensive error: the run was
            working and the detector killed it. A user does not get a cheaper
            answer, they get no answer.
        fn: Stuck runs it missed. Costs the tail of a bill that
            :func:`fsllm.agent.price_loop` already showed is quadratic in the
            step count.
        tn: Healthy runs it left alone.
        lead: Mean tool calls saved on the runs it caught -- how many more the
            run would have made after the detector fired. **A detector that
            fires on the last call is a true positive that saved nothing**, and
            neither precision nor recall can say so.
        wasted: Mean tool calls burned after the onset on the runs it missed.
        premature: Stuck runs it fired on *before* the labelled onset. Not an
            error here, since the run is stuck either way, but worth seeing:
            a detector that fires early on a stuck run fires early on a healthy
            one too, and that is where ``fp`` comes from.
        agreement: Chance-corrected agreement with the labels. Report it
            instead of accuracy: on a set that is 70% healthy, a detector that
            never fires scores 0.70 and a kappa of exactly zero.
    """

    detector: str
    layer: str
    cases: int
    tp: int
    fp: int
    fn: int
    tn: int
    lead: float
    wasted: float
    premature: int
    agreement: Agreement

    @property
    def precision(self) -> float:
        """Of the runs it stopped, the share that deserved it."""
        fired = self.tp + self.fp
        return self.tp / fired if fired else 0.0

    @property
    def recall(self) -> float:
        """Of the stuck runs, the share it caught."""
        stuck = self.tp + self.fn
        return self.tp / stuck if stuck else 0.0

    @property
    def false_positive_rate(self) -> float:
        """Of the healthy runs, the share it killed. The number to lead with."""
        healthy = self.fp + self.tn
        return self.fp / healthy if healthy else 0.0

    def summarise(self) -> str:
        return (
            f"{self.detector:<26} {self.layer:<9} n={self.cases:<3} "
            f"recall {self.recall:.3f}  fp-rate {self.false_positive_rate:.3f}  "
            f"lead {self.lead:.1f}  wasted {self.wasted:.1f}  "
            f"kappa {self.agreement.kappa:+.3f}"
        )


def score_detector(
    detector: Detector,
    trajectories: Sequence[Trajectory],
    *,
    layer: str | None = None,
) -> DetectorScore:
    """Both error rates for one detector on one labelled set.

    Args:
        detector: What to score.
        trajectories: The labelled set.
        layer: Restrict to one declared layer. **Score each layer separately.**
            A derived layer and an authored one measure different things and a
            blended rate is a number about neither -- Part 13 shipped 1.000 and
            0.800 side by side rather than 0.941.

    Raises:
        ValueError: No trajectories in the requested layer.
    """
    rows = [t for t in trajectories if layer is None or t.layer == layer]
    if not rows:
        raise ValueError(f"no trajectories in layer {layer!r}")
    tp = fp = fn = tn = premature = 0
    leads: list[int] = []
    wastes: list[int] = []
    truth: list[int] = []
    guess: list[int] = []
    for row in rows:
        hit = detector.check(row.results)
        truth.append(1 if row.stuck else 0)
        guess.append(1 if hit is not None else 0)
        if row.stuck and hit is not None:
            tp += 1
            leads.append(len(row.results) - hit.at - 1)
            if row.at is not None and hit.at < row.at:
                premature += 1
        elif row.stuck:
            fn += 1
            wastes.append(len(row.results) - (row.at or 0))
        elif hit is not None:
            fp += 1
        else:
            tn += 1
    return DetectorScore(
        detector=detector.name,
        layer=layer or "all",
        cases=len(rows),
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        lead=sum(leads) / len(leads) if leads else 0.0,
        wasted=sum(wastes) / len(wastes) if wastes else 0.0,
        premature=premature,
        agreement=cohen_kappa(truth, guess),
    )


def disagreements(
    left: Detector, right: Detector, trajectories: Sequence[Trajectory]
) -> tuple[str, ...]:
    """Ids where the two detectors reach different verdicts.

    The column that says whether two detectors are the same instrument. Part 13
    found two dialects at an identical 0.800 losing entirely different cases,
    and a single rate would have called them equivalent. Same arithmetic here:
    if this comes back empty, one of the two is redundant and should be deleted
    rather than reported.
    """
    out: list[str] = []
    for row in trajectories:
        if (left.check(row.results) is None) != (right.check(row.results) is None):
            out.append(row.id)
    return tuple(out)


def report(
    detectors: Iterable[Detector],
    trajectories: Sequence[Trajectory],
    *,
    layers: Sequence[str] = ("derived", "authored"),
) -> str:
    """Every detector against every declared layer, as a table.

    Layers as rows rather than one blended number, for the reason
    :func:`score_detector` gives.
    """
    lines: list[str] = []
    for detector in detectors:
        for name in [*layers, None]:
            try:
                score = score_detector(detector, trajectories, layer=name)
            except ValueError:
                continue
            lines.append("  " + score.summarise())
    return "\n".join(lines)
