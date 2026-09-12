"""Walking a wrong answer back to the span that caused it, and then proving it.

Two published span tables, one working OpenTelemetry wiring, one dashboard tour
and a triage checklist -- and nowhere in the forty-one repositories a single
trace of a deliberately wrong answer walked to a root cause. The gap is not
laziness. It is that a trace tree cannot answer the question on its own, which
is what :mod:`fsllm.trace` establishes before this module starts: parent and
child mean *"happened during"*, never *"caused"*, so opening the tree tells you
where and when and leaves why to a person.

This is the ladder that mechanises the *why*, and the thing that makes it more
than a checklist is the second half:

* :func:`explain` runs **every** stage and reports which fired. Several are
  usually true at once -- a query that could not match also produces evidence
  that lacks the fact -- so the list is the honest output.
* :func:`blame` takes the earliest one. Part 09 settled that rule for a RAG
  pipeline and this is its third boundary, after a pipeline and a release.
* :func:`confirm` **tests the claim by repair.** If the cause is really stage
  X, then repairing X alone makes the answer right. Nothing in the pool does
  this, and it is what separates a root cause from the earliest thing that
  looks wrong: on this part's bundles the ladder's answer is confirmed on most
  of them and on the over-determined ones it is not, because the earliest
  broken stage was broken *and* insufficient.

The third measurement is about what you would have seen instead. A wrong answer
raises nothing, costs the usual money and takes the usual time, so the six
panels the audited dashboard tour lists -- latency, cost, request errors,
explicit feedback, implicit feedback, accuracy -- see a confidently wrong run in
exactly two, and both of those two need a human or a judge to fill them in.
:func:`visible` is that table, and it is why the error-triggered sampler in
:mod:`fsllm.trace` keeps none of the runs this module exists to debug.

Direction is ``rootcause -> trace``, never the reverse.
"""

from __future__ import annotations

import json
import pathlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

from fsllm.cite import checkable_items
from fsllm.errors import ConfigError
from fsllm.rag import fact_in
from fsllm.stats import cohen_kappa
from fsllm.trace import GEN_AI, Span, Trace, span_from_json

__all__ = [
    "PANELS",
    "STAGES",
    "AlwaysStage",
    "Blind",
    "Bundle",
    "Cause",
    "Confirmation",
    "ErrorOnly",
    "Finding",
    "Ladder",
    "LadderScore",
    "Need",
    "Oracle",
    "StageLadder",
    "blame",
    "blind_spot",
    "confirm",
    "evidence_of",
    "explain",
    "invented",
    "load_bundles",
    "queries_of",
    "score_ladder",
    "stage_index",
    "visible",
]


# --------------------------------------------------------------------------
# The ladder
# --------------------------------------------------------------------------

STAGES: tuple[str, ...] = (
    "routing",
    "arguments",
    "tool_error",
    "empty",
    "truncation",
    "evidence",
    "synthesis",
    "fabrication",
)
"""The stages of an agent answer, earliest first.

Ordered so that a stage can only be blamed for something the stages before it
did not already cause. ``truncation`` sits **before** ``evidence`` for exactly
that reason: a result cut at a character limit is a result that lacks the fact,
so a ladder that checked the evidence first would report the symptom and send an
engineer to look at a retriever that is working.

* ``routing`` -- the tool holding the answer was never called.
* ``arguments`` -- it was called, with a query that cannot match.
* ``tool_error`` -- it ran and failed.
* ``empty`` -- it succeeded and returned nothing.
* ``truncation`` -- it returned something and the span says it was cut.
* ``evidence`` -- it returned something whole, and the fact is not in it.
* ``synthesis`` -- the fact arrived and the answer does not carry it.
* ``fabrication`` -- the answer carries something no span ever returned.

``fabrication`` is last and is not redundant with ``evidence``: a run whose
evidence never held the fact and whose answer says *"I could not find that"* is a
retrieval failure and a correctly behaving reader, and a run whose answer
confidently states a different number is a retrieval failure **and** a
groundedness failure. Only the second one is dangerous, and ``evidence`` alone
cannot tell them apart -- which is why :func:`explain` reports every stage.
"""


def stage_index(stage: str) -> int:
    """Position in the ladder. Raises on an unknown stage.

    An unrecognised stage name is a typo, and a typo that sorts as ``-1`` makes
    an unknown cause the earliest cause -- Part 25's rule about an assertion key
    nobody parsed, one module along.
    """
    try:
        return STAGES.index(stage)
    except ValueError:
        raise ConfigError(f"unknown stage {stage!r}; expected one of {STAGES}") from None


@dataclass(frozen=True, slots=True)
class Need:
    """What one question needed, in the shape each stage looks for it.

    Attributes:
        question: What was asked.
        fact: The gold fact **as a tool writes it**. Part 25's rule: ``SKU-1140``
            costs ``54.5`` in the tool's JSON and ``54.50`` in a sentence, and
            pinning one shape against the other reports a correct run broken.
            Empty means the question has no gold answer, and then ``truncation``,
            ``evidence`` and ``synthesis`` all abstain -- which is Part 09's rule
            written into the type. A greeting a gate correctly refused has no
            fact, and a ladder without this reports every correct refusal as a
            retrieval failure: behaving correctly is not a failure with a
            different name.
        claim: The same fact **as the answer writes it**.
        tool: The tool that holds it, when the question has one. Empty means the
            ``routing`` stage abstains rather than guessing -- a metric has a
            domain of validity, for the seventh time in this curriculum.
        terms: Content words a query must carry to stand a chance. Empty means
            ``arguments`` abstains.
    """

    question: str
    fact: str
    claim: str = ""
    tool: str = ""
    terms: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.claim:
            object.__setattr__(self, "claim", self.fact)


@dataclass(frozen=True, slots=True)
class Finding:
    """One stage's verdict on one run.

    Attributes:
        stage: Which stage.
        fired: Whether this stage is broken on this run.
        why: One line, printed whether it fired or not. A ladder that says
            nothing about the stages it cleared is a ladder nobody can check.
        span_id: The span to open, when there is one. This is the product.
        applicable: Whether the stage could be judged at all. ``routing`` over a
            :class:`Need` with no ``tool`` is not passing, it is abstaining, and
            Part 25 spent a part on the difference between those two.
    """

    stage: str
    fired: bool
    why: str = ""
    span_id: str = ""
    applicable: bool = True


@dataclass(frozen=True, slots=True)
class Cause:
    """The earliest broken stage, and where to look.

    Attributes:
        stage: One of :data:`STAGES`.
        span_id: The span that carries the evidence for it.
        span_name: Its name, so a report reads without a second lookup.
        why: One line.
    """

    stage: str
    span_id: str = ""
    span_name: str = ""
    why: str = ""

    def describe(self) -> str:
        where = f" at {self.span_name} ({self.span_id})" if self.span_id else ""
        return f"{self.stage}{where}: {self.why}"


# --------------------------------------------------------------------------
# Reading a trace
# --------------------------------------------------------------------------

_TOOL_NAME = GEN_AI["tool_name"]
_TOOL_ARGS = GEN_AI["tool_arguments"]
_TOOL_RESULT = GEN_AI["tool_result"]
_TRUNCATED = "agent.tool.truncated"

_EMPTY = {"", "[]", "{}", "null", "none"}


def _tool_spans(trace: Trace, name: str = "") -> tuple[Span, ...]:
    spans = trace.of_category("tool")
    if not name:
        return spans
    return tuple(s for s in spans if str(s.get(_TOOL_NAME, "")) == name or s.name == f"tool.{name}")


def evidence_of(trace: Trace) -> str:
    """Everything the tools returned, concatenated in call order.

    The only field a **model-free** check can be computed over, which is Part
    19's ``headroom``, Part 22's ``reach`` and Part 23's ``ceiling`` arriving at
    a fifth boundary. The answer is prose a model wrote; this is what it had.
    """
    return "\n".join(str(s.get(_TOOL_RESULT, "")) for s in _tool_spans(trace))


def queries_of(trace: Trace, name: str = "") -> tuple[str, ...]:
    """Every argument string a tool was called with, in call order."""
    return tuple(str(s.get(_TOOL_ARGS, "")) for s in _tool_spans(trace, name))


def invented(answer: str, trace: Trace) -> tuple[str, ...]:
    """Figures and names in the answer that appear in no span's output, sorted.

    Part 10's separation of *misattributed* from *invented*, re-pointed at a
    span tree: the denominator is what the tools actually returned rather than
    one cited passage. It inherits that part's stated limits -- it looks for
    digits and proper nouns, so a corpus that spells its numbers out hides a
    fabricated figure, and ``names_in`` misses an internal-capital acronym.
    """
    haystack = evidence_of(trace)
    return tuple(sorted({item for item in checkable_items(answer) if not fact_in(haystack, item)}))


# --------------------------------------------------------------------------
# The stages
# --------------------------------------------------------------------------


def explain(trace: Trace, need: Need, answer: str) -> tuple[Finding, ...]:
    """Run every stage and report all of them, in ladder order.

    Deliberately not short-circuiting. Several stages are usually true of one
    wrong answer and the list is what makes the earliest-first rule checkable
    instead of assumed -- :func:`blame` is one line on top of this, and the
    interesting runs are the ones where four entries fired.
    """
    out: list[Finding] = []
    tool_spans = _tool_spans(trace, need.tool)
    all_tool_spans = _tool_spans(trace)
    evidence = evidence_of(trace)

    # routing
    if not need.tool:
        out.append(
            Finding(
                "routing", False, "no tool named for this question -- abstained", applicable=False
            )
        )
    elif not tool_spans:
        called = (
            ", ".join(sorted({str(s.get(_TOOL_NAME, s.name)) for s in all_tool_spans})) or "none"
        )
        first_model = trace.of_category("model")
        out.append(
            Finding(
                "routing",
                True,
                f"no tool.{need.tool} span; the run called {called}",
                span_id=first_model[0].span_id if first_model else "",
            )
        )
    else:
        out.append(Finding("routing", False, f"tool.{need.tool} was called {len(tool_spans)}x"))

    # arguments
    if not need.terms or not tool_spans:
        out.append(
            Finding(
                "arguments",
                False,
                "no required terms, or the tool was never called -- abstained",
                applicable=False,
            )
        )
    else:
        best: tuple[int, Span] | None = None
        for span in tool_spans:
            carried = sum(1 for term in need.terms if fact_in(str(span.get(_TOOL_ARGS, "")), term))
            if best is None or carried > best[0]:
                best = (carried, span)
        assert best is not None
        carried, span = best
        if carried == 0:
            out.append(
                Finding(
                    "arguments",
                    True,
                    f"no call to {need.tool} carried any of {list(need.terms)}",
                    span_id=span.span_id,
                )
            )
        else:
            out.append(
                Finding("arguments", False, f"best call carried {carried}/{len(need.terms)} terms")
            )

    # tool_error
    failed = [s for s in (tool_spans or all_tool_spans) if s.failed]
    if failed:
        out.append(
            Finding(
                "tool_error",
                True,
                f"{failed[0].name} failed: {failed[0].message or 'no message'}",
                span_id=failed[0].span_id,
            )
        )
    else:
        out.append(Finding("tool_error", False, "no tool span carries an error status"))

    # empty
    empties = [
        s
        for s in tool_spans
        if str(s.get(_TOOL_RESULT, "")).strip().lower() in _EMPTY and not s.failed
    ]
    if empties:
        out.append(
            Finding(
                "empty", True, f"{empties[0].name} returned nothing", span_id=empties[0].span_id
            )
        )
    else:
        out.append(Finding("empty", False, "every call returned something"))

    # truncation
    cut = [s for s in tool_spans if bool(s.get(_TRUNCATED, False))]
    if not need.fact:
        out.append(
            Finding(
                "truncation", False, "no gold fact for this question -- abstained", applicable=False
            )
        )
    elif cut and not fact_in(evidence, need.fact):
        out.append(
            Finding(
                "truncation",
                True,
                f"{cut[0].name} was truncated and the fact is not in what survived",
                span_id=cut[0].span_id,
            )
        )
    elif cut:
        out.append(Finding("truncation", False, "a result was truncated and the fact survived"))
    else:
        out.append(Finding("truncation", False, "nothing was truncated"))

    # evidence
    if not need.fact:
        out.append(
            Finding(
                "evidence", False, "no gold fact for this question -- abstained", applicable=False
            )
        )
    elif not fact_in(evidence, need.fact):
        where = tool_spans[-1] if tool_spans else (all_tool_spans[-1] if all_tool_spans else None)
        out.append(
            Finding(
                "evidence",
                True,
                f"{need.fact!r} is in no tool result",
                span_id=where.span_id if where else "",
            )
        )
    else:
        out.append(Finding("evidence", False, f"{need.fact!r} reached the run"))

    # synthesis
    if not need.fact:
        out.append(
            Finding(
                "synthesis", False, "no gold fact for this question -- abstained", applicable=False
            )
        )
    elif fact_in(evidence, need.fact) and not fact_in(answer, need.claim):
        models = trace.of_category("model")
        out.append(
            Finding(
                "synthesis",
                True,
                f"the fact arrived and {need.claim!r} is not in the answer",
                span_id=models[-1].span_id if models else "",
            )
        )
    elif not fact_in(evidence, need.fact):
        out.append(
            Finding("synthesis", False, "the fact never arrived -- abstained", applicable=False)
        )
    else:
        out.append(Finding("synthesis", False, "the answer carries the claim"))

    # fabrication
    made_up = invented(answer, trace)
    if made_up:
        out.append(
            Finding(
                "fabrication",
                True,
                f"answer asserts {list(made_up)}, which no span returned",
                span_id=trace.roots[0].span_id if trace.roots else "",
            )
        )
    else:
        out.append(Finding("fabrication", False, "every figure and name in the answer has a span"))
    return tuple(out)


def blame(trace: Trace, need: Need, answer: str) -> Cause | None:
    """The earliest broken stage, or ``None`` when nothing fired.

    ``None`` is a real answer and not a failure to decide: a run that answered
    correctly has no cause, and a ladder that falls through to its last rung
    reports every healthy run as a fabrication. Part 09 recorded exactly that --
    a greeting a gate correctly refused has no fact, so a ladder without a
    short-circuit called every *"hello"* unanswerable.
    """
    findings = explain(trace, need, answer)
    names = {s.span_id: s.name for s in trace.spans}
    for finding in findings:
        if finding.fired:
            return Cause(
                stage=finding.stage,
                span_id=finding.span_id,
                span_name=names.get(finding.span_id, ""),
                why=finding.why,
            )
    return None


# --------------------------------------------------------------------------
# Ladders, so the real one has something to be compared against
# --------------------------------------------------------------------------


@runtime_checkable
class Ladder(Protocol):
    """Anything that names a cause from a trace.

    ``name`` is a property because a ``Protocol`` declaring ``name: str``
    demands a settable attribute and every frozen dataclass below would fail it
    -- Part 21 recorded the rule and Part 25 hit it from the caller's side.
    """

    @property
    def name(self) -> str: ...

    def blame(self, trace: Trace, need: Need, answer: str) -> Cause | None: ...


@dataclass(frozen=True, slots=True)
class StageLadder:
    """The eight stages, earliest first. The instrument under test."""

    @property
    def name(self) -> str:
        return "stages"

    def blame(self, trace: Trace, need: Need, answer: str) -> Cause | None:
        return blame(trace, need, answer)


@dataclass(frozen=True, slots=True)
class AlwaysStage:
    """Name the same stage every time. The constant baseline.

    Every classifier in this curriculum ships one, and the reason is always the
    same: accuracy on an unbalanced label set is mostly a fact about the label
    set. If ``AlwaysStage("evidence")`` scores 0.500 then the ladder's 0.800 is
    worth 0.300 and its kappa says how much.
    """

    stage: str

    @property
    def name(self) -> str:
        return f"always-{self.stage}"

    def blame(self, trace: Trace, need: Need, answer: str) -> Cause | None:
        return Cause(stage=self.stage, why="constant")


@dataclass(frozen=True, slots=True)
class ErrorOnly:
    """Blame a stage only when a span carries an error status.

    **This is the baseline that matters**, because it is what every tool in the
    pool can do without a labelled fact: an exception reached the collector, the
    tail sampler kept the trace, the dashboard's error panel moved. On a
    confidently wrong answer it returns ``None``, and returning ``None`` is not
    a wrong diagnosis -- it is the diagnosis never being attempted, which is why
    :class:`LadderScore` counts ``silent`` separately from ``wrong``.
    """

    stage: str = "tool_error"

    @property
    def name(self) -> str:
        return "error-only"

    def blame(self, trace: Trace, need: Need, answer: str) -> Cause | None:
        failed = trace.failed
        if not failed:
            return None
        return Cause(
            stage=self.stage,
            span_id=failed[0].span_id,
            span_name=failed[0].name,
            why=failed[0].message or "a span carries an error status",
        )


@dataclass(frozen=True, slots=True)
class Oracle:
    """Read the label. The ceiling, and it is not 1.000 unless the labels are.

    Same discipline as Part 19's oracle grader, which scored 0.981 because
    ``fact_in`` is lexical. Here the ceiling really is 1.000 by construction,
    and saying so is the point: an oracle that reports the ceiling of the
    labelling rather than of the instrument is the only honest version.
    """

    labels: Mapping[str, str] = field(default_factory=dict)
    key: str = ""

    @property
    def name(self) -> str:
        return "oracle"

    def blame(self, trace: Trace, need: Need, answer: str) -> Cause | None:
        stage = self.labels.get(self.key or trace.trace_id, "")
        return Cause(stage=stage, why="from the label") if stage else None


# --------------------------------------------------------------------------
# Bundles
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Bundle:
    """One recorded run, everything needed to debug it, and the answer key.

    The ToC's *"three pre-recorded trace bundles replayable into"* a viewer,
    generalised: a bundle is replayable because it carries the trace, and it is
    *gradeable* because it carries the stage that was injured and the answer
    each single repair produced.

    Attributes:
        id: Stable identifier, and the trace id.
        trace: The span tree.
        need: What the question needed.
        answer: What came out.
        label: The stage the injury is at, or ``"none"`` for a healthy run.
        injury: One line saying what was done to it. Never read by the ladder.
        layer: ``"derived"`` or ``"authored"``, reported separately.
        repairs: ``stage -> the answer after repairing that stage alone``. The
            input to :func:`confirm`, and the reason a root-cause claim here is
            testable rather than plausible.
    """

    id: str
    trace: Trace
    need: Need
    answer: str
    label: str = "none"
    injury: str = ""
    layer: str = "authored"
    repairs: Mapping[str, str] = field(default_factory=dict)

    @property
    def correct(self) -> bool:
        """Whether the answer carries the claim it needed.

        A :class:`Need` with no ``claim`` has nothing to be wrong about, and
        this returns ``True`` there -- so read it as *"not demonstrably wrong"*.
        The alternative makes a correct refusal on an unanswerable question
        score as an incorrect answer, which is the same mistake as a ladder that
        falls through to its last rung.
        """
        return not self.need.claim or fact_in(self.answer, self.need.claim)


def load_bundles(path: str | pathlib.Path) -> tuple[Bundle, ...]:
    """Read a bundle file, refusing one that does not declare where it came from.

    Raises:
        ConfigError: No ``source``, a duplicate id, an unknown stage label, or a
            row labelled with a stage whose repair is not recorded -- which
            would make :func:`confirm` unfalsifiable in the one direction it
            exists to test.
    """
    payload = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if not payload.get("source"):
        raise ConfigError(
            f"{path} declares no `source`. Every rate this part publishes about a "
            "bundle is a fact about whether the run was executed or written."
        )
    out: list[Bundle] = []
    seen: set[str] = set()
    for row in payload.get("bundles", ()):
        bundle_id = str(row["id"])
        if bundle_id in seen:
            raise ConfigError(f"{path} repeats bundle id {bundle_id!r}")
        seen.add(bundle_id)
        label = str(row.get("label", "none"))
        if label != "none":
            stage_index(label)
        repairs = {str(k): str(v) for k, v in (row.get("repairs") or {}).items()}
        for stage in repairs:
            stage_index(stage)
        if label != "none" and label not in repairs:
            raise ConfigError(
                f"{path}: bundle {bundle_id!r} is labelled {label!r} and records no repair "
                "for it. A root cause nobody can undo is an opinion."
            )
        need_row = row["need"]
        out.append(
            Bundle(
                id=bundle_id,
                trace=Trace(
                    trace_id=bundle_id,
                    spans=tuple(span_from_json(s) for s in row["trace"]["spans"]),
                ),
                need=Need(
                    question=str(need_row["question"]),
                    fact=str(need_row["fact"]),
                    claim=str(need_row.get("claim", "")),
                    tool=str(need_row.get("tool", "")),
                    terms=tuple(str(t) for t in need_row.get("terms", ())),
                ),
                answer=str(row.get("answer", "")),
                label=label,
                injury=str(row.get("injury", "")),
                layer=str(row.get("layer", "authored")),
                repairs=MappingProxyType(repairs),
            )
        )
    return tuple(out)


# --------------------------------------------------------------------------
# Confirmation by repair
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Confirmation:
    """Whether repairing the blamed stage actually fixed the answer.

    Attributes:
        bundle: Which run.
        blamed: What the ladder said, or ``""``.
        label: What was actually injured.
        fixes: Stages whose single repair produced a correct answer, in ladder
            order.
        tested: Stages a repair was recorded for.
        confirmed: The blamed stage is among the fixes.
        sole: Exactly one repair worked, so the cause is not over-determined.
    """

    bundle: str
    blamed: str
    label: str
    fixes: tuple[str, ...] = ()
    tested: tuple[str, ...] = ()
    confirmed: bool = False
    sole: bool = False

    @property
    def alternatives(self) -> tuple[str, ...]:
        """Other single repairs that also worked."""
        return tuple(s for s in self.fixes if s != self.blamed)

    def describe(self) -> str:
        state = "CONFIRMED" if self.confirmed else "not confirmed"
        extra = f", also fixed by {list(self.alternatives)}" if self.alternatives else ""
        return f"{self.bundle}: blamed {self.blamed or '-'} -- {state}{extra}"


def confirm(bundle: Bundle, ladder: Ladder | None = None) -> Confirmation:
    """Test a root-cause claim by undoing it.

    A cause is a claim that *this* is what went wrong, and the claim has a
    consequence: repairing it alone should make the answer right. Nothing in the
    audited material tests that, and the two cases it separates are the whole
    difference between triage and root cause.

    * **Confirmed and sole.** Repairing the blamed stage fixed the run and
      nothing else did. The blame is actionable.
    * **Confirmed with alternatives.** More than one single repair worked, so
      the run was over-determined and the ladder picked one of several true
      answers. Still actionable; the report should say so.
    * **Not confirmed.** The blamed stage was broken and fixing it was not
      enough, because something later was broken too. The earliest-first rule
      pointed at a real defect and at the wrong *sufficient* one, and only this
      test can tell you -- which is the honest limit of Part 09's rule, stated
      for the first time with evidence.
    """
    engine = ladder or StageLadder()
    cause = engine.blame(bundle.trace, bundle.need, bundle.answer)
    blamed = cause.stage if cause else ""
    fixes = tuple(
        stage
        for stage in STAGES
        if stage in bundle.repairs and fact_in(bundle.repairs[stage], bundle.need.claim)
    )
    return Confirmation(
        bundle=bundle.id,
        blamed=blamed,
        label=bundle.label,
        fixes=fixes,
        tested=tuple(s for s in STAGES if s in bundle.repairs),
        confirmed=bool(blamed) and blamed in fixes,
        sole=len(fixes) == 1,
    )


# --------------------------------------------------------------------------
# Scoring the ladder
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LadderScore:
    """A root-cause ladder as a classifier -- the twelfth in this curriculum.

    After a retrieval gate (09), a judge (11), a router (12), a stop rule (14),
    a detector (15), a grader (19), a catalogue selector (21), a memory grader
    (22), a leak detector (24) and a release gate (25). What is new here is the
    third outcome: a ladder can decline to name anything, and declining is not
    the same as being wrong. An error-triggered tool is **silent** on every
    confidently wrong answer, which reads as a perfect precision if you only
    count what it said.

    Attributes:
        ladder: Its name.
        bundles: How many were scored.
        right: Named the injured stage.
        wrong: Named a different stage.
        silent: Named nothing on a run that had an injury.
        spurious: Named a stage on a healthy run.
        clean: Correctly named nothing on a healthy run.
        confusions: ``(label, called, count)``, sorted, so the table is readable
            rather than a single number.
    """

    ladder: str
    bundles: int
    right: int
    wrong: int
    silent: int
    spurious: int
    clean: int
    kappa: float = 0.0
    confusions: tuple[tuple[str, str, int], ...] = ()

    @property
    def accuracy(self) -> float:
        return 0.0 if self.bundles == 0 else (self.right + self.clean) / self.bundles

    @property
    def coverage(self) -> float:
        """Share of injured runs the ladder was willing to name anything for."""
        injured = self.right + self.wrong + self.silent
        return 0.0 if injured == 0 else (self.right + self.wrong) / injured

    def describe(self) -> str:
        return (
            f"{self.ladder}: {self.right} right, {self.wrong} wrong, {self.silent} silent, "
            f"{self.spurious} spurious, {self.clean} clean -- accuracy {self.accuracy:.3f}, "
            f"coverage {self.coverage:.3f}, kappa {self.kappa:+.3f}"
        )


_VOCAB: tuple[str, ...] = ("none", *STAGES)


def _kappa(truth: Sequence[str], called: Sequence[str]) -> float:
    """Chance-corrected agreement over stage names.

    :func:`fsllm.stats.cohen_kappa` takes integers because Part 03 built it for
    an ordinal rating; a stage is nominal, so the mapping is an arbitrary but
    stable index and the unweighted form is the correct one. Reporting a
    *weighted* kappa here would say that blaming ``arguments`` for a
    ``truncation`` is a near miss because they are adjacent in a tuple, which is
    a fact about the tuple.
    """
    if not truth:
        return 0.0
    index = {name: i for i, name in enumerate(_VOCAB)}
    return cohen_kappa([index[t] for t in truth], [index[c] for c in called]).kappa


def score_ladder(ladder: Ladder, bundles: Sequence[Bundle], *, layer: str = "") -> LadderScore:
    """Score a ladder against labelled bundles, optionally one layer at a time.

    ``layer`` filters to ``"derived"`` or ``"authored"``. Report them separately
    and never publish the blend: Part 13 established the rule and Part 21 found
    the widest gap yet, 1.000 against 0.462. An authored injury is one a person
    thought of, and a ladder tuned on those is a ladder that has only met them.
    """
    rows = [b for b in bundles if not layer or b.layer == layer]
    right = wrong = silent = spurious = clean = 0
    truth: list[str] = []
    called: list[str] = []
    counts: dict[tuple[str, str], int] = {}
    for bundle in rows:
        cause = ladder.blame(bundle.trace, bundle.need, bundle.answer)
        said = cause.stage if cause else ""
        truth.append(bundle.label)
        called.append(said or "none")
        counts[(bundle.label, said or "none")] = counts.get((bundle.label, said or "none"), 0) + 1
        if bundle.label == "none":
            if said:
                spurious += 1
            else:
                clean += 1
        elif not said:
            silent += 1
        elif said == bundle.label:
            right += 1
        else:
            wrong += 1
    return LadderScore(
        ladder=ladder.name,
        bundles=len(rows),
        right=right,
        wrong=wrong,
        silent=silent,
        spurious=spurious,
        clean=clean,
        kappa=_kappa(truth, called),
        confusions=tuple(sorted((a, b, n) for (a, b), n in counts.items())),
    )


# --------------------------------------------------------------------------
# What a dashboard would have shown you instead
# --------------------------------------------------------------------------

PANELS: Mapping[str, str] = MappingProxyType(
    {
        "latency": "how long the run took",
        "cost": "what it spent",
        "request_errors": "how many calls failed",
        "user_feedback": "an explicit thumbs up or down",
        "implicit_feedback": "a rephrase, a retry, a repeated question",
        "accuracy": "an automated or human judgment of the answer",
    }
)
"""The six panels ``huggingface/agents-course`` lists as *"key metrics to monitor"*.

A good list, and the point of putting it here as data is that a wrong answer can
be run past it. :func:`visible` does that, and the result is the argument for
this whole module: four of the six cannot move on a confidently wrong run
because nothing about it is unusual, and the two that can both need somebody to
say so -- a user who bothers to click, or a judge Part 24 measured at kappa
+0.115 against a human reading.
"""


@dataclass(frozen=True, slots=True)
class Blind:
    """Which dashboard panels would have moved on one bundle.

    Attributes:
        bundle: Which run.
        moved: Panels that would show something, sorted.
        needs_human: Of those, the ones that only move because a person or a
            judge supplied the verdict.
    """

    bundle: str
    moved: tuple[str, ...] = ()
    needs_human: tuple[str, ...] = ()

    @property
    def automatic(self) -> tuple[str, ...]:
        """Panels that move on their own."""
        return tuple(p for p in self.moved if p not in set(self.needs_human))

    @property
    def invisible(self) -> bool:
        """Whether nothing would have moved without a person looking."""
        return not self.automatic


def visible(
    bundle: Bundle,
    *,
    slow_ms: float = 0.0,
    expensive_usd: float = 0.0,
    judged: bool = False,
    feedback: bool = False,
) -> Blind:
    """Which of :data:`PANELS` a bundle would light up.

    The thresholds are arguments with zero defaults meaning *"no threshold
    configured"*, because *"slow"* and *"expensive"* are decisions somebody made
    about a workload and not properties of a run -- Part 15's rule that a
    metric's domain of validity can be set by somebody else's setting, and the
    reason a latency panel with no threshold on it is a chart rather than an
    alarm.

    ``judged`` and ``feedback`` say whether those two signals were actually
    collected. They default to false, which is the state of every system before
    somebody builds them, and it is why :attr:`Blind.invisible` is usually true
    for exactly the runs this module debugs.
    """
    moved: list[str] = []
    needs_human: list[str] = []
    root = bundle.trace.roots[0] if len(bundle.trace.roots) == 1 else None
    if slow_ms and root is not None and root.duration_ms > slow_ms:
        moved.append("latency")
    cost = float(root.get("agent.cost_usd", 0.0) or 0.0) if root is not None else 0.0
    if expensive_usd and cost > expensive_usd:
        moved.append("cost")
    if bundle.trace.failed:
        moved.append("request_errors")
    if not bundle.correct:
        if feedback:
            moved.append("user_feedback")
            needs_human.append("user_feedback")
        if judged:
            moved.append("accuracy")
            needs_human.append("accuracy")
    return Blind(
        bundle=bundle.id,
        moved=tuple(sorted(moved)),
        needs_human=tuple(sorted(needs_human)),
    )


def blind_spot(bundles: Iterable[Bundle], **kwargs: Any) -> tuple[int, int]:
    """``(runs with a wrong answer, of those, how many a dashboard sees on its own)``.

    Two integers, and on this part's corpus the second is the number that makes
    the case for reading traces at all.
    """
    wrong = [b for b in bundles if not b.correct]
    seen = sum(1 for b in wrong if not visible(b, **kwargs).invisible)
    return len(wrong), seen
