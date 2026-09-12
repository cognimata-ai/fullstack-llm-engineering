"""Spans, traces, and the one signal a wrong answer does not send.

Two repositories in the forty-one this curriculum audits write down what an
agent span should carry, in tables good enough to implement from. Neither
implements it. A third wires OpenTelemetry into a real agent and gets a trace
with **one** hand-made span in it. A fourth tours a hosted dashboard. Nobody in
the pool walks a wrong answer back to the span that caused it, which is what
this part is for -- and the reason it is hard is visible before any of the code:

**The trace that contains the lie is indistinguishable from a healthy one by
every signal a sampler reads.** A confidently wrong answer raises no exception,
sets no span status, costs the usual money, takes the usual time and returns
the usual number of tokens. Every sampling policy in the pool is written as
*"always-on for errors, tail-based one hundred per cent on any error span,
head-based ten per cent for the rest"* -- so the run you need files itself in
the ten per cent bucket with everything else. :func:`retained` is the
arithmetic, and on the traces this part ships the error-triggered policies keep
**none** of the wrong answers.

Three more things fall out of writing the tree down rather than describing it:

* **A trace is a tree and the tree does not say why.** Parent and child mean
  *"this happened during that"*. They never mean *"this caused that"*.
  :func:`from_agent_run` produces a two-level tree by construction because
  :class:`~fsllm.agent.AgentRun` is a list of steps each holding a list of
  results, and no amount of instrumentation recovers structure the loop never
  had. That is why :mod:`fsllm.rootcause` exists and why it is a separate
  module: the tree is *where* and *when*, and a ladder is needed for *why*.
* **The root's duration is not the sum of its children, and the difference is
  a measurement.** Subtract the union of the children's intervals from the
  root and what is left is time nobody instrumented; subtract the union from
  the *sum* and what is left is concurrency. Two subtractions, opposite signs,
  and neither audited source computes either. See :class:`Timing`.
* **Redaction and the assertion runner want opposite things.** Part 25's
  ``args_match`` reads a tool call's arguments and ``repeats`` compares them
  across calls; the redaction rule in both published span tables says not to
  put a tool's payload on a span at all. :func:`redact` and :func:`slots`
  price that: of Part 13's nine run fields, two are recoverable from the tree
  *only* while the arguments are still on it.

The conventions themselves are worth checking rather than quoting. Measured
against ``opentelemetry-semantic-conventions`` 0.65b0: **all sixty**
``gen_ai.*`` attributes are marked deprecated and moved to a separate
repository, there is no stable ``gen_ai`` module at all -- only a private
``_incubating`` path -- and there is no attribute for **cost** anywhere in the
namespace, which is the headline number of every chapter that quotes it. See
:data:`GEN_AI` and :func:`slots`.

OTLP is a published specification, so this module implements it in the standard
library the way :mod:`fsllm.mcp` implements MCP, and the reference SDK is an
extra that CI installs purely so :func:`conformance` is a check rather than a
claim. Measured, ``opentelemetry-sdk`` plus the HTTP exporter is 14 wheels and
8 MB -- the smallest third-party runtime in the tree, and a quarter of what
the gRPC exporter the audited README tells you to install costs for a
connection to localhost.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Protocol, runtime_checkable

from fsllm.agent import AgentRun
from fsllm.contract import RECORD_FIELDS
from fsllm.errors import ConfigError

__all__ = [
    "AGENT",
    "CATEGORIES",
    "CONVENTION_VERSION",
    "GEN_AI",
    "QUOTED",
    "STATUSES",
    "AlwaysOn",
    "AnyOf",
    "Cardinality",
    "CostTail",
    "Event",
    "HeadBased",
    "Leak",
    "Never",
    "Observation",
    "OnError",
    "Reach",
    "Report",
    "Retention",
    "Sampler",
    "Shape",
    "Slot",
    "Span",
    "Status",
    "Timing",
    "Trace",
    "available",
    "cardinality",
    "category_of",
    "conformance",
    "dropped_over_wire",
    "from_agent_run",
    "from_otlp",
    "is_otlp_json",
    "leaks",
    "load_observations",
    "load_traces",
    "misspelled",
    "observe",
    "reach",
    "redact",
    "retained",
    "round_trip",
    "save_observations",
    "sdk_version",
    "semconv_version",
    "shape",
    "slots",
    "span_from_json",
    "timing",
    "to_otlp",
    "unbounded",
    "well_named",
    "wire_survives",
]


# --------------------------------------------------------------------------
# Naming
# --------------------------------------------------------------------------

CATEGORIES: tuple[str, ...] = (
    "model",
    "tool",
    "mcp",
    "skill",
    "guardrail",
    "approval",
    "memory",
)
"""The span-name categories ``oxbshw/LLM-Agents-Ecosystem-Handbook`` publishes.

Seven prefixes in a ``<category>.<name>`` grammar, so spans group. The table is
good and the same repository's own illustrated span tree breaks it: ``run`` and
``plan`` sit at the top of the tree with no category at all, and
``bryanyzhu/agentic-ai-system-course`` -- which publishes the same idea one repo
away -- names its root ``agent.run`` and its delegations ``subagent.run``, using
two categories this list does not have. :func:`well_named` is the check, and it
is two lines. A naming convention nobody can run is a naming convention that
holds until the second person writes a span.
"""

AGENT = "agent"
"""The namespace both published tables tell you to put your own attributes in.

``bryanyzhu`` states the rule outright -- *"namespace your custom attributes so
renames are scoped"* -- and it is the right rule. What :func:`slots` measures is
how much of an agent run ends up there: a custom namespace is invisible to every
backend's built-in rendering, so a number that lands in it is a number you can
store and not a number anybody sees.
"""

_NAME = re.compile(r"^([a-z][a-z0-9_]*)\.([a-z0-9_.\-]+)$")


def category_of(name: str) -> str:
    """The category prefix of a span name, or ``""`` when it has none.

    Low cardinality is the whole point of the grammar, so this reads only the
    first dotted segment. ``tool.fetch_url`` is ``tool``; ``tool.fetch_url.example.com``
    is still ``tool``, and is the cardinality explosion both sources warn about
    rather than a new category.
    """
    match = _NAME.match(name)
    return match.group(1) if match else ""


def well_named(names: Iterable[str], *, categories: Sequence[str] = CATEGORIES) -> tuple[str, ...]:
    """Names that break the ``<category>.<name>`` grammar, in order.

    Takes the category list as an argument rather than reading the module
    constant, because the published convention is one repository's list and the
    next repository's is different. Every rate in this module is a fact about
    which list you asked against.
    """
    allowed = set(categories)
    return tuple(n for n in names if category_of(n) not in allowed)


# --------------------------------------------------------------------------
# The span
# --------------------------------------------------------------------------

Status = Literal["unset", "ok", "error"]

STATUSES: tuple[Status, ...] = ("unset", "ok", "error")
"""OpenTelemetry's three span statuses, and the reason ``succeeded`` is hard.

Two of the three mean *"not an error"* and only one of those two means the work
was done. The SDK leaves every span ``unset`` unless something calls
``set_status``, and nothing in the automatic instrumentation does on success, so
on a real trace ``unset`` is what a span that worked perfectly looks like --
identical to a span whose author never thought about it. :attr:`Span.failed` is
decidable from a trace and :attr:`Span.succeeded` is not, which is Part 20's
``isError`` finding arriving from the other side: there, one bit stood in for
four distinguishable values; here, three values collapse to one bit and the
useful half is the one that is missing.
"""


@dataclass(frozen=True, slots=True)
class Event:
    """A timestamped point inside a span.

    Attributes:
        name: Conventional, low-cardinality, like a span name.
        time_ns: When, on the same clock as the enclosing span.
        attributes: The payload. **Redactors forget this one** -- see
            :func:`leaks`.
    """

    name: str
    time_ns: int = 0
    attributes: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Span:
    """One unit of work, in the shape OTLP puts on the wire.

    Deliberately not a wrapper around the SDK's ``Span``: the subject is a
    published specification and a library is one reading of it, which is the
    bargain Part 20 struck with MCP. Everything here is a plain value, so a
    recorded trace from somebody else's harness is the same type as one this
    repository produced.

    Attributes:
        span_id: Unique inside the trace. Hex on the wire; opaque here.
        name: ``<category>.<name>``, ideally. See :func:`well_named`.
        trace_id: Which trace this belongs to.
        parent_id: The enclosing span, or ``""`` for a root. A ``parent_id``
            naming a span that is not in the bundle makes this an **orphan**,
            which is a different failure from being a root and is the one
            ``bryanyzhu`` names and nobody checks.
        start_ns, end_ns: Wall clock in nanoseconds, as OTLP carries it.
        attributes: The span's own key/values.
        events: Timestamped points inside it.
        status: ``"unset"``, ``"ok"`` or ``"error"``. See :data:`STATUSES`.
        message: One line, set with an error status.
    """

    span_id: str
    name: str
    trace_id: str = ""
    parent_id: str = ""
    start_ns: int = 0
    end_ns: int = 0
    attributes: Mapping[str, Any] = field(default_factory=dict)
    events: tuple[Event, ...] = ()
    status: Status = "unset"
    message: str = ""

    @property
    def duration_ms(self) -> float:
        """Wall clock, in milliseconds."""
        return max(0.0, (self.end_ns - self.start_ns) / 1_000_000)

    @property
    def category(self) -> str:
        """The naming-convention prefix, or ``""``."""
        return category_of(self.name)

    @property
    def failed(self) -> bool:
        """Whether this span carries an error status."""
        return self.status == "error"

    @property
    def succeeded(self) -> bool:
        """Whether this span was explicitly marked successful.

        Almost never true on a trace an SDK produced, because nothing sets it.
        Kept separate from ``not failed`` on purpose: reading *"did not fail"*
        as *"worked"* is how a run that silently did nothing passes a health
        check.
        """
        return self.status == "ok"

    def get(self, key: str, default: Any = None) -> Any:
        """One attribute."""
        return self.attributes.get(key, default)

    def to_json(self) -> dict[str, Any]:
        return {
            "span_id": self.span_id,
            "name": self.name,
            "trace_id": self.trace_id,
            "parent_id": self.parent_id,
            "start_ns": self.start_ns,
            "end_ns": self.end_ns,
            "attributes": dict(self.attributes),
            "events": [
                {"name": e.name, "time_ns": e.time_ns, "attributes": dict(e.attributes)}
                for e in self.events
            ],
            "status": self.status,
            "message": self.message,
        }


def span_from_json(row: Mapping[str, Any]) -> Span:
    """Read one span from a recorded row, refusing an unknown status.

    Public because :mod:`fsllm.rootcause` reads bundles that embed spans, and a
    second parser would be a second set of rules about what a valid span is.
    """
    status = str(row.get("status", "unset"))
    if status not in STATUSES:
        raise ConfigError(
            f"span {row.get('span_id')!r} has status {status!r}, not one of {STATUSES}"
        )
    events = tuple(
        Event(
            name=str(e["name"]),
            time_ns=int(e.get("time_ns", 0)),
            attributes=dict(e.get("attributes", {})),
        )
        for e in row.get("events", ())
    )
    return Span(
        span_id=str(row["span_id"]),
        name=str(row["name"]),
        trace_id=str(row.get("trace_id", "")),
        parent_id=str(row.get("parent_id", "")),
        start_ns=int(row.get("start_ns", 0)),
        end_ns=int(row.get("end_ns", 0)),
        attributes=dict(row.get("attributes", {})),
        events=events,
        status=status,
        message=str(row.get("message", "")),
    )


# --------------------------------------------------------------------------
# The trace
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Trace:
    """One run as a tree of spans.

    The spans arrive in whatever order the exporter flushed them, which on the
    reference SDK is **children before parents** -- a span is exported when it
    ends, and a child ends first. Anything that walks the list in order and
    expects to have seen a parent already reports every child as an orphan, so
    every accessor here works off :attr:`by_id` instead.

    Attributes:
        trace_id: Stable identifier for the whole run.
        spans: Every span, in arrival order.
    """

    trace_id: str
    spans: tuple[Span, ...] = ()

    @property
    def by_id(self) -> Mapping[str, Span]:
        return {s.span_id: s for s in self.spans}

    @property
    def roots(self) -> tuple[Span, ...]:
        """Spans with no parent. More than one means context did not propagate."""
        return tuple(s for s in self.spans if not s.parent_id)

    @property
    def orphans(self) -> tuple[Span, ...]:
        """Spans whose parent is named and absent.

        Distinct from a root, and the distinction matters: two roots means the
        instrumentation started a second trace, an orphan means a span's parent
        was dropped, sampled away or exported to somewhere else. The fix is
        different in each case and the list view shows neither.
        """
        known = set(self.by_id)
        return tuple(s for s in self.spans if s.parent_id and s.parent_id not in known)

    def children_of(self, span_id: str) -> tuple[Span, ...]:
        """Direct children, in start order."""
        return tuple(sorted((s for s in self.spans if s.parent_id == span_id), key=_order))

    def descendants(self, span_id: str) -> tuple[Span, ...]:
        """Everything under this span, depth first."""
        out: list[Span] = []
        for child in self.children_of(span_id):
            out.append(child)
            out.extend(self.descendants(child.span_id))
        return tuple(out)

    def walk(self) -> tuple[tuple[int, Span], ...]:
        """``(depth, span)`` depth-first from every root, then every orphan.

        Orphans are walked last and at depth zero rather than dropped. A tree
        renderer that silently omits what it cannot place is how a flat pile of
        disconnected spans looks like a clean trace.
        """
        out: list[tuple[int, Span]] = []

        def descend(span: Span, depth: int) -> None:
            out.append((depth, span))
            for child in self.children_of(span.span_id):
                descend(child, depth + 1)

        for root in sorted(self.roots, key=_order):
            descend(root, 0)
        for orphan in sorted(self.orphans, key=_order):
            descend(orphan, 0)
        return tuple(out)

    def render(self) -> str:
        """The indented tree, which is the debugging surface both sources describe."""
        lines = []
        for depth, span in self.walk():
            mark = "!" if span.failed else " "
            lines.append(f"{'  ' * depth}{mark} {span.name}  {span.duration_ms:.1f}ms")
        return "\n".join(lines)

    def named(self, name: str) -> tuple[Span, ...]:
        """Every span with this exact name, in start order."""
        return tuple(sorted((s for s in self.spans if s.name == name), key=_order))

    def of_category(self, category: str) -> tuple[Span, ...]:
        """Every span in this category, in start order."""
        return tuple(sorted((s for s in self.spans if s.category == category), key=_order))

    @property
    def failed(self) -> tuple[Span, ...]:
        """Every span carrying an error status."""
        return tuple(sorted((s for s in self.spans if s.failed), key=_order))

    @property
    def duration_ms(self) -> float:
        """The root's wall clock, or zero when there is no single root."""
        roots = self.roots
        return roots[0].duration_ms if len(roots) == 1 else 0.0

    def to_json(self) -> dict[str, Any]:
        return {"trace_id": self.trace_id, "spans": [s.to_json() for s in self.spans]}


def _order(span: Span) -> tuple[int, str]:
    return (span.start_ns, span.span_id)


# --------------------------------------------------------------------------
# Shape
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Shape:
    """What a trace looks like before anybody reads its attributes.

    ``bryanyzhu`` names the failure -- *"flat pile of disconnected spans"* --
    and says to *"alarm on tree shape (orphan-span rate, one root per run)
    rather than span volume"*. This is that alarm, and it is six numbers.

    Attributes:
        spans: How many.
        roots: How many had no parent. One is correct.
        orphans: How many named a parent that is not here.
        depth: Deepest nesting, counting a root as one.
        categories: Distinct naming-convention prefixes present, sorted.
        unnamed: Span names that break the grammar, sorted and deduplicated.
    """

    spans: int
    roots: int
    orphans: int
    depth: int
    categories: tuple[str, ...] = ()
    unnamed: tuple[str, ...] = ()

    @property
    def orphan_rate(self) -> float:
        return 0.0 if self.spans == 0 else self.orphans / self.spans

    @property
    def connected(self) -> bool:
        """Exactly one root and nothing orphaned."""
        return self.roots == 1 and self.orphans == 0

    def describe(self) -> str:
        state = "connected" if self.connected else "FRAGMENTED"
        return (
            f"{self.spans} spans, {self.roots} root(s), {self.orphans} orphan(s), "
            f"depth {self.depth} -- {state}"
        )


def shape(trace: Trace, *, categories: Sequence[str] = CATEGORIES) -> Shape:
    """Measure a trace's tree before trusting anything inside it."""
    depth = max((d for d, _ in trace.walk()), default=-1) + 1
    return Shape(
        spans=len(trace.spans),
        roots=len(trace.roots),
        orphans=len(trace.orphans),
        depth=depth,
        categories=tuple(sorted({s.category for s in trace.spans if s.category})),
        unnamed=tuple(
            sorted(set(well_named((s.name for s in trace.spans), categories=categories)))
        ),
    )


# --------------------------------------------------------------------------
# Timing
# --------------------------------------------------------------------------


def _union_ms(intervals: Sequence[tuple[int, int]]) -> float:
    """Milliseconds covered by the union of half-open intervals."""
    if not intervals:
        return 0.0
    merged: list[list[int]] = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return sum(end - start for start, end in merged) / 1_000_000


@dataclass(frozen=True, slots=True)
class Timing:
    """Where a run's wall clock went, and how much of it nobody instrumented.

    Two subtractions on the same three numbers, and they answer different
    questions:

    * ``unattributed_ms`` is the root's duration minus the **union** of its
      children's intervals -- time inside the run that no child span covers.
      Prompt assembly, retrieval post-processing, the harness's own overhead,
      a queue wait. It is the part of a latency budget nobody can optimise
      because nobody has measured it.
    * ``overlap_ms`` is the **sum** of the children minus that same union --
      time two children were running at once. A trace with concurrency in it
      has a sum larger than its root, which reads as an arithmetic error to
      anybody adding up a span list, and is why the union is the right
      denominator.

    Both are zero on a sequential, fully instrumented run, which is exactly why
    neither is worth asserting and both are worth computing.

    Attributes:
        root_ms: The root span's wall clock.
        children_ms: The sum of the direct children's durations.
        covered_ms: The union of their intervals.
        unattributed_ms: ``root_ms - covered_ms``, floored at zero.
        overlap_ms: ``children_ms - covered_ms``, floored at zero.
    """

    root_ms: float
    children_ms: float
    covered_ms: float
    unattributed_ms: float
    overlap_ms: float

    @property
    def concurrent(self) -> bool:
        """Whether any two children ran at the same time."""
        return self.overlap_ms > 0.0

    @property
    def attributed(self) -> float:
        """Share of the root's wall clock some child accounts for."""
        return 1.0 if self.root_ms <= 0 else min(1.0, self.covered_ms / self.root_ms)


def timing(trace: Trace, *, span_id: str = "") -> Timing:
    """Attribute one span's wall clock to its direct children.

    Direct children rather than every descendant: a grandchild's time is inside
    its parent's already, and summing the whole subtree double-counts every
    level. Defaults to the sole root, and raises when there is not exactly one,
    because attributing a fragmented trace produces a number that looks fine.
    """
    if span_id:
        parent = trace.by_id.get(span_id)
        if parent is None:
            raise ConfigError(f"no span {span_id!r} in trace {trace.trace_id!r}")
    else:
        roots = trace.roots
        if len(roots) != 1:
            raise ConfigError(
                f"trace {trace.trace_id!r} has {len(roots)} roots; name a span_id, or fix "
                "the context propagation first -- a timing budget over a fragmented "
                "trace attributes one run's clock to another run's spans."
            )
        parent = roots[0]
    children = trace.children_of(parent.span_id)
    covered = _union_ms([(c.start_ns, c.end_ns) for c in children])
    total = sum(c.duration_ms for c in children)
    return Timing(
        root_ms=parent.duration_ms,
        children_ms=total,
        covered_ms=covered,
        unattributed_ms=max(0.0, parent.duration_ms - covered),
        overlap_ms=max(0.0, total - covered),
    )


# --------------------------------------------------------------------------
# The conventions
# --------------------------------------------------------------------------

CONVENTION_VERSION = "0.65b0"
"""The ``opentelemetry-semantic-conventions`` release :data:`GEN_AI` was read at.

A claim about a convention is a claim about a version of it, which is the rule
:class:`fsllm.contract.Surface` carries for a runtime and
:class:`fsllm.mcp.Envelope` carries for a protocol revision. Here it matters
more than usual: at this release **all sixty** ``gen_ai.*`` attributes are
marked deprecated and moved to a separate repository, and none of them has ever
had a stable home -- they live under ``opentelemetry.semconv._incubating``, a
private path, which is the semantic-conventions project saying *expect renames*
in the only way a package can.
"""

GEN_AI: Mapping[str, str] = MappingProxyType(
    {
        "operation": "gen_ai.operation.name",
        "provider": "gen_ai.provider.name",
        "request_model": "gen_ai.request.model",
        "response_model": "gen_ai.response.model",
        "input_tokens": "gen_ai.usage.input_tokens",
        "output_tokens": "gen_ai.usage.output_tokens",
        "cache_read_tokens": "gen_ai.usage.cache_read.input_tokens",
        "cache_write_tokens": "gen_ai.usage.cache_creation.input_tokens",
        "finish_reasons": "gen_ai.response.finish_reasons",
        "tool_name": "gen_ai.tool.name",
        "tool_arguments": "gen_ai.tool.call.arguments",
        "tool_result": "gen_ai.tool.call.result",
        "input_messages": "gen_ai.input.messages",
        "output_messages": "gen_ai.output.messages",
        "conversation": "gen_ai.conversation.id",
    }
)
"""The published attribute names, read from the package rather than from a blog.

Fifteen of the sixty, chosen because they are the ones an agent loop can fill.
The two cache entries are the reason this table exists as data: Part 05
measured that a cache which writes every request and reads none costs 25% more
than not caching, Part 13 priced an unstable prefix at 1.24x, and Part 22 found
a possible hit rate of 0.853 realising as exactly 0.000 -- so
``cache_read.input_tokens`` is the single attribute that turns *"a hit rate is
not a saving"* from an argument into a dashboard. It is also the one the
audited chapter misspells. See :data:`QUOTED`.
"""

QUOTED: Mapping[str, str] = MappingProxyType(
    {
        "cache_read_tokens": "gen_ai.usage.cache_read_input_tokens",
        "cache_write_tokens": "gen_ai.usage.cache_creation_input_tokens",
    }
)
"""How ``bryanyzhu/agentic-ai-system-course`` spells two of them, in a table and again in code.

Underscore where the convention has a dot. An OpenTelemetry attribute key is a
free-form string: nothing validates it, nothing warns, the span exports cleanly
and the backend renders a field it has no idea about beside the ones it does.
The chapter that quotes them calls cache hit ratio *"critical -- every agent
from day one"* and *"too cheap to skip"*.

This is Part 25's rule one layer down. There, an assertion key nobody parsed was
an assertion that passed; here, an attribute nobody recognises is a metric that
reads zero forever. :func:`misspelled` is the check and it needs the published
list, which is why :data:`GEN_AI` is data.
"""


def misspelled(
    quoted: Mapping[str, str] = QUOTED, published: Mapping[str, str] = GEN_AI
) -> tuple[tuple[str, str, str], ...]:
    """``(field, what was written, what the convention says)`` for every mismatch.

    Both mappings are arguments so this can be pointed at your own attribute
    table against a convention release you pin, which is the only form of the
    check that keeps working. A field the published mapping does not mention at
    all is not a misspelling and is not reported -- that is a custom attribute,
    and :func:`slots` is where those are counted.
    """
    out: list[tuple[str, str, str]] = []
    for field_name, written in quoted.items():
        official = published.get(field_name)
        if official is not None and official != written:
            out.append((field_name, written, official))
    return tuple(out)


@dataclass(frozen=True, slots=True)
class Slot:
    """Where one of Part 13's nine run fields lives in a span tree.

    Attributes:
        field: One of :data:`fsllm.contract.RECORD_FIELDS`.
        source: ``"attribute"`` when a published ``gen_ai.*`` name carries it,
            ``"tree"`` when it is recoverable by counting or comparing spans,
            ``"custom"`` when it needs your own namespace, and ``"none"`` when
            nothing in a trace can produce it.
        attribute: The published name, when there is one.
        needs: What a ``"tree"`` answer depends on. The interesting entries are
            the two that depend on the tool arguments still being present,
            because that is exactly what every redaction rule removes.
    """

    field: str
    source: Literal["attribute", "tree", "custom", "none"]
    attribute: str = ""
    needs: str = ""

    @property
    def standard(self) -> bool:
        """Whether a backend renders this without being told how."""
        return self.source == "attribute"


def slots(*, redacted: bool = False) -> tuple[Slot, ...]:
    """Which of Part 13's nine numbers survive the move into a span tree.

    Part 16 asked this of a graph checkpoint and found seven of nine had no
    source at all. Part 17 asked it of five agent runtimes. Part 20 asked it of
    a process boundary. This is the sixth costume, and the answer has a shape
    the others did not: three fields are carried by a published attribute, four
    are **recoverable from the tree** rather than stored, and two of those four
    stop being recoverable the moment you apply the redaction rule the same
    documents give you.

    Args:
        redacted: Whether tool arguments have been removed from the spans. With
            ``True``, ``repeats`` and the argument half of ``tool_calls`` move
            from ``"tree"`` to ``"none"``.

    Returns:
        One :class:`Slot` per field of :data:`fsllm.contract.RECORD_FIELDS`, in
        that order, so the table reads beside Parts 16, 17 and 20's.
    """
    table: dict[str, Slot] = {
        "answer": Slot("answer", "attribute", GEN_AI["output_messages"]),
        "steps": Slot(
            "steps",
            "tree",
            needs="one span per model call, which is the convention's own shape",
        ),
        "stop": Slot(
            "stop",
            "attribute",
            GEN_AI["finish_reasons"],
            needs=(
                "a provider finish reason, which has no value for stuck, governed, "
                "budget or tool_errors -- so the slot exists and is narrower than "
                "the field"
            ),
        ),
        "usage": Slot("usage", "attribute", GEN_AI["input_tokens"]),
        "cost_usd": Slot(
            "cost_usd",
            "custom",
            needs="there is no cost attribute anywhere in the gen_ai namespace",
        ),
        "tool_calls": Slot("tool_calls", "tree", needs="counting spans in the tool category"),
        "tool_errors": Slot(
            "tool_errors",
            "tree",
            needs="a tool span whose status was set to error, which nothing sets on its own",
        ),
        "parse_errors": Slot(
            "parse_errors",
            "none",
            needs="a model reply the loop could not read produces no span at all",
        ),
        "repeats": Slot(
            "repeats",
            "tree",
            needs=f"comparing {GEN_AI['tool_arguments']} across tool spans",
        ),
    }
    if redacted:
        table["repeats"] = Slot(
            "repeats",
            "none",
            needs="the arguments it compares were removed at the trace boundary",
        )
        table["tool_calls"] = Slot(
            "tool_calls",
            "tree",
            needs="counting spans still works; telling two identical calls apart does not",
        )
    return tuple(table[name] for name in RECORD_FIELDS)


# --------------------------------------------------------------------------
# The bridge from a run
# --------------------------------------------------------------------------


def from_agent_run(
    run: AgentRun,
    *,
    trace_id: str,
    start_ns: int = 0,
    step_ms: float = 40.0,
    tool_ms: float = 0.0,
) -> Trace:
    """Turn one of this repository's runs into a span tree.

    **The tree is two levels deep by construction and that is not a
    simplification.** :class:`~fsllm.agent.AgentRun` is a tuple of steps, each
    holding a tuple of results; there is no record anywhere in it of which tool
    result changed which later claim, so no instrumentation can emit that edge.
    Parent and child here mean *"happened during"* and nothing more. Every
    audited source describes the tree as *"the debugging surface"* and every one
    of them is describing a structure that answers where and when.

    Timings are synthesised when the run does not carry them --
    :attr:`fsllm.agent.ToolResult.elapsed_s` is real and a model call's wall
    clock is not recorded anywhere, so ``step_ms`` stands in and is declared
    rather than invented silently. A run whose spans were timed by a clock has
    ``start_ns`` and real durations; this bridge exists so a *recorded* run can
    be looked at as a tree, not so a synthetic duration can be reported as
    latency.

    Args:
        run: What the loop produced.
        trace_id: Identifier for the whole tree.
        start_ns: Wall clock for the root's start.
        step_ms: Stand-in duration for one model call.
        tool_ms: Stand-in duration for a tool whose ``elapsed_s`` is zero.
    """
    spans: list[Span] = []
    clock = start_ns
    root_id = f"{trace_id}-root"
    for index, step in enumerate(run.steps):
        step_id = f"{trace_id}-s{index}"
        step_start = clock
        model_span = Span(
            span_id=f"{step_id}-m",
            name="model.call",
            trace_id=trace_id,
            parent_id=step_id,
            start_ns=clock,
            end_ns=clock + int(step_ms * 1_000_000),
            attributes={
                GEN_AI["operation"]: "chat",
                GEN_AI["input_tokens"]: step.usage.input_tokens,
                GEN_AI["output_tokens"]: step.usage.output_tokens,
                f"{AGENT}.step": index,
                f"{AGENT}.cost_usd": round(step.cost_usd, 6),
            },
            status="error" if step.parse_error else "unset",
            message=step.parse_error,
        )
        clock = model_span.end_ns
        children: list[Span] = [model_span]
        for position, result in enumerate(step.results):
            span_ms = result.elapsed_s * 1000 if result.elapsed_s else tool_ms
            tool_span = Span(
                span_id=f"{step_id}-t{position}",
                name=f"tool.{result.name}",
                trace_id=trace_id,
                parent_id=step_id,
                start_ns=clock,
                end_ns=clock + int(span_ms * 1_000_000),
                attributes={
                    GEN_AI["tool_name"]: result.name,
                    GEN_AI["tool_arguments"]: json.dumps(dict(result.arguments), sort_keys=True),
                    GEN_AI["tool_result"]: result.content,
                    f"{AGENT}.tool.truncated": result.truncated,
                },
                status="error" if not result.ok else "unset",
                message=result.error or "",
            )
            clock = tool_span.end_ns
            children.append(tool_span)
        spans.append(
            Span(
                span_id=step_id,
                name="agent.step",
                trace_id=trace_id,
                parent_id=root_id,
                start_ns=step_start,
                end_ns=clock,
                attributes={f"{AGENT}.step": index},
            )
        )
        spans.extend(children)
    root = Span(
        span_id=root_id,
        name="agent.run",
        trace_id=trace_id,
        parent_id="",
        start_ns=start_ns,
        end_ns=max(clock, start_ns),
        attributes={
            f"{AGENT}.question": run.question,
            f"{AGENT}.answer": run.answer,
            f"{AGENT}.stop": run.stop,
            f"{AGENT}.steps": len(run.steps),
            f"{AGENT}.cost_usd": round(run.cost_usd, 6),
            f"{AGENT}.prefix_sha": run.prefix_sha,
            f"{AGENT}.dialect": run.dialect,
            GEN_AI["input_tokens"]: run.usage.input_tokens,
            GEN_AI["output_tokens"]: run.usage.output_tokens,
        },
        status="unset" if run.answered else "error",
        message="" if run.answered else str(run.detail),
    )
    return Trace(trace_id=trace_id, spans=(root, *spans))


# --------------------------------------------------------------------------
# Cardinality
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Cardinality:
    """How many distinct values one key took across a corpus of traces.

    Attributes:
        key: The attribute key, or ``"<span name>"`` for the name itself.
        distinct: Distinct values seen.
        traces: How many traces were read.
        present_in: How many traces carried the key at all.
        shared: Distinct values that appeared in **more than one** trace. This
            is the column that makes the test work, and getting it wrong is the
            first thing that happens: a ratio of distinct values to traces calls
            a two-name corpus over two traces unbounded, because two names over
            two traces is a ratio of one.
    """

    key: str
    distinct: int
    traces: int
    present_in: int
    shared: int = 0

    @property
    def per_trace(self) -> float:
        return 0.0 if self.present_in == 0 else self.distinct / self.present_in

    @property
    def unbounded(self) -> bool:
        """Whether no value was ever seen in two traces.

        A lower-bound test and nothing more: it cannot see a key that is
        unbounded in production and happens to repeat inside a small corpus,
        which is the honest limit of measuring cardinality on a fixture rather
        than on a month of traffic. What it *can* see is the shape the published
        warning is about -- an identifier that is new every run, wherever it was
        put.
        """
        return self.present_in >= 2 and self.shared == 0


def cardinality(traces: Sequence[Trace]) -> tuple[Cardinality, ...]:
    """Distinct values per attribute key, plus the span name, across a corpus.

    The rule both published tables state -- *"keep span names low-cardinality,
    put high-cardinality information in attributes"* -- is a rule about **where**
    a value goes, so this reports every key including the ones that are supposed
    to be unbounded. An unbounded span **name** is the cardinality explosion; an
    unbounded ``run_id`` **attribute** is correct and is the point of the field.
    :func:`unbounded` is the list; deciding which entries are a defect needs the
    destination, which is why nothing here calls anything a violation.
    """
    seen: dict[str, dict[str, set[str]]] = {}
    for trace in traces:
        for span in trace.spans:
            rows = [("<span name>", span.name)]
            rows += [
                (key, json.dumps(value, sort_keys=True, default=str))
                for key, value in span.attributes.items()
            ]
            for key, value in rows:
                seen.setdefault(key, {}).setdefault(value, set()).add(trace.trace_id)
    return tuple(
        Cardinality(
            key=key,
            distinct=len(values),
            traces=len(traces),
            present_in=len({t for owners in values.values() for t in owners}),
            shared=sum(1 for owners in values.values() if len(owners) > 1),
        )
        for key, values in sorted(seen.items())
    )


def unbounded(traces: Sequence[Trace]) -> tuple[str, ...]:
    """Keys whose distinct count keeps pace with the trace count, sorted."""
    return tuple(row.key for row in cardinality(traces) if row.unbounded)


# --------------------------------------------------------------------------
# Redaction
# --------------------------------------------------------------------------

CANARY = "sk-canary-"
"""Prefix for the secret a redaction test plants.

``bryanyzhu``'s own remedy for a leak is *"prove it with a continuously-run
canary secret"*, which is right and is not implemented anywhere in the pool.
Part 24 used the same construction for benchmark contamination. A canary is the
only leak test that keeps working, because it does not need a list of the shapes
a secret can take.
"""

REDACTED = "[REDACTED]"

_PLACES = ("attributes", "events", "message", "name")
"""Every place inside a span a string can be."""


@dataclass(frozen=True, slots=True)
class Leak:
    """One place a secret reached.

    Attributes:
        span_id: Which span.
        span_name: Its name, so the report reads without a lookup.
        place: One of ``attributes``, ``events``, ``message``, ``name``.
        key: The attribute or event key, when there is one.
    """

    span_id: str
    span_name: str
    place: str
    key: str = ""


@dataclass(frozen=True, slots=True)
class Reach:
    """How far one secret got, counted by place rather than by span.

    Attributes:
        secret: What was looked for.
        leaks: Every hit, in span order.
        places: Distinct places, sorted.
        spans: How many distinct spans carried it.
    """

    secret: str
    leaks: tuple[Leak, ...] = ()
    places: tuple[str, ...] = ()
    spans: int = 0

    @property
    def clean(self) -> bool:
        return not self.leaks

    def describe(self) -> str:
        if self.clean:
            return f"{self.secret!r}: clean"
        return (
            f"{self.secret!r}: {len(self.leaks)} hit(s) across {self.spans} span(s), "
            f"places {', '.join(self.places)}"
        )


def _contains(value: Any, secret: str) -> bool:
    if isinstance(value, str):
        return secret in value
    return secret in json.dumps(value, sort_keys=True, default=str)


def leaks(trace: Trace, secret: str) -> tuple[Leak, ...]:
    """Every place in a trace a secret appears, in span order.

    Four places, and a redactor that walks only the first is the one everybody
    writes: an exception message set with an error status, the attributes of a
    span **event**, and a span *name* built by interpolating something are all
    outside an ``attributes`` loop. The interesting result is not that a secret
    leaks -- it is how many places one leak becomes, because a tool argument is
    copied into the tool's own span, into whatever the tool said back, and into
    the next model call's input messages, so redacting where you put it is not
    redacting it.
    """
    out: list[Leak] = []
    for span in sorted(trace.spans, key=_order):
        if secret in span.name:
            out.append(Leak(span.span_id, span.name, "name"))
        for key, value in sorted(span.attributes.items()):
            if _contains(value, secret):
                out.append(Leak(span.span_id, span.name, "attributes", key))
        for event in span.events:
            for key, value in sorted(event.attributes.items()):
                if _contains(value, secret):
                    out.append(Leak(span.span_id, span.name, "events", f"{event.name}.{key}"))
        if secret in span.message:
            out.append(Leak(span.span_id, span.name, "message"))
    return tuple(out)


def reach(trace: Trace, secret: str) -> Reach:
    """:func:`leaks`, summarised."""
    found = leaks(trace, secret)
    return Reach(
        secret=secret,
        leaks=found,
        places=tuple(sorted({leak.place for leak in found})),
        spans=len({leak.span_id for leak in found}),
    )


def _scrub(value: Any, pattern: re.Pattern[str]) -> Any:
    if isinstance(value, str):
        return pattern.sub(REDACTED, value)
    if isinstance(value, Mapping):
        return {k: _scrub(v, pattern) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_scrub(v, pattern) for v in value]
    return value


def redact(
    trace: Trace,
    *,
    pattern: str | re.Pattern[str] = rf"{CANARY}[A-Za-z0-9]+",
    drop: Sequence[str] = (),
    places: Sequence[str] = _PLACES,
) -> Trace:
    """Remove matching text everywhere in a trace, and optionally drop keys outright.

    Args:
        trace: What to clean.
        pattern: What a secret looks like. Defaults to the canary.
        drop: Attribute keys to remove entirely -- the published rule's
            *"record token counts, never the full text"*. Dropping
            :data:`GEN_AI`\\ ``["tool_arguments"]`` is the one that costs
            something: :func:`slots` reports ``repeats`` moving from ``"tree"``
            to ``"none"``, and Part 25's ``args_match`` has nothing left to
            match. The trace you are allowed to keep is not the trace the
            assertion runner needs.
        places: Which of ``attributes``, ``events``, ``message``, ``name`` to
            clean. The default is all four, and passing a subset is how you
            measure what a partial redactor misses.
    """
    compiled = re.compile(pattern) if isinstance(pattern, str) else pattern
    dropped = set(drop)
    chosen = set(places)
    out: list[Span] = []
    for span in trace.spans:
        attributes = {k: v for k, v in span.attributes.items() if k not in dropped}
        if "attributes" in chosen:
            attributes = {k: _scrub(v, compiled) for k, v in attributes.items()}
        events = span.events
        if "events" in chosen:
            events = tuple(
                Event(
                    name=e.name,
                    time_ns=e.time_ns,
                    attributes={k: _scrub(v, compiled) for k, v in e.attributes.items()},
                )
                for e in span.events
            )
        message = compiled.sub(REDACTED, span.message) if "message" in chosen else span.message
        name = compiled.sub(REDACTED, span.name) if "name" in chosen else span.name
        out.append(
            Span(
                span_id=span.span_id,
                name=name,
                trace_id=span.trace_id,
                parent_id=span.parent_id,
                start_ns=span.start_ns,
                end_ns=span.end_ns,
                attributes=attributes,
                events=events,
                status=span.status,
                message=message,
            )
        )
    return Trace(trace_id=trace.trace_id, spans=tuple(out))


# --------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------


@runtime_checkable
class Sampler(Protocol):
    """A policy deciding which traces are kept.

    ``name`` is a property rather than an attribute for the reason Part 21
    recorded and Part 25 hit from the caller's side: a ``Protocol`` declaring
    ``name: str`` demands a *settable* attribute, which every frozen dataclass
    below fails, and the error surfaces only where an implementation is passed
    as the protocol.
    """

    @property
    def name(self) -> str: ...

    def keeps(self, trace: Trace) -> bool: ...


@dataclass(frozen=True, slots=True)
class AlwaysOn:
    """Keep everything. The control, and the only policy that cannot miss."""

    @property
    def name(self) -> str:
        return "always-on"

    def keeps(self, trace: Trace) -> bool:
        return True


@dataclass(frozen=True, slots=True)
class Never:
    """Keep nothing. The other control, and the one that exposes a metric that cannot fall."""

    @property
    def name(self) -> str:
        return "never"

    def keeps(self, trace: Trace) -> bool:
        return False


@dataclass(frozen=True, slots=True)
class HeadBased:
    """Decide at trace start from a hash of the id.

    Deterministic on purpose: the published advice is to hash the id so that a
    session's runs are all kept or all dropped, which is what stops a sampled
    corpus from containing half a conversation. It is also what makes retention
    reproducible here.
    """

    rate: float = 0.10

    @property
    def name(self) -> str:
        return f"head-{self.rate:.2f}"

    def keeps(self, trace: Trace) -> bool:
        if self.rate >= 1.0:
            return True
        if self.rate <= 0.0:
            return False
        digest = hashlib.sha256(trace.trace_id.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big") / 2**64 < self.rate


@dataclass(frozen=True, slots=True)
class OnError:
    """Keep a trace if any span in it failed.

    The tail-based policy every source recommends, and it needs the whole tree
    buffered before the decision -- which needs every span of one trace to reach
    the same collector instance. Part 20 found the same requirement wearing
    different clothes: without a session there is no sticky routing, so two
    instances behind a load balancer see half a tree each and neither sees an
    error that happened in the other half.
    """

    @property
    def name(self) -> str:
        return "on-error"

    def keeps(self, trace: Trace) -> bool:
        return bool(trace.failed)


@dataclass(frozen=True, slots=True)
class CostTail:
    """Keep a trace whose recorded cost crosses a threshold.

    Reads the custom attribute, because :func:`slots` reports that cost has no
    published one.
    """

    threshold_usd: float = 0.10
    key: str = f"{AGENT}.cost_usd"

    @property
    def name(self) -> str:
        return f"cost>{self.threshold_usd:g}"

    def keeps(self, trace: Trace) -> bool:
        return any(float(s.get(self.key, 0.0) or 0.0) > self.threshold_usd for s in trace.spans)


@dataclass(frozen=True, slots=True)
class AnyOf:
    """Union of several policies, which is how every published recipe is written."""

    samplers: tuple[Sampler, ...]

    @property
    def name(self) -> str:
        return "any-of(" + ", ".join(s.name for s in self.samplers) + ")"

    def keeps(self, trace: Trace) -> bool:
        return any(s.keeps(trace) for s in self.samplers)


@dataclass(frozen=True, slots=True)
class Retention:
    """What one sampling policy kept, and what it kept of the traces you needed.

    Attributes:
        sampler: Its name.
        traces: How many were offered.
        kept: How many survived.
        interesting: How many of the offered traces were the ones worth keeping.
        interesting_kept: How many of those survived.
    """

    sampler: str
    traces: int
    kept: int
    interesting: int
    interesting_kept: int

    @property
    def rate(self) -> float:
        return 0.0 if self.traces == 0 else self.kept / self.traces

    @property
    def recall(self) -> float:
        """Share of the traces worth keeping that the policy kept."""
        return 0.0 if self.interesting == 0 else self.interesting_kept / self.interesting

    def describe(self) -> str:
        return (
            f"{self.sampler}: kept {self.kept}/{self.traces} ({self.rate:.3f}), "
            f"of the {self.interesting} that mattered {self.interesting_kept} "
            f"({self.recall:.3f})"
        )


def retained(
    sampler: Sampler, traces: Sequence[Trace], *, interesting: Iterable[str] = ()
) -> Retention:
    """Score a sampling policy against the traces you would have wanted.

    ``interesting`` is a set of trace ids and is an **argument**, because what
    makes a trace worth keeping is not a property of the trace -- it is the
    label somebody attached after reading the answer. Every graded check in this
    curriculum takes its facts as arguments for the same reason; here it is
    load-bearing rather than housekeeping, since a policy that could read the
    label would not be a sampling policy, it would be the answer.
    """
    wanted = set(interesting)
    kept = [t for t in traces if sampler.keeps(t)]
    return Retention(
        sampler=sampler.name,
        traces=len(traces),
        kept=len(kept),
        interesting=sum(1 for t in traces if t.trace_id in wanted),
        interesting_kept=sum(1 for t in kept if t.trace_id in wanted),
    )


# --------------------------------------------------------------------------
# The wire
# --------------------------------------------------------------------------

_STATUS_CODE: Mapping[Status, str] = MappingProxyType(
    {"unset": "STATUS_CODE_UNSET", "ok": "STATUS_CODE_OK", "error": "STATUS_CODE_ERROR"}
)
_STATUS_BACK: Mapping[str, Status] = MappingProxyType({v: k for k, v in _STATUS_CODE.items()})


def _any_value(value: Any) -> dict[str, Any]:
    """One attribute value in OTLP's tagged-union encoding.

    ``bool`` before ``int`` on purpose: ``True`` is an ``int`` in Python and
    would otherwise cross the wire as ``1``, which is a different type on the
    other side and is the sort of thing that only shows up in a backend's filter
    six weeks later.
    """
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    if isinstance(value, str):
        return {"stringValue": value}
    if isinstance(value, (list, tuple)):
        return {"arrayValue": {"values": [_any_value(v) for v in value]}}
    return {"stringValue": json.dumps(value, sort_keys=True, default=str)}


def _from_any_value(payload: Mapping[str, Any]) -> Any:
    if "boolValue" in payload:
        return bool(payload["boolValue"])
    if "intValue" in payload:
        return int(payload["intValue"])
    if "doubleValue" in payload:
        return float(payload["doubleValue"])
    if "stringValue" in payload:
        return str(payload["stringValue"])
    if "arrayValue" in payload:
        return [_from_any_value(v) for v in payload["arrayValue"].get("values", ())]
    return None


def _kv(attributes: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [{"key": k, "value": _any_value(v)} for k, v in attributes.items()]


def _unkv(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    return {str(r["key"]): _from_any_value(r.get("value", {})) for r in rows}


def _hex(value: str, width: int) -> str:
    """A span or trace id as OTLP/JSON wants it: lowercase hex, fixed width.

    An arbitrary identifier is hashed rather than rejected, because the ids in a
    recorded trace from somebody else's harness are strings and the alternative
    is refusing to export anything that did not come from us.
    """
    cleaned = value.lower()
    if len(cleaned) == width and all(c in "0123456789abcdef" for c in cleaned):
        return cleaned
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:width]


def to_otlp(
    traces: Sequence[Trace],
    *,
    service_name: str = "fsllm",
    scope_name: str = "fsllm.trace",
    resource: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Encode traces as OTLP/JSON.

    **OTLP/JSON is not the standard Protobuf JSON mapping**, and the one place
    it diverges is the one every hand-rolled exporter gets wrong: the
    specification says the ``traceId`` and ``spanId`` byte arrays are
    *"represented as case-insensitive hex-encoded strings; they are not
    base64-encoded as is defined in the standard Protobuf JSON Mapping"*. Run
    the reference SDK's own encoder through ``MessageToDict`` -- the obvious way
    to get JSON out of the Python SDK, which ships no JSON exporter -- and every
    id comes out base64. It is accepted by nothing. :func:`is_otlp_json` is the
    check.

    Timestamps are strings because they are ``fixed64`` in the protobuf and
    proto3 JSON renders 64-bit integers as strings. A receiver that parses them
    as JSON numbers loses nanosecond precision above 2^53, which is every
    timestamp after 1970 plus about 104 days.
    """
    attributes = dict(resource or {})
    attributes.setdefault("service.name", service_name)
    spans: list[dict[str, Any]] = []
    for trace in traces:
        for span in trace.spans:
            row: dict[str, Any] = {
                "traceId": _hex(span.trace_id or trace.trace_id, 32),
                "spanId": _hex(span.span_id, 16),
                "name": span.name,
                "kind": "SPAN_KIND_INTERNAL",
                "startTimeUnixNano": str(span.start_ns),
                "endTimeUnixNano": str(span.end_ns),
                "attributes": _kv(span.attributes),
            }
            if span.parent_id:
                row["parentSpanId"] = _hex(span.parent_id, 16)
            if span.events:
                row["events"] = [
                    {
                        "name": e.name,
                        "timeUnixNano": str(e.time_ns),
                        "attributes": _kv(e.attributes),
                    }
                    for e in span.events
                ]
            status: dict[str, Any] = {}
            if span.status != "unset":
                status["code"] = _STATUS_CODE[span.status]
            if span.message:
                status["message"] = span.message
            row["status"] = status
            spans.append(row)
    return {
        "resourceSpans": [
            {
                "resource": {"attributes": _kv(attributes)},
                "scopeSpans": [{"scope": {"name": scope_name}, "spans": spans}],
            }
        ]
    }


_HEX32 = re.compile(r"^[0-9a-f]{32}$")
_HEX16 = re.compile(r"^[0-9a-f]{16}$")


def is_otlp_json(payload: Mapping[str, Any]) -> bool:
    """Whether every id in the payload is hex rather than base64.

    The one-line check that separates OTLP/JSON from what the protobuf JSON
    mapping produces. Returns ``True`` for a payload with no spans in it, which
    is correct and is worth saying out loud: an empty export is well-formed, and
    a checker that reports it as valid is not being generous, it is being
    accurate about a payload that will teach you nothing.
    """
    for resource_spans in payload.get("resourceSpans", ()):
        for scope_spans in resource_spans.get("scopeSpans", ()):
            for span in scope_spans.get("spans", ()):
                if not _HEX32.match(str(span.get("traceId", ""))):
                    return False
                if not _HEX16.match(str(span.get("spanId", ""))):
                    return False
                parent = str(span.get("parentSpanId", ""))
                if parent and not _HEX16.match(parent):
                    return False
    return True


def from_otlp(payload: Mapping[str, Any]) -> tuple[Trace, ...]:
    """Decode OTLP/JSON back into traces, grouped by trace id and sorted by start."""
    by_trace: dict[str, list[Span]] = {}
    for resource_spans in payload.get("resourceSpans", ()):
        for scope_spans in resource_spans.get("scopeSpans", ()):
            for row in scope_spans.get("spans", ()):
                trace_id = str(row.get("traceId", ""))
                status_row = row.get("status", {}) or {}
                code = str(status_row.get("code", "STATUS_CODE_UNSET"))
                span = Span(
                    span_id=str(row.get("spanId", "")),
                    name=str(row.get("name", "")),
                    trace_id=trace_id,
                    parent_id=str(row.get("parentSpanId", "")),
                    start_ns=int(row.get("startTimeUnixNano", 0)),
                    end_ns=int(row.get("endTimeUnixNano", 0)),
                    attributes=_unkv(row.get("attributes", ())),
                    events=tuple(
                        Event(
                            name=str(e.get("name", "")),
                            time_ns=int(e.get("timeUnixNano", 0)),
                            attributes=_unkv(e.get("attributes", ())),
                        )
                        for e in row.get("events", ())
                    ),
                    status=_STATUS_BACK.get(code, "unset"),
                    message=str(status_row.get("message", "")),
                )
                by_trace.setdefault(trace_id, []).append(span)
    return tuple(
        Trace(trace_id=trace_id, spans=tuple(sorted(spans, key=_order)))
        for trace_id, spans in sorted(by_trace.items())
    )


def round_trip(trace: Trace) -> Trace:
    """Encode one trace and decode it back."""
    out = from_otlp(to_otlp([trace]))
    return out[0] if out else Trace(trace_id=trace.trace_id)


def dropped_over_wire(trace: Trace) -> tuple[str, ...]:
    """What a round trip through OTLP/JSON changed, as readable lines.

    Part 20 established the control this belongs to: a boundary needs three
    names, and the wire is only the middle one. Establishing that the wire keeps
    everything is what makes it possible to say that the *instrumentation*
    dropped something -- without it, *"OTLP lost my attribute"* and *"my
    exporter never set it"* are the same sentence.

    **Identifiers are compared after hex normalisation, because they do not
    survive and cannot.** An OTLP span id is eight bytes and a trace id is
    sixteen; anything else is hashed on the way out. So a run identifier that
    means something to you -- a ticket number, a tenant, a session -- belongs in
    an *attribute*, which is why both published tables carry ``run_id`` as one
    and neither relies on the trace id. Reporting the ids as "changed" would
    bury every real difference under one that is a property of the format.
    """
    back = round_trip(trace)
    mine = {_hex(s.span_id, 16): s for s in trace.spans}
    theirs = {s.span_id: s for s in back.spans}
    out: list[str] = []
    for span_id in sorted(set(mine) - set(theirs)):
        out.append(f"{span_id}: span dropped")
    for span_id in sorted(set(mine) & set(theirs)):
        a, b = mine[span_id], theirs[span_id]
        if a.name != b.name:
            out.append(f"{span_id}: name {a.name!r} -> {b.name!r}")
        if a.status != b.status:
            out.append(f"{span_id}: status {a.status} -> {b.status}")
        if a.message != b.message:
            out.append(f"{span_id}: message changed")
        for key in sorted(set(a.attributes) | set(b.attributes)):
            if key not in b.attributes:
                out.append(f"{span_id}: attribute {key!r} dropped")
            elif key not in a.attributes:
                out.append(f"{span_id}: attribute {key!r} invented")
            elif a.attributes[key] != b.attributes[key]:
                out.append(f"{span_id}: attribute {key!r} changed")
        if len(a.events) != len(b.events):
            out.append(f"{span_id}: events {len(a.events)} -> {len(b.events)}")
    return tuple(out)


def wire_survives(trace: Trace) -> bool:
    """Whether a round trip through OTLP/JSON changed nothing."""
    return not dropped_over_wire(trace)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


def load_traces(path: str | pathlib.Path) -> tuple[Trace, ...]:
    """Read a recorded trace file, refusing one that does not say where it came from.

    The rule since Part 10's ``rewrites.json``: every rate published about a
    fixture is a fact about that fixture, so the file declares itself.

    Raises:
        ConfigError: No ``source``, a duplicate trace id, or a span whose
            ``end_ns`` precedes its ``start_ns`` -- which produces a negative
            duration that a latency histogram renders as zero and a percentile
            renders as a fast request.
    """
    payload = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if not payload.get("source"):
        raise ConfigError(
            f"{path} declares no `source`. A recorded trace is either produced by "
            "executing a corpus or written by a person, and every number about it "
            "is a fact about which."
        )
    traces: list[Trace] = []
    seen: set[str] = set()
    for row in payload.get("traces", ()):
        trace_id = str(row["trace_id"])
        if trace_id in seen:
            raise ConfigError(f"{path} repeats trace id {trace_id!r}")
        seen.add(trace_id)
        spans = tuple(span_from_json(s) for s in row.get("spans", ()))
        for span in spans:
            if span.end_ns < span.start_ns:
                raise ConfigError(
                    f"{path}: span {span.span_id!r} ends before it starts. A negative "
                    "duration is not a slow request and not a fast one; it is a clock, "
                    "and a percentile over it is a number about nothing."
                )
        traces.append(Trace(trace_id=trace_id, spans=spans))
    return tuple(traces)


# --------------------------------------------------------------------------
# The reference SDK
# --------------------------------------------------------------------------


def available() -> bool:
    """Whether the OpenTelemetry SDK and its OTLP encoder are importable.

    An extra CI installs, never a dependency, lazily imported -- the third
    runtime admitted on exactly the reasoning that admitted ``langgraph`` and
    ``mcp``. Measured: ``opentelemetry-sdk`` plus
    ``opentelemetry-exporter-otlp-proto-http`` is 14 wheels and 8 MB with no
    inference runtime, which makes it the smallest of the three by a factor of
    four. Nothing in :mod:`fsllm.trace`'s own encoder, this part's exercise or
    its capstone consults it; it exists so :func:`conformance` is a check rather
    than a claim.
    """
    try:
        import opentelemetry.sdk.trace  # noqa: F401
        from opentelemetry.exporter.otlp.proto.common._internal.trace_encoder import (  # noqa: F401
            encode_spans,
        )
    except Exception:
        return False
    return True


def sdk_version() -> str:
    """The installed ``opentelemetry-sdk`` version, or ``""``."""
    from importlib.metadata import version

    try:
        return version("opentelemetry-sdk")
    except Exception:
        return ""


def semconv_version() -> str:
    """The installed ``opentelemetry-semantic-conventions`` version, or ``""``."""
    from importlib.metadata import version

    try:
        return version("opentelemetry-semantic-conventions")
    except Exception:
        return ""


@dataclass(frozen=True, slots=True)
class Observation:
    """What one encoder made of one span.

    Split deliberately into what a **receiver reads** and how the encoder wrote
    it. The two are not the same question, and conflating them makes a
    conformance table report a disagreement that is a property of protobuf
    rather than of either implementation: proto3's JSON mapping omits any field
    holding its default, so a span with no attributes has no ``attributes`` key
    and a span starting at Unix epoch has no ``startTimeUnixNano``. Both encoders
    are right; only one of them is terse. :attr:`fields` records that and
    :func:`conformance` reports it separately from a real difference.

    Attributes:
        implementation: ``"fsllm"`` for ours, ``"otel"`` for the reference SDK.
        version: What it was observed at.
        span: The span name, which is the join key.
        fields: Sorted top-level keys the encoder emitted. Encoding, not content.
        status: The status object, rendered as sorted JSON.
        attributes: Sorted ``key=json(value)`` pairs.
        events: Sorted ``name:key=json(value)`` triples.
        parented: Whether a ``parentSpanId`` was written.
        hex_ids: Whether the ids came out hex rather than base64.
    """

    implementation: str
    version: str
    span: str
    fields: tuple[str, ...] = ()
    status: str = "{}"
    attributes: tuple[str, ...] = ()
    events: tuple[str, ...] = ()
    parented: bool = False
    hex_ids: bool = True

    @property
    def content(self) -> tuple[Any, ...]:
        """Everything a receiver would read. The conformance key."""
        return (self.status, self.attributes, self.events, self.parented, self.hex_ids)

    def to_json(self) -> dict[str, Any]:
        return {
            "implementation": self.implementation,
            "version": self.version,
            "span": self.span,
            "fields": list(self.fields),
            "status": self.status,
            "attributes": list(self.attributes),
            "events": list(self.events),
            "parented": self.parented,
            "hex_ids": self.hex_ids,
        }


def _render(attributes: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(
        f"{k}={json.dumps(v, sort_keys=True, default=str)}" for k, v in sorted(attributes.items())
    )


def _observe_payload(
    payload: Mapping[str, Any], implementation: str, version: str
) -> tuple[Observation, ...]:
    hex_ids = is_otlp_json(payload)
    out: list[Observation] = []
    for resource_spans in payload.get("resourceSpans", ()):
        for scope_spans in resource_spans.get("scopeSpans", ()):
            for row in scope_spans.get("spans", ()):
                events: list[str] = []
                for event in row.get("events", ()):
                    name = str(event.get("name", ""))
                    events.extend(
                        f"{name}:{pair}" for pair in _render(_unkv(event.get("attributes", ())))
                    )
                out.append(
                    Observation(
                        implementation=implementation,
                        version=version,
                        span=str(row.get("name", "")),
                        fields=tuple(sorted(row)),
                        status=json.dumps(row.get("status", {}) or {}, sort_keys=True),
                        attributes=_render(_unkv(row.get("attributes", ()))),
                        events=tuple(sorted(events)),
                        parented=bool(row.get("parentSpanId")),
                        hex_ids=hex_ids,
                    )
                )
    return tuple(sorted(out, key=lambda o: o.span))


def observe(
    trace: Trace, *, implementation: str = "fsllm", repair_ids: bool = True
) -> tuple[Observation, ...]:
    """Encode one trace and record what the encoder produced.

    With ``implementation="otel"`` the same spans are rebuilt through the real
    SDK and encoded by its own ``encode_spans``, then rendered as JSON. That is
    the comparison: two encoders, one logical span set, published disagreements
    rather than a rate.

    Args:
        trace: What to encode.
        implementation: ``"fsllm"`` or ``"otel"``.
        repair_ids: Whether to convert the SDK path's base64 identifiers into
            the hex OTLP/JSON requires. Defaults to true because that is what a
            correct exporter does. Passing ``False`` is the **demonstration**:
            it is what you get by reaching for ``MessageToDict``, which is the
            obvious way to produce JSON from a library that ships no JSON
            exporter, and :func:`conformance` then reports every span as a
            disagreement on one field.

    Raises:
        ConfigError: ``implementation="otel"`` with the extra not installed.
    """
    if implementation == "fsllm":
        return _observe_payload(to_otlp([trace]), "fsllm", "stdlib")
    if implementation != "otel":
        raise ConfigError(f"unknown implementation {implementation!r}")
    if not available():
        raise ConfigError(
            "the opentelemetry extra is not installed; `uv sync --all-extras`, or "
            "read the recording instead"
        )
    return _observe_payload(_encode_with_sdk(trace, repair_ids=repair_ids), "otel", sdk_version())


def _encode_with_sdk(trace: Trace, *, repair_ids: bool = True) -> dict[str, Any]:
    """Rebuild a trace as real SDK spans and encode it with the SDK's own encoder.

    The SDK's exporters speak protobuf, not JSON, so the only way to compare two
    JSON encodings is to render the protobuf through ``MessageToDict`` -- which
    is where the base64 divergence comes from, and the reason this function
    repairs the ids before returning. The repair is the finding: a hand-rolled
    JSON exporter built the obvious way is wrong at exactly one field, and
    nothing in the SDK tells you.
    """
    from google.protobuf.json_format import MessageToDict
    from opentelemetry.exporter.otlp.proto.common._internal.trace_encoder import encode_spans
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import Event as SdkEvent
    from opentelemetry.sdk.trace import ReadableSpan
    from opentelemetry.sdk.util.instrumentation import InstrumentationScope
    from opentelemetry.trace import SpanContext, Status, StatusCode, TraceFlags

    codes = {"unset": StatusCode.UNSET, "ok": StatusCode.OK, "error": StatusCode.ERROR}
    resource = Resource.create({"service.name": "fsllm"})
    scope = InstrumentationScope("fsllm.trace")
    readable: list[ReadableSpan] = []
    for span in trace.spans:
        context = SpanContext(
            trace_id=int(_hex(span.trace_id or trace.trace_id, 32), 16),
            span_id=int(_hex(span.span_id, 16), 16),
            is_remote=False,
            trace_flags=TraceFlags(TraceFlags.SAMPLED),
        )
        parent = None
        if span.parent_id:
            parent = SpanContext(
                trace_id=context.trace_id,
                span_id=int(_hex(span.parent_id, 16), 16),
                is_remote=False,
                trace_flags=TraceFlags(TraceFlags.SAMPLED),
            )
        readable.append(
            ReadableSpan(
                name=span.name,
                context=context,
                parent=parent,
                resource=resource,
                attributes=dict(span.attributes),
                events=tuple(
                    SdkEvent(name=e.name, attributes=dict(e.attributes), timestamp=e.time_ns)
                    for e in span.events
                ),
                status=Status(codes[span.status], span.message or None),
                start_time=span.start_ns,
                end_time=span.end_ns,
                instrumentation_scope=scope,
            )
        )
    payload: dict[str, Any] = MessageToDict(encode_spans(readable))
    if not repair_ids:
        return payload
    for resource_spans in payload.get("resourceSpans", ()):
        for scope_spans in resource_spans.get("scopeSpans", ()):
            for row in scope_spans.get("spans", ()):
                for key, width in (("traceId", 32), ("spanId", 16), ("parentSpanId", 16)):
                    if key in row:
                        row[key] = _b64_to_hex(str(row[key]), width)
    return payload


def _b64_to_hex(value: str, width: int) -> str:
    """Repair one id from the protobuf JSON mapping into what OTLP/JSON requires."""
    import base64

    if re.fullmatch(rf"[0-9a-f]{{{width}}}", value):
        return value
    return base64.b64decode(value).hex()


def save_observations(
    path: str | pathlib.Path, observations: Sequence[Observation], *, source: str
) -> None:
    """Write a recording, declaring where it came from."""
    payload = {
        "source": source,
        "observations": [o.to_json() for o in observations],
    }
    pathlib.Path(path).write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def load_observations(path: str | pathlib.Path) -> tuple[Observation, ...]:
    """Read a recording, refusing one that does not declare a source."""
    payload = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if not payload.get("source"):
        raise ConfigError(f"{path} declares no `source`.")
    return tuple(
        Observation(
            implementation=str(row["implementation"]),
            version=str(row.get("version", "")),
            span=str(row["span"]),
            fields=tuple(row.get("fields", ())),
            status=str(row.get("status", "{}")),
            attributes=tuple(row.get("attributes", ())),
            hex_ids=bool(row.get("hex_ids", True)),
        )
        for row in payload.get("observations", ())
    )


@dataclass(frozen=True, slots=True)
class Report:
    """Where two encoders of one specification agree, and where they do not.

    Attributes:
        spans: How many were compared.
        agreed: How many carried identical content.
        disagreements: ``(span, ours, theirs)`` where a receiver would read
            something different, published rather than summarised -- Part 16's
            rule that a conformance rate on its own is several findings wearing
            one hat.
        encoding: ``(span, only ours, only theirs)`` where the two wrote
            different **keys** for the same content. Not a disagreement and not
            hidden: every entry here is proto3's default-field omission, and
            keeping it in its own column is what stops a table of them from
            reading as five bugs.
    """

    spans: int
    agreed: int
    disagreements: tuple[tuple[str, str, str], ...] = ()
    encoding: tuple[tuple[str, str, str], ...] = ()

    @property
    def rate(self) -> float:
        return 1.0 if self.spans == 0 else self.agreed / self.spans

    def describe(self) -> str:
        head = f"{self.agreed}/{self.spans} spans agree on content ({self.rate:.3f})"
        rows = [f"    {n}: ours {a} theirs {b}" for n, a, b in self.disagreements]
        rows += [f"    {n}: encoding only -- ours {a}, theirs {b}" for n, a, b in self.encoding]
        return head + ("\n" + "\n".join(rows) if rows else "")


def conformance(ours: Sequence[Observation], theirs: Sequence[Observation]) -> Report:
    """Compare two encoders span by span, on content first and encoding second.

    Only spans both encoded are compared, and one side skipping a span is not
    silently counted as agreement -- the silent-drop shape this repository has
    now hit in a capstone path, a subgraph interface, an eval set and a
    conformance table.
    """
    mine = {o.span: o for o in ours}
    yours = {o.span: o for o in theirs}
    shared = sorted(set(mine) & set(yours))
    bad: list[tuple[str, str, str]] = []
    encoding: list[tuple[str, str, str]] = []
    for name in shared:
        a, b = mine[name], yours[name]
        if a.content != b.content:
            bad.append((name, _summarise(a), _summarise(b)))
        only_a = tuple(f for f in a.fields if f not in b.fields)
        only_b = tuple(f for f in b.fields if f not in a.fields)
        if only_a or only_b:
            encoding.append((name, ", ".join(only_a) or "-", ", ".join(only_b) or "-"))
    return Report(len(shared), len(shared) - len(bad), tuple(bad), tuple(encoding))


def _summarise(observation: Observation) -> str:
    return (
        f"status={observation.status} attrs={len(observation.attributes)} "
        f"events={len(observation.events)} parented={observation.parented} "
        f"hex={observation.hex_ids}"
    )
