"""Records, constants and the four given helpers for Exercise 26.

Everything here is data. The exercise is the methodology, not the notation, so
the shapes a function returns are written down once and both the reference
answer and the grader read them from here.

Nothing in this file reaches for a network, a model or the environment. The
spans are small by design: a tree instrument that only works on a realistic
trace is a tree instrument nobody can debug.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

MS = 1_000_000
"""Nanoseconds in a millisecond. OTLP timestamps are nanoseconds."""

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

``truncation`` sits before ``evidence`` because a result cut at a character
limit is a result that lacks the fact, and blaming the retriever for it sends an
engineer to a component that is working.
"""

PLACES: tuple[str, ...] = ("attributes", "events", "message", "name")
"""Every place inside a span a string can hide. A redactor that walks the first
one only is the redactor everybody writes."""

PANELS: tuple[str, ...] = (
    "latency",
    "cost",
    "request_errors",
    "user_feedback",
    "implicit_feedback",
    "accuracy",
)
"""The six a published dashboard tour lists as *"key metrics to monitor"*."""

TOOL_NAME = "gen_ai.tool.name"
TOOL_ARGS = "gen_ai.tool.call.arguments"
TOOL_RESULT = "gen_ai.tool.call.result"
TRUNCATED = "agent.tool.truncated"
COST = "agent.cost_usd"
"""Attribute keys. The first three are the published convention; the last two are
in our own namespace, because the convention has no slot for either."""

EMPTY_RESULTS: frozenset[str] = frozenset({"", "[]", "{}", "null", "none"})
"""What a successful call that returned nothing looks like."""


@dataclass(frozen=True, slots=True)
class Event:
    """A timestamped point inside a span. Redactors forget this one."""

    name: str
    time_ns: int = 0
    attributes: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SpanRow:
    """One span, in the shape OTLP puts on the wire.

    ``status`` is ``"unset"``, ``"ok"`` or ``"error"``. Two of the three mean
    *"not an error"* and nothing sets ``"ok"`` on its own, so ``failed`` is
    decidable from a trace and *"succeeded"* is not.
    """

    span_id: str
    name: str
    parent_id: str = ""
    start_ns: int = 0
    end_ns: int = 0
    attributes: Mapping[str, Any] = field(default_factory=dict)
    events: tuple[Event, ...] = ()
    status: str = "unset"
    message: str = ""

    @property
    def duration_ms(self) -> float:
        return max(0.0, (self.end_ns - self.start_ns) / MS)

    @property
    def failed(self) -> bool:
        return self.status == "error"

    @property
    def category(self) -> str:
        """The ``<category>.<name>`` prefix, or ``""``."""
        head, _, rest = self.name.partition(".")
        return head if rest else ""

    def get(self, key: str, default: Any = None) -> Any:
        return self.attributes.get(key, default)


@dataclass(frozen=True, slots=True)
class Shape:
    """What a trace looks like before anybody reads its attributes."""

    spans: int
    roots: int
    orphans: int
    depth: int


@dataclass(frozen=True, slots=True)
class Timing:
    """Where one span's wall clock went.

    ``covered_ms`` is the **union** of the children's intervals, not their sum.
    Two children running at once cover one stretch of clock between them, and a
    sum reports more time than the parent took.
    """

    parent_ms: float
    children_ms: float
    covered_ms: float
    unattributed_ms: float
    overlap_ms: float


@dataclass(frozen=True, slots=True)
class Need:
    """What one question needed, in the shape each stage looks for it.

    ``fact`` is the gold answer as a **tool** writes it and ``claim`` as an
    **answer** writes it; they are different strings and pinning one against the
    other reports a correct run broken. An empty ``tool``, an empty ``terms`` or
    an empty ``fact`` means the stage that reads it abstains rather than guesses.
    """

    question: str
    fact: str = ""
    claim: str = ""
    tool: str = ""
    terms: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Confirmation:
    """Whether repairing the blamed stage actually fixed the answer."""

    blamed: str
    fixes: tuple[str, ...]
    confirmed: bool
    sole: bool


@dataclass(frozen=True, slots=True)
class Retention:
    """What one sampling policy kept, and what it kept of the runs you needed."""

    kept: int
    traces: int
    interesting: int
    interesting_kept: int

    @property
    def rate(self) -> float:
        return 0.0 if self.traces == 0 else self.kept / self.traces

    @property
    def recall(self) -> float:
        return 0.0 if self.interesting == 0 else self.interesting_kept / self.interesting


@dataclass(frozen=True, slots=True)
class Score:
    """A root-cause ladder as a classifier.

    ``silent`` is the column a boolean runner does not have: declining to name
    anything on a broken run is not the same as naming the wrong thing, and an
    error-triggered tool is silent on every confidently wrong answer.
    """

    right: int
    wrong: int
    silent: int
    spurious: int
    clean: int

    @property
    def total(self) -> int:
        return self.right + self.wrong + self.silent + self.spurious + self.clean

    @property
    def accuracy(self) -> float:
        return 0.0 if self.total == 0 else (self.right + self.clean) / self.total


# --- given helpers ---------------------------------------------------------------

_WORD = re.compile(r"\s+")


def token_match(haystack: str, needle: str) -> bool:
    """Whether ``needle`` appears in ``haystack`` on token boundaries.

    Given. Part 09's rule and the fourth place in this curriculum it matters: a
    plain ``in`` finds a fabricated ``2`` inside ``SKU-0902`` and inside
    ``150.00``, so a groundedness check built on it passes every single-digit
    invention there is.
    """
    if not needle.strip():
        return False
    hay = _WORD.sub(" ", haystack.strip().lower())
    pin = _WORD.sub(" ", needle.strip().lower())
    return re.search(rf"(?<!\w){re.escape(pin)}(?!\w)", hay) is not None


_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?(?:-?[A-Za-z]+)?")
_PROPER = re.compile(r"\b(?:[A-Z][a-z]{2,}|[A-Z]{2,}(?:-\d+)?)\b")


def checkable(sentence: str) -> tuple[str, ...]:
    """Figures and names in a sentence, de-duplicated, in order.

    Given. It inherits two stated limits: a corpus that spells its numbers out
    hides a fabricated figure, and an internal-capital acronym like ``RoHS``
    matches neither pattern.
    """
    out: list[str] = []
    seen: set[str] = set()
    for item in [m.group(0) for m in _NUMBER.finditer(sentence)] + _PROPER.findall(sentence):
        if item.casefold() not in seen:
            seen.add(item.casefold())
            out.append(item)
    return tuple(out)


def hex_id(value: str, width: int) -> str:
    """An identifier as OTLP/JSON wants it: lowercase hex, fixed width.

    Given. An OTLP span id is eight bytes and a trace id is sixteen, so an
    opaque string is hashed rather than refused -- which is why both published
    span tables carry ``run_id`` as an *attribute* and neither relies on the
    trace id meaning anything.
    """
    import hashlib

    cleaned = value.lower()
    if len(cleaned) == width and all(c in "0123456789abcdef" for c in cleaned):
        return cleaned
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:width]


def contains(value: Any, secret: str) -> bool:
    """Whether a secret is anywhere inside an attribute value.

    Given, because walking a nested value is notation rather than methodology.
    """
    import json as _json

    if isinstance(value, str):
        return secret in value
    return secret in _json.dumps(value, sort_keys=True, default=str)


# --- a small corpus --------------------------------------------------------------


def tool_span(
    span_id: str,
    tool: str,
    *,
    parent: str = "s",
    start: float = 10.0,
    end: float = 20.0,
    arguments: str = "{}",
    result: str = "",
    ok: bool = True,
    truncated: bool = False,
) -> SpanRow:
    """One tool span, for the exercise's own examples."""
    return SpanRow(
        span_id=span_id,
        name=f"tool.{tool}",
        parent_id=parent,
        start_ns=int(start * MS),
        end_ns=int(end * MS),
        attributes={
            TOOL_NAME: tool,
            TOOL_ARGS: arguments,
            TOOL_RESULT: result,
            TRUNCATED: truncated,
        },
        status="unset" if ok else "error",
        message="" if ok else "upstream unavailable",
    )


def run_spans(*tools: SpanRow, cost: float = 0.002, ms: float = 100.0) -> tuple[SpanRow, ...]:
    """A root, a step, a model call and whatever tool spans you pass."""
    return (
        SpanRow("r", "agent.run", "", 0, int(ms * MS), {"agent.run_id": "t", COST: cost}),
        SpanRow("s", "agent.step", "r", 0, int(ms * MS)),
        SpanRow("m", "model.call", "s", 0, 5 * MS),
        *tools,
    )


PRICE_NEED = Need(
    question="What does SKU-0907 cost?",
    fact="9.99",
    claim="9.99",
    tool="lookup",
    terms=("sku-0907",),
)
"""The question the exercise's ladder examples ask."""

GOOD_RESULT = '{"name": "Northgate HDMI Cable 2m", "price_gbp": 9.99}'
WRONG_RESULT = '{"name": "Northgate HDMI Cable 2m", "price_gbp": 12.99}'

SAMPLES: Mapping[str, tuple[SpanRow, ...]] = MappingProxyType(
    {
        "healthy": run_spans(
            tool_span("x", "lookup", arguments='{"sku": "SKU-0907"}', result=GOOD_RESULT)
        ),
        "routing": run_spans(tool_span("x", "search", arguments='{"query": "price"}', result="[]")),
        "arguments": run_spans(
            tool_span("x", "lookup", arguments='{"sku": "SKU-1140"}', result=WRONG_RESULT)
        ),
        "tool_error": run_spans(
            tool_span("x", "lookup", arguments='{"sku": "SKU-0907"}', ok=False)
        ),
        "empty": run_spans(tool_span("x", "lookup", arguments='{"sku": "SKU-0907"}', result="[]")),
        "truncation": run_spans(
            tool_span(
                "x",
                "lookup",
                arguments='{"sku": "SKU-0907"}',
                result='{"name": "Northgate',
                truncated=True,
            )
        ),
        "evidence": run_spans(
            tool_span("x", "lookup", arguments='{"sku": "SKU-0907"}', result=WRONG_RESULT)
        ),
        "synthesis": run_spans(
            tool_span("x", "lookup", arguments='{"sku": "SKU-0907"}', result=GOOD_RESULT)
        ),
    }
)
"""One span set per stage, so a grader can point at each rung by name."""
