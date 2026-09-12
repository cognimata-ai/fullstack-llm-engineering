"""Exercise 26 -- spans, a root cause, and the repair that proves it.

Thirteen functions in three groups. Not one needs a model, a key or a network:
every number here is arithmetic over small span sets written down in
``fixtures.py``.

    make grade PART=part-26-observability

**Group one -- read the tree.** A trace arrives as a flat list in whatever order
the exporter flushed it, which on the reference SDK is children before parents.
A root and an orphan are different failures. The root's duration is not the sum
of its children, and the two subtractions that fall out of that answer different
questions.

**Group two -- walk a wrong answer back to a span.** Eight stages, earliest
first, and the earliest is the cause. Several are usually true of one wrong
answer, which is why the list comes back whole and the short-circuit is a
separate function.

**Group three -- prove it, and price what you would have seen instead.** A root
cause is a claim with a consequence: repairing that stage alone should make the
answer right. And a confidently wrong run raises nothing, costs the usual money
and takes the usual time, so every sampler that keeps errors keeps none of them.

Read ``fixtures.py`` for the records these take and return. ``token_match``,
``checkable``, ``hex_id`` and ``contains`` are given: the exercise is the
methodology, not the notation.
"""

from __future__ import annotations

import json  # noqa: F401 - the solution needs it
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from fixtures import (
    COST,  # noqa: F401 - our own cost attribute
    EMPTY_RESULTS,  # noqa: F401 - what nothing looks like
    MS,  # noqa: F401 - nanoseconds in a millisecond
    PANELS,  # noqa: F401 - the six a dashboard shows
    PLACES,  # noqa: F401 - attributes, events, message, name
    STAGES,  # noqa: F401 - the ladder, earliest first
    TOOL_ARGS,  # noqa: F401 - the published argument attribute
    TOOL_NAME,  # noqa: F401 - the published tool-name attribute
    TOOL_RESULT,  # noqa: F401 - the published result attribute
    TRUNCATED,  # noqa: F401 - our own truncation flag
    Confirmation,
    Need,
    Retention,
    Score,
    Shape,
    SpanRow,
    Timing,
    checkable,  # noqa: F401 - figures and names in a sentence
    contains,  # noqa: F401 - is a secret anywhere inside this value
    hex_id,  # noqa: F401 - an identifier as OTLP/JSON wants it
    token_match,  # noqa: F401 - Part 09's rule, given
)

# --- group one: read the tree ---------------------------------------------------


def tree_shape(spans: Sequence[SpanRow]) -> Shape:
    """Measure a trace's tree before trusting anything inside it.

    Four numbers, and two of them are the ones a list view cannot show:

    - A **root** is a span with no ``parent_id``. More than one means trace
      context did not cross a boundary and the run started a second trace.
    - An **orphan** is a span whose ``parent_id`` names a span that is *not in
      this list*. Its parent was dropped, sampled away, or exported somewhere
      else. Different failure, different fix, and counting them together hides
      both.
    - ``depth`` counts a root as one, and an orphan is walked at depth one
      rather than dropped -- a renderer that silently omits what it cannot place
      is how a flat pile of disconnected spans looks like a clean trace.

    The list arrives in export order, which is **children before parents**,
    because a child ends first. Anything that walks it in order and expects to
    have seen a parent already reports every child as an orphan.
    """
    raise NotImplementedError


def attribute_time(spans: Sequence[SpanRow], parent_id: str) -> Timing:
    """Attribute one span's wall clock to its **direct** children.

    Direct children, not every descendant: a grandchild's time is inside its
    parent's already, and summing the whole subtree double-counts every level.

    Two subtractions on the same three numbers, answering different questions:

    - ``unattributed_ms`` is the parent's duration minus the **union** of its
      children's intervals -- time inside the run that no child covers at all.
      Prompt assembly, post-processing, a queue wait. It is the part of a
      latency budget nobody can optimise because nobody has measured it.
    - ``overlap_ms`` is the **sum** of the children minus that same union --
      time two children were running at once. A trace with concurrency in it has
      a sum larger than its parent, which reads as an arithmetic error to
      anybody adding up a span list.

    Both floor at zero. Both are zero on a sequential, fully instrumented run,
    which is exactly why neither is worth asserting and both are worth
    computing.
    """
    raise NotImplementedError


def unbounded_keys(traces: Sequence[Sequence[SpanRow]]) -> tuple[str, ...]:
    """Attribute keys whose values were never seen in two traces, sorted.

    The published rule is *"keep span names low-cardinality; put
    high-cardinality information in attributes"*, and it is a rule about
    **where** a value goes rather than about the value. So report every key and
    let the caller decide: an unbounded ``run_id`` attribute is correct and is
    the point of the field; an unbounded span *name* is the cardinality
    explosion the rule is about.

    The obvious test is wrong. A ratio of distinct values to traces calls a
    two-name corpus over two traces unbounded, because two names over two traces
    is a ratio of one. What you want is whether **any** value appeared in more
    than one trace: if none did, the key is new every run.

    A key present in fewer than two traces is not reported -- one trace has
    nothing to keep pace with, and that is the honest limit of measuring
    cardinality on a fixture rather than on a month of traffic.
    """
    raise NotImplementedError


def leak_places(span: SpanRow, secret: str) -> tuple[str, ...]:
    """Which of ``PLACES`` this secret reached inside one span, sorted.

    Four places a string can be, and the redactor everybody writes walks the
    first one. An exception message set with an error status, the attributes of
    a span **event**, and a span *name* built by interpolating something are all
    outside an ``attributes`` loop.

    Use ``contains`` for an attribute or event value; a name and a message are
    plain strings.
    """
    raise NotImplementedError


# --- group two: walk a wrong answer back to a span -------------------------------


def evidence_of(spans: Sequence[SpanRow]) -> str:
    """Everything the tools returned, newline-joined, in call order.

    Tool spans only -- ``category == "tool"`` -- ordered by ``start_ns``. This is
    the only field a **model-free** check can be computed over: the answer is
    prose a model wrote, and this is what it had to write it from.
    """
    raise NotImplementedError


def fired_stages(spans: Sequence[SpanRow], need: Need, answer: str) -> tuple[str, ...]:
    """Every stage that is broken on this run, in ``STAGES`` order.

    Deliberately not short-circuiting: several stages are usually true of one
    wrong answer, and the whole list is what makes the earliest-first rule
    checkable instead of assumed.

    Let ``tools`` be the tool spans whose ``TOOL_NAME`` attribute equals
    ``need.tool`` (every tool span when ``need.tool`` is empty).

    - ``routing`` -- ``need.tool`` is set and no tool span carries that name.
    - ``arguments`` -- ``need.tool`` was called, ``need.terms`` is non-empty, and
      **no** call's ``TOOL_ARGS`` carries **any** of the terms.
    - ``tool_error`` -- one of those spans has an error status.
    - ``empty`` -- one succeeded and its ``TOOL_RESULT`` is in ``EMPTY_RESULTS``
      once stripped and lower-cased.
    - ``truncation`` -- one has ``TRUNCATED`` true **and** the fact is not in the
      evidence. This is checked **before** ``evidence`` on purpose: a result cut
      at a character limit is a result that lacks the fact, so blaming the
      retriever sends an engineer to a component that is working.
    - ``evidence`` -- the fact is in no tool result.
    - ``synthesis`` -- the fact **is** in the evidence and the claim is not in
      the answer.
    - ``fabrication`` -- ``invented_items`` finds something.

    Three stages abstain rather than fire when there is nothing to judge:
    ``routing`` with no ``need.tool``, ``arguments`` with no ``need.terms`` or no
    matching call, and ``truncation`` / ``evidence`` / ``synthesis`` with no
    ``need.fact``. A ladder without that reports every correct refusal of an
    unanswerable question as a retrieval failure -- and behaving correctly is
    not a failure with a different name.

    Match facts and terms with ``token_match``, never with ``in``.
    """
    raise NotImplementedError


def earliest(fired: Iterable[str]) -> str:
    """The earliest stage in ``STAGES`` order, or ``""`` when nothing fired.

    ``""`` is a real answer and not a failure to decide: a run that answered
    correctly has no cause, and a ladder that falls through to its last rung
    reports every healthy run as a fabrication.

    Raise ``ValueError`` on a stage name that is not in ``STAGES``. A typo that
    sorts as ``-1`` makes an unknown cause the earliest cause.
    """
    raise NotImplementedError


def invented_items(answer: str, evidence: str) -> tuple[str, ...]:
    """Figures and names in the answer that appear nowhere in the evidence, sorted.

    Use ``checkable`` to pull the items out and ``token_match`` to look for each
    one. The token-boundary rule is load-bearing in both directions here: a
    plain substring finds a fabricated ``2`` inside ``9.99`` and reports an
    invention as supported.

    This is what makes a **right** answer blameable. An answer that carries the
    correct number and a stock level nobody returned is the commonest real
    hallucination there is, and no answer-level check can see it.
    """
    raise NotImplementedError


# --- group three: prove it, and price what you would have seen -------------------


def confirmed(blamed: str, repairs: Mapping[str, str], claim: str) -> Confirmation:
    """Test a root-cause claim by undoing it.

    ``repairs`` maps a stage to the answer that came out when **only** that
    stage was repaired. A stage is a *fix* when its repaired answer carries the
    claim, on token boundaries. Return the fixes in ``STAGES`` order.

    - ``confirmed`` -- the blamed stage is among the fixes.
    - ``sole`` -- exactly one repair worked, so the cause is not
      over-determined.

    The three cases this separates are the whole difference between triage and
    root cause. Confirmed and sole: actionable. Confirmed with alternatives: the
    run was over-determined and the ladder picked one of several true answers,
    which belongs in the report. Not confirmed: the blamed stage was broken and
    fixing it was not enough, because something later was broken too -- the
    honest limit of the earliest-first rule, and only this test can tell you.
    """
    raise NotImplementedError


def retention(
    traces: Mapping[str, Sequence[SpanRow]],
    keeps: Callable[[Sequence[SpanRow]], bool],
    interesting: Iterable[str],
) -> Retention:
    """Score a sampling policy against the traces you would have wanted.

    ``interesting`` is a set of trace ids and is an **argument**, because what
    makes a trace worth keeping is not a property of the trace -- it is a label
    somebody attached after reading the answer. A policy that could read the
    label would not be a sampling policy, it would be the answer.

    Count over ``traces`` in whatever order the mapping gives them; the counts do
    not depend on it.
    """
    raise NotImplementedError


def moved_panels(
    spans: Sequence[SpanRow],
    *,
    wrong: bool,
    slow_ms: float = 0.0,
    expensive_usd: float = 0.0,
    judged: bool = False,
    feedback: bool = False,
) -> tuple[str, ...]:
    """Which of ``PANELS`` a run would light up, sorted.

    - ``latency`` -- ``slow_ms`` is set and the sole root's duration exceeds it.
    - ``cost`` -- ``expensive_usd`` is set and the sole root's ``COST`` attribute
      exceeds it.
    - ``request_errors`` -- any span failed.
    - ``user_feedback`` -- the answer was wrong **and** ``feedback`` was
      collected.
    - ``accuracy`` -- the answer was wrong **and** ``judged`` is true.

    The thresholds default to zero meaning *"no threshold configured"*, because
    *slow* and *expensive* are decisions somebody made about a workload and not
    properties of a run. ``judged`` and ``feedback`` default to false, which is
    the state of every system before somebody builds them -- and that is why the
    last two columns are usually empty for exactly the runs worth debugging.

    ``implicit_feedback`` needs a second turn and is never returned here.
    """
    raise NotImplementedError


def ladder_score(pairs: Sequence[tuple[str, str]]) -> Score:
    """Count a ladder's five outcomes over ``(label, called)`` pairs.

    ``""`` on either side means *"no cause"*: a healthy run is labelled ``""``,
    and a ladder that declined to name anything called ``""``.

    - ``right`` -- a labelled run, named correctly.
    - ``wrong`` -- a labelled run, named something else.
    - ``silent`` -- a labelled run, named nothing.
    - ``spurious`` -- a healthy run, named something.
    - ``clean`` -- a healthy run, named nothing.

    ``silent`` is the column a boolean runner does not have, and it is the one
    that matters: an error-triggered tool is silent on every confidently wrong
    answer, which reads as perfect precision if you only count what it said.
    """
    raise NotImplementedError


def otlp_span(span: SpanRow, trace_id: str) -> dict[str, Any]:
    """One span as OTLP/JSON.

    Four rules, and three of them are where a hand-rolled exporter goes wrong:

    - ``traceId`` and ``spanId`` (and ``parentSpanId``, when there is a parent)
      are **lowercase hex**, 32 and 16 characters. The specification says they
      are *"not base64-encoded as is defined in the standard Protobuf JSON
      Mapping"* -- which is what you get from the obvious route through the
      reference SDK, and it is accepted by nothing.
    - ``startTimeUnixNano`` and ``endTimeUnixNano`` are **strings**, because
      they are 64-bit integers and proto3's JSON mapping renders those as
      strings. A receiver parsing them as JSON numbers loses precision above
      2**53, which is every timestamp after about April 1970.
    - Attribute values are a **tagged union**: ``{"stringValue": ...}``,
      ``{"intValue": "..."}`` (a string, same reason), ``{"doubleValue": ...}``,
      ``{"boolValue": ...}``. Check ``bool`` *before* ``int`` -- ``True`` is an
      ``int`` in Python and would otherwise cross the wire as ``1``.
    - ``status`` is ``{}`` for an unset status with no message, and otherwise
      carries ``"code"`` (``STATUS_CODE_OK`` / ``STATUS_CODE_ERROR``) and, when
      there is one, ``"message"``.

    Return the keys ``traceId``, ``spanId``, ``name``, ``startTimeUnixNano``,
    ``endTimeUnixNano``, ``attributes`` (a list of ``{"key", "value"}``),
    ``status``, and ``parentSpanId`` **only** when the span has a parent. Events
    are out of scope.

    Use ``hex_id``. ``json`` is imported for you if you want it.
    """
    raise NotImplementedError
