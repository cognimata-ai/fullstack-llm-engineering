"""What a runtime makes of the tool you wrote, and what that costs you.

Every framework comparison in the audited pool is a comparison of **topology**:
a graph against an org chart against a chat room against a box with tools
hanging off it. Those are real differences and they are also the part you can
write yourself in thirty lines, which is why the matrices agree with each other
and none of them helps you choose.

The part you cannot write yourself is the part between your Python function and
the JSON the model actually receives. Every runtime in this part is handed the
**same three functions with the same docstrings** and derives a different
contract from them -- different parameter descriptions, a different tool
description, a different answer to whether the schema is closed. None of that
is visible from the outside, none of it is in any matrix, and all of it is
arithmetic.

Four questions, and this module is the arithmetic for all four:

* **What survived?** :func:`losses` and :func:`fidelity`, against the contract
  you authored. The output is the list of losses; the rate is attached to it so
  it cannot be quoted on its own.
* **What happens when the docstring is incomplete?** :func:`on_incomplete`.
  Three behaviours, and the dangerous one is not the one that raises.
* **What happens when the model breaks the contract?** :func:`handling` and
  :func:`actionable`, over a call that was actually made.
* **What is on the record at the end, and what does the bound count?**
  :func:`accounting` and :class:`Bound` -- :func:`fsllm.pregel.accounting` one
  level up, and for the same reason: a field moves from ``none`` to ``field``
  the moment somebody records it, so this computes rather than asserts.

Nothing here imports a framework, touches a network or needs a model. That is
the point rather than a limitation: a runtime's treatment of your tool contract
is settled before the first token, so it can be checked, and because it can be
checked it can be got wrong on purpose and caught.

Authored here. See ``parts/part-17-framework-landscape/REFERENCES.md``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from fsllm.errors import ConfigError

__all__ = [
    "ALIASES",
    "RECORD_FIELDS",
    "ArgumentCheck",
    "Bound",
    "Contract",
    "Fidelity",
    "Loss",
    "Param",
    "Source",
    "Surface",
    "absent",
    "accounting",
    "actionable",
    "bounds_a_resource",
    "dropped",
    "fidelity",
    "handling",
    "invented",
    "leaks",
    "losses",
    "on_failure",
    "on_incomplete",
    "portable",
    "prefix_chars",
]

DOCSTRING_MARKERS = ("Args:", "Arguments:", "Parameters\n", "Returns:", ":param ")
"""Section headers that mean a raw docstring reached the tool description.

Not a style complaint. A tool description is the field that decides whether a
weak model reaches for the right tool -- Part 04's exercise grades it -- and a
runtime that pastes ``Args:``, its indentation and a ``Returns:`` block into it
has replaced a sentence written for a model with a block written for a reader
of source code. The parameter descriptions usually go missing in the same move,
so the information is not lost, it is **relocated** out of the field the
provider renders per argument and into one blob of prose.
"""


# --------------------------------------------------------------------------
# The contract itself
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Param:
    """One argument, as a runtime will actually describe it to the model.

    Attributes:
        name: The argument name.
        type: Its JSON Schema type, or ``""`` when the runtime emitted none.
        items: Element type for an array, ``None`` otherwise. A ``list[str]``
            that arrives as a bare ``array`` has lost the only part of its type
            the model can act on.
        description: **What it is for.** ``""`` when the runtime dropped it.
        required: Whether the runtime marked it required.
    """

    name: str
    type: str = ""
    items: str | None = None
    description: str = ""
    required: bool = True

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": self.type,
            "items": self.items,
            "description": self.description,
            "required": self.required,
        }

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> Param:
        return cls(
            name=str(raw["name"]),
            type=str(raw.get("type", "")),
            items=None if raw.get("items") is None else str(raw["items"]),
            description=str(raw.get("description", "")),
            required=bool(raw.get("required", True)),
        )


@dataclass(frozen=True, slots=True)
class Contract:
    """One tool, in the form it will be sent.

    Not in the form you wrote it. The distance between the two is this part's
    subject, and :class:`Contract` is deliberately the *shared* shape both ends
    can be expressed in -- what you authored, and what each runtime derived --
    so that the difference is subtraction rather than opinion.

    Attributes:
        name: The tool name the model will call.
        description: When to reach for it.
        params: The arguments, in the order the runtime emitted them.
        closed: Whether ``additionalProperties: false`` was set. An open schema
            is a suggestion; Part 04's :func:`fsllm.tools.harden` is the
            function that closes one.
        strict: Whether the runtime asked the provider to *guarantee* the
            arguments validate. ``None`` when the runtime has no such concept.
        runtime: Who produced this. ``"authored"`` for the one you wrote.
        schema_native: False when the runtime does not emit JSON Schema at all
            and this is our normalisation of its own format. Recorded because a
            normalised contract is one step further from the wire than a
            derived one, and saying so is cheaper than being asked.
    """

    name: str
    description: str = ""
    params: tuple[Param, ...] = ()
    closed: bool = False
    strict: bool | None = None
    runtime: str = "authored"
    schema_native: bool = True

    def param(self, name: str) -> Param | None:
        """The named argument, or ``None``."""
        for item in self.params:
            if item.name == name:
                return item
        return None

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(p.name for p in self.params)

    @classmethod
    def from_schema(
        cls,
        name: str,
        description: str,
        schema: Mapping[str, Any],
        *,
        runtime: str,
        strict: bool | None = None,
        schema_native: bool = True,
    ) -> Contract:
        """Read a JSON Schema ``object`` into a contract.

        Tolerant on purpose: half the runtimes in this part emit a ``title`` on
        every property and half emit none, some emit ``required`` and some do
        not, and a reader that insisted on one spelling would be measuring its
        own strictness.
        """
        if schema.get("type") not in (None, "object"):
            raise ConfigError(
                f"{runtime}/{name}: a tool's arguments must be an object schema, "
                f"got type={schema.get('type')!r}"
            )
        properties: Mapping[str, Any] = schema.get("properties") or {}
        required = set(schema.get("required") or ())
        params = tuple(
            Param(
                name=key,
                type=str(spec.get("type", "")),
                items=_items_type(spec),
                description=str(spec.get("description", "")),
                required=key in required,
            )
            for key, spec in properties.items()
        )
        return cls(
            name=name,
            description=description,
            params=params,
            closed=schema.get("additionalProperties") is False,
            strict=strict,
            runtime=runtime,
            schema_native=schema_native,
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "params": [p.to_json() for p in self.params],
            "closed": self.closed,
            "strict": self.strict,
            "runtime": self.runtime,
            "schema_native": self.schema_native,
        }

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> Contract:
        return cls(
            name=str(raw["name"]),
            description=str(raw.get("description", "")),
            params=tuple(Param.from_json(p) for p in raw.get("params", ())),
            closed=bool(raw.get("closed", False)),
            strict=None if raw.get("strict") is None else bool(raw["strict"]),
            runtime=str(raw.get("runtime", "authored")),
            schema_native=bool(raw.get("schema_native", True)),
        )


def _items_type(spec: Mapping[str, Any]) -> str | None:
    items = spec.get("items")
    if isinstance(items, Mapping):
        value = items.get("type")
        return None if value is None else str(value)
    return None


# --------------------------------------------------------------------------
# What survived
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Loss:
    """One thing the authored contract said that the derived one does not.

    Attributes:
        kind: What was lost. One of ``tool_description``, ``param_description``,
            ``param_type``, ``items_type``, ``required``, ``closed``,
            ``param_missing``, ``docstring_leak``.
        where: The parameter it happened to, or ``""`` for the tool itself.
        detail: What it was, and what it became.
    """

    kind: str
    where: str = ""
    detail: str = ""

    def describe(self) -> str:
        at = f" [{self.where}]" if self.where else ""
        return f"{self.kind}{at}: {self.detail}"


def losses(authored: Contract, derived: Contract) -> tuple[Loss, ...]:
    """Everything the authored contract carried that the derived one does not.

    Subtraction, in a fixed order so two runs of the same comparison produce the
    same list. Six kinds of loss and one gain worth flagging:

    * a **parameter that vanished** entirely,
    * a parameter whose **description** was dropped,
    * a parameter whose **type** changed or went missing,
    * an array whose **element type** went missing -- ``list[str]`` arriving as
      a bare ``array``,
    * a parameter that stopped being **required**,
    * a schema that stopped being **closed**, and
    * a ``docstring_leak``: the raw docstring, section headers and all, where a
      sentence for the model should be.

    A derived description that differs from the authored one is *not* a loss on
    its own. Two runtimes rewrap the summary -- one in XML, one by appending the
    ``Returns:`` block -- and rewrapping is not dropping. The leak is the
    reportable case because it is the one that takes the per-parameter
    descriptions with it.
    """
    out: list[Loss] = []
    if authored.description and not derived.description:
        out.append(Loss("tool_description", "", "dropped"))
    if _leaks(derived.description):
        out.append(
            Loss(
                "docstring_leak",
                "",
                "the raw docstring reached the description field, section headers and all",
            )
        )
    for want in authored.params:
        got = derived.param(want.name)
        if got is None:
            out.append(
                Loss("param_missing", want.name, "the argument is not in the derived schema")
            )
            continue
        if want.description and not got.description:
            out.append(Loss("param_description", want.name, f"dropped {want.description!r}"))
        if want.type and got.type != want.type:
            out.append(Loss("param_type", want.name, f"{want.type!r} -> {got.type!r}"))
        if want.items is not None and got.items != want.items:
            out.append(Loss("items_type", want.name, f"{want.items!r} -> {got.items!r}"))
        if want.required and not got.required:
            out.append(Loss("required", want.name, "no longer required"))
    if authored.closed and not derived.closed:
        out.append(Loss("closed", "", "additionalProperties is not false"))
    return tuple(out)


def _leaks(description: str) -> bool:
    return any(marker in description for marker in DOCSTRING_MARKERS)


def leaks(contract: Contract) -> bool:
    """Did a docstring section header reach the tool description?

    See :data:`DOCSTRING_MARKERS` for why this is worth a function, and read the
    answer with :func:`dropped` beside it, because **leaking and dropping are
    independent** and this part has an example of each combination. One runtime
    pastes the whole docstring in and derives no parameter descriptions at all;
    another appends only the ``Returns:`` block and keeps every parameter
    description intact. The first is a relocation and the second is untidiness.
    A single tick in a matrix column called "docstring handling" would say they
    were the same thing.
    """
    return _leaks(contract.description)


def dropped(authored: Contract, derived: Contract) -> tuple[str, ...]:
    """Parameters whose description the runtime threw away, sorted.

    The narrowest of the losses and the one that costs the most, because a
    parameter description is rendered by the provider *next to the argument*
    and the tool description is not. ``goal_id: The id of the goal to break
    down.`` becomes ``goal_id: integer``.
    """
    return tuple(
        sorted(item.where for item in losses(authored, derived) if item.kind == "param_description")
    )


def invented(authored: Contract, derived: Contract) -> tuple[str, ...]:
    """Parameters the runtime wrote a description for that you did not. Sorted.

    The third behaviour, and the one to watch. A runtime that drops a missing
    description leaves a hole you can find; a runtime that fills it with
    ``"Parameter goal_id"`` leaves a field that is **present, useless, and
    passes any check for presence**. Same shape as Part 11's positive control
    that never fired and Part 15's layer that never bound a run: a value that
    exists is not evidence that anything happened.
    """
    return tuple(
        sorted(
            got.name
            for got in derived.params
            if got.description and not (authored.param(got.name) or Param(got.name)).description
        )
    )


@dataclass(frozen=True, slots=True)
class Fidelity:
    """How much of one authored contract survived one runtime, and what did not.

    The rate is a property of this record and never returned on its own, which
    is deliberate. ``0.833`` is four runtimes' answer on this part's three
    tools and it means four different things; the :attr:`losses` list is what
    distinguishes them. Part 16 published disagreements rather than a
    conformance rate for the same reason.
    """

    runtime: str
    tool: str
    kept: int
    total: int
    losses: tuple[Loss, ...] = ()

    @property
    def rate(self) -> float:
        return 1.0 if self.total == 0 else self.kept / self.total

    def describe(self) -> str:
        head = f"{self.runtime}/{self.tool}: {self.kept}/{self.total} kept"
        if not self.losses:
            return head + " -- nothing lost"
        return head + "\n" + "\n".join(f"    {item.describe()}" for item in self.losses)


def fidelity(authored: Contract, derived: Contract) -> Fidelity:
    """Score one derivation against what was authored.

    The denominator is the number of *claims the authored contract makes* --
    its description, and for every parameter its type, its element type where
    it has one, its description and its requiredness, plus closedness -- so a
    tool with three well-documented arguments has more to lose than a tool with
    one bare one, which is the right way round.

    A ``docstring_leak`` is counted as a loss but adds nothing to the
    denominator: it is a claim the derived contract makes, not one the authored
    contract made.
    """
    total = 1 if authored.description else 0
    for item in authored.params:
        total += 1  # the parameter exists at all
        total += 1 if item.type else 0
        total += 1 if item.items is not None else 0
        total += 1 if item.description else 0
        total += 1 if item.required else 0
    total += 1 if authored.closed else 0
    found = losses(authored, derived)
    countable = sum(1 for item in found if item.kind != "docstring_leak")
    return Fidelity(
        runtime=derived.runtime,
        tool=authored.name,
        kept=max(total - countable, 0),
        total=total,
        losses=found,
    )


def portable(authored: Contract, derived: Sequence[Contract]) -> tuple[str, ...]:
    """The runtimes that would send this tool the way you wrote it. Sorted.

    The question a lint can answer at startup, which is where Part 04's capstone
    already lints tools. It turns a chapter's table into a check: *this tool's
    contract does not survive two of the runtimes we deploy on, and here they
    are.*
    """
    return tuple(sorted(item.runtime for item in derived if not fidelity(authored, item).losses))


def prefix_chars(contracts: Sequence[Contract]) -> int:
    """Bytes of JSON the tool block costs, as this runtime would send it.

    Counted in characters rather than tokens on purpose: a token count here
    would be a labelled estimate offline and a network round-trip on the
    frontier path, and neither is worth it when the comparison is between two
    encodings of *the same three tools*. The ratio is the finding, and the
    ratio is the same either way.

    It is a prefix cost, so it is paid on every step of every run, and a loop
    re-sends its whole conversation each step -- Part 13 measured that total as
    quadratic in the step count. A description field carrying an indented
    ``Args:`` block is not a tidiness problem.
    """
    payload = [
        {
            "name": item.name,
            "description": item.description,
            "parameters": {
                "type": "object",
                "properties": {
                    p.name: {
                        k: v
                        for k, v in (
                            ("type", p.type),
                            ("items", None if p.items is None else {"type": p.items}),
                            ("description", p.description),
                        )
                        if v
                    }
                    for p in item.params
                },
                "required": [p.name for p in item.params if p.required],
                **({"additionalProperties": False} if item.closed else {}),
            },
        }
        for item in contracts
    ]
    return len(json.dumps(payload, sort_keys=True, separators=(",", ":")))


# --------------------------------------------------------------------------
# What happens when the docstring is incomplete
# --------------------------------------------------------------------------


def on_incomplete(derived: Contract | None, error: str | None) -> str:
    """What a runtime did with a function whose docstring documents no argument.

    Three behaviours, from a recording of the same function with its ``Args:``
    block removed:

    * ``"raises"`` -- it refuses to build the tool. Loud, early, and by a wide
      margin the safest: the failure lands on the developer at import time.
    * ``"drops"`` -- it builds a tool with no parameter descriptions. The model
      is handed types and no meaning.
    * ``"invents"`` -- it builds a tool whose parameter descriptions it wrote
      itself. This is the one to watch, because ``"Parameter goal_id"`` is
      indistinguishable from a real description to every automated check and
      worth nothing to the model.

    Args:
        derived: What the runtime produced, or ``None`` if it produced nothing.
        error: The exception it raised, if it raised.

    Returns:
        ``"raises"``, ``"drops"`` or ``"invents"``.
    """
    if error:
        return "raises"
    if derived is None:
        raise ConfigError("on_incomplete needs either a derived contract or an error")
    if any(item.description for item in derived.params):
        return "invents"
    return "drops"


# --------------------------------------------------------------------------
# What happens when the model breaks the contract
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ArgumentCheck:
    """A recording of one tool called with an argument its own schema forbids.

    Executed, not asserted. ``plan_steps(goal_id="one", steps=["a"])`` against
    a schema that says ``goal_id`` is an integer, and then the two questions
    that matter: did the body run anyway, and does whatever came back name the
    argument.

    Attributes:
        runtime: Which runtime ran it.
        body_ran: How many times the function body was entered. Non-zero is the
            finding all by itself.
        returned: What came back to the caller, or ``None`` if it raised.
        raised: The exception type and message, or ``None``.
        message: What the model would be shown. ``""`` when nothing reaches it.
    """

    runtime: str
    body_ran: int = 0
    returned: str | None = None
    raised: str | None = None
    message: str = ""

    def to_json(self) -> dict[str, Any]:
        return {
            "runtime": self.runtime,
            "body_ran": self.body_ran,
            "returned": self.returned,
            "raised": self.raised,
            "message": self.message,
        }

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> ArgumentCheck:
        return cls(
            runtime=str(raw["runtime"]),
            body_ran=int(raw.get("body_ran", 0)),
            returned=None if raw.get("returned") is None else str(raw["returned"]),
            raised=None if raw.get("raised") is None else str(raw["raised"]),
            message=str(raw.get("message", "")),
        )


def handling(check: ArgumentCheck) -> str:
    """What the runtime did with the forbidden argument.

    * ``"executed"`` -- it ran the function body with the wrong type. The schema
      was a comment. Whatever happens next happens inside your code.
    * ``"raised"`` -- it stopped, out through the caller. Safe, and it makes
      the *loop* responsible for deciding whether the model ever hears about
      it; an uncaught one ends the run and takes the transcript with it.
    * ``"returned"`` -- it came back as a result the model can read. This is
      Part 13's rule (*a tool failure must be data and counted*), and it is the
      only one of the three from which a model can recover on its own.

    ``body_ran`` decides it, which is why the check records it. A runtime that
    validates and a runtime that does not can return the same string.

    Only ask this of a call whose arguments were **wrong**. For a tool that is
    supposed to run and then fails, the body running is the normal case and
    says nothing; :func:`on_failure` is the question there.
    """
    if check.body_ran:
        return "executed"
    if check.raised is not None:
        return "raised"
    return "returned"


def on_failure(check: ArgumentCheck) -> str:
    """What the runtime did with a tool that ran and raised.

    ``"returned"`` if the failure came back as a result the model can read,
    ``"raised"`` if it came out through the caller. Part 13's rule is that a
    tool failure must be data *and* counted, and this is the first half of it:
    an agent that cannot read its own errors cannot correct them.

    Deliberately **not** :func:`handling`. The body ran in every case here --
    that is what a failing tool does -- so ``body_ran`` carries no information
    and a classifier built on it would report that every runtime "executed",
    which is true and useless. The first version of this part's fixture did
    exactly that.
    """
    return "raised" if check.raised is not None else "returned"


def actionable(check: ArgumentCheck, parameter: str) -> bool:
    """Does what the model is shown say *which* argument was wrong?

    Part 13, one layer down: a model told only ``"error"`` retries the same
    broken call, and a model told ``"goal_id must be an integer"`` fixes it. Two
    runtimes here return the failure as data and one of them names nothing, so
    "the error reaches the model" and "the error is useful" are separate columns
    and a single tick mark hides the difference.
    """
    return parameter in (check.message or "")


# --------------------------------------------------------------------------
# The record, and the bound
# --------------------------------------------------------------------------


RECORD_FIELDS = (
    "answer",
    "steps",
    "stop",
    "usage",
    "cost_usd",
    "tool_calls",
    "tool_errors",
    "parse_errors",
    "repeats",
)
"""The nine fields Part 13's :class:`fsllm.agent.AgentRun` carries.

Part 16 asked which of them survive a move to a graph runtime and found that
seven have no source in a checkpoint at all. This asks the same question of five
agent runtimes, where the answer is much better and still not complete.
"""

ALIASES: Mapping[str, tuple[str, ...]] = {
    "answer": ("final_output", "output", "message", "raw", "answer"),
    "steps": ("steps", "current_turn", "turns", "iterations"),
    "stop": ("stop_reason", "stop", "finish_reason"),
    "usage": ("usage", "token_usage", "metrics", "total_tokens"),
    "cost_usd": ("cost", "cost_usd", "total_cost"),
    "tool_calls": ("tool_calls", "new_items", "all_messages", "messages", "tasks_output"),
    "tool_errors": ("tool_errors", "failed_tool_calls"),
    "parse_errors": ("parse_errors", "model_behavior_errors"),
    "repeats": ("repeats",),
}
"""Names a runtime might give each field. **Authored, and declared as authored.**

The mapping is a person's reading of seven runtimes' vocabularies; the *paths*
it is matched against are introspected from the installed packages. That split
is the same one Part 11's qrels and Part 13's cases carry: derived where it can
be derived, authored where it cannot, and never blended into one number.

``tool_calls`` is the interesting row. Four runtimes expose a list of messages
or items from which tool calls can be counted, and none of them exposes a
count, so the field is reachable and nobody hands it to you -- which is exactly
what ``kind="derived"`` is for.
"""

DERIVABLE: Mapping[str, tuple[str, ...]] = {
    "tool_calls": ("new_items", "all_messages", "messages", "tasks_output"),
    "steps": ("new_items", "all_messages", "messages"),
}
"""Fields reachable only by walking something else the runtime does expose."""


@dataclass(frozen=True, slots=True)
class Bound:
    """The knob a runtime gives you, and what it counts.

    Attributes:
        runtime: Whose knob.
        knob: How it is spelled, including where it is passed.
        counts: What it counts. Some of ``steps``, ``turns``, ``requests``,
            ``tokens``, ``cost``, ``time``, ``supersteps``, ``faults``.
        gate: ``"before"`` if the bound is checked before the request is sent,
            ``"after"`` if it is checked once the request has already been paid
            for, ``"none"`` if there is no bound at all.
        partial: Whether a breach returns the run so far. Part 13's rule --
            an exception thrown from inside the loop loses the transcript, which
            is the only evidence of what the run spent.
    """

    runtime: str
    knob: str = ""
    counts: tuple[str, ...] = ()
    gate: str = "after"
    partial: bool = False

    def to_json(self) -> dict[str, Any]:
        return {
            "runtime": self.runtime,
            "knob": self.knob,
            "counts": list(self.counts),
            "gate": self.gate,
            "partial": self.partial,
        }

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> Bound:
        return cls(
            runtime=str(raw["runtime"]),
            knob=str(raw.get("knob", "")),
            counts=tuple(str(c) for c in raw.get("counts", ())),
            gate=str(raw.get("gate", "after")),
            partial=bool(raw.get("partial", False)),
        )


RESOURCES = ("tokens", "cost")
"""What a bound has to count to be a budget rather than a ceiling.

Part 13 measured why: four pairs of runs invert on prompt total as ``max_steps``
rises, because a step that searches returns three passages and a step of
arithmetic returns nine characters. A step counter bounds the number of times
you may be surprised, not the size of the surprise.

``time`` is deliberately **not** in here. One runtime bounds wall clock and
nothing else beyond an iteration count, and a wall-clock cap bounds how long
you wait rather than what you spend -- a real thing to want and a different
thing. Folding it in would let a stopwatch count as a budget.
"""


def bounds_a_resource(bound: Bound) -> bool:
    """Does this bound count something you are billed for?

    Two of the five ported runtimes do. The other three, and Part 16's graph
    runtime, count occasions -- steps, turns, supersteps -- and one of the three
    adds a stopwatch, which bounds latency rather than spend.
    """
    return any(item in RESOURCES for item in bound.counts)


@dataclass(frozen=True, slots=True)
class Surface:
    """What is reachable on one runtime's result object, as introspected.

    A recording, and a shallow one on purpose: attribute *names*, not values.
    Nothing here ran an agent, so nothing here needed a key, a model or a
    network, and the table it produces is a fact about the installed package
    rather than about a run that happened to go well.

    Attributes:
        runtime: The runtime.
        version: The version it was introspected at. A claim about a library's
            surface is a claim about a version of it.
        result: Public attribute names on the type returned by a completed run.
        usage: Public attribute names on whatever that result calls usage,
            flattened into ``result`` for matching but kept for the chapter.
        bound: Its bound.
    """

    runtime: str
    version: str = ""
    result: tuple[str, ...] = ()
    usage: tuple[str, ...] = ()
    bound: Bound = field(default_factory=lambda: Bound("unknown"))

    @property
    def reachable(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.result) | set(self.usage)))

    def to_json(self) -> dict[str, Any]:
        return {
            "runtime": self.runtime,
            "version": self.version,
            "result": list(self.result),
            "usage": list(self.usage),
            "bound": self.bound.to_json(),
        }

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> Surface:
        return cls(
            runtime=str(raw["runtime"]),
            version=str(raw.get("version", "")),
            result=tuple(str(x) for x in raw.get("result", ())),
            usage=tuple(str(x) for x in raw.get("usage", ())),
            bound=Bound.from_json(raw.get("bound") or {"runtime": raw["runtime"]}),
        )


@dataclass(frozen=True, slots=True)
class Source:
    """Where one record field comes from in one runtime, or that it does not.

    Attributes:
        field: One of :data:`RECORD_FIELDS`.
        kind: ``"field"`` if the runtime hands it to you, ``"derived"`` if you
            can compute it from something it does hand you, ``"none"`` if there
            is nothing to compute it from.
        path: The attribute it was found on, or ``""``.
    """

    field: str
    kind: str
    path: str = ""


def accounting(surface: Surface) -> tuple[Source, ...]:
    """Which of Part 13's nine numbers survive a move to this runtime.

    Computed from what was introspected, not asserted from a table -- the rule
    :func:`fsllm.pregel.accounting` set one part ago, and for the same payoff: a
    field moves from ``none`` to ``field`` the moment somebody records it, and
    the table updates itself rather than going quietly stale.

    ``"derived"`` is the answer that does the work here. Four runtimes return a
    list of items or messages from which tool calls can be counted, and not one
    of them counts them, so ``tool_calls`` is available everywhere and free
    nowhere. Compare Part 13: ``ToolResult.ok`` is one boolean, and it is the
    reason ``stop='tool_errors' tool_errors=3 repeats=2`` can be printed at all.
    """
    have = set(surface.reachable)
    out: list[Source] = []
    for name in RECORD_FIELDS:
        direct = next((alias for alias in ALIASES.get(name, ()) if alias in have), None)
        if direct is not None and direct not in DERIVABLE.get(name, ()):
            out.append(Source(name, "field", direct))
            continue
        indirect = next((alias for alias in DERIVABLE.get(name, ()) if alias in have), None)
        if indirect is not None:
            out.append(Source(name, "derived", indirect))
            continue
        out.append(Source(name, "none"))
    return tuple(out)


def absent(surface: Surface) -> tuple[str, ...]:
    """The record fields this runtime gives you no way to reach. Sorted.

    Not "hidden" -- absent. The distinction matters because the remedy differs:
    a derived field costs you a loop over messages, and an absent one costs you
    a wrapper around the runtime, which is the thing the framework was supposed
    to save you writing.
    """
    return tuple(sorted(item.field for item in accounting(surface) if item.kind == "none"))
