"""The records the exercise takes and returns, and the recordings behind them.

Written out here rather than imported from :mod:`fsllm.contract`, because
importing that module would import the answers. Same arrangement as Part 16's
exercise: the *types* are shared between the starter, the solution and the
grader so nothing drifts, and the *arithmetic* is what you write.

Everything under ``../data/`` is a recording. Eight runtimes were handed the
identical three Python functions -- same signatures, same Google-style
docstrings -- and each one's answer was read back out of it. Five of those
runtimes are not installed in this repository and are not going to be; the
recording is what makes the measurement reproducible offline.
"""

from __future__ import annotations

import json
import pathlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

# Part 17's own data directory. The one relative path in this file, and it
# belongs to the part that owns it -- see CLAUDE.md on `parents[N]`.
DATA = pathlib.Path(__file__).resolve().parents[1] / "data"

RUNTIMES: tuple[str, ...] = (
    "none",
    "langchain",
    "langchain-default",
    "smolagents",
    "openai-agents",
    "pydantic-ai",
    "strands",
    "crewai",
)
"""Eight rows for seven runtimes: LangChain appears twice.

``@tool`` takes a ``parse_docstring`` argument that changes the derived contract
completely, and it defaults to ``False``. ``none`` is no framework at all --
Part 13's loop, with the argument schema written out as a Pydantic model.
"""

TOOLS: tuple[str, ...] = ("show_todos", "plan_steps", "complete_task")

DOCSTRING_MARKERS: tuple[str, ...] = ("Args:", "Arguments:", "Parameters\n", "Returns:", ":param ")
"""Section headers that mean a raw docstring reached the tool description.

A tool description is the field that decides whether a weak model reaches for
the right tool. A runtime that pastes ``Args:``, its indentation and a
``Returns:`` block into it has put a block written for a reader of source code
where a sentence written for a model belongs.
"""

RECORD_FIELDS: tuple[str, ...] = (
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
"""The nine numbers Part 13's ``AgentRun`` carries off every run."""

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
"""Names a runtime might give each field. Authored, and declared as authored.

The *paths* these are matched against were introspected from the installed
packages. The vocabulary is a person's reading of seven runtimes' naming. Two
declared layers, never blended.
"""

DERIVABLE: Mapping[str, tuple[str, ...]] = {
    "tool_calls": ("new_items", "all_messages", "messages", "tasks_output"),
    "steps": ("new_items", "all_messages", "messages"),
}
"""Fields reachable only by walking something else the runtime does expose."""

RESOURCES: tuple[str, ...] = ("tokens", "cost")
"""What a bound has to count to be a budget rather than a ceiling.

``time`` is deliberately not in here. One runtime bounds wall clock, which
bounds how long you wait rather than what you spend.
"""


@dataclass(frozen=True, slots=True)
class Param:
    """One argument, as a runtime will actually describe it to the model."""

    name: str
    type: str = ""
    items: str | None = None
    """Element type for an array, ``None`` otherwise."""
    description: str = ""
    """``""`` when the runtime dropped it."""
    required: bool = True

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
    """One tool, in the form it will be sent -- not the form you wrote it in."""

    name: str
    description: str = ""
    params: tuple[Param, ...] = ()
    closed: bool = False
    """Whether ``additionalProperties: false`` was set. An open schema is a suggestion."""
    strict: bool | None = None
    runtime: str = "authored"
    schema_native: bool = True
    """False when the runtime emits its own format and this is our normalisation."""

    def param(self, name: str) -> Param | None:
        for item in self.params:
            if item.name == name:
                return item
        return None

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


@dataclass(frozen=True, slots=True)
class Loss:
    """One thing the authored contract said that the derived one does not.

    ``kind`` is one of ``tool_description``, ``param_description``,
    ``param_type``, ``items_type``, ``required``, ``closed``, ``param_missing``,
    ``docstring_leak``.
    """

    kind: str
    where: str = ""
    detail: str = ""


@dataclass(frozen=True, slots=True)
class ArgumentCheck:
    """A recording of one tool called with an argument its own schema forbids.

    Executed, not asserted. ``plan_steps(goal_id="one", steps=["a"])`` against a
    schema that says ``goal_id`` is an integer.
    """

    runtime: str
    body_ran: int = 0
    """How many times the function body was entered. Non-zero is a finding."""
    returned: str | None = None
    raised: str | None = None
    message: str = ""
    """What the model would be shown. ``""`` when nothing reaches it."""

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> ArgumentCheck:
        return cls(
            runtime=str(raw["runtime"]),
            body_ran=int(raw.get("body_ran", 0)),
            returned=None if raw.get("returned") is None else str(raw["returned"]),
            raised=None if raw.get("raised") is None else str(raw["raised"]),
            message=str(raw.get("message", "")),
        )


@dataclass(frozen=True, slots=True)
class Bound:
    """The knob a runtime gives you, and what it counts.

    ``gate`` is ``"before"`` if the bound is checked before the request is sent
    and ``"after"`` if it is checked once the request has already been paid for.
    """

    runtime: str
    knob: str = ""
    counts: tuple[str, ...] = ()
    gate: str = "after"
    partial: bool = False
    """Whether a breach returns the run so far."""

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> Bound:
        return cls(
            runtime=str(raw["runtime"]),
            knob=str(raw.get("knob", "")),
            counts=tuple(str(c) for c in raw.get("counts", ())),
            gate=str(raw.get("gate", "after")),
            partial=bool(raw.get("partial", False)),
        )


@dataclass(frozen=True, slots=True)
class Surface:
    """Public attribute names on the object one runtime hands back at the end.

    Names only -- no run happened. Running seven runtimes to completion would
    need seven keys and would measure whichever model answered.
    """

    runtime: str
    version: str = ""
    result: tuple[str, ...] = ()
    usage: tuple[str, ...] = ()
    bound: Bound = field(default_factory=lambda: Bound("unknown"))

    @property
    def reachable(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.result) | set(self.usage)))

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

    ``kind`` is ``"field"`` when the runtime hands it to you, ``"derived"`` when
    you can compute it from something it does hand you, and ``"none"`` when
    there is nothing to compute it from.
    """

    field: str
    kind: str
    path: str = ""


@dataclass(frozen=True, slots=True)
class Observation:
    """Everything one runtime did with the shared stimulus, on one version."""

    runtime: str
    version: str = ""
    contracts: tuple[Contract, ...] = ()
    incomplete: Contract | None = None
    """What it derived from the same function with its ``Args:`` block removed."""
    incomplete_error: str | None = None
    """...or the exception it raised instead of deriving anything."""
    bad_argument: ArgumentCheck | None = None
    failing_tool: ArgumentCheck | None = None
    surface: Surface | None = None

    def contract(self, name: str) -> Contract | None:
        for item in self.contracts:
            if item.name == name:
                return item
        return None

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> Observation:
        def maybe(key: str, reader: Any) -> Any:
            return None if raw.get(key) is None else reader(raw[key])

        return cls(
            runtime=str(raw["runtime"]),
            version=str(raw.get("version", "")),
            contracts=tuple(Contract.from_json(c) for c in raw.get("contracts", ())),
            incomplete=maybe("incomplete", Contract.from_json),
            incomplete_error=maybe("incomplete_error", str),
            bad_argument=maybe("bad_argument", ArgumentCheck.from_json),
            failing_tool=maybe("failing_tool", ArgumentCheck.from_json),
            surface=maybe("surface", Surface.from_json),
        )


# --------------------------------------------------------------------------
# The contract that was authored
# --------------------------------------------------------------------------

AUTHORED: Mapping[str, Contract] = {
    "show_todos": Contract(
        name="show_todos",
        description="List every todo on the board, goals and steps, oldest first.",
        params=(),
        closed=True,
        strict=True,
    ),
    "plan_steps": Contract(
        name="plan_steps",
        description="Break a goal into an ordered checklist of steps on the board.",
        params=(
            Param("goal_id", "integer", None, "The id of the goal to break down.", True),
            Param(
                "steps",
                "array",
                "string",
                "Short descriptions of the steps to take, in order.",
                True,
            ),
        ),
        closed=True,
        strict=True,
    ),
    "complete_task": Contract(
        name="complete_task",
        description="Mark a todo done and record a short summary of what was accomplished.",
        params=(
            Param("task_id", "integer", None, "The id of the todo to mark done.", True),
            Param("result", "string", None, "A short summary of what was accomplished.", True),
        ),
        closed=True,
        strict=True,
    ),
    "plan_steps_bare": Contract(
        name="plan_steps_bare",
        description="Break a goal into an ordered checklist of steps on the board.",
        params=(
            Param("goal_id", "integer", None, "", True),
            Param("steps", "array", "string", "", True),
        ),
        closed=True,
        strict=True,
    ),
}
"""What the three functions actually claim, and deliberately not any runtime's answer.

If one runtime were the reference, this exercise would only measure how far the
other seven are from that one.

``plan_steps_bare`` is the same tool with no parameter descriptions, which is
what "an incomplete docstring" means: the author left them out.
"""


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


def load_observations(path: str | pathlib.Path | None = None) -> dict[str, Observation]:
    """Read the recordings, refusing a file that does not declare where it came from.

    A file *recorded* from eight runtimes and a file somebody *wrote* to make a
    table look tidy are the same bytes, and only one of them is evidence.
    """
    target = pathlib.Path(path or DATA / "contracts.json")
    raw = json.loads(target.read_text(encoding="utf-8"))
    if raw.get("source") != "recorded":
        raise ValueError(f"{target} does not declare source='recorded'; refusing to load it")
    return {o["runtime"]: Observation.from_json(o) for o in raw["observations"]}


def load_facts(path: str | pathlib.Path | None = None) -> dict[str, Any]:
    """Version-level facts: what each number in this part is quoted at."""
    target = pathlib.Path(path or DATA / "facts.json")
    raw: dict[str, Any] = json.loads(target.read_text(encoding="utf-8"))
    if raw.get("source") != "recorded":
        raise ValueError(f"{target} does not declare source='recorded'")
    return raw


def load_footprints(path: str | pathlib.Path | None = None) -> list[dict[str, Any]]:
    """What each runtime costs to install, from uv's own resolution."""
    target = pathlib.Path(path or DATA / "footprint.json")
    raw = json.loads(target.read_text(encoding="utf-8"))
    if raw.get("source") != "recorded":
        raise ValueError(f"{target} does not declare source='recorded'")
    footprints: list[dict[str, Any]] = raw["footprints"]
    return footprints


def bounds() -> dict[str, Bound]:
    """Each runtime's bound, read off the recorded surfaces."""
    return {
        name: observed.surface.bound
        for name, observed in load_observations().items()
        if observed.surface
    }


def contracts_for(
    tool: str, observations: Mapping[str, Observation] | None = None
) -> list[Contract]:
    """Every runtime's derivation of one tool, in :data:`RUNTIMES` order."""
    observed = observations or load_observations()
    out: list[Contract] = []
    for name in RUNTIMES:
        found = observed[name].contract(tool)
        if found is not None:
            out.append(found)
    return out


def json_payload(contracts: Sequence[Contract]) -> list[dict[str, Any]]:
    """The tool block as it would be sent, for :func:`prefix_chars` to measure.

    Given to you because the exact encoding is not the lesson -- what it costs
    is. Serialise it with ``json.dumps(payload, sort_keys=True,
    separators=(",", ":"))`` and count the characters.
    """
    return [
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
