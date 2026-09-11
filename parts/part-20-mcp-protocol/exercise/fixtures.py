"""Records, constants and the committed frames Exercise 20 works from.

Given to you. Nothing here is the exercise -- these are the shapes the three
altitudes pass between them, plus the recordings that let every check run with
no network, no subprocess and no ``mcp`` package installed.

The three altitudes are the same server seen from three heights:

* **the frame** -- what one request looks like on the wire, and the one rule
  JSON-RPC has that nobody implements;
* **the server** -- what a revision requires of every request, and the two
  separate channels a tool call can fail on;
* **the adapter** -- what a client does to the schema before a model ever sees
  it, which is where the losses actually are.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DATA = Path(__file__).resolve().parents[1] / "data"

# --------------------------------------------------------------------------
# Revisions
# --------------------------------------------------------------------------

V2025 = "2025-11-25"
V2026 = "2026-07-28"
REVISIONS = (V2025, V2026)

VERSION_KEY = "io.modelcontextprotocol/protocolVersion"
CAPABILITIES_KEY = "io.modelcontextprotocol/clientCapabilities"
CLIENT_INFO_KEY = "io.modelcontextprotocol/clientInfo"

HANDSHAKE: dict[str, tuple[str, ...]] = {
    V2025: ("initialize", "notifications/initialized"),
    V2026: (),
}
"""Methods that must complete before any useful call, per revision.

Two, then none. SEP-2575 removes the handshake and SEP-2567 removes the session
id it issued; what the handshake used to announce once now rides on every
request in ``_meta``.
"""

MISSING_RESOURCE: dict[str, int] = {V2025: -32002, V2026: -32602}
"""The error code for a resource that is not there.

SEP-2164 replaces the MCP-custom ``-32002`` with the standard *Invalid Params*.
The quiet one: a client matching on the literal old value does not begin to
error, it begins to *not recognise*, and falls through to whatever its
unknown-error branch does.
"""

# --------------------------------------------------------------------------
# Error codes
# --------------------------------------------------------------------------

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
UNSUPPORTED_PROTOCOL_VERSION = -32022

FAULTS = ("permanent", "caller", "transient", "protocol", "unknown")
"""Part 15's fault classes, plus the one a versioned wire adds.

``protocol`` is not a retry problem and not an argument problem: the two ends
disagree about what they are speaking, and the fix is a different client.
"""


# --------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Problem:
    """A refusal: a JSON-RPC error code and a message."""

    code: int
    message: str = ""


@dataclass(frozen=True, slots=True)
class Answer:
    """What a client made of one line that arrived.

    Attributes:
        matched: Whether this frame answers the request that was waiting. A
            notification never does, and neither does a response to an earlier
            request -- which is the whole reason ``id`` is in the standard.
        result: The result member, or ``None``.
        problem: The error member, or ``None``.
        fault: Which of :data:`FAULTS` a problem belongs to, or ``""``.
    """

    matched: bool
    result: dict[str, Any] | None = None
    problem: Problem | None = None
    fault: str = ""


@dataclass(frozen=True, slots=True)
class Param:
    """One argument of a tool, in the form a model will receive it."""

    name: str
    type: str = ""
    items: str | None = None
    description: str = ""
    required: bool = True


@dataclass(frozen=True, slots=True)
class Tool:
    """One tool, as its author meant it or as a model finally receives it."""

    name: str
    description: str = ""
    params: tuple[Param, ...] = ()
    closed: bool = False

    def param(self, name: str) -> Param | None:
        for item in self.params:
            if item.name == name:
                return item
        return None


@dataclass(frozen=True, slots=True)
class Crossed:
    """What happened to one tool between its author and a model.

    Attributes:
        dropped: Claims the author made that did not arrive. Sorted strings of
            the form ``"kind:where"``.
        invented: Claims that arrived which nobody upstream made.
        faithful: How many authored claims arrived **unchanged**.
        total: How many the author made.
    """

    dropped: tuple[str, ...] = ()
    invented: tuple[str, ...] = ()
    faithful: int = 0
    total: int = 0

    @property
    def rate(self) -> float:
        return 1.0 if self.total == 0 else self.faithful / self.total


@dataclass(frozen=True, slots=True)
class ToolEntry:
    """A tool a toy server publishes: a name, a description, a schema."""

    name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=dict)
    handler: Any = None


# --------------------------------------------------------------------------
# Given helpers -- not the exercise
# --------------------------------------------------------------------------


def to_tool(published: dict[str, Any]) -> Tool:
    """A published MCP tool as a :class:`Tool`.

    Given, because reading JSON Schema is not what is being taught here. One
    decision inside it *is* worth knowing about: a parameter's ``title`` is not
    read as a description. Pydantic-derived schemas give every argument a title
    made from its own name, so ``goal_id`` arrives carrying ``"Goal Id"``, and
    counting that as documentation scores an undocumented tool as a documented
    one.
    """
    schema = published.get("inputSchema") or {}
    props = schema.get("properties") or {}
    required = set(schema.get("required") or ())
    params = []
    for name, spec in props.items():
        spec = spec if isinstance(spec, dict) else {}
        items = spec.get("items")
        params.append(
            Param(
                name=name,
                type=str(spec.get("type") or ""),
                items=str(items.get("type"))
                if isinstance(items, dict) and items.get("type")
                else None,
                description=str(spec.get("description") or ""),
                required=name in required,
            )
        )
    return Tool(
        name=str(published.get("name") or ""),
        description=str(published.get("description") or ""),
        params=tuple(params),
        closed=schema.get("additionalProperties") is False,
    )


def first_paragraph(text: str) -> str:
    """Everything up to the first blank line, stripped."""
    return text.split("\n\n")[0].strip()


def authored_tools() -> tuple[Tool, ...]:
    """The three probe tools as their author meant them, from ``data/``."""
    raw = json.loads((DATA / "tools.json").read_text())["tools"]
    return tuple(
        Tool(
            name=item["name"],
            description=item["description"],
            params=tuple(
                Param(
                    name=p["name"],
                    type=p.get("type", ""),
                    items=p.get("items"),
                    description=p.get("description", ""),
                    required=bool(p.get("required", True)),
                )
                for p in item.get("params", ())
            ),
            closed=bool(item.get("closed", False)),
        )
        for item in raw
    )


def sdk_published() -> tuple[dict[str, Any], ...]:
    """What the reference SDK actually put on the wire for those three.

    A committed recording, captured over real stdio. It is the stimulus for the
    third altitude and it is why that altitude needs nothing installed.
    """
    return tuple(json.loads((DATA / "contracts.json").read_text())["tools"])


REBUILT_TOOL: dict[str, Any] = {
    "name": "plan_steps",
    "description": "Break a goal into an ordered checklist of steps on the board.",
    "parameters": {
        "type": "object",
        "properties": {
            "goal_id": {"type": "integer", "description": "Goal Id"},
            "steps": {"type": "array", "description": "Steps"},
        },
        "required": ["goal_id", "steps"],
        "additionalProperties": False,
    },
}
"""What a client that rebuilds each parameter from scratch sends to a model.

Reconstructed from the behaviour of the audited stdio client, which was read
and never copied -- it carries no licence, which is the most restrictive state
and not the least. Four things happened here and each looks sensible alone:
the description was cut at the first blank line, every parameter was rebuilt as
``{type, description}`` so ``items`` went with the rest, a missing description
was manufactured from the parameter's own name, and the schema was closed
whatever the server said.
"""


TOY_TOOLS: tuple[ToolEntry, ...] = (
    ToolEntry(
        name="echo",
        description="Return what you were given.",
        input_schema={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
        handler=lambda args: {"text": args["text"]},
    ),
    ToolEntry(
        name="divide",
        description="Divide two numbers.",
        input_schema={
            "type": "object",
            "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
            "required": ["a", "b"],
        },
        handler=lambda args: {"value": args["a"] / args["b"]},
    ),
)
"""Two tools for the second altitude. ``divide`` raises on a zero denominator,
which is how a tool reports failure and how the two failure channels come
apart."""
