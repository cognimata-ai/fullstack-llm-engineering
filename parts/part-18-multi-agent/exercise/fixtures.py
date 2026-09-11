"""Records, data and helpers shared by the starter, the solution and the grader.

Written down once so the three cannot drift. Nothing here needs a model, a key,
a network or a framework: a delegation boundary's losses are settled before the
first token, and a topology's call count is settled before the first task, so
both are arithmetic and arithmetic can be graded.

The records are deliberately *this exercise's own* rather than imports from
:mod:`fsllm.handoff` and :mod:`fsllm.team`. You are writing the arithmetic, and
handing you the library's version of it would leave nothing to write.
"""

from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass, field
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE.parent / "data"
"""This part's own fixtures.

Named from this file rather than counted up with ``parents[N]``. Part 13's
catalogue lives under ``part-13-agent-loop/data`` and Part 16's graph specs
under ``part-16-langgraph/data``; a relative hop lands on whichever part the
file was last copied into, and the failure is a plausible-looking wrong number
rather than a crash.
"""

PACKET_FIELDS: tuple[str, ...] = (
    "role",
    "objective",
    "context",
    "tools",
    "constraints",
    "max_steps",
    "max_usd",
    "returns",
    "depth",
)
"""The nine fields of a delegation packet, in the order the source lists them.

``bryanyzhu``'s ``DelegationPacket``: who the specialist is, what it must do,
what is already known, what it may use, what it must respect, what it may spend,
what it must return, and how much further it may delegate.
"""

DIALECTS: tuple[str, ...] = ("prose", "labelled", "json")
"""How a delegation actually gets written down, worst first.

``prose`` is ``ed-donner``'s: two fields interpolated into a sentence and sent as
the worker's first message. ``labelled`` is one ``Key: value`` line per field,
with list items as bullets. ``json`` is the whole packet encoded.
"""

RESOURCES: tuple[str, ...] = ("max_steps", "max_usd")
"""The two packet fields that bound what a worker may spend."""

RECORD_FIELDS: tuple[str, ...] = (
    "steps",
    "tool_calls",
    "tool_errors",
    "parse_errors",
    "fabricated",
    "repeats",
    "usage",
    "cost_usd",
    "interventions",
)
"""Part 13's nine numbers, per agent.

Part 17 asked seven third-party agent runtimes for these and found
``tool_errors``, ``parse_errors`` and ``repeats`` absent from all seven. A team
has nine per member, and the system-level answer exists only if somebody writes
the addition.
"""


@dataclass(frozen=True, slots=True)
class Packet:
    """What a supervisor sends a worker.

    Everything the worker will ever know about the task. It does not share the
    supervisor's conversation -- that is what makes it a separate agent rather
    than a function call -- so whatever this drops is gone.
    """

    role: str
    objective: str
    context: tuple[str, ...] = ()
    tools: tuple[str, ...] = ()
    constraints: tuple[str, ...] = ()
    max_steps: int = 0
    max_usd: float = 0.0
    returns: tuple[str, ...] = ()
    depth: int = 0

    @property
    def populated(self) -> tuple[str, ...]:
        """The fields this packet actually carries something in, in field order."""
        return tuple(name for name in PACKET_FIELDS if getattr(self, name))

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> Packet:
        return cls(
            role=str(raw.get("role", "")),
            objective=str(raw.get("objective", "")),
            context=tuple(str(item) for item in raw.get("context", ())),
            tools=tuple(str(item) for item in raw.get("tools", ())),
            constraints=tuple(str(item) for item in raw.get("constraints", ())),
            max_steps=int(raw.get("max_steps", 0)),
            max_usd=float(raw.get("max_usd", 0.0)),
            returns=tuple(str(item.get("name", "")) for item in raw.get("returns", ())),
            depth=int(raw.get("depth", 0)),
        )


@dataclass(frozen=True, slots=True)
class Loss:
    """One thing the supervisor knew that the worker did not receive.

    Attributes:
        kind: ``field_missing``, ``field_changed``, ``list_flattened``,
            ``bound_dropped``, ``schema_dropped`` or ``depth_dropped``.
        where: Which field.
    """

    kind: str
    where: str = ""

    def describe(self) -> str:
        return f"{self.kind}[{self.where}]"


@dataclass(frozen=True, slots=True)
class Crossing:
    """One delegation, as the record of it: sent, received, and what came back.

    Attributes:
        member: Who it went to.
        sent: The packet as the supervisor meant it.
        received: The packet as the worker read it.
        report: What the worker returned, as text.
        fields: The promised fields the parent could read without a model.
        ok: Whether the worker's own run succeeded.
    """

    member: str
    sent: Packet
    received: Packet
    report: str = ""
    fields: tuple[str, ...] = ()
    ok: bool = True


@dataclass(frozen=True, slots=True)
class Spec:
    """A topology, described as data so its cost can be priced before it runs.

    Attributes:
        kind: ``solo``, ``pipeline``, ``delegated`` or ``blackboard``.
        workers: How many specialists. Zero for ``solo``.
        max_steps: Each loop's own step ceiling.
        rounds: ``blackboard`` only: how many times each member runs.
        delegations: ``delegated`` only: how many crossings the supervisor made.
            It is an argument because it is the output of the supervisor's first
            call rather than a constructor setting -- which is the finding.
        interprets: Whether each report costs the supervisor a model call to read.
    """

    kind: str
    workers: int = 0
    max_steps: int = 4
    rounds: int = 1
    delegations: int = 0
    interprets: bool = False


@dataclass(frozen=True, slots=True)
class Tax:
    """What the extra agents cost, in tokens, split by the boundary that charged it."""

    prefix: int = 0
    restated: int = 0
    reports: int = 0
    interpretation: int = 0

    @property
    def total(self) -> int:
        return self.prefix + self.restated + self.reports + self.interpretation


@dataclass(frozen=True, slots=True)
class MemberRecord:
    """One agent's nine numbers, as the team's record carries them."""

    name: str
    numbers: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Arm:
    """One row of the comparison table.

    Attributes:
        name: Which topology.
        tools: The tool names this arm could reach. Two rows whose tool sets
            differ are not two arms of one experiment.
        bound: ``per-team`` or ``per-member``. A team whose members each got the
            solo agent's ``max_steps`` got ``agents`` times the budget.
        agents: How many agents ran.
        passed: Tasks answered correctly.
        tasks: Tasks attempted.
        tokens: Total tokens.
        lost_fields: Packet fields that did not survive the crossings.
    """

    name: str
    tools: tuple[str, ...] = ()
    bound: str = "per-team"
    agents: int = 1
    passed: int = 0
    tasks: int = 0
    tokens: int = 0
    lost_fields: int = 0

    @property
    def rate(self) -> float:
        return 0.0 if not self.tasks else self.passed / self.tasks


# --- the committed fixtures ---------------------------------------------------


def load_packets() -> dict[str, list[tuple[str, Packet, str]]]:
    """``../data/packets.json``, by declared layer.

    Two layers, never one blended rate. The derived layer is the packets the
    topologies actually build; the authored layer is the awkward-but-real ones,
    each carrying the piece of framing it collides with.
    """
    payload = json.loads((DATA / "packets.json").read_text(encoding="utf-8"))
    if not payload.get("source"):
        raise ValueError("packets.json declares no source")
    return {
        layer: [
            (str(row["id"]), Packet.from_json(row["packet"]), str(row["collision"])) for row in rows
        ]
        for layer, rows in payload["layers"].items()
    }


def render(packet: Packet, dialect: str) -> str:
    """Write ``packet`` the way a *perfectly compliant* supervisor would.

    Given to you, along with :func:`parse`, because the point of the exercise is
    what the boundary costs rather than how to write a parser. If a packet does
    not survive these two, no model was involved in losing it.
    """
    if dialect == "json":
        return json.dumps(
            {
                name: list(value) if isinstance(value, tuple) else value
                for name, value in (
                    (field_name, getattr(packet, field_name)) for field_name in PACKET_FIELDS
                )
            },
            sort_keys=True,
        )
    if dialect == "prose":
        return f"Search term: {packet.objective}\nReason for searching: {packet.role}"
    if dialect != "labelled":
        raise ValueError(f"unknown dialect {dialect!r}")
    lines = [f"Role: {packet.role}", f"Objective: {packet.objective}"]
    for name, label in (("context", "Context"), ("tools", "Tools"), ("constraints", "Constraints")):
        items: tuple[str, ...] = getattr(packet, name)
        if items:
            lines.append(f"{label}:")
            lines.extend(f"- {item}" for item in items)
    if packet.max_steps:
        lines.append(f"Max steps: {packet.max_steps}")
    if packet.max_usd:
        lines.append(f"Max USD: {packet.max_usd}")
    if packet.returns:
        lines.append("Returns:")
        lines.extend(f"- {item}" for item in packet.returns)
    if packet.depth:
        lines.append(f"Depth: {packet.depth}")
    return "\n".join(lines)


_LABELS = {
    "Role": "role",
    "Objective": "objective",
    "Context": "context",
    "Tools": "tools",
    "Constraints": "constraints",
    "Max steps": "max_steps",
    "Max USD": "max_usd",
    "Returns": "returns",
    "Depth": "depth",
}


def parse(text: str, dialect: str, role: str = "") -> Packet:
    """Read a rendered packet back the way the worker's loop would.

    The most forgiving reader each dialect allows. A strict one would charge the
    format's losses to the reader.
    """
    if dialect == "json":
        return Packet.from_json(
            {
                key: [{"name": name} for name in value] if key == "returns" else value
                for key, value in json.loads(text).items()
            }
        )
    if dialect == "prose":
        head, _, tail = text.partition("\n")
        stated = tail[len("Reason for searching: ") :].strip()
        return Packet(
            role=stated or role or "worker",
            objective=head[len("Search term: ") :] if head.startswith("Search term: ") else text,
        )
    if dialect != "labelled":
        raise ValueError(f"unknown dialect {dialect!r}")

    values: dict[str, Any] = {"role": role or "worker", "objective": ""}
    lists: dict[str, list[str]] = {"context": [], "tools": [], "constraints": [], "returns": []}
    current = ""
    for line in text.splitlines():
        item = line.strip()
        if item.startswith("- ") and current in lists:
            lists[current].append(item[2:])
            continue
        label, sep, rest = line.partition(": ")
        name = _LABELS.get(label if sep else line.rstrip(":"))
        if name is None:
            if current == "objective":
                values["objective"] = f"{values['objective']}\n{line}".strip()
            continue
        current = name
        if name in ("role", "objective"):
            values[name] = rest.strip()
        elif name == "max_usd":
            values[name] = float(rest or 0.0)
        elif name in ("max_steps", "depth"):
            values[name] = int(rest or 0)
    return Packet(
        role=str(values["role"]) or role or "worker",
        objective=str(values["objective"]),
        context=tuple(lists["context"]),
        tools=tuple(lists["tools"]),
        constraints=tuple(lists["constraints"]),
        max_steps=int(values.get("max_steps", 0)),
        max_usd=float(values.get("max_usd", 0.0)),
        returns=tuple(lists["returns"]),
        depth=int(values.get("depth", 0)),
    )


def cross(packet: Packet, dialect: str) -> Packet:
    """``render`` then ``parse``. What the worker ends up holding."""
    return parse(render(packet, dialect), dialect, role=packet.role)


def tokens(text: str) -> int:
    """A whitespace token count. Crude on purpose and identical on both sides.

    The comparison is between two encodings of the same facts, so the ratio is
    the finding and it is the same under any consistent counter.
    """
    return len(text.split())
