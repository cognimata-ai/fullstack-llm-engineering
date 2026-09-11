"""What a supervisor sends a worker, and what the boundary does to it.

Part 17 measured what a *runtime* makes of the tool you wrote: eight frameworks
handed the same three functions derived eight different contracts, and five of
eight left ``additionalProperties`` open without saying so. That boundary is
between your Python and the JSON a model receives.

A multi-agent system has a second boundary of exactly the same kind, one level
up, and nobody measures it. When a supervisor delegates, everything the worker
will ever know about the task has to cross a **packet**: the objective, the
facts already established, the tool allowlist, the constraints, the bound, and
the shape of the answer expected back. The worker does not share the
supervisor's conversation -- that is what makes it a separate agent rather than
a function call -- so whatever the packet drops is simply gone.

``bryanyzhu``'s delegation lesson writes that packet down as nine fields.
``ed-donner``'s deep-research manager, the best-regarded implementation in the
pool, sends **two of them, flattened into one prose string**::

    input_message = f"Search term: {item.query}\\nReason for searching: {item.reason}"
    result = await Runner.run(search_agent, input_message)

and the receiving agent's own instructions open *"Given a search term"* -- so
the second of the two fields has no consumer. That is not a criticism of a good
repository. It is what the shape of a text boundary does to a structured intent,
and it is Part 13's finding about a one-slot tool grammar arriving one level up:
:func:`fsllm.react.round_trip` asked whether a tool call survived being rendered
and read back, and this asks the same question about a delegation.

Four things this module is:

* **A packet you can subtract.** :class:`Packet` is the nine fields typed, and
  :func:`losses` returns :class:`fsllm.contract.Loss` records -- the same record
  type, deliberately, because this is the same measurement at a different
  boundary.
* **A round trip with no model in it.** :func:`render` writes a packet the way a
  *perfectly compliant* supervisor would; :func:`parse` reads it the way the
  worker's loop would; :func:`survives` asks whether the same request came out.
  Three dialects. Unlike Part 13's two, they are totally **ordered** -- and
  the reason is worth the sentence: those two framed one slot two ways, while
  these differ in how many slots they have at all. :func:`structural` is that
  count, and it separates a loss you could escape your way out of from one you
  cannot.
* **A result contract.** :meth:`Packet.result_contract` hands the promised
  answer shape to :mod:`fsllm.contract` directly, because a result schema *is* a
  schema. :func:`needs_interpreting` is the cost bryanyzhu names and nobody
  prices: a worker that returns prose costs the supervisor another model call.
* **A classifier over what came back.** :func:`classify_return`, with Part 15's
  rule at a new boundary -- classify a fault or do not retry it -- and with the
  one class it honestly cannot reach named rather than guessed at.

Nothing here needs a model, a network or a framework. Authored here, from
``bryanyzhu/agentic-ai-system-course`` (MIT) for the packet's field list and
``ed-donner/agents`` (MIT) for the prose dialect. See
``parts/part-18-multi-agent/REFERENCES.md``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from fsllm.contract import Contract, Fidelity, Loss, Param
from fsllm.errors import ConfigError

__all__ = [
    "DIALECTS",
    "PACKET_FIELDS",
    "Dialect",
    "Packet",
    "Report",
    "classify_return",
    "fidelity",
    "losses",
    "needs_interpreting",
    "parse",
    "promised",
    "render",
    "round_trip",
    "structural",
    "survives",
    "tighter",
]

Dialect = Literal["prose", "labelled", "json"]

DIALECTS: tuple[Dialect, ...] = ("prose", "labelled", "json")
"""The three ways a delegation actually gets written, worst first.

``prose`` is what the pool ships: a handful of fields interpolated into a
sentence, sent as the worker's first user message. ``labelled`` is what a
careful person writes when they notice the first one losing things. ``json`` is
what a structured-output path gives you, and it is the only one that survives
every packet in this part's fixture -- at the cost of a model that can emit it,
which on the local path is not a given.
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
"""bryanyzhu's ``DelegationPacket``, field for field.

Written down as data rather than as prose so that "how many of these crossed"
is a number instead of an impression. The order is the source's.
"""

_LABELS: dict[str, str] = {
    "role": "Role",
    "objective": "Objective",
    "context": "Context",
    "tools": "Tools",
    "constraints": "Constraints",
    "max_steps": "Max steps",
    "max_usd": "Max USD",
    "returns": "Returns",
    "depth": "Depth",
}

_LABEL_LINE = re.compile(r"^([A-Z][A-Za-z ]{1,20}):\s?(.*)$")

_PROSE_HEAD = "Search term: "
_PROSE_TAIL = "Reason for searching: "


# --------------------------------------------------------------------------
# The packet
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Packet:
    """Everything a worker will ever know about the task it was given.

    The nine fields of ``bryanyzhu``'s ``DelegationPacket``, typed. Frozen,
    because a packet that the supervisor edits after sending is a packet whose
    losses cannot be measured -- the same reason a loop's prefix is built once.

    Attributes:
        role: Which specialist this is for. The supervisor picks by name, so a
            role the receiving end does not recognise is a silent mis-route.
        objective: The subtask, in prose. The one field every implementation in
            the pool sends.
        context: Facts the supervisor has already established. **The expensive
            field and the one most often dropped**: every fact that does not
            cross is a tool call the worker pays to make again, and Part 13
            measured what a repeated lookup does to a loop's bill.
        tools: The allowlist, which should be *tighter* than the parent's. See
            :func:`tighter` -- a packet that names every tool the supervisor has
            has delegated the work and kept none of the benefit.
        constraints: Rules the answer must respect. Dropping one is invisible
            until the answer breaks it, which is the failure the chapter's
            fixture is built around.
        max_steps: The worker's own step ceiling.
        max_usd: The worker's own spend ceiling. Zero means "not bounded here",
            which :func:`fsllm.contract.bounds_a_resource` has already argued is
            the answer that matters.
        returns: The result contract, as :class:`fsllm.contract.Param` records,
            so :mod:`fsllm.contract` scores it with no adapter in between.
        depth: Remaining delegation depth. Decremented on every spawn; at zero
            the worker may not delegate further. bryanyzhu's depth-1 default.

    Note:
        ``context`` and ``constraints`` are tuples of separate items on purpose.
        A list that crosses the boundary as one blob of prose is the loss
        :func:`losses` calls ``list_flattened``, and it is invisible if the
        field was a string on both sides.
    """

    role: str
    objective: str
    context: tuple[str, ...] = ()
    tools: tuple[str, ...] = ()
    constraints: tuple[str, ...] = ()
    max_steps: int = 0
    max_usd: float = 0.0
    returns: tuple[Param, ...] = ()
    depth: int = 0

    def __post_init__(self) -> None:
        if not self.role:
            raise ConfigError("a packet with no role cannot be routed to a specialist")
        if not self.objective:
            raise ConfigError(
                "a packet with no objective is the 'look into this' delegation "
                "bryanyzhu's lesson opens by warning about"
            )

    @property
    def populated(self) -> tuple[str, ...]:
        """The fields this packet actually carries something in, in field order.

        The denominator for everything else. A packet that left ``constraints``
        empty has not *lost* them at the boundary, and counting it as a loss
        would make an under-specified delegation look like a lossless one.
        """
        return tuple(name for name in PACKET_FIELDS if getattr(self, name))

    def result_contract(self) -> Contract:
        """The promised answer shape, as a :class:`fsllm.contract.Contract`.

        Literal reuse rather than an analogy: a result schema is a schema, so
        the function that scored what ``langchain``'s ``@tool`` did to your
        arguments scores what a supervisor asked a worker to return, with no
        adapter in between. ``closed`` is true because a worker that returns
        extra fields the parent did not ask for is the wall-of-text failure
        bryanyzhu lists, and the parent pays to read them.
        """
        return Contract(
            name=self.role,
            description=self.objective,
            params=self.returns,
            closed=True,
            runtime="authored",
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "objective": self.objective,
            "context": list(self.context),
            "tools": list(self.tools),
            "constraints": list(self.constraints),
            "max_steps": self.max_steps,
            "max_usd": self.max_usd,
            "returns": [item.to_json() for item in self.returns],
            "depth": self.depth,
        }

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> Packet:
        return cls(
            role=str(raw.get("role", "")),
            objective=str(raw.get("objective", "")),
            context=tuple(str(item) for item in raw.get("context", ())),
            tools=tuple(str(item) for item in raw.get("tools", ())),
            constraints=tuple(str(item) for item in raw.get("constraints", ())),
            max_steps=int(raw.get("max_steps", 0)),
            max_usd=float(raw.get("max_usd", 0.0)),
            returns=tuple(Param.from_json(item) for item in raw.get("returns", ())),
            depth=int(raw.get("depth", 0)),
        )


@dataclass(frozen=True, slots=True)
class Report:
    """What the worker hands back, and whether anyone could check it.

    Attributes:
        role: Who produced it.
        text: The answer as the worker wrote it. Always populated -- a worker
            that failed still says something, and the supervisor reads it either
            way.
        fields: What could be pulled out of ``text`` against the packet's
            ``returns``, where anything could. Empty when the worker replied in
            prose, which is the common case and the expensive one.
        ok: Whether the worker's own run succeeded. Distinct from whether the
            *answer* is right, which nothing here can see -- see
            :func:`classify_return`.
        error: Short description when ``ok`` is false.
        calls: Model calls the worker spent.
        tokens: Tokens the worker spent.
        cost_usd: What the worker spent, for the parent's budget roll-up.
        tools_used: Which tools ran, for audit.
    """

    role: str
    text: str = ""
    fields: Mapping[str, Any] = field(default_factory=dict)
    ok: bool = True
    error: str | None = None
    calls: int = 0
    tokens: int = 0
    cost_usd: float = 0.0
    tools_used: tuple[str, ...] = ()


# --------------------------------------------------------------------------
# Rendering and parsing: the boundary itself
# --------------------------------------------------------------------------


def render(packet: Packet, *, dialect: Dialect = "labelled") -> str:
    """Write ``packet`` the way a **perfectly compliant** supervisor would.

    Perfectly compliant matters. Part 13 measured a text tool grammar by
    rendering exactly what the format asks for and reading it back, so that any
    loss was the grammar's rather than the model's. The same move here: if a
    packet does not survive this, no model was involved in losing it.

    Args:
        packet: What the supervisor meant.
        dialect: How it gets written down. See :data:`DIALECTS`.

    Returns:
        The worker's first user message.

    Note:
        ``prose`` is ``ed-donner``'s two-field interpolation, reproduced
        faithfully including the fact that it has nowhere to put seven of the
        nine fields. It is not a straw man -- it is the shape of the boundary in
        the most-copied multi-agent example in the pool, and the point of
        including it is that its losses are structural rather than accidental.
    """
    if dialect == "json":
        return json.dumps(packet.to_json(), indent=2, sort_keys=True)
    if dialect == "prose":
        return f"{_PROSE_HEAD}{packet.objective}\n{_PROSE_TAIL}{packet.role}"
    if dialect != "labelled":
        raise ConfigError(f"unknown dialect {dialect!r}; expected one of {list(DIALECTS)}")

    lines: list[str] = [
        f"{_LABELS['role']}: {packet.role}",
        f"{_LABELS['objective']}: {packet.objective}",
    ]
    for name in ("context", "tools", "constraints"):
        items: tuple[str, ...] = getattr(packet, name)
        if items:
            lines.append(f"{_LABELS[name]}:")
            lines.extend(f"- {item}" for item in items)
    if packet.max_steps:
        lines.append(f"{_LABELS['max_steps']}: {packet.max_steps}")
    if packet.max_usd:
        lines.append(f"{_LABELS['max_usd']}: {packet.max_usd}")
    if packet.returns:
        lines.append(f"{_LABELS['returns']}:")
        lines.extend(f"- {item.name} ({item.type}): {item.description}" for item in packet.returns)
    if packet.depth:
        lines.append(f"{_LABELS['depth']}: {packet.depth}")
    return "\n".join(lines)


def parse(text: str, *, dialect: Dialect = "labelled", role: str = "") -> Packet:
    """Read a rendered packet back the way the worker's loop would.

    The most forgiving reader the dialect allows, for the same reason Part 13
    parsed with the most forgiving parser its grammar allowed: a strict reader
    would attribute the format's losses to the reader.

    Args:
        text: The message as the worker received it.
        dialect: Which shape to read it as.
        role: Fallback role, for a dialect with nowhere to carry one. The
            ``prose`` dialect has no role field -- ``ed-donner``'s specialist is
            identified by *which agent object the manager called*, which is real
            information the message itself does not hold -- so a reader that
            invented one would be scoring the wrong thing.

    Returns:
        The packet as the worker understood it. Comparing this to what was sent
        is the whole measurement.
    """
    if dialect == "json":
        return Packet.from_json(json.loads(text))
    if dialect == "prose":
        objective, _, tail = text.partition("\n")
        stated = tail[len(_PROSE_TAIL) :].strip() if tail.startswith(_PROSE_TAIL) else ""
        return Packet(
            role=stated or role or "worker",
            objective=objective[len(_PROSE_HEAD) :] if objective.startswith(_PROSE_HEAD) else text,
        )
    if dialect != "labelled":
        raise ConfigError(f"unknown dialect {dialect!r}; expected one of {list(DIALECTS)}")

    values: dict[str, Any] = {"role": role or "worker", "objective": ""}
    lists: dict[str, list[str]] = {"context": [], "tools": [], "constraints": []}
    returns: list[Param] = []
    inverse = {label: name for name, label in _LABELS.items()}
    current = ""
    for line in text.splitlines():
        item = line.strip()
        if item.startswith("- ") and current:
            body = item[2:]
            if current == "returns":
                returns.append(_parse_return(body))
            elif current in lists:
                lists[current].append(body)
            continue
        match = _LABEL_LINE.match(line)
        if match is None:
            # A continuation line, or prose the supervisor let through. It
            # belongs to whatever field was open; with none open it is lost, and
            # that loss is the measurement rather than a bug in this reader.
            if current == "objective":
                values["objective"] = f"{values['objective']}\n{line}".strip()
            continue
        name = inverse.get(match.group(1), "")
        if not name:
            current = ""
            continue
        current, rest = name, match.group(2).strip()
        if name in ("role", "objective"):
            values[name] = rest
        elif name == "max_steps":
            values[name] = int(rest or 0)
        elif name == "max_usd":
            values[name] = float(rest or 0.0)
        elif name == "depth":
            values[name] = int(rest or 0)
    return Packet(
        role=values["role"] or role or "worker",
        objective=values["objective"],
        context=tuple(lists["context"]),
        tools=tuple(lists["tools"]),
        constraints=tuple(lists["constraints"]),
        max_steps=int(values.get("max_steps", 0)),
        max_usd=float(values.get("max_usd", 0.0)),
        returns=tuple(returns),
        depth=int(values.get("depth", 0)),
    )


def structural(dialect: Dialect) -> tuple[str, ...]:
    """Which packet fields this dialect has **no slot for**. Sorted by field order.

    The distinction that decides whether a loss is worth arguing about, and it
    needs no packet, no model and no fixture -- it is a property of the format.

    * A **structural** loss is a field the dialect cannot carry at all. Writing
      the delegation more carefully does not help; the slot does not exist.
      ``prose`` is missing seven of the nine, which is the honest reason it is
      in this part rather than a straw man: ``ed-donner``'s manager is not
      careless, it is using a boundary with two slots to carry an intent with
      nine fields, exactly as Part 13's one-slot tool grammar forced a
      schema-free registry.
    * A **collisional** loss is a field the dialect *does* carry, lost because
      the content ran into the framing -- a newline inside a constraint, an
      empty item in a list. :func:`losses` reports those as ``field_changed`` or
      ``list_flattened``, and they are fixable by escaping.

    A dialect returning ``()`` here can still lose things. It means every loss
    it does have is the second kind.
    """
    if dialect == "prose":
        return tuple(name for name in PACKET_FIELDS if name not in ("role", "objective"))
    if dialect in ("labelled", "json"):
        return ()
    raise ConfigError(f"unknown dialect {dialect!r}; expected one of {list(DIALECTS)}")


def _parse_return(body: str) -> Param:
    """``name (type): description`` back into a :class:`Param`."""
    head, _, description = body.partition(": ")
    name, _, rest = head.partition(" (")
    return Param(
        name=name.strip(),
        type=rest.rstrip(")").strip(),
        description=description.strip(),
    )


def round_trip(packet: Packet, *, dialect: Dialect = "labelled") -> Packet:
    """``render`` then ``parse``. What the worker ends up holding."""
    return parse(render(packet, dialect=dialect), dialect=dialect, role=packet.role)


def survives(packet: Packet, *, dialect: Dialect = "labelled") -> bool:
    """Did the same delegation come out the other side?

    Compares only the fields the packet actually populated, so an
    under-specified delegation is not scored as a lossless one -- see
    :attr:`Packet.populated`.
    """
    return not losses(packet, round_trip(packet, dialect=dialect))


# --------------------------------------------------------------------------
# Subtraction
# --------------------------------------------------------------------------


def losses(sent: Packet, received: Packet) -> tuple[Loss, ...]:
    """Everything the supervisor knew that the worker did not receive.

    Returns :class:`fsllm.contract.Loss` records. The same record type as Part
    17's, deliberately: this is the same measurement -- what a boundary does to
    a contract -- at a boundary one level up, and giving it a parallel type
    would invite the two tables to be read as unrelated findings.

    Six kinds, in a fixed order so two runs of the same comparison produce the
    same list:

    * ``field_missing`` -- a populated field is empty on the far side. The
      structural loss: ``prose`` has nowhere to put seven of the nine.
    * ``field_changed`` -- it arrived, altered. A constraint that crossed as
      something else is worse than one that did not cross at all, because the
      worker will obey it.
    * ``list_flattened`` -- a list of *n* items arrived as fewer. Invisible when
      both sides type the field as a string, which is why :class:`Packet` does
      not.
    * ``bound_dropped`` -- ``max_steps`` or ``max_usd`` did not cross, so the
      worker is unbounded and the parent believes otherwise. Part 15's subject
      at this boundary.
    * ``schema_dropped`` -- the result contract did not cross, so whatever comes
      back is prose and :func:`needs_interpreting` is true.
    * ``depth_dropped`` -- the remaining delegation depth did not cross, so the
      worker may spawn without limit. bryanyzhu's ``assertCanSpawnChild`` has
      nothing to read.

    A field the packet left empty is never a loss. The denominator is what was
    populated, not what the type has room for.
    """
    out: list[Loss] = []
    populated = set(sent.populated)
    for name in ("role", "objective"):
        if name not in populated:
            continue
        before, after = getattr(sent, name), getattr(received, name)
        if not after:
            out.append(Loss("field_missing", name, "did not cross the boundary"))
        elif before != after:
            out.append(Loss("field_changed", name, f"{before!r} -> {after!r}"))
    for name in ("context", "tools", "constraints"):
        if name not in populated:
            continue
        before_items: tuple[str, ...] = getattr(sent, name)
        after_items: tuple[str, ...] = getattr(received, name)
        if not after_items:
            out.append(Loss("field_missing", name, f"{len(before_items)} item(s) did not cross"))
        elif len(after_items) < len(before_items):
            out.append(
                Loss(
                    "list_flattened",
                    name,
                    f"{len(before_items)} item(s) arrived as {len(after_items)}",
                )
            )
        elif tuple(after_items) != tuple(before_items):
            out.append(Loss("field_changed", name, "the items arrived altered"))
    for name in ("max_steps", "max_usd"):
        if name in populated and not getattr(received, name):
            out.append(
                Loss(
                    "bound_dropped", name, "the worker runs unbounded and the parent does not know"
                )
            )
    if "returns" in populated:
        got = {item.name for item in received.returns}
        missing = tuple(item.name for item in sent.returns if item.name not in got)
        if len(got) == 0:
            out.append(Loss("schema_dropped", "returns", "the result contract did not cross"))
        elif missing:
            out.append(Loss("schema_dropped", "returns", f"lost {list(missing)}"))
    if "depth" in populated and not received.depth:
        out.append(Loss("depth_dropped", "depth", "the worker may spawn without a limit"))
    return tuple(out)


def fidelity(sent: Packet, received: Packet, *, dialect: str = "") -> Fidelity:
    """Score one crossing, with the losses attached.

    The denominator is :attr:`Packet.populated` -- how many fields this
    delegation actually carried something in -- so a supervisor that filled in
    all nine has more to lose than one that filled in two, which is the right
    way round and is also why ``ed-donner``'s prose dialect does not score 1.000
    by virtue of sending almost nothing.

    Returns a :class:`fsllm.contract.Fidelity`, whose rate is a property of the
    record rather than a number that can be quoted on its own. Part 17's reason
    holds unchanged: two dialects scoring the same lose different things.
    """
    found = losses(sent, received)
    total = len(sent.populated)
    return Fidelity(
        runtime=dialect or received.role or "worker",
        tool=sent.role,
        kept=max(total - len(found), 0),
        total=total,
        losses=found,
    )


def tighter(packet: Packet, parent_tools: Sequence[str]) -> bool:
    """Is the worker's allowlist actually narrower than the supervisor's?

    The question worth asking before any of the rest, because a specialist
    handed every tool the parent has is not a specialist. bryanyzhu lists the
    tighter tool list as one of the four reasons to delegate at all, and it is
    the one that is checkable at construction -- Part 04's capstone already
    lints tools at startup, and this is one more line in that lint.

    A packet naming *no* tools is not tighter: it is a worker with either
    everything or nothing, and which one it is depends on the receiving loop.
    """
    if not packet.tools:
        return False
    return set(packet.tools) < set(parent_tools)


# --------------------------------------------------------------------------
# What comes back
# --------------------------------------------------------------------------


def promised(report: Report, packet: Packet) -> tuple[str, ...]:
    """Which of the promised result fields are actually present. Sorted.

    Reads :attr:`Report.fields` rather than scanning the prose, because a
    substring scan over a worker's answer is the LLM-judge-as-substring-check
    Part 11 priced at kappa +0.115. A field is present when the worker returned
    it in a shape the parent can read without asking a model.
    """
    have = set(report.fields)
    return tuple(sorted(item.name for item in packet.returns if item.name in have))


def needs_interpreting(report: Report, packet: Packet) -> bool:
    """Must the supervisor spend another model call to read this answer?

    The cost bryanyzhu names -- *"Unstructured outputs force the parent to call
    the model again to interpret them -- a second hidden cost on every
    delegation"* -- and that no implementation in the pool prices. It is not a
    rounding error: it is ``+1`` model call per delegation, so a fan of five
    specialists is five extra calls before the synthesis step, and the synthesis
    prompt carries every worker's full prose because nothing narrowed it.

    True when the packet asked for a shape and the report did not deliver every
    field of it. A packet that asked for nothing cannot be disappointed, and
    returns False -- which is worth stating plainly, because "no interpretation
    needed" there means "nothing was promised", not "the contract held".
    """
    if not packet.returns:
        return False
    return len(promised(report, packet)) < len(packet.returns)


def classify_return(report: Report, packet: Packet) -> str:
    """What kind of failure this is, in the only four classes evidence supports.

    Part 15's rule at a new boundary: *classify a fault or do not retry it*. A
    supervisor with one counter over every kind of worker failure retries a
    missing credential three times and gives up on a schema slip that a
    corrective sentence would have fixed.

    Returns one of:

    * ``"ok"`` -- the worker succeeded and returned every promised field.
    * ``"recoverable"`` -- it ran, but the result does not match the contract.
      Retry once or twice with a corrective packet; the work is done and only
      the shape is wrong.
    * ``"permanent"`` -- the worker's own run failed for a reason another
      attempt will reproduce. Route elsewhere or fail up. Following
      :func:`fsllm.govern.classify_fault`, an **unrecognised** failure counts as
      permanent rather than as a free retry.
    * ``"unknown"`` -- it returned the right shape, and whether the content is
      true is not visible from here.

    That last class is the honest one. bryanyzhu calls it *silent* and it is the
    hardest of the three; naming it ``silent`` here would claim this function
    detects it. It does not, and it cannot: a well-shaped wrong answer and a
    well-shaped right one are the same object to every check in this module.
    Catching it needs a verifier with independent access to the evidence --
    :class:`fsllm.bench.Verifier` -- which is an argument this deliberately does
    not take, so that nobody reads ``"unknown"`` as a clean bill of health.
    """
    if not report.ok:
        return "permanent"
    if needs_interpreting(report, packet):
        return "recoverable"
    if not report.text.strip():
        return "recoverable"
    return "ok" if packet.returns else "unknown"


def with_context(packet: Packet, facts: Sequence[str]) -> Packet:
    """A copy of ``packet`` carrying ``facts`` the supervisor already established.

    The convenience that makes the expensive thing explicit. Every fact added
    here is a tool call the worker does not repeat and a token the supervisor
    pays for twice -- once in its own conversation and once in this packet --
    which is the trade :func:`fsllm.team.context_tax` prices.
    """
    return replace(packet, context=tuple(facts))
