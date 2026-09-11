"""What crosses an MCP boundary, and what the adapters on its ends lose.

:mod:`fsllm.mcp` is the protocol. This is every place the protocol meets
something that is not the protocol, which is where the cost lives.

A tool crosses **three** boundaries on its way from a Python function to a
model, and the middle one is the only one anybody audits:

1. **derive** -- a Python function becomes an ``inputSchema`` on the server;
2. **transport** -- that schema becomes JSON-RPC frames and back;
3. **adapt** -- the client turns the received schema into whatever its provider
   wants in a tool block.

Stage 2 is lossless. That is worth establishing rather than assuming, because
every claim this module makes about stages 1 and 3 is subtracted from it:
:func:`wire_survives` encodes a published tool, decodes it, and compares, and
on this part's fixtures it keeps **every** field of every tool. JSON-RPC is not
where your schema goes to die.

Stages 1 and 3 are not lossless, and stage 3 is worse, because a client adapter
is a function somebody wrote in an afternoon to get a demo working and then
never looked at again. The audited stdio client in this curriculum's pool
rebuilds each parameter from scratch, keeping ``type`` and ``description`` and
nothing else. What that costs, on this part's three tools:

* ``list[str]`` arrives as a bare ``array``. The element type is dropped, which
  is Part 17's ``items_type`` loss -- and unlike there, the result is not merely
  vaguer, it is **invalid**: a provider function schema requires ``items`` on an
  array, so the tool block that gets built cannot be sent.
* ``additionalProperties`` is **invented closed**. Part 17 found five of eight
  runtimes leaving it open and called that the commonest loss; this is the
  opposite error and the same root, which is that neither end asked the other.
  A server that accepts extra arguments now faces a client that forbids them.
* A parameter with no description gets one **fabricated from its own name** --
  ``goal_id`` becomes ``"Goal Id"``. The reference SDK independently does the
  same thing, in a ``title`` field, and Part 17 found ``strands`` doing it a
  third time with ``"Parameter goal_id"``. Three implementations, three
  boundaries, one useless string, and every automated check for *presence* of a
  description passes on all three.

Then there is what the protocol has no field for at all. Part 13's
:class:`fsllm.agent.ToolResult` carries seven things about a tool that ran.
Over MCP, two arrive as fields, two the caller already knew, **two are absent**
-- and the seventh, ``error``, arrives only as English prose inside the result
content. That last one is not a shrug. Part 15's :func:`fsllm.govern.classify_fault`
reads ``ToolResult.error`` to decide whether a failure may be retried, so
porting it across an MCP boundary turns it into a substring match against a
sentence -- which is precisely the stop-rule bug Part 14 measured at 4 of 8.
:func:`carriage` computes that table rather than asserting it, and
:func:`blind_spot` names what goes dark.

The reference ``mcp`` SDK is reachable from here behind :func:`available`, and
is an optional extra that CI installs, for the same reason ``langgraph`` is:
admitting it is what makes :func:`conformance` a real check rather than a claim
about a protocol we also implemented. ``import fsllm`` never touches it, and
nothing in this part's exercise or capstone needs it.

Authored here. ``DataTalksClub/llm-zoomcamp``'s converter was **read and
re-implemented**, never copied -- it carries no licence, which is the most
restrictive state and not the least. See
``parts/part-20-mcp-protocol/REFERENCES.md``.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fsllm.contract import Contract, Fidelity, Param, fidelity
from fsllm.mcp import (
    VERSION_KEY,
    CacheHint,
    Client,
    InProcess,
    Request,
    Response,
    Server,
    is_error_result,
)

__all__ = [
    "ADAPTERS",
    "STAGES",
    "TOOL_RESULT_FIELDS",
    "Carriage",
    "Crossing",
    "Observation",
    "Prefix",
    "Report",
    "adapt",
    "available",
    "blind_spot",
    "cache_value",
    "carriage",
    "conformance",
    "crossing",
    "dropped_over_wire",
    "faithfulness",
    "load_observations",
    "observe",
    "prefix_of",
    "save_observations",
    "sdk_version",
    "to_contract",
    "to_published",
    "wire_survives",
]


STAGES: tuple[str, ...] = ("derive", "transport", "adapt")
"""The three boundaries a tool crosses, in the order it crosses them.

Naming them separately is the whole method. "Does MCP lose anything" has no
answer, because MCP is only the middle one -- and the middle one is the one
that does not.
"""


# --------------------------------------------------------------------------
# MCP tool JSON <-> Part 17's Contract
# --------------------------------------------------------------------------


def to_contract(published: Mapping[str, Any], *, runtime: str = "mcp") -> Contract:
    """One published MCP tool as a :class:`fsllm.contract.Contract`.

    Part 17's record type, reused deliberately and not re-invented: this is the
    same measurement at a different boundary, so it must produce the same
    object or the two tables cannot be read side by side. Part 18 made the same
    call with :func:`fsllm.handoff.losses`.

    ``title`` is **not** read as a description, and that decision is
    load-bearing. Pydantic-derived schemas -- which is what the reference SDK
    emits -- give every parameter a ``title`` generated from its own name and
    no ``description`` at all, so ``goal_id`` arrives carrying ``"Goal Id"``.
    Accepting that as documentation would score an undocumented tool as a
    documented one, which is the failure Part 11 named when a positive control
    saturated: an instrument that cannot report the thing it was built to find.
    """
    schema = published.get("inputSchema") or {}
    props = schema.get("properties") or {}
    required = set(schema.get("required") or ())
    params: list[Param] = []
    for name, spec in props.items():
        spec = spec if isinstance(spec, Mapping) else {}
        items = spec.get("items")
        # `title` is deliberately NOT read as a description: a pydantic-derived
        # schema gives every parameter a title made from its own name, and
        # counting that as documentation scores an undocumented tool as a
        # documented one.
        description = spec.get("description") or ""
        params.append(
            Param(
                name=name,
                type=str(spec.get("type") or ""),
                items=str(items.get("type"))
                if isinstance(items, Mapping) and items.get("type")
                else None,
                description=str(description),
                required=name in required,
            )
        )
    return Contract(
        name=str(published.get("name") or ""),
        description=str(published.get("description") or ""),
        params=tuple(params),
        closed=schema.get("additionalProperties") is False,
        strict=None,
        runtime=runtime,
        schema_native=True,
    )


def to_published(contract: Contract) -> dict[str, Any]:
    """A contract as the ``tools/list`` entry that would carry it.

    The inverse of :func:`to_contract` on everything MCP has a slot for, which
    is what makes stage 2 checkable: if these two compose to the identity, the
    only thing left to blame is an adapter.
    """
    props: dict[str, Any] = {}
    for param in contract.params:
        spec: dict[str, Any] = {}
        if param.type:
            spec["type"] = param.type
        if param.items:
            spec["items"] = {"type": param.items}
        if param.description:
            spec["description"] = param.description
        props[param.name] = spec
    schema: dict[str, Any] = {
        "type": "object",
        "properties": props,
        "required": [p.name for p in contract.params if p.required],
    }
    if contract.closed:
        schema["additionalProperties"] = False
    return {
        "name": contract.name,
        "description": contract.description,
        "inputSchema": schema,
    }


# --------------------------------------------------------------------------
# Stage 2: the transport
# --------------------------------------------------------------------------


def wire_survives(published: Mapping[str, Any]) -> bool:
    """Whether a published tool is byte-identical after a round trip.

    Part 13's :func:`fsllm.react.round_trip` and Part 18's
    :func:`fsllm.handoff.survives` asked this of a *text* dialect and got
    0.800 both times. Asking it of JSON-RPC is not a formality -- it is the
    control. A measurement that blames an adapter has to show that the thing
    underneath the adapter kept everything, or "MCP loses your schema" and
    "your client loses your schema" are indistinguishable.
    """
    frame = json.dumps(dict(published), sort_keys=True)
    return json.dumps(json.loads(frame), sort_keys=True) == frame


def dropped_over_wire(published: Mapping[str, Any]) -> tuple[str, ...]:
    """Schema keys that do not survive :func:`to_contract` and back. Sorted.

    Not a transport loss -- a *modelling* loss, and ours. ``Contract`` has five
    fields per parameter, and ``2026-07-28`` lifts ``inputSchema`` to full JSON
    Schema 2020-12 (SEP-2106), so ``oneOf``, ``$ref``, ``$defs``, ``minimum``
    and ``enum`` are all legal on the wire and none of them has a slot here.
    Reporting that is cheaper than being asked, and it is the honest limit on
    every fidelity number this module produces: a tool using composition is
    measured as if it did not.
    """
    schema = published.get("inputSchema") or {}
    props = schema.get("properties") or {}
    known = {"type", "items", "description", "title"}
    out: set[str] = set()
    for spec in props.values():
        if isinstance(spec, Mapping):
            out |= set(spec) - known
    out |= set(schema) - {"type", "properties", "required", "additionalProperties"}
    return tuple(sorted(out))


# --------------------------------------------------------------------------
# Stage 3: the client adapters
# --------------------------------------------------------------------------

Adapter = Callable[[Mapping[str, Any]], dict[str, Any]]


def _passthrough(published: Mapping[str, Any]) -> dict[str, Any]:
    """Send what the server sent.

    The dialect a careful client uses: the server published JSON Schema, the
    provider accepts JSON Schema, so hand it over. It loses nothing, it is four
    lines, and it is not what either audited client does.
    """
    return {
        "name": published.get("name", ""),
        "description": published.get("description", ""),
        "parameters": dict(published.get("inputSchema") or {}),
    }


def _first_paragraph(text: str) -> str:
    """Everything up to the first blank line.

    A reasonable-looking way to turn a docstring into a one-line description,
    and the reason a server that was careful about its ``description`` is
    punished for it: the leak Part 17 measured happens on the *server*, and
    this is the client trying to clean up after it by cutting on whitespace.
    """
    return text.split("\n\n")[0].strip()


def _rebuilt(published: Mapping[str, Any]) -> dict[str, Any]:
    """Rebuild the schema parameter by parameter, keeping type and description.

    A reconstruction of the pattern in the audited stdio client -- read for its
    behaviour and written here from scratch, since that source carries no
    licence. Four things happen, and every one of them looks reasonable in
    isolation:

    * the description is cut at the first blank line;
    * each parameter is rebuilt as ``{type, description}``, so **every other
      keyword is dropped**, ``items`` included;
    * a parameter with no description is given one made from its own name; and
    * ``additionalProperties: false`` is set unconditionally, whatever the
      server said.

    The third and fourth are the interesting ones, because they are not losses.
    They are **inventions**: the adapter asserts to the model two things the
    server never said, and Part 17's ``invented`` is the category for exactly
    that.
    """
    schema = published.get("inputSchema") or {}
    props = schema.get("properties") or {}
    rebuilt: dict[str, Any] = {}
    for name, spec in props.items():
        spec = spec if isinstance(spec, Mapping) else {}
        described = spec.get("description") or spec.get("title") or name.replace("_", " ").title()
        rebuilt[name] = {"type": spec.get("type", "string"), "description": str(described)}
    return {
        "name": published.get("name", ""),
        "description": _first_paragraph(str(published.get("description", ""))),
        "parameters": {
            "type": "object",
            "properties": rebuilt,
            "required": list(schema.get("required") or ()),
            "additionalProperties": False,
        },
    }


def _trimmed(published: Mapping[str, Any]) -> dict[str, Any]:
    """Keep the schema whole; trim only the tool description.

    The middle dialect, and the one worth knowing about, because it is what a
    client should do when a server leaks its docstring: fix the field that is
    actually wrong and touch nothing else. It is the difference between
    cleaning a description and rewriting a contract.
    """
    return {
        "name": published.get("name", ""),
        "description": _first_paragraph(str(published.get("description", ""))),
        "parameters": dict(published.get("inputSchema") or {}),
    }


ADAPTERS: Mapping[str, Adapter] = {
    "passthrough": _passthrough,
    "trimmed": _trimmed,
    "rebuilt": _rebuilt,
}
"""The three client dialects, best first.

Unlike Part 13's two text dialects, which lost **disjoint** cases, these are
totally ordered -- ``passthrough`` keeps everything ``trimmed`` keeps and
``trimmed`` keeps everything ``rebuilt`` keeps. That is the same shape Part 18
found in its three packet dialects and for the same reason: these differ in how
much of the structure they *reconstruct*, not in how they frame one slot.
"""


def adapt(published: Mapping[str, Any], dialect: str) -> dict[str, Any]:
    """Run one client adapter over one published tool."""
    if dialect not in ADAPTERS:
        raise KeyError(f"unknown adapter dialect: {dialect!r}")
    return ADAPTERS[dialect](published)


def _adapted_contract(block: Mapping[str, Any], dialect: str) -> Contract:
    """A provider tool block back as a contract, for subtraction."""
    return to_contract(
        {
            "name": block.get("name", ""),
            "description": block.get("description", ""),
            "inputSchema": block.get("parameters", {}),
        },
        runtime=dialect,
    )


# --------------------------------------------------------------------------
# All three stages at once
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Crossing:
    """One tool, carried the whole way, scored at each boundary.

    Attributes:
        tool: The tool name.
        dialect: Which client adapter was used.
        transport_ok: Whether stage 2 kept everything.
        published: Fidelity of what the *server* published against what was
            authored. Stage 1.
        delivered: Fidelity of what the *model* finally receives. Stages 1
            through 3.
        invented: Claims the model receives that nobody made -- a fabricated
            description, a closedness the server never declared. Not losses,
            and reported separately because the remedy is opposite: a loss is
            fixed by carrying more, an invention by carrying less.
    """

    tool: str
    dialect: str
    transport_ok: bool
    published: Fidelity
    delivered: Fidelity
    faithful: Fidelity
    invented: tuple[str, ...] = ()

    @property
    def adapter_cost(self) -> int:
        """Claims lost at stage 3 alone, holding stages 1 and 2 fixed.

        Never negative. An adapter that *adds* a claim has not recovered one,
        and a stage cost that can go below zero is a cost model that rewards
        fabrication -- the same defect as an nDCG whose ideal comes from the
        retrieved list.
        """
        return max(self.published.kept - self.delivered.kept, 0)

    @property
    def unfaithful(self) -> int:
        """Claims that arrive **present and not what the author wrote**.

        The gap between presence and faithfulness, and the number an audit
        checking only for presence reports as zero. Two different things land
        here and both deserve to: a description *manufactured* from a
        parameter name, and a description *over-included* because the server
        leaked its whole docstring. Neither is missing and neither is right.

        It is not the length of :attr:`invented`. An invention that happens to
        agree with the author -- an adapter closing a schema the author also
        wanted closed -- is faithful by luck and is still an invention, which
        is why the list is published beside the count rather than replaced
        by it.
        """
        return max(self.delivered.kept - self.faithful.kept, 0)

    def describe(self) -> str:
        head = (
            f"{self.tool} via {self.dialect}: "
            f"present {self.delivered.kept}/{self.delivered.total}, "
            f"faithful {self.faithful.kept}/{self.faithful.total}"
        )
        bits = [head, f"    server published {self.published.kept}/{self.published.total}"]
        bits.append(f"    adapter dropped {self.adapter_cost}, unfaithful {self.unfaithful}")
        for lost in self.delivered.losses:
            bits.append(f"    {lost.describe()}")
        for claim in self.invented:
            bits.append(f"    invented: {claim}")
        return "\n".join(bits)


def _inventions(authored: Contract, served: Contract, delivered: Contract) -> tuple[str, ...]:
    """Claims the delivered contract makes that nobody upstream made.

    Measured against what the **server published**, not against what was
    authored, and the difference is the whole point. A description the author
    wrote and the server dropped is a *loss*; the client putting a different
    one back is an *invention*. Scored against the authored contract alone the
    two cancel out and the round trip looks clean.
    """
    out: list[str] = []
    if delivered.closed and not served.closed:
        out.append("additionalProperties: false, which the server never declared")
    for param in delivered.params:
        upstream = served.param(param.name)
        if param.description and (upstream is None or not upstream.description):
            source = authored.param(param.name)
            meant = source.description if source is not None else ""
            out.append(
                f"[{param.name}] description {param.description!r} manufactured from the "
                f"parameter name" + (f"; the author wrote {meant!r}" if meant else "")
            )
    return tuple(out)


def faithfulness(authored: Contract, delivered: Contract) -> Fidelity:
    """How many authored claims arrive **unchanged**, not merely present.

    Part 17 did not need this function and this part does, which is the honest
    answer to whether its instruments transfer. :func:`fsllm.contract.fidelity`
    counts a claim as kept when the derived contract still makes one, and over
    Part 17's boundary that was right: a runtime deriving a schema from your
    docstring either carries a description or drops it, so presence and
    correctness move together.

    A client adapter breaks that. It can *manufacture* a description from the
    parameter name, and a presence check scores the manufactured one exactly
    as it scores the real one -- so on this part's tools the adapter that
    rebuilds every parameter from scratch scores **higher** than the one that
    changes nothing. An instrument that prefers the worst adapter is not a
    strict instrument, it is a broken one, and this is Part 11's rule arriving
    from the other side: there, a control that could never fire; here, a score
    that cannot fall.

    Same denominator as :func:`fsllm.contract.fidelity`, so the two are
    directly comparable and the **gap between them is the fabrication count**.
    """
    total = 1 if authored.description else 0
    kept = 1 if authored.description and delivered.description == authored.description else 0
    for item in authored.params:
        got = delivered.param(item.name)
        total += 1  # the parameter exists at all
        kept += 1 if got is not None else 0
        if item.type:
            total += 1
            kept += 1 if got is not None and got.type == item.type else 0
        if item.items is not None:
            total += 1
            kept += 1 if got is not None and got.items == item.items else 0
        if item.description:
            total += 1
            kept += 1 if got is not None and got.description == item.description else 0
        if item.required:
            total += 1
            kept += 1 if got is not None and got.required else 0
    if authored.closed:
        total += 1
        kept += 1 if delivered.closed else 0
    return Fidelity(
        runtime=delivered.runtime,
        tool=authored.name,
        kept=kept,
        total=total,
        losses=(),
    )


def crossing(authored: Contract, published: Mapping[str, Any], dialect: str) -> Crossing:
    """Carry one tool across all three boundaries and score each.

    ``authored`` is the truth -- what the tool's author meant. ``published`` is
    what the server actually put on the wire, which may already have lost
    something. The subtraction between them is stage 1; the subtraction between
    ``published`` and what the adapter emits is stage 3; and stage 2 is checked
    rather than assumed.
    """
    served = to_contract(published, runtime="server")
    block = adapt(published, dialect)
    delivered = _adapted_contract(block, dialect)
    return Crossing(
        tool=authored.name,
        dialect=dialect,
        transport_ok=wire_survives(published),
        published=fidelity(authored, served),
        delivered=fidelity(authored, delivered),
        faithful=faithfulness(authored, delivered),
        invented=_inventions(authored, served, delivered),
    )


# --------------------------------------------------------------------------
# What a process boundary carries of a tool result
# --------------------------------------------------------------------------

TOOL_RESULT_FIELDS: tuple[str, ...] = (
    "name",
    "arguments",
    "content",
    "ok",
    "error",
    "truncated",
    "elapsed_s",
)
"""The seven things Part 13's :class:`fsllm.agent.ToolResult` records.

Part 16 asked which of Part 13's nine *run* fields survive a graph runtime and
found seven absent. Part 17 asked eight tool runtimes the same question. This
asks it of a process boundary, where the population is a tool result rather
than a run, because a server runs one tool and never a loop.
"""


@dataclass(frozen=True, slots=True)
class Carriage:
    """How one ``ToolResult`` field reaches a client over MCP.

    Attributes:
        field: One of :data:`TOOL_RESULT_FIELDS`.
        kind: ``"field"`` -- the protocol has a slot and fills it.
            ``"caller"`` -- the client already knew, having sent it.
            ``"prose"`` -- present only as human-readable text inside the
            result content, recoverable only by reading English.
            ``"none"`` -- absent, with nothing to compute it from.
        where: The wire location, or ``""``.
    """

    field: str
    kind: str
    where: str = ""

    def describe(self) -> str:
        at = f" ({self.where})" if self.where else ""
        return f"{self.field}: {self.kind}{at}"


def carriage() -> tuple[Carriage, ...]:
    """Which parts of a tool result cross a process boundary, and how.

    Computed from the shape of a ``tools/call`` result rather than asserted
    from a table -- the rule :func:`fsllm.pregel.accounting` set in Part 16 and
    :func:`fsllm.contract.accounting` kept in Part 17, for the same payoff: a
    field moves the day the protocol grows a slot for it.

    ``"prose"`` is the class this boundary adds, and it is the one that costs.
    A local registry hands :func:`fsllm.govern.classify_fault` a short
    ``error`` string with four distinguishable values. MCP hands it one boolean
    and a sentence. See :func:`blind_spot`.
    """
    return (
        Carriage("name", "caller", "the client sent it"),
        Carriage("arguments", "caller", "the client sent it"),
        Carriage("content", "field", "result.content[].text"),
        Carriage("ok", "field", "result.isError"),
        Carriage("error", "prose", "result.content[].text when isError"),
        Carriage("truncated", "none"),
        Carriage("elapsed_s", "none"),
    )


def blind_spot() -> tuple[str, ...]:
    """What stops working when Part 15's instruments cross this boundary.

    Not a list of missing features -- a list of *measurements this curriculum
    already made* that cannot be made again on the far side of a process.

    Each entry names the instrument and why. The common cause is that
    ``isError`` is one bit where :class:`fsllm.agent.ToolResult` had a
    classifiable string, so every rule keyed on *which kind* of failure
    happened is reduced to matching substrings against a sentence a server
    author wrote for a human -- the same construction Part 14 scored at 4 of 8
    on eight labelled critiques, and for the same reason.
    """
    return (
        "govern.classify_fault: four fault classes collapse to one boolean, so "
        "a missing credential and a rate limit are retried alike",
        "agent.Limits.max_tool_errors: still counts, but counts one population",
        "an unknown tool and a tool that raised are the identical frame, so "
        "'stop registering this tool' and 'repair these arguments' are one signal",
        "ToolResult.truncated: no slot, so a cut result reads as a complete one",
    )


# --------------------------------------------------------------------------
# tools/list is a prefix
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Prefix:
    """What a server's ``tools/list`` costs as a cached prompt prefix.

    Part 13 priced a stable tool prefix at 0.76x of no cache and an unstable
    one at **1.24x** -- everything written, nothing ever read, no error and no
    symptom. Over MCP the prefix is somebody else's output, so its stability is
    somebody else's decision, and ``2026-07-28`` is the first revision where
    that decision is *stated*: ``ttlMs`` and ``cacheScope`` (SEP-2549).

    Stated, and the two implementations measured for this part choose
    opposites. The reference SDK ships ``ttlMs=0`` -- never cache -- and
    ``rohitg00``'s stdlib server ships sixty seconds, public. A client that
    honours the hint gets no saving from the first and a real one from the
    second, with no way to tell which it is talking to except by asking.

    Attributes:
        chars: Encoded length of the tool block.
        stable: Whether every instance asked returned byte-identical tools.

            **Across instances, not across calls**, and that distinction is
            this part's own. A ``tools/list`` built from an unsorted mapping is
            perfectly stable within one process -- a dict preserves insertion
            order, so calling twice proves nothing -- and differs between two
            processes that registered their tools in different orders. Which is
            exactly the deployment ``2026-07-28`` exists to enable: no session
            means no sticky routing, so consecutive calls are *expected* to
            land on different instances. Statelessness makes prefix stability a
            property of your fleet rather than of your process, and a
            single-process test can never see it.
        hint: What the server said about caching.
    """

    chars: int
    stable: bool
    hint: CacheHint

    @property
    def cacheable(self) -> bool:
        """Whether it is *worth* caching: the server allows it and it is stable."""
        return self.hint.cacheable and self.stable

    def describe(self) -> str:
        state = "stable" if self.stable else "UNSTABLE"
        allow = f"ttlMs={self.hint.ttl_ms} scope={self.hint.scope}"
        return f"{self.chars} chars, {state}, {allow} -> cacheable={self.cacheable}"


def _list_tools(server: Server) -> tuple[str, CacheHint]:
    """One instance's ``tools/list``, as the exact string a prefix would hash."""
    peer = Client(server.envelope.revision)
    transport = InProcess(server)
    for frame in peer.open():
        transport.send(frame)
    response = peer.call(transport, "tools/list", {})
    result = response.result or {}
    hint = CacheHint(
        int(result.get("ttlMs", 0) or 0),
        "public" if result.get("cacheScope") == "public" else "private",
    )
    return json.dumps(result.get("tools", []), sort_keys=False), hint


def prefix_of(server: Server, *others: Server) -> Prefix:
    """Ask one or more server *instances* for their tools and price the answer.

    Pass the instances a load balancer might route you to. With one, this
    measures the prefix's size and reports whatever the server said about
    caching; with two or more it also answers the question a single process
    cannot -- whether they agree.

    Part 13 priced a stable tool prefix at 0.76x of no cache and an unstable
    one at 1.24x, with no error and no symptom but a hit rate nobody checks.
    Over MCP the prefix is somebody else's output *and* somebody else's
    deployment, so the failure needs two instances to become visible at all.
    """
    first, hint = _list_tools(server)
    stable = all(_list_tools(other)[0] == first for other in others)
    return Prefix(chars=len(first), stable=stable, hint=hint)


def cache_value(prefix: Prefix, calls: int, *, write: float = 1.25, read: float = 0.10) -> float:
    """What caching this prefix costs, relative to not caching it at all.

    Part 05's arithmetic and Part 13's rates: a cache write is 1.25x a plain
    token and a read is 0.10x. Over ``calls`` requests a stable, permitted
    prefix is written once and read ``calls - 1`` times; an unstable one is
    written every time and read never.

    Returns a multiple of the uncached cost, so ``1.0`` is break-even and
    anything above it is the case Part 05 named: a cache that costs more than
    having none, with a hit rate nobody checks.
    """
    if calls <= 0:
        raise ValueError("calls must be positive")
    if not prefix.cacheable:
        # Not permitted, or not stable. If the server forbids caching, a client
        # that honours the hint simply pays full price; if the server permits
        # it but reorders, the client pays the write every time and never reads.
        return 1.0 if not prefix.hint.cacheable else write
    return (write + read * (calls - 1)) / calls


# --------------------------------------------------------------------------
# The reference SDK
# --------------------------------------------------------------------------


def available() -> bool:
    """Whether the reference ``mcp`` package is importable.

    An optional extra, never a dependency, and lazily imported -- the same
    treatment ``langgraph`` gets in :func:`fsllm.lg.available` and for the same
    reason. Nothing in :mod:`fsllm.mcp`, this part's exercise or its capstone
    consults it. It exists so that :func:`conformance` is a check rather than
    a claim.
    """
    try:
        import mcp  # noqa: F401
    except Exception:
        return False
    return True


def sdk_version() -> str:
    """The installed ``mcp`` version, or ``""``."""
    if not available():
        return ""
    from importlib.metadata import version

    try:
        return version("mcp")
    except Exception:  # pragma: no cover - metadata edge
        return ""


@dataclass(frozen=True, slots=True)
class Observation:
    """What one implementation did with one protocol scenario.

    Attributes:
        implementation: ``"fsllm"`` for ours, ``"mcp"`` for the reference SDK.
        version: What it was observed at. A claim about a protocol
            implementation is a claim about a version of it.
        scenario: The scenario name, from the fixture.
        outcome: ``"ok"``, or ``"error:<code>"``.
        keys: Sorted top-level keys of the result, or ``()`` on an error.
    """

    implementation: str
    version: str
    scenario: str
    outcome: str
    keys: tuple[str, ...] = ()

    def to_json(self) -> dict[str, Any]:
        return {
            "implementation": self.implementation,
            "version": self.version,
            "scenario": self.scenario,
            "outcome": self.outcome,
            "keys": list(self.keys),
        }

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> Observation:
        return cls(
            implementation=str(raw["implementation"]),
            version=str(raw.get("version", "")),
            scenario=str(raw["scenario"]),
            outcome=str(raw["outcome"]),
            keys=tuple(raw.get("keys") or ()),
        )


def save_observations(path: str | Path, rows: Sequence[Observation], *, note: str = "") -> None:
    """Write observations as a fixture, sorted so regeneration is byte-identical."""
    payload = {
        "note": note,
        "observations": [
            r.to_json() for r in sorted(rows, key=lambda o: (o.implementation, o.scenario))
        ],
    }
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def load_observations(path: str | Path) -> tuple[Observation, ...]:
    """Read a recording back."""
    raw = json.loads(Path(path).read_text())
    return tuple(Observation.from_json(r) for r in raw["observations"])


def observe(
    scenarios: Sequence[Mapping[str, Any]],
    *,
    server: Server,
    implementation: str = "fsllm",
    version: str = "",
) -> tuple[Observation, ...]:
    """Run every scenario against one server and record what came back.

    The scenarios are **data**, read from this part's fixture, so neither
    implementation is the source of the question -- Part 16's rule, where ten
    graphs were described as data so neither runtime wrote the test.
    """
    peer = Client(server.envelope.revision)
    transport = InProcess(server)
    for frame in peer.open():
        transport.send(frame)
    out: list[Observation] = []
    for scenario in scenarios:
        method = str(scenario["method"])
        params = dict(scenario.get("params") or {})
        # A scenario may deliberately send a broken envelope. Half of what a
        # conformance check is for is the refusals: two implementations that
        # agree on every well-formed request and disagree on a missing `_meta`
        # do not agree about the protocol, they agree about the happy path.
        if "meta" in scenario:
            request = peer.build(method, params)
            body = dict(request.params)
            if scenario["meta"] is False:
                body.pop("_meta", None)
            else:
                meta = dict(body.get("_meta") or {})
                meta[VERSION_KEY] = str(scenario["meta"])
                body["_meta"] = meta
            frames = transport.send(Request(request.id, method, body))
            response = next(
                (f for f in frames if isinstance(f, Response)),
                Response(request.id, {}, None),
            )
        else:
            response = peer.call(transport, method, params)
        if response.error is not None:
            outcome = f"error:{response.error.code}"
            keys: tuple[str, ...] = ()
        else:
            result = response.result or {}
            outcome = "error-result" if is_error_result(response) else "ok"
            keys = tuple(sorted(k for k in result if k != "_meta"))
        out.append(Observation(implementation, version, str(scenario["name"]), outcome, keys))
    return tuple(out)


@dataclass(frozen=True, slots=True)
class Report:
    """Where two implementations of one protocol agree, and where they do not.

    Attributes:
        scenarios: How many were compared.
        agreed: How many matched on outcome and result keys.
        disagreements: ``(scenario, ours, theirs)``, published rather than
            summarised. Part 16's rule: a conformance rate on its own is
            several different findings wearing one hat.
    """

    scenarios: int
    agreed: int
    disagreements: tuple[tuple[str, str, str], ...] = ()

    @property
    def rate(self) -> float:
        return 1.0 if self.scenarios == 0 else self.agreed / self.scenarios

    def describe(self) -> str:
        head = f"{self.agreed}/{self.scenarios} scenarios agree ({self.rate:.3f})"
        if not self.disagreements:
            return head
        rows = "\n".join(f"    {n}: ours {a!r} theirs {b!r}" for n, a, b in self.disagreements)
        return head + "\n" + rows


def conformance(ours: Sequence[Observation], theirs: Sequence[Observation]) -> Report:
    """Compare two implementations scenario by scenario.

    Only scenarios both ran are compared, and a scenario one side skipped is
    not silently counted as agreement -- the silent-drop shape this repo has
    now hit in a capstone path, a subgraph interface and an eval set.
    """
    mine = {o.scenario: o for o in ours}
    yours = {o.scenario: o for o in theirs}
    shared = sorted(set(mine) & set(yours))
    bad: list[tuple[str, str, str]] = []
    for name in shared:
        a, b = mine[name], yours[name]
        if a.outcome != b.outcome or a.keys != b.keys:
            bad.append((name, f"{a.outcome} {a.keys}", f"{b.outcome} {b.keys}"))
    return Report(len(shared), len(shared) - len(bad), tuple(bad))
