"""Exercise 20 solution -- the same server, from three altitudes.

Twelve functions, in three groups, and not one of them needs a model, a key, a
network or the ``mcp`` package. That is not a limitation of the exercise. A
protocol is a published document with a date on it, so what it requires, what it
refuses and what it cannot carry are all decidable from the frames alone.

    make grade PART=part-20-mcp-protocol

**Altitude one -- the frame.** What one request looks like on the wire under
each revision, and the single rule JSON-RPC 2.0 has that the audited client in
this curriculum's pool does not implement.

**Altitude two -- the server.** What a revision requires of every request, and
the two *separate* channels a ``tools/call`` can fail on -- which matters
because Part 15 will only retry a failure it can classify.

**Altitude three -- the adapter.** What the client does to the schema on its way
to a model. Stage 2 of the crossing is lossless; this is where the losses are,
and the last function is the one that says why measuring them is harder than it
looks.

Read ``fixtures.py`` for the records these take and return. ``to_tool``,
``first_paragraph`` and the committed recordings are given to you -- the
exercise is the boundary, not JSON Schema parsing.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from fixtures import (
    CAPABILITIES_KEY,
    CLIENT_INFO_KEY,
    HANDSHAKE,
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    UNSUPPORTED_PROTOCOL_VERSION,
    V2026,
    VERSION_KEY,
    Answer,
    Crossed,
    Problem,
    Tool,
    ToolEntry,
    first_paragraph,
)

# --- altitude one: the frame --------------------------------------------------


def build_request(
    revision: str, request_id: int, method: str, params: dict[str, Any], client: str = "fsllm"
) -> dict[str, Any]:
    """One JSON-RPC request, enveloped for ``revision``.

    Always ``{"jsonrpc": "2.0", "id": ..., "method": ..., "params": ...}``.

    On ``2026-07-28`` the params carry a ``_meta`` object with three keys:
    :data:`VERSION_KEY` set to the revision, :data:`CAPABILITIES_KEY` set to an
    empty object, and :data:`CLIENT_INFO_KEY` set to
    ``{"name": client, "version": "1.0.0"}``. There is no session, so every
    single request says who is calling and what it speaks.

    On ``2025-11-25`` it carries no ``_meta`` at all -- the version was
    announced once, at the handshake.
    """
    body = dict(params)
    if revision == V2026:
        body["_meta"] = {
            VERSION_KEY: revision,
            CAPABILITIES_KEY: {},
            CLIENT_INFO_KEY: {"name": client, "version": "1.0.0"},
        }
    return {"jsonrpc": "2.0", "id": request_id, "method": method, "params": body}


def handshake_frames(revision: str) -> tuple[dict[str, Any], ...]:
    """The frames a client of this revision must send before any useful call.

    For ``2025-11-25``: an ``initialize`` *request* with id 0, whose params are
    ``{"protocolVersion": revision, "capabilities": {}, "clientInfo": {...}}``,
    followed by a ``notifications/initialized`` *notification* -- which has no
    ``id`` at all, because nothing answers it.

    For ``2026-07-28``: nothing. Return an empty tuple.

    Use :data:`HANDSHAKE` rather than writing the method names again.
    """
    methods = HANDSHAKE.get(revision, ())
    if not methods:
        return ()
    return (
        {
            "jsonrpc": "2.0",
            "id": 0,
            "method": methods[0],
            "params": {
                "protocolVersion": revision,
                "capabilities": {},
                "clientInfo": {"name": "fsllm", "version": "1.0.0"},
            },
        },
        {"jsonrpc": "2.0", "method": methods[1], "params": {}},
    )


def read_line(line: str, waiting_for: int) -> Answer:
    """Read one line that arrived and say whether it answers ``waiting_for``.

    The rule the whole altitude is for. A server may emit a notification at any
    moment -- a log line, progress, a changed tool list -- and a notification
    has no ``id``, so it is a line that answers nothing. Return
    ``Answer(matched=False)`` for it, and for a response whose ``id`` is some
    other request's.

    For the frame that *does* answer: ``matched=True``, with ``result`` set, or
    with ``problem`` set and ``fault`` from :func:`classify_fault`.

    A line that is not valid JSON is ``Answer(matched=False)`` too. It is not
    this request's answer, whatever else it is.
    """
    try:
        frame = json.loads(line)
    except (ValueError, TypeError):
        return Answer(matched=False)
    if not isinstance(frame, dict) or "id" not in frame:
        return Answer(matched=False)
    if frame["id"] != waiting_for:
        return Answer(matched=False)
    error = frame.get("error")
    if isinstance(error, dict):
        problem = Problem(int(error.get("code", 0)), str(error.get("message", "")))
        return Answer(True, None, problem, classify_fault(problem.code))
    result = frame.get("result")
    return Answer(True, result if isinstance(result, dict) else {}, None, "")


def classify_fault(code: int) -> str:
    """Which of :data:`FAULTS` an error code belongs to.

    * :data:`UNSUPPORTED_PROTOCOL_VERSION` -- ``"protocol"``. The two ends
      disagree about what they are speaking; no retry and no repair helps.
    * :data:`METHOD_NOT_FOUND`, and ``-32002`` -- ``"permanent"``.
    * :data:`INVALID_PARAMS`, :data:`INVALID_REQUEST`, :data:`PARSE_ERROR` --
      ``"caller"``. A *different* request would work, which is Part 04's repair
      rather than Part 13's retry.
    * :data:`INTERNAL_ERROR` -- ``"transient"``.
    * anything else -- ``"unknown"``, and an unknown failure is treated as
      permanent one layer down, because retrying an unclassified error three
      times is three times the damage.
    """
    if code == UNSUPPORTED_PROTOCOL_VERSION:
        return "protocol"
    if code in (METHOD_NOT_FOUND, -32002):
        return "permanent"
    if code in (INVALID_PARAMS, INVALID_REQUEST, PARSE_ERROR):
        return "caller"
    if code == INTERNAL_ERROR:
        return "transient"
    return "unknown"


# --- altitude two: the server -------------------------------------------------


def check_envelope(revision: str, request: dict[str, Any], initialized: bool) -> Problem | None:
    """Whatever this revision requires of every request, or ``None`` if it is met.

    On ``2026-07-28``:

    * no ``_meta`` object in params -> :data:`INVALID_PARAMS`;
    * no :data:`VERSION_KEY` string in it -> :data:`INVALID_PARAMS`;
    * a version that is not this server's -> :data:`UNSUPPORTED_PROTOCOL_VERSION`;
    * no :data:`CAPABILITIES_KEY` object -> :data:`INVALID_PARAMS`.

    On ``2025-11-25``: a handshake method is always allowed; anything else
    before ``initialized`` is :data:`INVALID_REQUEST`.

    One ordering matters and it is worth the thought: an ``initialize`` arriving
    at a ``2026-07-28`` server should be refused as
    :data:`UNSUPPORTED_PROTOCOL_VERSION`, not as a missing ``_meta``. Both are
    true; only one tells the reader that what arrived is a client from a
    different year.
    """
    method = request.get("method", "")
    if revision == V2026:
        if method == "initialize":
            return Problem(
                UNSUPPORTED_PROTOCOL_VERSION, f"{revision} removed the initialize handshake"
            )
        meta = (request.get("params") or {}).get("_meta")
        if not isinstance(meta, dict):
            return Problem(INVALID_PARAMS, "params._meta is required")
        announced = meta.get(VERSION_KEY)
        if not isinstance(announced, str):
            return Problem(INVALID_PARAMS, f"{VERSION_KEY} is required")
        if announced != revision:
            return Problem(UNSUPPORTED_PROTOCOL_VERSION, f"server speaks {revision}")
        if not isinstance(meta.get(CAPABILITIES_KEY), dict):
            return Problem(INVALID_PARAMS, f"{CAPABILITIES_KEY} is required")
        return None
    if method in HANDSHAKE.get(revision, ()):
        return None
    if not initialized:
        return Problem(INVALID_REQUEST, "received a request before initialization")
    return None


def answer_tools_call(
    tools: Sequence[ToolEntry], arguments: dict[str, Any], name: str
) -> dict[str, Any]:
    """Run a tool and return the ``tools/call`` **result**, never an error frame.

    This is the shape both the reference SDK and the audited stdlib server use,
    and reproducing it is the point: a tool that fails is a *successful* frame
    carrying ``isError``.

    Return ``{"content": [{"type": "text", "text": ...}], "isError": bool}``,
    where ``text`` is ``json.dumps(value, sort_keys=True)`` on success and
    ``str(exc)`` when the handler raised.

    A name that matches no tool is ``isError: True`` with text
    ``f"Unknown tool: {name}"`` -- the same shape as a tool that raised, which
    is exactly the collapse the next function has to live with.
    """
    entry = next((tool for tool in tools if tool.name == name), None)
    if entry is None or entry.handler is None:
        text, failed = f"Unknown tool: {name}", True
    else:
        try:
            text, failed = json.dumps(entry.handler(arguments), sort_keys=True), False
        except Exception as exc:
            text, failed = str(exc), True
    return {"content": [{"type": "text", "text": text}], "isError": failed}


def failure_channel(response: dict[str, Any]) -> str:
    """Which channel a ``tools/call`` response reports a failure on.

    ``"frame"`` when the response carries an ``error`` member -- the call could
    not be made. ``"tool"`` when it carries a result whose ``isError`` is true
    -- the call was made and the tool raised. ``""`` when nothing failed.

    Both audited clients in the pool read only the first, so a tool that fails
    every time reads as a tool that answers every time.
    """
    if isinstance(response.get("error"), dict):
        return "frame"
    result = response.get("result", response)
    if isinstance(result, dict) and result.get("isError"):
        return "tool"
    return ""


def retryable(response: dict[str, Any]) -> bool:
    """Whether re-sending this identical request could possibly help.

    True only for a ``"frame"`` failure classified ``"transient"``.

    A ``"tool"`` failure is never retryable **from the response alone**, and
    that is the finding rather than a simplification: an unknown tool and a
    bad argument arrive in the identical shape, so the only way to tell them
    apart is matching substrings against a sentence a server author wrote for a
    human. Part 14 scored that construction at 4 of 8 on eight labelled
    critiques. Say no rather than guess.
    """
    if failure_channel(response) != "frame":
        return False
    code = int((response.get("error") or {}).get("code", 0))
    return classify_fault(code) == "transient"


# --- altitude three: the adapter ----------------------------------------------


def to_tool_block(published: dict[str, Any]) -> dict[str, Any]:
    """Turn a published MCP tool into a provider tool block, losing nothing.

    Return ``{"name", "description", "parameters"}``, where ``parameters`` is
    the server's ``inputSchema`` **unchanged** and ``description`` is
    :func:`first_paragraph` of what the server sent.

    Trimming the description is the one edit worth making, because a server that
    leaks its whole docstring puts an ``Args:`` block in the field a provider
    renders as "when to use this tool". Touching the schema is not: the server
    published JSON Schema and the provider accepts JSON Schema.
    """
    return {
        "name": published.get("name", ""),
        "description": first_paragraph(str(published.get("description", ""))),
        "parameters": dict(published.get("inputSchema") or {}),
    }


def dropped(authored: Tool, delivered: Tool) -> tuple[str, ...]:
    """Claims the author made that did not arrive. Sorted.

    One string per loss, as ``"kind:where"``, with ``where`` the parameter name
    or ``""`` for the tool itself:

    * ``"description:"`` -- the tool description is gone;
    * ``"param:<name>"`` -- the parameter is gone entirely;
    * ``"type:<name>"``, ``"items:<name>"``, ``"description:<name>"`` -- that
      part of it is gone;
    * ``"required:<name>"`` -- it stopped being required;
    * ``"closed:"`` -- the schema stopped being closed.

    ``items`` is the one to watch. A ``list[str]`` arriving as a bare ``array``
    is not a vaguer schema -- a provider function schema *requires* ``items`` on
    an array, so the tool block cannot be sent at all.
    """
    out: list[str] = []
    if authored.description and not delivered.description:
        out.append("description:")
    for item in authored.params:
        got = delivered.param(item.name)
        if got is None:
            out.append(f"param:{item.name}")
            continue
        if item.type and got.type != item.type:
            out.append(f"type:{item.name}")
        if item.items is not None and got.items is None:
            out.append(f"items:{item.name}")
        if item.description and not got.description:
            out.append(f"description:{item.name}")
        if item.required and not got.required:
            out.append(f"required:{item.name}")
    if authored.closed and not delivered.closed:
        out.append("closed:")
    return tuple(sorted(out))


def invented(served: Tool, delivered: Tool) -> tuple[str, ...]:
    """Claims the model receives that the server never made. Sorted.

    * ``"closed:"`` when the delivered schema is closed and the served one was
      not. Five of the eight runtimes Part 17 measured left
      ``additionalProperties`` open; an adapter that closes it regardless has
      made the opposite error from the same cause.
    * ``"description:<name>"`` for any parameter with a description the server
      did not send. This is the one that matters: a description manufactured
      from the parameter's own name -- ``goal_id`` becoming ``"Goal Id"`` --
      is present, useless, and passes every automated check for presence.

    Measured against what the **server published**, not against what was
    authored. A description the author wrote and the server dropped is a loss;
    the client putting a different one back is an invention, and scoring both
    against the author alone makes them cancel.
    """
    out: list[str] = []
    if delivered.closed and not served.closed:
        out.append("closed:")
    for item in delivered.params:
        upstream = served.param(item.name)
        if item.description and (upstream is None or not upstream.description):
            out.append(f"description:{item.name}")
    return tuple(sorted(out))


def crossing(authored: Tool, served: Tool, delivered: Tool) -> Crossed:
    """Score one whole crossing: what was lost, what was made up, what is true.

    ``dropped`` and ``invented`` are the two lists above. ``total`` counts the
    claims the **author** made -- the tool description, and per parameter its
    existence, its type, its element type where it has one, its description and
    its requiredness, plus closedness. ``faithful`` counts how many of those
    arrived **equal** to what was authored.

    Equal, not merely present, and that is the whole point of the function.
    Part 17 scored presence and was right to: a runtime deriving a schema from
    your docstring either carries a description or drops it. A client adapter
    can *manufacture* one, so a presence check scores the fabricated value
    exactly as it scores the real one -- and on this part's own tools the
    adapter that rebuilds every parameter from scratch then outscores the one
    that changes nothing. An instrument that prefers the worst adapter is not
    strict, it is broken.
    """
    total = 1 if authored.description else 0
    faithful = 1 if authored.description and delivered.description == authored.description else 0
    for item in authored.params:
        got = delivered.param(item.name)
        total += 1
        faithful += 1 if got is not None else 0
        if item.type:
            total += 1
            faithful += 1 if got is not None and got.type == item.type else 0
        if item.items is not None:
            total += 1
            faithful += 1 if got is not None and got.items == item.items else 0
        if item.description:
            total += 1
            faithful += 1 if got is not None and got.description == item.description else 0
        if item.required:
            total += 1
            faithful += 1 if got is not None and got.required else 0
    if authored.closed:
        total += 1
        faithful += 1 if delivered.closed else 0
    return Crossed(
        dropped=dropped(authored, delivered),
        invented=invented(served, delivered),
        faithful=faithful,
        total=total,
    )
