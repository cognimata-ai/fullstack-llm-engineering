"""The Model Context Protocol from the frame up, in two revisions.

Every part since Part 13 has measured a boundary. Part 17 measured what a
*runtime* makes of the tool you wrote -- eight frameworks handed three
identical functions derived eight different contracts. Part 18 measured what a
*delegation* does to an intent -- a nine-field packet arriving as two fields of
prose. This part measures the boundary those two have in common and neither
crosses: a **process**.

An MCP server is a tool contract that has to survive leaving your address
space. That changes three things at once, and only the first is the one people
talk about:

* the schema is **transported** rather than derived, so the derivation happens
  on somebody else's machine;
* the transport is **versioned**, so the same call means different things on
  two dates; and
* the thing at the far end is a **program you did not write**, so every failure
  arrives as data rather than as a traceback.

What this module is:

* **The frames.** :class:`Request`, :class:`Notification`, :class:`Response`
  and :class:`RpcError`, with :func:`encode` and :func:`decode`. JSON-RPC 2.0
  is four shapes and one correlation rule, and writing it out is the only way
  to see that the rule is the part everybody skips.
* **Two revisions as one record.** :class:`Envelope` is what a revision
  *requires*, as data -- the handshake methods, whether ``_meta`` is mandatory,
  whether a session id exists, which error code a missing resource gets. The
  ``2025-11-25`` and ``2026-07-28`` envelopes differ in seven fields, so
  "what changed" is subtraction rather than prose. :data:`ENVELOPES` is the
  source; neither :class:`Server` nor :class:`Client` hard-codes a revision's
  behaviour anywhere else.
* **A server and a client that each speak either one.** Crossed, they give a
  two-by-two, and the interesting cell is not the one that fails. A
  ``2025`` client meeting a ``2026`` server is rejected with
  :data:`UNSUPPORTED_PROTOCOL_VERSION` and a message naming both versions --
  loud, immediate, unmissable. A ``2026`` client meeting a *lax* ``2025``
  server **works**, because ``_meta`` is an extension point and an unknown key
  is not an error: the client's declared protocol version is never read by
  anybody and the call succeeds anyway. One direction fails safely and the
  other succeeds unsafely.
* **The correlation rule, with the bug it exists to prevent.**
  :class:`Client` takes ``correlate``. With it on, a response is matched to its
  request by ``id``. With it off -- which is what reading one line of stdout
  and returning it amounts to -- a single interleaved notification shifts every
  later answer onto the previous question, permanently and silently.
  :func:`desynchronised` is that measurement.

Nothing here needs a model, a network, a framework or the ``mcp`` package.
Everything is stdlib, because the subject is a published specification and a
library is a reading of it rather than the thing itself.
:mod:`fsllm.bridge` is where this meets anything that is not the protocol.

Adapted from ``rohitg00/ai-engineering-from-scratch`` (MIT) for the stateless
server's shape and from ``microsoft/mcp-for-beginners`` (MIT) for the revision
table; ``DataTalksClub/llm-zoomcamp`` is read but never copied, having no
licence at all. See ``parts/part-20-mcp-protocol/REFERENCES.md``.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

__all__ = [
    "CAPABILITIES_KEY",
    "CLIENT_INFO_KEY",
    "ENVELOPES",
    "INTERNAL_ERROR",
    "INVALID_PARAMS",
    "INVALID_REQUEST",
    "METHOD_NOT_FOUND",
    "NO_CACHE",
    "PARSE_ERROR",
    "PROTOCOL_ERROR",
    "RESOURCE_NOT_FOUND_2025",
    "REVISIONS",
    "SERVER_INFO_KEY",
    "UNSUPPORTED_PROTOCOL_VERSION",
    "V2025",
    "V2026",
    "VERSION_KEY",
    "CacheHint",
    "Client",
    "Envelope",
    "Exchange",
    "Fault",
    "Frame",
    "InProcess",
    "Notification",
    "Request",
    "Response",
    "RpcError",
    "Server",
    "ToolEntry",
    "classify_rpc",
    "decode",
    "desynchronised",
    "encode",
    "envelope_of",
    "exchange",
    "handshake_frames",
    "is_error_result",
    "preamble",
    "round_trip",
    "wire_bytes",
]


# --------------------------------------------------------------------------
# Revisions
# --------------------------------------------------------------------------

V2025 = "2025-11-25"
"""The session-based revision. Every source in this curriculum's pool targets
this one or older -- ``DataTalksClub/llm-zoomcamp``'s client announces
``2024-11-05``, two revisions behind it."""

V2026 = "2026-07-28"
"""The stateless revision. Six SEPs remove the protocol-level session: the
``initialize``/``initialized`` handshake (SEP-2575) and the ``Mcp-Session-Id``
header (SEP-2567) are gone, protocol version and client capabilities move into
``_meta`` on every request, and ``server/discover`` replaces the handshake as
the way to learn what a server can do."""

REVISIONS: tuple[str, ...] = (V2025, V2026)
"""Both revisions, oldest first. The order is the comparison's order."""


# --------------------------------------------------------------------------
# Error codes
# --------------------------------------------------------------------------
#
# The five JSON-RPC 2.0 codes plus the two MCP adds. Every value here was read
# back from the reference SDK's own constants (``mcp`` 2.2.0,
# ``mcp.types.UNSUPPORTED_PROTOCOL_VERSION``) rather than from the prose, per
# this repo's rule about quoting a number from memory.

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

UNSUPPORTED_PROTOCOL_VERSION = -32022
"""What a ``2026-07-28`` server answers a request announcing a version it does
not speak. In the implementation-defined server range, and confirmed against
the reference SDK, which names the same integer."""

RESOURCE_NOT_FOUND_2025 = -32002
"""What ``2025-11-25`` returned for a missing resource.

SEP-2164 replaces it with the standard :data:`INVALID_PARAMS`. It is kept here
under a name that says which revision it belongs to, because a client matching
on the literal ``-32002`` stops recognising a missing resource the day its
server upgrades -- and *stops recognising* it means falling through to whatever
the unknown-error branch does, which in every client in this curriculum's pool
is a bare ``raise``."""

PROTOCOL_ERROR = "protocol"
"""The :class:`Fault` class for a frame the peer should never have sent."""


Fault = Literal["permanent", "caller", "transient", "protocol", "unknown"]
"""What kind of failure an error frame reports, in Part 15's four classes plus
one the wire adds.

* ``permanent`` -- no retry can help. An unknown method, an unknown tool.
* ``caller`` -- the request was wrong and a *different* request would work.
  Part 04's repair, not Part 13's retry.
* ``transient`` -- retry the identical request.
* ``protocol`` -- the two ends disagree about what protocol they are speaking.
  Retrying is pointless and so is repairing the arguments; the fix is a
  different *client*.
* ``unknown`` -- unrecognised, and therefore treated as permanent, which is the
  rule :mod:`fsllm.retry` already keeps one layer down.
"""


# --------------------------------------------------------------------------
# The `_meta` keys
# --------------------------------------------------------------------------

VERSION_KEY = "io.modelcontextprotocol/protocolVersion"
CAPABILITIES_KEY = "io.modelcontextprotocol/clientCapabilities"
CLIENT_INFO_KEY = "io.modelcontextprotocol/clientInfo"
SERVER_INFO_KEY = "io.modelcontextprotocol/serverInfo"


@dataclass(frozen=True, slots=True)
class Envelope:
    """What one protocol revision requires of every request, as data.

    The point of this record is that :class:`Server` and :class:`Client` read
    it instead of branching on a version string. A revision is then a *value*,
    the difference between two revisions is subtraction, and adding a third
    costs one more entry in :data:`ENVELOPES` rather than a third branch in
    nine places.

    Attributes:
        revision: The date string that goes on the wire.
        handshake: Methods that must complete before any useful call. Two for
            ``2025-11-25``; **empty** for ``2026-07-28``, which is the whole
            change in one field.
        meta_required: Whether every request must carry ``_meta`` with a
            protocol version. The mirror image of ``handshake``: the version is
            announced once per session, or once per request.
        session_id: The header that pins a client to one server instance, or
            ``""`` when there is none. A non-empty value here is what forces
            sticky routing and a shared session store on a horizontally scaled
            deployment.
        discover: The method that returns server capabilities without a
            handshake, or ``""``.
        result_type: Whether a successful result carries ``resultType``.
        cache_hints: Whether list and read results carry ``ttlMs`` and
            ``cacheScope``.
        missing_resource: The error code for a resource that does not exist.
            The one field here that is a silent change rather than a loud one.
    """

    revision: str
    handshake: tuple[str, ...]
    meta_required: bool
    session_id: str
    discover: str
    result_type: bool
    cache_hints: bool
    missing_resource: int

    @property
    def stateless(self) -> bool:
        """True when nothing about this revision pins a client to an instance."""
        return not self.handshake and not self.session_id

    def differences(self, other: Envelope) -> tuple[str, ...]:
        """The field names on which two revisions disagree, in declaration order."""
        names = (
            "handshake",
            "meta_required",
            "session_id",
            "discover",
            "result_type",
            "cache_hints",
            "missing_resource",
        )
        return tuple(n for n in names if getattr(self, n) != getattr(other, n))


ENVELOPES: dict[str, Envelope] = {
    V2025: Envelope(
        revision=V2025,
        handshake=("initialize", "notifications/initialized"),
        meta_required=False,
        session_id="Mcp-Session-Id",
        discover="",
        result_type=False,
        cache_hints=False,
        missing_resource=RESOURCE_NOT_FOUND_2025,
    ),
    V2026: Envelope(
        revision=V2026,
        handshake=(),
        meta_required=True,
        session_id="",
        discover="server/discover",
        result_type=True,
        cache_hints=True,
        missing_resource=INVALID_PARAMS,
    ),
}
"""Both revisions as records. Seven fields differ; :meth:`Envelope.differences`
is the list, and the chapter prints it rather than describing it."""


def envelope_of(revision: str) -> Envelope:
    """The :class:`Envelope` for a revision.

    Raises:
        KeyError: For a revision this module does not model. Deliberately not a
            fallback to the newest: guessing which protocol a peer speaks is
            the mistake the whole revision axis exists to make impossible.
    """
    if revision not in ENVELOPES:
        raise KeyError(f"unmodelled protocol revision: {revision!r}")
    return ENVELOPES[revision]


def handshake_frames(revision: str) -> int:
    """How many frames must cross before the first useful call.

    Two for ``2025-11-25`` (a request and a notification), **zero** for
    ``2026-07-28``. It is the smallest honest statement of what statelessness
    buys, it needs no benchmark, and it is paid on every new connection --
    which on a serverless deployment is every request.
    """
    return len(envelope_of(revision).handshake)


# --------------------------------------------------------------------------
# Frames
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RpcError:
    """The ``error`` member of a failed response."""

    code: int
    message: str
    data: Any | None = None

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.data is not None:
            out["data"] = self.data
        return out


@dataclass(frozen=True, slots=True)
class Request:
    """A call that expects exactly one response, correlated by :attr:`id`."""

    id: int | str
    method: str
    params: Mapping[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": self.id,
            "method": self.method,
            "params": dict(self.params),
        }


@dataclass(frozen=True, slots=True)
class Notification:
    """A frame with no ``id``, and therefore no response.

    Its existence is the reason :attr:`Client.correlate` matters. A server may
    emit one at any time -- progress, a changed tool list, a log line -- and a
    client that reads one line of output per request will read *this* instead
    of the answer it was waiting for.
    """

    method: str
    params: Mapping[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "method": self.method, "params": dict(self.params)}


@dataclass(frozen=True, slots=True)
class Response:
    """The answer to one :class:`Request`. Exactly one of result or error."""

    id: int | str | None
    result: Mapping[str, Any] | None = None
    error: RpcError | None = None

    @property
    def ok(self) -> bool:
        """Whether the *frame* succeeded.

        Not whether the tool did. A ``tools/call`` that ran and failed is a
        successful frame carrying ``isError: true``, which is the distinction
        :func:`is_error_result` exists to make and the one every client in the
        pool collapses.
        """
        return self.error is None

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {"jsonrpc": "2.0", "id": self.id}
        if self.error is not None:
            out["error"] = self.error.to_json()
        else:
            out["result"] = dict(self.result or {})
        return out


Frame = Request | Notification | Response
"""Everything that crosses the wire."""


def encode(frame: Frame) -> str:
    """One frame as one line of JSON, newline-delimited as stdio requires.

    ``separators`` is tightened and keys are **not** sorted: a frame's byte
    length is a cost this part prices (:func:`wire_bytes`), and pretty-printing
    a frame to look at it would change the number being reported.
    """
    return json.dumps(frame.to_json(), separators=(",", ":")) + "\n"


def decode(line: str) -> Frame:
    """Read one line back into the frame it encodes.

    Raises:
        ValueError: On anything that is not a well-formed JSON-RPC 2.0 frame.
            Including a frame carrying both ``result`` and ``error``, which the
            specification forbids and which a peer that builds its response
            dict by mutation will eventually send you.
    """
    try:
        raw = json.loads(line)
    except json.JSONDecodeError as exc:  # pragma: no cover - message only
        raise ValueError(f"not JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("a frame must be a JSON object")
    if raw.get("jsonrpc") != "2.0":
        raise ValueError("missing or wrong jsonrpc version")
    has_method = isinstance(raw.get("method"), str)
    has_id = "id" in raw
    if has_method and not has_id:
        return Notification(raw["method"], raw.get("params") or {})
    if has_method:
        ident = raw["id"]
        if type(ident) not in (int, str):
            raise ValueError("id must be a string or an integer")
        return Request(ident, raw["method"], raw.get("params") or {})
    if not has_id:
        raise ValueError("a response must carry an id")
    if "result" in raw and "error" in raw:
        raise ValueError("a response carries a result or an error, never both")
    if "error" in raw:
        err = raw["error"]
        if not isinstance(err, dict) or not isinstance(err.get("code"), int):
            raise ValueError("malformed error member")
        return Response(
            raw["id"], None, RpcError(err["code"], err.get("message", ""), err.get("data"))
        )
    if "result" not in raw:
        raise ValueError("a response carries a result or an error")
    return Response(raw["id"], raw["result"], None)


def round_trip(frame: Frame) -> Frame:
    """Encode a frame and read it back.

    The identity this part needs to establish before it can blame anything on
    the adapters: the *transport* is lossless. It is a two-line function and it
    is worth having a name, because "JSON round-trips" is an assumption
    everywhere in the pool and an assumption is what the next four measurements
    are subtracted from.
    """
    return decode(encode(frame))


def wire_bytes(frames: Iterable[Frame]) -> int:
    """Total encoded length of a conversation, newlines included."""
    return sum(len(encode(f).encode("utf-8")) for f in frames)


def is_error_result(response: Response) -> bool:
    """Whether a *successful* frame reports a tool that ran and failed.

    ``tools/call`` has two failure channels and they mean different things. A
    JSON-RPC ``error`` says the call could not be made. An ``isError: true``
    result says it was made and the tool raised. Both audited clients in the
    pool read only the first, so a tool that fails every time reads as a tool
    that answers every time.
    """
    return bool(response.ok and (response.result or {}).get("isError"))


def classify_rpc(error: RpcError) -> Fault:
    """Which of Part 15's fault classes an error frame belongs to.

    The rule Part 15 states -- classify a fault or do not retry it -- with the
    wire's own codes as the evidence, and the same treatment of an unrecognised
    code: **permanent**, because an unknown failure that is retried three times
    is three times the damage of one that is not.
    """
    if error.code == UNSUPPORTED_PROTOCOL_VERSION:
        return "protocol"
    if error.code in (METHOD_NOT_FOUND, RESOURCE_NOT_FOUND_2025):
        return "permanent"
    if error.code in (INVALID_PARAMS, INVALID_REQUEST, PARSE_ERROR):
        return "caller"
    if error.code == INTERNAL_ERROR:
        return "transient"
    return "unknown"


# --------------------------------------------------------------------------
# Cache hints
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CacheHint:
    """How long a list result is fresh, and who may share it.

    New in ``2026-07-28`` (SEP-2549), modelled on HTTP ``Cache-Control``, and
    the field this curriculum has been waiting for since Part 13 priced a
    stable tool prefix at 0.76x of no cache and an unstable one at **1.24x**.
    Before this, a client wanting to cache ``tools/list`` had to guess; now the
    server states a number.

    It states a number and the two implementations measured for this part
    choose opposite ones. The reference SDK ships ``ttlMs=0, scope="private"``
    -- never cache, never share -- and ``rohitg00``'s stdlib server ships
    ``60000`` and ``"public"``. Neither is wrong. The default is the safe one
    and the safe one forgoes the saving, which is the same shape as Part 05's
    finding that a cache nobody reads costs 25% more than no cache at all.
    """

    ttl_ms: int = 0
    scope: Literal["private", "public"] = "private"

    @property
    def cacheable(self) -> bool:
        return self.ttl_ms > 0

    def to_json(self) -> dict[str, Any]:
        return {"ttlMs": self.ttl_ms, "cacheScope": self.scope}


NO_CACHE = CacheHint(0, "private")
"""The specification's safe default, and the reference SDK's."""


# --------------------------------------------------------------------------
# The server
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ToolEntry:
    """One tool as a server publishes it.

    The schema is a **dict**, not something derived from a Python signature,
    and that is the point of building this from the protocol up: what crosses
    the wire is JSON Schema, so the schema is the primary artifact and any
    derivation from a function is one end's convenience.
    :func:`fsllm.bridge.derive` is that convenience, measured separately.

    Attributes:
        name: What the model calls.
        description: When to reach for it.
        input_schema: JSON Schema for the arguments. ``2026-07-28`` lifts this
            to full JSON Schema 2020-12 (SEP-2106), so ``oneOf``, ``$ref`` and
            ``$defs`` become legal here -- and legal on the wire is not the
            same as understood at the far end, which :mod:`fsllm.bridge`
            measures.
        handler: What runs. Returns the result content; raising is how a tool
            reports failure, and :meth:`Server.handle` turns that into
            ``isError``.
        annotations: ``readOnlyHint`` and friends. Hints, never enforcement.
    """

    name: str
    description: str
    input_schema: Mapping[str, Any]
    handler: Callable[[Mapping[str, Any]], Any] | None = None
    annotations: Mapping[str, Any] = field(default_factory=dict)

    def published(self) -> dict[str, Any]:
        """The tool as it appears in a ``tools/list`` result."""
        out: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "inputSchema": dict(self.input_schema),
        }
        if self.annotations:
            out["annotations"] = dict(self.annotations)
        return out


class Server:
    """An MCP server speaking one revision, over any transport.

    Both revisions are the same handler table behind two different envelopes,
    which is exactly the claim the ``2026-07-28`` release makes and is worth
    demonstrating rather than repeating: the *methods* did not change, the
    thing wrapped around them did.

    Args:
        name: Server identity, reported in result ``_meta``.
        tools: What it publishes.
        revision: Which envelope to enforce.
        cache: The hint attached to cacheable results. Ignored on
            ``2025-11-25``, which has no field for it.
        strict: Whether to enforce this revision's envelope. Only meaningful on
            ``2025-11-25``, where it decides whether a call arriving before the
            handshake is refused. **Both settings exist in the wild**, because
            the specification's requirement is one a server can satisfy by
            doing nothing, and a lax server is the reason the cross-revision
            matrix has a silent cell. See :func:`exchange`.
        sort_tools: Whether ``tools/list`` returns a deterministic order. A
            server that does not sort changes its own prefix on every call, and
            Part 13 priced that at 1.24x of not caching at all. Defaulting it
            to ``True`` and leaving the switch is how that cost stays
            measurable instead of becoming an anecdote.
    """

    def __init__(
        self,
        name: str,
        tools: Sequence[ToolEntry] = (),
        *,
        revision: str = V2026,
        version: str = "1.0.0",
        cache: CacheHint = NO_CACHE,
        resources: Mapping[str, str] | None = None,
        strict: bool = True,
        sort_tools: bool = True,
    ) -> None:
        self.name = name
        self.version = version
        self.envelope = envelope_of(revision)
        self.tools = tuple(tools)
        self.cache = cache
        self.resources = dict(resources or {})
        self.strict = strict
        self.sort_tools = sort_tools
        self.session: str | None = None
        self.initialized = False
        self.seen: list[str] = []
        """Every method this server was asked for, in order. The server-side
        half of :func:`preamble` -- what the client spent before it asked for
        anything useful."""

    # -- envelope ---------------------------------------------------------

    def _check_envelope(self, request: Request) -> RpcError | None:
        """Whatever this revision requires of every request, or ``None``."""
        env = self.envelope
        if env.meta_required:
            params = request.params or {}
            meta = params.get("_meta")
            if not isinstance(meta, dict):
                return RpcError(INVALID_PARAMS, f"params._meta is required by {env.revision}")
            announced = meta.get(VERSION_KEY)
            if not isinstance(announced, str):
                return RpcError(INVALID_PARAMS, f"{VERSION_KEY} is required")
            if announced != env.revision:
                return RpcError(
                    UNSUPPORTED_PROTOCOL_VERSION,
                    f"server speaks {env.revision}",
                    {"requested": announced, "supported": [env.revision]},
                )
            if not isinstance(meta.get(CAPABILITIES_KEY), dict):
                return RpcError(INVALID_PARAMS, f"{CAPABILITIES_KEY} is required")
            return None
        # 2025-11-25: the version was announced once, at the handshake.
        if request.method in env.handshake:
            return None
        if self.strict and not self.initialized:
            return RpcError(INVALID_REQUEST, "received a request before initialization")
        return None

    def _meta(self) -> dict[str, Any]:
        return {SERVER_INFO_KEY: {"name": self.name, "version": self.version}}

    def _complete(self, payload: Mapping[str, Any], *, cacheable: bool = False) -> dict[str, Any]:
        """Wrap a payload in whatever this revision puts around a result."""
        out: dict[str, Any] = dict(payload)
        if self.envelope.result_type:
            out = {"resultType": "complete", **out}
        if cacheable and self.envelope.cache_hints:
            out.update(self.cache.to_json())
        out["_meta"] = self._meta()
        return out

    # -- methods ----------------------------------------------------------

    def _handle_initialize(self, request: Request) -> dict[str, Any] | RpcError:
        announced = (request.params or {}).get("protocolVersion")
        if announced != self.envelope.revision:
            return RpcError(
                UNSUPPORTED_PROTOCOL_VERSION,
                f"server speaks {self.envelope.revision}",
                {"requested": announced, "supported": [self.envelope.revision]},
            )
        self.session = f"session-{self.name}"
        return {
            "protocolVersion": self.envelope.revision,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": self.name, "version": self.version},
        }

    def _handle_tools_list(self, request: Request) -> dict[str, Any]:
        tools = list(self.tools)
        if self.sort_tools:
            tools.sort(key=lambda t: t.name)
        return self._complete({"tools": [t.published() for t in tools]}, cacheable=True)

    def _handle_discover(self, request: Request) -> dict[str, Any]:
        return self._complete(
            {
                "supportedVersions": [self.envelope.revision],
                "capabilities": {"tools": {"listChanged": False}},
            },
            cacheable=True,
        )

    def _handle_tools_call(self, request: Request) -> dict[str, Any] | RpcError:
        params = request.params or {}
        name = params.get("name")
        args = params.get("arguments", {})
        if not isinstance(name, str) or not isinstance(args, dict):
            return RpcError(INVALID_PARAMS, "tools/call needs a string name and object arguments")
        entry = next((t for t in self.tools if t.name == name), None)
        if entry is None:
            # Note what this is *not*: a JSON-RPC error. Both the reference SDK
            # and rohitg00's server answer an unknown tool with a successful
            # frame carrying isError. So "this tool does not exist" -- which no
            # retry can fix -- and "this tool raised" -- which a repaired
            # argument might -- arrive in the identical shape.
            return self._complete(
                {"content": [{"type": "text", "text": f"Unknown tool: {name}"}], "isError": True}
            )
        if entry.handler is None:
            return self._complete(
                {"content": [{"type": "text", "text": "no handler"}], "isError": True}
            )
        try:
            value = entry.handler(args)
        except Exception as exc:
            return self._complete(
                {"content": [{"type": "text", "text": str(exc)}], "isError": True}
            )
        payload: dict[str, Any] = {
            "content": [{"type": "text", "text": json.dumps(value, sort_keys=True)}],
            "isError": False,
        }
        # SEP-2106 lifts `outputSchema` to full JSON Schema 2020-12 and lets
        # `structuredContent` be any JSON value rather than only an object, so
        # a 2026-07-28 server returns the result twice: once as text for the
        # model and once as data for the client. Ours did not until the
        # conformance check against the reference SDK said so -- which is the
        # entire argument for admitting that SDK to CI.
        if self.envelope.result_type and value is not None:
            payload["structuredContent"] = value
        return self._complete(payload)

    def _handle_resources_read(self, request: Request) -> dict[str, Any] | RpcError:
        uri = (request.params or {}).get("uri")
        if not isinstance(uri, str):
            return RpcError(INVALID_PARAMS, "resources/read needs a uri")
        if uri not in self.resources:
            # The one code that changed silently between revisions.
            return RpcError(self.envelope.missing_resource, "resource not found", {"uri": uri})
        return self._complete(
            {"contents": [{"uri": uri, "text": self.resources[uri]}]}, cacheable=True
        )

    def handle(self, frame: Frame) -> Response | None:
        """Answer one frame, or ``None`` for a notification.

        Returning ``None`` rather than an empty response is the specification's
        rule and it is also what makes the correlation bug reproducible: a
        notification produces no line, so a client counting lines is already
        wrong before anything goes visibly astray.
        """
        if isinstance(frame, Notification):
            if frame.method == "notifications/initialized":
                self.initialized = True
            self.seen.append(frame.method)
            return None
        if isinstance(frame, Response):  # pragma: no cover - servers are asked, not told
            return None
        self.seen.append(frame.method)
        env = self.envelope
        # `initialize` is checked *before* the envelope, and the order is the
        # difference between a useful answer and a true one. A stateless server
        # applying its envelope check first would refuse this frame for having
        # no `_meta` -- accurate, and it sends the reader looking for a missing
        # field when what arrived is a client from a different year. Answering
        # UNSUPPORTED_PROTOCOL_VERSION names the actual disagreement, and it is
        # what the reference SDK does: *"connection is serving the 2026-07-28
        # protocol; the initialize handshake is not accepted"*.
        if frame.method == "initialize" and not env.handshake:
            return Response(
                frame.id,
                None,
                RpcError(
                    UNSUPPORTED_PROTOCOL_VERSION,
                    f"{env.revision} removed the initialize handshake",
                    {"supported": [env.revision]},
                ),
            )
        problem = self._check_envelope(frame)
        if problem is not None:
            return Response(frame.id, None, problem)
        if frame.method == "initialize":
            outcome = self._handle_initialize(frame)
            if isinstance(outcome, RpcError):
                return Response(frame.id, None, outcome)
            self.initialized = True
            return Response(frame.id, outcome, None)
        if frame.method == env.discover and env.discover:
            return Response(frame.id, self._handle_discover(frame), None)
        handlers: dict[str, Callable[[Request], dict[str, Any] | RpcError]] = {
            "tools/list": self._handle_tools_list,
            "tools/call": self._handle_tools_call,
            "resources/read": self._handle_resources_read,
        }
        handler = handlers.get(frame.method)
        if handler is None:
            return Response(
                frame.id, None, RpcError(METHOD_NOT_FOUND, f"method not found: {frame.method}")
            )
        outcome = handler(frame)
        if isinstance(outcome, RpcError):
            return Response(frame.id, None, outcome)
        return Response(frame.id, outcome, None)


# --------------------------------------------------------------------------
# Transport and client
# --------------------------------------------------------------------------


class InProcess:
    """A transport that hands frames straight to a :class:`Server`.

    Every frame still goes through :func:`encode` and :func:`decode`, so
    nothing here can accidentally pass a Python object where the wire would
    have carried JSON. A transport that skips the encoding is a transport that
    cannot show you a serialisation bug, which is most of what a process
    boundary has to offer.

    Args:
        server: What answers.
        chatter: Notifications the server emits *before* the response to the
            request whose index is the key. This is not a contrivance -- a
            server sends progress and log notifications whenever it likes, and
            it is the single input that separates a client that correlates from
            one that counts lines.
    """

    def __init__(
        self, server: Server, chatter: Mapping[int, Sequence[Notification]] | None = None
    ) -> None:
        self.server = server
        self.chatter = {k: tuple(v) for k, v in (chatter or {}).items()}
        self.sent: list[Frame] = []
        self.received: list[Frame] = []
        self._n = 0

    def send(self, frame: Frame) -> tuple[Frame, ...]:
        """Write one frame; return every frame that came back, in order."""
        wire = encode(frame)
        self.sent.append(decode(wire))
        out: list[Frame] = list(self.chatter.get(self._n, ()))
        self._n += 1
        response = self.server.handle(decode(wire))
        if response is not None:
            out.append(response)
        read_back = tuple(decode(encode(f)) for f in out)
        self.received.extend(read_back)
        return read_back


class Client:
    """An MCP client speaking one revision.

    Args:
        revision: Which envelope to send.
        name: Client identity. Self-reported display data, never a credential.
        correlate: Whether to match a response to its request by ``id``.

            Defaulting this to ``True`` and keeping the switch is the point of
            the class. JSON-RPC has an ``id`` for exactly one reason, and the
            audited stdio client in this curriculum's pool never reads it: it
            writes a request, calls ``readline()``, and returns whatever
            arrived. With ``correlate=False`` this class does the same thing,
            so the failure is demonstrable rather than described.
    """

    def __init__(
        self, revision: str = V2026, *, name: str = "fsllm", correlate: bool = True
    ) -> None:
        self.envelope = envelope_of(revision)
        self.name = name
        self.correlate = correlate
        self._id = 0
        self.pending: list[Frame] = []
        """Frames that arrived while a different response was being waited for.
        Empty for a client that correlates; the wreckage for one that does not."""

    def _next_id(self) -> int:
        self._id += 1
        return self._id

    def meta(self) -> dict[str, Any]:
        """The ``_meta`` block this revision puts on every request."""
        if not self.envelope.meta_required:
            return {}
        return {
            VERSION_KEY: self.envelope.revision,
            CAPABILITIES_KEY: {},
            CLIENT_INFO_KEY: {"name": self.name, "version": "1.0.0"},
        }

    def build(self, method: str, params: Mapping[str, Any] | None = None) -> Request:
        """One request, enveloped for this revision."""
        body: dict[str, Any] = dict(params or {})
        meta = self.meta()
        if meta:
            body["_meta"] = meta
        return Request(self._next_id(), method, body)

    def open(self) -> tuple[Frame, ...]:
        """The frames this revision requires before any useful call.

        Two for ``2025-11-25``, **none** for ``2026-07-28``.
        """
        if not self.envelope.handshake:
            return ()
        return (
            Request(
                self._next_id(),
                "initialize",
                {
                    "protocolVersion": self.envelope.revision,
                    "capabilities": {},
                    "clientInfo": {"name": self.name, "version": "1.0.0"},
                },
            ),
            Notification("notifications/initialized"),
        )

    def call(
        self, transport: InProcess, method: str, params: Mapping[str, Any] | None = None
    ) -> Response:
        """Send one request and return the response that answers *it*.

        With :attr:`correlate` on, frames that are not the answer are set aside
        in :attr:`pending` and the read continues. With it off, the first frame
        back is returned whatever it is -- and since a notification has no
        ``id`` at all, what comes back may not even be a response.
        """
        request = self.build(method, params)
        arrived = transport.send(request)
        if not self.correlate:
            first = (
                arrived[0]
                if arrived
                else Response(None, None, RpcError(INTERNAL_ERROR, "no frame"))
            )
            if isinstance(first, Response):
                return first
            # A notification read as if it were the answer. The audited client
            # does `response.get("result", {})` on it, which yields {} -- an
            # empty tool list, an empty search result, no error anywhere.
            self.pending.append(first)
            return Response(request.id, {}, None)
        for frame in arrived:
            if isinstance(frame, Response) and frame.id == request.id:
                return frame
            self.pending.append(frame)
        return Response(request.id, None, RpcError(INTERNAL_ERROR, "no response for this id"))


# --------------------------------------------------------------------------
# Conversations
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Exchange:
    """One client meeting one server, and what it cost.

    Attributes:
        client_revision: What the client speaks.
        server_revision: What the server speaks.
        frames: Every frame that crossed, in order.
        opening: The responses to the *handshake*, where this client has one.

            Kept rather than discarded, and the reason is a bug this part
            shipped for an afternoon: a ``2025-11-25`` client meeting a
            ``2026-07-28`` server is refused at ``initialize`` with
            :data:`UNSUPPORTED_PROTOCOL_VERSION`, and that refusal **is** the
            finding. An earlier version of :func:`exchange` sent the handshake
            for its side effects and threw the answers away, so the cell
            reported two ``caller`` faults from the calls that followed and
            the loud, correct, version-naming rejection was invisible. The
            preamble is not plumbing; it is where a version mismatch is
            supposed to be caught.
        responses: The responses to the useful calls.
        preamble: Frames spent before the first useful call.
        bytes_on_wire: Total encoded length.
    """

    client_revision: str
    server_revision: str
    frames: tuple[Frame, ...]
    opening: tuple[Response, ...]
    responses: tuple[Response, ...]
    preamble: int
    bytes_on_wire: int

    @property
    def all_responses(self) -> tuple[Response, ...]:
        """Handshake and calls together, in the order they happened."""
        return self.opening + self.responses

    @property
    def ok(self) -> bool:
        """Whether every frame, handshake included, succeeded."""
        return all(r.ok for r in self.all_responses)

    @property
    def faults(self) -> tuple[Fault, ...]:
        """The fault class of each failure, handshake first."""
        return tuple(classify_rpc(r.error) for r in self.all_responses if r.error is not None)

    @property
    def refused_at(self) -> str:
        """Where this pairing first said no: ``handshake``, ``call`` or ``""``."""
        if any(not r.ok for r in self.opening):
            return "handshake"
        if any(not r.ok for r in self.responses):
            return "call"
        return ""

    def describe(self) -> str:
        head = f"{self.client_revision} client -> {self.server_revision} server"
        if self.ok:
            return f"{head}: {len(self.responses)} calls ok, {self.preamble} preamble frames"
        return f"{head}: refused at {self.refused_at}, {'/'.join(self.faults)}"


def preamble(revision: str) -> int:
    """Frames a client of this revision spends before its first useful call.

    Named separately from :func:`handshake_frames` because they answer
    different questions and happen to agree today: this is what a *client*
    spends, that is what the *envelope* requires. They come apart the moment a
    client calls ``server/discover`` first, which ``2026-07-28`` permits and
    does not require -- discovery is useful, but it is not a gate.
    """
    return handshake_frames(revision)


def exchange(
    client: Client,
    server: Server,
    calls: Sequence[tuple[str, Mapping[str, Any]]],
    *,
    chatter: Mapping[int, Sequence[Notification]] | None = None,
) -> Exchange:
    """Drive one whole conversation and record it.

    The handshake, if this client's revision has one, is sent first and is
    counted as preamble rather than as a call -- because that is what it is: a
    cost paid before any question is asked, on every new connection.
    """
    transport = InProcess(server, chatter)
    spent = 0
    opening: list[Response] = []
    for frame in client.open():
        for back in transport.send(frame):
            if isinstance(back, Response):
                opening.append(back)
        spent += 1
    responses = [client.call(transport, method, params) for method, params in calls]
    frames = tuple(transport.sent) + tuple(transport.received)
    return Exchange(
        client_revision=client.envelope.revision,
        server_revision=server.envelope.revision,
        frames=frames,
        opening=tuple(opening),
        responses=tuple(responses),
        preamble=spent,
        bytes_on_wire=wire_bytes(transport.sent) + wire_bytes(transport.received),
    )


def desynchronised(
    server: Server,
    calls: Sequence[tuple[str, Mapping[str, Any]]],
    chatter: Mapping[int, Sequence[Notification]],
) -> tuple[int, int]:
    """How many answers land on the wrong question, correlating and not.

    Returns ``(with_correlation, without)``. The first is always zero, which is
    the point: the ``id`` is not decoration, and a client that ignores it does
    not fail when the notification arrives -- it fails **from** then on, one
    answer behind, with every frame still well-formed and every response still
    carrying ``result``.
    """
    out: list[int] = []
    for correlate in (True, False):
        client = Client(server.envelope.revision, correlate=correlate)
        transport = InProcess(server, chatter)
        for frame in client.open():
            transport.send(frame)
        wrong = 0
        for index, (method, params) in enumerate(calls):
            request_id = client._id + 1
            response = client.call(transport, method, params)
            if response.id != request_id:
                wrong += 1
            elif not response.ok and response.error is not None:
                wrong += 0
            elif response.result == {} and index in chatter:
                # A notification returned in place of the answer: well formed,
                # carries no result, and `result.get("tools", [])` is [].
                wrong += 1
        out.append(wrong)
    return out[0], out[1]
