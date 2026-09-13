"""The records, constants and given helpers exercise 31 shares.

Written down once so the starter, the solution and the grader cannot drift. The one
file read here is the part's own conformance corpus -- fifteen stream bodies with
what the event-stream grammar dispatches for each -- which ``data/make_fixtures.py``
checked against the library before it wrote it, and which the TypeScript front end
is held to as well. Nothing reaches a network, a model, a clock or the environment.
"""

from __future__ import annotations

import json
import pathlib
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
CORPUS: dict[str, Any] = json.loads(
    (HERE.parent / "data" / "conformance.json").read_text(encoding="utf-8")
)
STREAMS: Mapping[str, dict[str, Any]] = MappingProxyType({s["name"]: s for s in CORPUS["streams"]})
"""Every stream in the corpus, by name."""


def body_of(stream: Mapping[str, Any]) -> bytes:
    """A stream's whole body, as the server wrote it."""
    return "".join(stream["yields"]).encode("utf-8")


# --- group one: the receiver -------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Event:
    """One dispatched event.

    Attributes:
        data: The ``data`` lines, joined with a newline.
        type: The ``event`` field, or ``"message"``.
        last_id: The last ``id`` seen when this event dispatched.
    """

    data: str
    type: str = "message"
    last_id: str = ""


@dataclass(frozen=True, slots=True)
class Received:
    """What a receiver made of a whole stream.

    Attributes:
        events: Every event dispatched, in order.
        discarded: Whether the stream ended part-way through an event.
        retry_ms: The last valid ``retry`` field, if any.
    """

    events: tuple[Event, ...]
    discarded: bool
    retry_ms: int | None = None


KINDS = ("metadata", "chunk", "done", "error")
"""What a frame can be."""

ENDINGS = ("complete", "errored", "cut", "silent")
"""How a stream can end, as a receiver can know it."""


# --- group two: the screen and the transport ------------------------------------------

CHECKS = ("error", "done", "chunk", "metadata")
"""The four questions a client asks of a frame. Their order is the client's policy."""


@dataclass(frozen=True, slots=True)
class Policy:
    """How a front end turns frames into what is on the screen.

    Attributes:
        order: :data:`CHECKS` in the order the client asks them.
        metadata_by_sources: ``True`` -- a frame is metadata when it has a
            ``sources`` key. ``False`` -- metadata is whatever nothing else matched.
        replace_on_error: Whether an error frame replaces the text on the screen.
        done_answer: Whether a done frame's ``answer`` replaces the chunks' text.
        requires_done: Whether only a done frame makes the answer look finished.
    """

    order: tuple[str, ...]
    metadata_by_sources: bool
    replace_on_error: bool
    done_answer: bool
    requires_done: bool


AUDITED = Policy(
    order=("error", "metadata", "chunk", "done"),
    metadata_by_sources=True,
    replace_on_error=True,
    done_answer=True,
    requires_done=False,
)
"""The audited Gradio client's ``stream_response``."""

PRODUCT = Policy(
    order=("error", "done", "chunk", "metadata"),
    metadata_by_sources=False,
    replace_on_error=False,
    done_answer=True,
    requires_done=True,
)
"""This product's front ends."""


@dataclass(frozen=True, slots=True)
class Shown:
    """What a policy left on the screen.

    Attributes:
        state: ``"complete"``, ``"errored"``, ``"partial"`` or ``"unchanged"`` --
            the last meaning the client never rendered anything, so what the
            reader sees is up to the framework.
        text: The answer area. Empty when unchanged.
        lost: ``(frame index, role)`` for each ``error``, ``done``, ``chunk`` or
            ``answer`` a frame carried that its branch did not act on.
        erased: Text an error replaced.
        looks_finished: Whether a reader would take the answer as complete.
    """

    state: str
    text: str
    lost: tuple[tuple[int, str], ...]
    erased: str
    looks_finished: bool


@dataclass(frozen=True, slots=True)
class Transport:
    """What a browser API can send and read."""

    name: str
    methods: tuple[str, ...]
    body: bool
    headers: bool
    media_types: tuple[str, ...]
    unnamed_only: bool


EVENTSOURCE = Transport(
    name="eventsource",
    methods=("GET",),
    body=False,
    headers=False,
    media_types=("text/event-stream",),
    unnamed_only=True,
)
FETCH_READER = Transport(
    name="fetch-reader",
    methods=("GET", "POST", "PUT", "PATCH", "DELETE"),
    body=True,
    headers=True,
    media_types=(),
    unnamed_only=False,
)


@dataclass(frozen=True, slots=True)
class Endpoint:
    """What a client must do to read a streaming endpoint."""

    name: str
    method: str
    media_type: str
    body: bool
    headers: bool = False
    named_events: bool = False


# --- group three: the conversation -----------------------------------------------------

HISTORY_AT = ("nowhere", "page", "server-process", "server-disk", "browser-storage")
KEY_AT = ("none", "page", "connection", "browser-storage", "account")
EVENTS = ("refresh", "restart", "second-worker", "second-device")
OUTCOMES = ("kept", "lost", "orphaned", "never")
RETRIEVES_WITH = ("question", "history", "rewritten")
CLIENT_ROLES = ("user", "assistant")


def canonical_turn(conversation_id: str, index: int, role: str, content: str) -> bytes:
    """The bytes a turn's signature covers: its conversation, its place, its role, its text."""
    return json.dumps(
        [conversation_id, index, role, content], ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")


@dataclass(frozen=True, slots=True)
class Cut:
    """What a trimming rule kept of a conversation, by message index."""

    whole: tuple[int, ...]
    partial: int | None
    dropped: tuple[int, ...]


# --- group four: citations and the report ---------------------------------------------


@dataclass(frozen=True, slots=True)
class Marker:
    """One citation marker: ``"number"`` for ``[2]``, ``"arxiv"`` for ``[arXiv:id]``."""

    style: str
    value: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class Source:
    """A numbered source, as a metadata frame carries it."""

    n: int
    doc_id: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class Resolution:
    """Numbers resolved in text order, dangling marker values, never-cited sources."""

    resolved: tuple[int, ...]
    dangling: tuple[str, ...]
    uncited: tuple[int, ...]


REPORT_FIELDS = (
    "run_id",
    "release",
    "arm",
    "model",
    "conversation_id",
    "turn",
    "sources",
    "spans",
    "first_text_s",
    "cost_usd",
)
"""What a bug report about one answer needs."""

FIELD_KEYS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "run_id": ("run_id", "trace_id"),
        "release": ("release",),
        "arm": ("arm",),
        "model": ("model",),
        "conversation_id": ("conversation_id", "session_id"),
        "turn": ("turn",),
        "sources": ("sources",),
        "spans": ("spans", "sources.start"),
        "first_text_s": ("first_text_s",),
        "cost_usd": ("cost_usd",),
    }
)
"""The keys that can supply each field. ``sources.start`` is a key inside a source object."""

BUCKETS = 10_000
"""How many buckets a salted digest is taken modulo."""
