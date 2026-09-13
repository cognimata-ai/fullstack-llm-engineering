"""Exercise 31 -- one API, three front ends.

Twenty-five functions. Each is something a front end has to get right that no
single stream makes obvious: how bytes become events, what a client's dispatch
leaves on the screen, where a conversation lives and what a follow-up sends, and
whether a citation can be followed. None needs a model, a browser or a network.

Run the grader::

    make grade PART=part-31-user-facing
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from fixtures import (  # noqa: F401 -- the vocabulary and records every function uses
    BUCKETS,
    CHECKS,
    CLIENT_ROLES,
    ENDINGS,
    FIELD_KEYS,
    REPORT_FIELDS,
    Cut,
    Endpoint,
    Event,
    Marker,
    Policy,
    Received,
    Resolution,
    Shown,
    Source,
    Transport,
    canonical_turn,
)

# --- group one: the receiver ----------------------------------------------------------


def decode_reads(reads: Sequence[bytes]) -> str:
    """Decode UTF-8 read by read, without breaking a character a boundary cut in two.

    Use an incremental decoder (``codecs.getincrementaldecoder``) with
    ``errors="replace"``, feed it each read, and flush it at the end. Decoding each
    read on its own turns a cut character into replacement characters.
    """
    raise NotImplementedError


def lines_of(pieces: Sequence[str]) -> tuple[list[str], str]:
    """Split text into lines as it arrives. Returns the complete lines and the remainder.

    A line ends at ``"\\r\\n"``, ``"\\n"`` or ``"\\r"``, and at nothing else. Carry
    the unfinished remainder from one piece to the next. A ``"\\r"`` at the very end
    of one piece followed by ``"\\n"`` at the start of the next is **one** line end,
    not two.
    """
    raise NotImplementedError


def field_of(line: str) -> tuple[str, str] | None:
    """Read one non-empty line as ``(field name, value)``.

    * A line starting with ``":"`` is a comment: return ``None``.
    * Otherwise the name is everything before the first ``":"`` and the value
      everything after it, with **one** leading space removed if there is one.
    * A line with no ``":"`` is a field with that name and an empty value.
    """
    raise NotImplementedError


def receive(reads: Sequence[bytes]) -> Received:
    """The whole event-stream grammar, over a sequence of reads.

    1. Decode incrementally (:func:`decode_reads`'s rule) and remove **one**
       ``"\\ufeff"`` if the decoded stream starts with it.
    2. Split into lines carrying the remainder (:func:`lines_of`'s rule).
    3. For each line: an empty line dispatches; otherwise :func:`field_of`.
       ``event`` sets the type; ``data`` appends its value to the data buffer;
       ``id`` sets the last id unless the value contains ``"\\x00"``; ``retry``
       sets ``retry_ms`` when the value is ASCII digits only; anything else is
       ignored.
    4. To dispatch: if the data buffer is empty, clear the type and dispatch
       nothing. Otherwise emit ``Event("\\n".join(data), type or "message",
       last_id)`` and clear the data buffer and the type.
    5. At the end, an unfinished line or a non-empty data buffer is discarded, and
       ``Received.discarded`` says so.
    """
    raise NotImplementedError


def payloads(events: Sequence[Event]) -> tuple[list[dict[str, Any]], int]:
    """Each event's data parsed as a JSON **object**. Returns the objects and how many were not."""
    raise NotImplementedError


def kind_of(data: Mapping[str, Any]) -> str:
    """A frame's kind, terminal kinds first.

    ``"error"`` if it has an ``error`` key; ``"done"`` if ``done`` is truthy;
    ``"chunk"`` if it has a ``chunk`` key; otherwise ``"metadata"``.
    """
    raise NotImplementedError


def damaged_cuts(read: Callable[[Sequence[bytes]], object], body: bytes) -> list[int]:
    """Every byte offset at which splitting the body into two reads changes what ``read`` returns.

    Try **every** offset from 1 to ``len(body) - 1`` -- do not sample -- and compare
    ``read((body[:cut], body[cut:]))`` with ``read((body,))``.
    """
    raise NotImplementedError


def ending(kinds: Sequence[str], *, clean_eof: bool) -> str:
    """How a stream ended. The first terminal frame wins.

    ``"errored"`` at the first ``error`` before any ``done``; ``"complete"`` at the
    first ``done``; otherwise ``"cut"`` when the connection did not close cleanly
    and ``"silent"`` when it did.
    """
    raise NotImplementedError


# --- group two: the screen and the transport -------------------------------------------


def show(frames: Sequence[Mapping[str, Any]], policy: Policy) -> Shown:
    """Replay frames through a client's dispatch.

    For each frame, the branch is the first check in ``policy.order`` that
    matches: ``error`` has an ``error`` key; ``done`` has a truthy ``done``;
    ``chunk`` has a ``chunk`` key; ``metadata`` has a ``sources`` key when
    ``policy.metadata_by_sources``, and matches anything otherwise. A frame no
    check matches is skipped.

    A frame's **roles** are ``error``, ``done`` and ``chunk`` by the same tests, plus
    ``answer`` when it has an ``answer`` key and is not ``done``. A ``done`` branch
    acts on ``answer`` too. Record ``(index, role)`` in ``lost`` for every role the
    branch did not act on.

    Branches: ``error`` -- if ``replace_on_error``, ``erased`` takes the text and
    the text becomes ``f"Error: {frame['error']}"``; count an update; state
    ``"errored"``; stop. ``metadata`` -- nothing on the screen changes. ``chunk``
    -- append ``str(frame["chunk"])``; count an update. ``done`` -- if
    ``done_answer`` and there is an ``answer``, the text becomes it; count an
    update; state ``"complete"``; stop.

    With no terminal branch, the state is ``"unchanged"`` when nothing was ever
    rendered and ``"partial"`` otherwise. It looks finished when complete, or when
    partial and the policy does not require a done frame. ``text`` is empty when
    unchanged.
    """

    raise NotImplementedError


def rerendered(chunk_lengths: Sequence[int], *, footer: int, whole: bool) -> int:
    """Characters handed to the display for one answer.

    ``whole`` -- every chunk re-renders the answer so far plus the footer, so the
    total is the sum of every prefix plus a footer per chunk. Otherwise each chunk
    sends only itself and the footer is sent once, if there were any chunks.
    """
    raise NotImplementedError


def obstacles(transport: Transport, endpoint: Endpoint) -> tuple[str, ...]:
    """Why a transport cannot read an endpoint, in this order.

    ``"method"`` if the method is not one it can issue; ``"body"`` if the endpoint
    needs a body and it cannot send one; ``"headers"`` likewise; ``"media-type"`` if
    it restricts media types and the endpoint's (lowercased, parameters removed) is
    not among them; ``"named-events"`` last, if the endpoint names its events and the
    transport's handler only hears unnamed ones.
    """
    raise NotImplementedError


# --- group three: the conversation ---------------------------------------------------------


def survives(history_at: str, key_at: str, event: str) -> str:
    """What an ordinary event does to a conversation, from where its history and key live.

    * History ``"nowhere"``: always ``"never"``.
    * ``"refresh"``: ``"lost"`` if the history is in the ``"page"``; ``"orphaned"``
      if it is on the server (``"server-process"`` or ``"server-disk"``) and the
      key is in the ``"page"`` or a ``"connection"``; otherwise ``"kept"``.
    * ``"restart"`` and ``"second-worker"``: ``"lost"`` if the history is in a
      ``"server-process"``; otherwise ``"kept"``.
    * ``"second-device"``: ``"lost"`` if the history is in the ``"page"`` or
      ``"browser-storage"``; otherwise ``"kept"`` only when the key is an
      ``"account"``, else ``"lost"``.
    """
    raise NotImplementedError


def same_worker(gaps: Sequence[float], *, workers: int, keepalive: float) -> float:
    """The probability every turn reaches the process holding the conversation.

    Each gap longer than ``keepalive`` opens a new connection, which reaches any of
    ``workers`` with equal chance: ``(1 / workers) ** reconnects``.

    Raises:
        ValueError: Fewer than one worker.
    """
    raise NotImplementedError


def query_for(questions: Sequence[str], resolved: str, retrieves_with: str) -> str:
    """The retrieval query for a conversation's last turn.

    ``"question"`` -- the last question alone. ``"history"`` -- every question joined
    with single spaces. ``"rewritten"`` -- ``resolved``.

    Raises:
        ValueError: Any other mode.
    """
    raise NotImplementedError


def sign(key: bytes, conversation_id: str, index: int, role: str, content: str) -> str:
    """HMAC-SHA256, hex, over :func:`fixtures.canonical_turn`."""
    raise NotImplementedError


def refused(
    key: bytes, conversation_id: str, turns: Sequence[Mapping[str, str]]
) -> tuple[list[int], list[int]]:
    """``(forged, foreign)`` indices in a history a client sent back.

    ``foreign`` -- a turn whose ``role`` is not in :data:`CLIENT_ROLES`. ``forged``
    -- an assistant turn whose ``sig`` is missing or is not :func:`sign` of that turn
    at that index. Compare signatures with ``hmac.compare_digest``. User turns are
    not checked: the user wrote them.
    """
    raise NotImplementedError


def escapes(root: str, key: str, suffix: str = ".json") -> bool:
    """Whether ``root / (key + suffix)`` leaves ``root``, after normalising both with ``posixpath``."""
    raise NotImplementedError


def left_cut(lengths: Sequence[int], keep: int) -> Cut:
    """Keep the last ``keep`` tokens, wherever that lands.

    Walk from the newest message back: a message that fits whole is kept whole; the
    first that does not, while any budget remains, is cut through; everything older
    is dropped. Return indices in ascending order.
    """
    raise NotImplementedError


def whole_turn_cut(lengths: Sequence[int], keep: int) -> Cut:
    """Keep message zero, then the newest messages that fit whole, and stop at the first that does not.

    If message zero alone does not fit, drop everything. Never cut through a
    message, and never skip past one that does not fit to an older one that would.
    """
    raise NotImplementedError


# --- group four: citations and the report -----------------------------------------------

_NUMBER = re.compile(r"\[(\d{1,3})\]")
_ARXIV = re.compile(r"\[arXiv:\s*([^\]\s]+)\]")


def markers(text: str) -> list[Marker]:
    """Every ``[n]`` (one to three digits) and ``[arXiv:id]`` marker, in reading order."""
    raise NotImplementedError


def resolve(text: str, sources: Sequence[Source]) -> Resolution:
    """Resolve ``[n]`` markers against numbered sources.

    ``resolved`` -- the source numbers the text cites, in the order cited, repeats
    included. ``dangling`` -- the values of markers naming no source. ``uncited`` --
    the numbers of sources nothing cites, in source order.
    """
    raise NotImplementedError


def straddles(chunks: Sequence[str]) -> list[str]:
    """The values of markers in the joined text that a boundary between two chunks cuts through."""
    raise NotImplementedError


def trail(releases: Sequence[str]) -> tuple[int, int | None]:
    """``(switches, first_switch)`` -- how often consecutive turns changed release, and where first."""
    raise NotImplementedError


def arms(
    salt: str, conversation_id: str, request_ids: Sequence[str], share: float, *, unit: str
) -> list[str]:
    """The arm each turn lands in.

    A unit is in the canary when ``int(sha256(f"{salt}:{unit_id}").hexdigest(), 16) %
    BUCKETS < share * BUCKETS``. With ``unit="request"`` each request id is its own
    unit; with ``unit="conversation"`` every turn uses the conversation id.

    Raises:
        ValueError: Any other unit.
    """
    raise NotImplementedError


def report(frames: Sequence[Mapping[str, Any]]) -> tuple[list[str], list[str]]:
    """``(present, absent)`` :data:`REPORT_FIELDS`, in that order, from the keys the frames carry.

    A frame's keys are its top-level keys, plus ``f"sources.{key}"`` for every key
    of every object inside a ``sources`` list. A field is present when any of its
    :data:`FIELD_KEYS` is among them.
    """
    raise NotImplementedError
