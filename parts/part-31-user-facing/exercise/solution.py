"""Exercise 31 -- one API, three front ends.

Twenty-five functions. Each is something a front end has to get right that no
single stream makes obvious: how bytes become events, what a client's dispatch
leaves on the screen, where a conversation lives and what a follow-up sends, and
whether a citation can be followed. None needs a model, a browser or a network.

Run the grader::

    make grade PART=part-31-user-facing
"""

from __future__ import annotations

import codecs
import hashlib
import hmac
import json
import posixpath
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
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    text = "".join(decoder.decode(read) for read in reads)
    return text + decoder.decode(b"", final=True)


def lines_of(pieces: Sequence[str]) -> tuple[list[str], str]:
    """Split text into lines as it arrives. Returns the complete lines and the remainder.

    A line ends at ``"\\r\\n"``, ``"\\n"`` or ``"\\r"``, and at nothing else. Carry
    the unfinished remainder from one piece to the next. A ``"\\r"`` at the very end
    of one piece followed by ``"\\n"`` at the start of the next is **one** line end,
    not two.
    """
    lines: list[str] = []
    buffer = ""
    skip_lf = False
    for piece in pieces:
        buffer += piece
        if skip_lf and buffer:
            if buffer.startswith("\n"):
                buffer = buffer[1:]
            skip_lf = False
        position = 0
        while True:
            cr = buffer.find("\r", position)
            lf = buffer.find("\n", position)
            if cr == -1 and lf == -1:
                break
            if cr == -1 or (lf != -1 and lf < cr):
                lines.append(buffer[position:lf])
                position = lf + 1
            elif cr + 1 < len(buffer):
                lines.append(buffer[position:cr])
                position = cr + 2 if buffer[cr + 1] == "\n" else cr + 1
            else:
                lines.append(buffer[position:cr])
                position = cr + 1
                skip_lf = True
        buffer = buffer[position:]
    return lines, buffer


def field_of(line: str) -> tuple[str, str] | None:
    """Read one non-empty line as ``(field name, value)``.

    * A line starting with ``":"`` is a comment: return ``None``.
    * Otherwise the name is everything before the first ``":"`` and the value
      everything after it, with **one** leading space removed if there is one.
    * A line with no ``":"`` is a field with that name and an empty value.
    """
    if line.startswith(":"):
        return None
    name, colon, value = line.partition(":")
    if colon and value.startswith(" "):
        value = value[1:]
    return name, value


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
    text = decode_reads(reads)
    if text.startswith("\ufeff"):
        text = text[1:]
    lines, remainder = lines_of([text])
    events: list[Event] = []
    data: list[str] = []
    kind = ""
    last_id = ""
    retry: int | None = None
    for line in lines:
        if line == "":
            if data:
                events.append(Event("\n".join(data), kind or "message", last_id))
            data = []
            kind = ""
            continue
        parsed = field_of(line)
        if parsed is None:
            continue
        name, value = parsed
        if name == "event":
            kind = value
        elif name == "data":
            data.append(value)
        elif name == "id":
            if "\x00" not in value:
                last_id = value
        elif name == "retry" and value.isascii() and value.isdigit():
            retry = int(value)
    return Received(tuple(events), bool(remainder) or bool(data), retry)


def payloads(events: Sequence[Event]) -> tuple[list[dict[str, Any]], int]:
    """Each event's data parsed as a JSON **object**. Returns the objects and how many were not."""
    found: list[dict[str, Any]] = []
    dropped = 0
    for event in events:
        try:
            value = json.loads(event.data)
        except json.JSONDecodeError:
            dropped += 1
            continue
        if isinstance(value, dict):
            found.append(value)
        else:
            dropped += 1
    return found, dropped


def kind_of(data: Mapping[str, Any]) -> str:
    """A frame's kind, terminal kinds first.

    ``"error"`` if it has an ``error`` key; ``"done"`` if ``done`` is truthy;
    ``"chunk"`` if it has a ``chunk`` key; otherwise ``"metadata"``.
    """
    if "error" in data:
        return "error"
    if data.get("done"):
        return "done"
    if "chunk" in data:
        return "chunk"
    return "metadata"


def damaged_cuts(read: Callable[[Sequence[bytes]], object], body: bytes) -> list[int]:
    """Every byte offset at which splitting the body into two reads changes what ``read`` returns.

    Try **every** offset from 1 to ``len(body) - 1`` -- do not sample -- and compare
    ``read((body[:cut], body[cut:]))`` with ``read((body,))``.
    """
    whole = read((body,))
    return [cut for cut in range(1, len(body)) if read((body[:cut], body[cut:])) != whole]


def ending(kinds: Sequence[str], *, clean_eof: bool) -> str:
    """How a stream ended. The first terminal frame wins.

    ``"errored"`` at the first ``error`` before any ``done``; ``"complete"`` at the
    first ``done``; otherwise ``"cut"`` when the connection did not close cleanly
    and ``"silent"`` when it did.
    """
    for kind in kinds:
        if kind == "error":
            return "errored"
        if kind == "done":
            return "complete"
    return "silent" if clean_eof else "cut"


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

    def matches(check: str, frame: Mapping[str, Any], by_sources: bool) -> bool:
        if check == "error":
            return "error" in frame
        if check == "done":
            return bool(frame.get("done"))
        if check == "chunk":
            return "chunk" in frame
        return "sources" in frame if by_sources else True

    text = ""
    updates = 0
    lost: list[tuple[int, str]] = []
    erased = ""
    state = ""
    for index, frame in enumerate(frames):
        branch = next(
            (c for c in policy.order if matches(c, frame, policy.metadata_by_sources)), None
        )
        roles = [c for c in ("error", "done", "chunk") if matches(c, frame, False)]
        if "answer" in frame and "done" not in roles:
            roles.append("answer")
        acted = {branch} if branch else set()
        if branch == "done" and "answer" in frame:
            acted.add("answer")
        lost.extend((index, role) for role in roles if role not in acted)
        if branch == "error":
            if policy.replace_on_error:
                erased = text
                text = f"Error: {frame['error']}"
            updates += 1
            state = "errored"
            break
        if branch == "chunk":
            text += str(frame["chunk"])
            updates += 1
        elif branch == "done":
            if policy.done_answer and "answer" in frame:
                text = str(frame["answer"])
            updates += 1
            state = "complete"
            break
    if not state:
        state = "unchanged" if updates == 0 else "partial"
    finished = state == "complete" or (state == "partial" and not policy.requires_done)
    return Shown(state, text if updates else "", tuple(lost), erased, finished)


def rerendered(chunk_lengths: Sequence[int], *, footer: int, whole: bool) -> int:
    """Characters handed to the display for one answer.

    ``whole`` -- every chunk re-renders the answer so far plus the footer, so the
    total is the sum of every prefix plus a footer per chunk. Otherwise each chunk
    sends only itself and the footer is sent once, if there were any chunks.
    """
    if not whole:
        return sum(chunk_lengths) + (footer if chunk_lengths else 0)
    total = 0
    prefix = 0
    for length in chunk_lengths:
        prefix += length
        total += prefix + footer
    return total


def obstacles(transport: Transport, endpoint: Endpoint) -> tuple[str, ...]:
    """Why a transport cannot read an endpoint, in this order.

    ``"method"`` if the method is not one it can issue; ``"body"`` if the endpoint
    needs a body and it cannot send one; ``"headers"`` likewise; ``"media-type"`` if
    it restricts media types and the endpoint's (lowercased, parameters removed) is
    not among them; ``"named-events"`` last, if the endpoint names its events and the
    transport's handler only hears unnamed ones.
    """
    found: list[str] = []
    if endpoint.method.upper() not in transport.methods:
        found.append("method")
    if endpoint.body and not transport.body:
        found.append("body")
    if endpoint.headers and not transport.headers:
        found.append("headers")
    media = endpoint.media_type.split(";")[0].strip().lower()
    if transport.media_types and media not in transport.media_types:
        found.append("media-type")
    if endpoint.named_events and transport.unnamed_only:
        found.append("named-events")
    return tuple(found)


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
    if history_at == "nowhere":
        return "never"
    server = history_at in ("server-process", "server-disk")
    if event == "refresh":
        if history_at == "page":
            return "lost"
        return "orphaned" if server and key_at in ("page", "connection") else "kept"
    if event in ("restart", "second-worker"):
        return "lost" if history_at == "server-process" else "kept"
    if event == "second-device":
        if history_at in ("page", "browser-storage"):
            return "lost"
        return "kept" if key_at == "account" else "lost"
    raise ValueError(f"unknown event {event!r}")


def same_worker(gaps: Sequence[float], *, workers: int, keepalive: float) -> float:
    """The probability every turn reaches the process holding the conversation.

    Each gap longer than ``keepalive`` opens a new connection, which reaches any of
    ``workers`` with equal chance: ``(1 / workers) ** reconnects``.

    Raises:
        ValueError: Fewer than one worker.
    """
    if workers < 1:
        raise ValueError("at least one worker")
    return (1.0 / workers) ** sum(1 for gap in gaps if gap > keepalive)


def query_for(questions: Sequence[str], resolved: str, retrieves_with: str) -> str:
    """The retrieval query for a conversation's last turn.

    ``"question"`` -- the last question alone. ``"history"`` -- every question joined
    with single spaces. ``"rewritten"`` -- ``resolved``.

    Raises:
        ValueError: Any other mode.
    """
    if retrieves_with == "question":
        return questions[-1]
    if retrieves_with == "history":
        return " ".join(questions)
    if retrieves_with == "rewritten":
        return resolved
    raise ValueError(f"unknown mode {retrieves_with!r}")


def sign(key: bytes, conversation_id: str, index: int, role: str, content: str) -> str:
    """HMAC-SHA256, hex, over :func:`fixtures.canonical_turn`."""
    return hmac.new(
        key, canonical_turn(conversation_id, index, role, content), hashlib.sha256
    ).hexdigest()


def refused(
    key: bytes, conversation_id: str, turns: Sequence[Mapping[str, str]]
) -> tuple[list[int], list[int]]:
    """``(forged, foreign)`` indices in a history a client sent back.

    ``foreign`` -- a turn whose ``role`` is not in :data:`CLIENT_ROLES`. ``forged``
    -- an assistant turn whose ``sig`` is missing or is not :func:`sign` of that turn
    at that index. Compare signatures with ``hmac.compare_digest``. User turns are
    not checked: the user wrote them.
    """
    forged: list[int] = []
    foreign: list[int] = []
    for index, turn in enumerate(turns):
        role = turn.get("role", "")
        if role not in CLIENT_ROLES:
            foreign.append(index)
        elif role == "assistant":
            expected = sign(key, conversation_id, index, role, turn.get("content", ""))
            if not hmac.compare_digest(expected, turn.get("sig", "")):
                forged.append(index)
    return forged, foreign


def escapes(root: str, key: str, suffix: str = ".json") -> bool:
    """Whether ``root / (key + suffix)`` leaves ``root``, after normalising both with ``posixpath``."""
    base = posixpath.normpath(root)
    target = posixpath.normpath(posixpath.join(base, key + suffix))
    return not target.startswith(base.rstrip("/") + "/")


def left_cut(lengths: Sequence[int], keep: int) -> Cut:
    """Keep the last ``keep`` tokens, wherever that lands.

    Walk from the newest message back: a message that fits whole is kept whole; the
    first that does not, while any budget remains, is cut through; everything older
    is dropped. Return indices in ascending order.
    """
    remaining = keep
    whole: list[int] = []
    partial: int | None = None
    dropped: list[int] = []
    for index in range(len(lengths) - 1, -1, -1):
        if lengths[index] <= remaining:
            whole.append(index)
            remaining -= lengths[index]
        elif remaining > 0:
            partial = index
            remaining = 0
        else:
            dropped.append(index)
    return Cut(tuple(sorted(whole)), partial, tuple(sorted(dropped)))


def whole_turn_cut(lengths: Sequence[int], keep: int) -> Cut:
    """Keep message zero, then the newest messages that fit whole, and stop at the first that does not.

    If message zero alone does not fit, drop everything. Never cut through a
    message, and never skip past one that does not fit to an older one that would.
    """
    if not lengths:
        return Cut((), None, ())
    remaining = keep - lengths[0]
    if remaining < 0:
        return Cut((), None, tuple(range(len(lengths))))
    whole = [0]
    dropped: list[int] = []
    stopped = False
    for index in range(len(lengths) - 1, 0, -1):
        if not stopped and lengths[index] <= remaining:
            whole.append(index)
            remaining -= lengths[index]
        else:
            stopped = True
            dropped.append(index)
    return Cut(tuple(sorted(whole)), None, tuple(sorted(dropped)))


# --- group four: citations and the report -----------------------------------------------

_NUMBER = re.compile(r"\[(\d{1,3})\]")
_ARXIV = re.compile(r"\[arXiv:\s*([^\]\s]+)\]")


def markers(text: str) -> list[Marker]:
    """Every ``[n]`` (one to three digits) and ``[arXiv:id]`` marker, in reading order."""
    found = [Marker("number", m.group(1), m.start(), m.end()) for m in _NUMBER.finditer(text)]
    found += [Marker("arxiv", m.group(1), m.start(), m.end()) for m in _ARXIV.finditer(text)]
    return sorted(found, key=lambda marker: marker.start)


def resolve(text: str, sources: Sequence[Source]) -> Resolution:
    """Resolve ``[n]`` markers against numbered sources.

    ``resolved`` -- the source numbers the text cites, in the order cited, repeats
    included. ``dangling`` -- the values of markers naming no source. ``uncited`` --
    the numbers of sources nothing cites, in source order.
    """
    by_n = {source.n: source for source in sources}
    resolved: list[int] = []
    dangling: list[str] = []
    for marker in markers(text):
        if marker.style != "number":
            continue
        if int(marker.value) in by_n:
            resolved.append(int(marker.value))
        else:
            dangling.append(marker.value)
    return Resolution(
        tuple(resolved),
        tuple(dangling),
        tuple(source.n for source in sources if source.n not in resolved),
    )


def straddles(chunks: Sequence[str]) -> list[str]:
    """The values of markers in the joined text that a boundary between two chunks cuts through."""
    boundaries: list[int] = []
    offset = 0
    for chunk in chunks[:-1]:
        offset += len(chunk)
        boundaries.append(offset)
    return [
        marker.value
        for marker in markers("".join(chunks))
        if any(marker.start < boundary < marker.end for boundary in boundaries)
    ]


def trail(releases: Sequence[str]) -> tuple[int, int | None]:
    """``(switches, first_switch)`` -- how often consecutive turns changed release, and where first."""
    switches = 0
    first: int | None = None
    for index in range(1, len(releases)):
        if releases[index] != releases[index - 1]:
            switches += 1
            if first is None:
                first = index
    return switches, first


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
    if unit not in ("request", "conversation"):
        raise ValueError(f"unknown unit {unit!r}")

    def arm(unit_id: str) -> str:
        bucket = int(hashlib.sha256(f"{salt}:{unit_id}".encode()).hexdigest(), 16) % BUCKETS
        return "canary" if bucket < share * BUCKETS else "control"

    if unit == "conversation":
        return [arm(conversation_id) for _ in request_ids]
    return [arm(request_id) for request_id in request_ids]


def report(frames: Sequence[Mapping[str, Any]]) -> tuple[list[str], list[str]]:
    """``(present, absent)`` :data:`REPORT_FIELDS`, in that order, from the keys the frames carry.

    A frame's keys are its top-level keys, plus ``f"sources.{key}"`` for every key
    of every object inside a ``sources`` list. A field is present when any of its
    :data:`FIELD_KEYS` is among them.
    """
    keys: set[str] = set()
    for frame in frames:
        for key, value in frame.items():
            keys.add(key)
            if key == "sources" and isinstance(value, list):
                for item in value:
                    if isinstance(item, Mapping):
                        keys.update(f"sources.{inner}" for inner in item)
    present = [f for f in REPORT_FIELDS if any(k in keys for k in FIELD_KEYS[f])]
    return present, [f for f in REPORT_FIELDS if f not in present]
