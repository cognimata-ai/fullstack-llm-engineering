"""The receiving end of a stream: what a front end does with the bytes.

Part 29 built the sending end -- frames, a ``done`` terminator, a status code fixed
before the body starts -- and measured it with a compliant sender and the most
forgiving receiver the grammar allows, over the **whole body at once**. That was
the right instrument for a question about the grammar. It is the wrong one for a
front end, because a front end is never handed a body. It is handed **reads**:
whatever the network, a proxy and the operating system delivered in one call to
``reader.read()``, cut wherever they liked.

Three buffers
-------------

A receiver turns reads into events in three steps, and each step has a naive
version and a correct one:

1. **Bytes to text.** A UTF-8 character can straddle two reads. Decoding each
   read on its own turns it into replacement characters. The fix is an
   incremental decoder -- ``TextDecoder`` with ``{stream: true}`` in a browser,
   ``codecs.getincrementaldecoder`` here.
2. **Text to lines.** A line, or a whole event, can straddle two reads. Splitting
   each read on its own loses both halves. The fix is to carry the unfinished
   remainder into the next read.
3. **Lines to events.** The event-stream grammar is a specification (WHATWG HTML,
   *Interpreting an event stream*), not ``split("\\n\\n")``. A line ends in CRLF,
   LF *or* CR; a ``data`` field may span several lines; one space after the colon
   is stripped and no more; a line starting with a colon is a comment; and an
   event that has not reached its blank line when the stream ends is
   **discarded**.

:class:`Receiver` has one switch per buffer, so each defect is measured on its
own rather than argued about, the way ``RepeatDetector``'s two modes and
``Client(correlate=False)`` are.

Every naive version passes every test run against a local server, because a
local socket hands the client each ``yield`` as its own read and the cuts fall
exactly between frames. The cut positions only move when something in between
re-chunks the bytes -- a proxy, compression, a slow link. :func:`damage`
therefore does not sample read boundaries; it **enumerates** them, all
``len(body) - 1`` positions a body can be cut at.

Two transports
--------------

A browser has two ways to read a stream, and the request the stream answers makes
the choice rather than taste. ``EventSource`` implements the grammar above
correctly and reconnects on its own -- and it can only issue a ``GET``, with no
body and no custom headers. So it cannot carry a conversation, and it cannot read
an endpoint that answers a ``POST`` at all. :data:`TRANSPORTS` holds both as data
and :func:`reachable` says which endpoints each can read.

Two front ends
--------------

What reaches the screen is a third decision after the transport and the grammar:
the order in which a client asks what a frame is. :class:`ClientPolicy` holds it
as data, and :func:`display` replays a frame sequence through it. The audited
Gradio client asks whether a frame carries ``sources`` before it asks whether the
frame is ``done`` -- and its own server's "nothing found" reply is a single frame
carrying both.

Authored here. The receivers in :data:`PRESETS` and the policies in
:data:`POLICIES` are re-implemented from their characterisations in Part 31's
``REFERENCES.md``; nothing is copied.
"""

from __future__ import annotations

import codecs
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from fsllm.serve import Frame

# ---------------------------------------------------------------------------
# transports
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Transport:
    """What a browser API lets a client send, and what it will read back.

    Attributes:
        name: ``"eventsource"`` or ``"fetch-reader"``.
        methods: The HTTP methods it can issue.
        body: Whether it can send a request body.
        headers: Whether it can set request headers, ``Authorization`` included.
        media_types: The response media types it will read. Empty means any.
        reconnects: Whether it re-issues the request by itself when a response
            ends -- successfully or not.
        unnamed_only: Whether a plain message handler sees only events with no
            ``event:`` field.
        parses: Whether it implements the event-stream grammar itself.
    """

    name: str
    methods: tuple[str, ...]
    body: bool
    headers: bool
    media_types: tuple[str, ...]
    reconnects: bool
    unnamed_only: bool
    parses: bool


TRANSPORTS: Mapping[str, Transport] = MappingProxyType(
    {
        "eventsource": Transport(
            name="eventsource",
            methods=("GET",),
            body=False,
            headers=False,
            media_types=("text/event-stream",),
            reconnects=True,
            unnamed_only=True,
            parses=True,
        ),
        "fetch-reader": Transport(
            name="fetch-reader",
            methods=("GET", "POST", "PUT", "PATCH", "DELETE"),
            body=True,
            headers=True,
            media_types=(),
            reconnects=False,
            unnamed_only=False,
            parses=False,
        ),
    }
)
"""The two ways a browser reads a stream. Read-only, so a test cannot empty it."""


@dataclass(frozen=True, slots=True)
class Endpoint:
    """A streaming endpoint, described by what a client must do to read it.

    Attributes:
        name: A label.
        method: The HTTP method it answers.
        media_type: The ``Content-Type`` it declares.
        body: Whether a request must carry a body -- a question, a conversation.
        headers: Whether a request must carry a custom header.
        named_events: Whether its events carry an ``event:`` field.
    """

    name: str
    method: str
    media_type: str
    body: bool
    headers: bool = False
    named_events: bool = False


ENDPOINTS: Mapping[str, Endpoint] = MappingProxyType(
    {
        "jamwithai-stream": Endpoint(
            name="jamwithai-stream", method="POST", media_type="text/plain", body=True
        ),
        "ed-donner-idea": Endpoint(
            name="ed-donner-idea", method="GET", media_type="text/event-stream", body=False
        ),
        "sse-starlette-named": Endpoint(
            name="sse-starlette-named",
            method="GET",
            media_type="text/event-stream",
            body=False,
            named_events=True,
        ),
        "this-product": Endpoint(
            name="this-product", method="POST", media_type="text/event-stream", body=True
        ),
    }
)
"""The endpoints this part reads, as the requests they require.

``jamwithai-stream`` is the audited service's ``/stream``; ``ed-donner-idea`` is the
one browser front end in the pool that streams; ``sse-starlette-named`` is any
endpoint that names its events, which the popular FastAPI extension makes a
one-argument choice."""


@dataclass(frozen=True, slots=True)
class Reach:
    """Whether a transport can read an endpoint, and what stops it.

    Attributes:
        transport: The transport's name.
        endpoint: The endpoint's name.
        blocked_by: Why no request can be made or no response read at all --
            ``"method"``, ``"body"``, ``"headers"``, ``"media-type"``.
        silent: Why a request succeeds and nothing ever reaches the handler --
            ``"named-events"``. The worse of the two, because it raises nothing.
    """

    transport: str
    endpoint: str
    blocked_by: tuple[str, ...]
    silent: tuple[str, ...]

    @property
    def reads(self) -> bool:
        return not self.blocked_by and not self.silent


def reachable(transport: Transport, endpoint: Endpoint) -> Reach:
    """Which of an endpoint's requirements a transport cannot meet."""
    blocked: list[str] = []
    if endpoint.method.upper() not in transport.methods:
        blocked.append("method")
    if endpoint.body and not transport.body:
        blocked.append("body")
    if endpoint.headers and not transport.headers:
        blocked.append("headers")
    media = endpoint.media_type.split(";")[0].strip().lower()
    if transport.media_types and media not in transport.media_types:
        blocked.append("media-type")
    silent = ("named-events",) if endpoint.named_events and transport.unnamed_only else ()
    return Reach(
        transport=transport.name,
        endpoint=endpoint.name,
        blocked_by=tuple(blocked),
        silent=silent,
    )


def carries_conversation(transport: Transport) -> bool:
    """Whether a transport has anywhere to put a conversation.

    Part 18's ``structural`` at a new boundary: not a question of care but of
    slots. ``EventSource``'s only input is a URL, so a conversation would have to
    travel in a query string -- bounded in length, and written to every access
    log between the browser and the model.
    """
    return transport.body


# ---------------------------------------------------------------------------
# the event-stream grammar
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Event:
    """One dispatched event.

    Attributes:
        data: The ``data`` field's lines, joined with a newline.
        type: The ``event`` field, or ``"message"`` when there was none.
        last_id: The last event id seen at the moment this one dispatched.
    """

    data: str
    type: str = "message"
    last_id: str = ""


class EventStreamParser:
    """The WHATWG *Interpreting an event stream* algorithm, fed a read at a time.

    Holds all three buffers: an incremental UTF-8 decoder, the unfinished line,
    and the event being assembled. Feed it reads with :meth:`feed` and end the
    stream with :meth:`close`, which reports whether an unfinished event was
    thrown away -- the specification's rule, and the one behaviour a forgiving
    parser gets backwards.
    """

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._line = ""
        self._started = False
        self._skip_lf = False
        self._data: list[str] = []
        self._type = ""
        self._last_id = ""
        self.retry_ms: int | None = None
        """The last valid ``retry`` field, which a reconnecting client obeys."""
        self.replaced = 0
        """Replacement characters in the decoded text."""

    def feed(self, read: bytes) -> tuple[Event, ...]:
        """Decode one read incrementally and return the events it completed."""
        return self.feed_text(self._decoder.decode(read))

    def feed_text(self, text: str) -> tuple[Event, ...]:
        """Consume already-decoded text and return the events it completed."""
        if not self._started and text:
            self._started = True
            if text.startswith("\ufeff"):
                text = text[1:]
        self.replaced += text.count("\ufffd")
        buffer = self._line + text
        if self._skip_lf and buffer:
            if buffer.startswith("\n"):
                buffer = buffer[1:]
            self._skip_lf = False
        events: list[Event] = []
        position = 0
        while True:
            cr = buffer.find("\r", position)
            lf = buffer.find("\n", position)
            if cr == -1 and lf == -1:
                break
            if cr == -1 or (lf != -1 and lf < cr):
                end, position_after = lf, lf + 1
            elif cr + 1 < len(buffer):
                end = cr
                position_after = cr + 2 if buffer[cr + 1] == "\n" else cr + 1
            else:
                # A CR at the very end of what has arrived: the LF that would
                # make it a CRLF may be in the next read.
                end, position_after = cr, cr + 1
                self._skip_lf = True
            event = self._process(buffer[position:end])
            if event is not None:
                events.append(event)
            position = position_after
        self._line = buffer[position:]
        return tuple(events)

    def close(self) -> tuple[tuple[Event, ...], bool]:
        """End the stream. Returns the events completed and whether anything was discarded."""
        events = self.feed_text(self._decoder.decode(b"", final=True))
        discarded = bool(self._line) or bool(self._data)
        self._line = ""
        self._data = []
        self._type = ""
        return events, discarded

    def _process(self, line: str) -> Event | None:
        if line == "":
            return self._dispatch()
        if line.startswith(":"):
            return None
        name, colon, value = line.partition(":")
        if colon and value.startswith(" "):
            value = value[1:]
        if name == "event":
            self._type = value
        elif name == "data":
            self._data.append(value)
        elif name == "id":
            if "\x00" not in value:
                self._last_id = value
        elif name == "retry" and value.isascii() and value.isdigit():
            self.retry_ms = int(value)
        return None

    def _dispatch(self) -> Event | None:
        if not self._data:
            self._type = ""
            return None
        event = Event(
            data="\n".join(self._data), type=self._type or "message", last_id=self._last_id
        )
        self._data = []
        self._type = ""
        return event


# ---------------------------------------------------------------------------
# receivers
# ---------------------------------------------------------------------------

DECODES: tuple[str, ...] = ("per-read", "incremental")
"""Buffer one: decode each read on its own, or carry a partial character forward."""

GRAMMARS: tuple[str, ...] = ("split", "lines", "spec")
"""Buffer three.

``split`` -- ``split("\\n\\n")`` and strip a ``"data: "`` prefix, which is Part 29's
forgiving :func:`fsllm.serve.parse` and most hand-written browser readers.

``lines`` -- split into lines the way ``httpx``'s ``aiter_lines`` does, which is
``str.splitlines`` and so has **ten** line terminators rather than the grammar's
three, and keep a line only if it starts with ``"data: "``. The audited Gradio
client reads its stream this way.

``spec`` -- :class:`EventStreamParser`.
"""

UNTERMINATED: tuple[str, ...] = ("none", "discarded", "kept")
"""What happened to bytes after the last complete event when the stream ended."""

_SPLITLINES = "\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029"
"""What ``str.splitlines`` treats as a line end. The grammar treats three of them so."""

_PREFIX = "data: "


@dataclass(frozen=True, slots=True)
class Reception:
    """What one receiver made of one sequence of reads.

    Attributes:
        receiver: The receiver's name.
        events: Every event it dispatched, in order.
        frames: The events whose data was a JSON object, as frames.
        dropped: Events whose data was not a JSON object -- a fragment, a
            corrupted character, a line that was only half a payload.
        replaced: Replacement characters the decoding produced.
        unterminated: One of :data:`UNTERMINATED`.
    """

    receiver: str
    events: tuple[Event, ...]
    frames: tuple[Frame, ...]
    dropped: int
    replaced: int
    unterminated: str

    @property
    def payloads(self) -> tuple[dict[str, Any], ...]:
        return tuple(dict(frame.data) for frame in self.frames)


def kind_of(data: Mapping[str, Any]) -> str:
    """A frame's kind, by the rule Part 29's :func:`fsllm.serve.parse` uses.

    Terminal kinds first: ``error``, then ``done``, then ``chunk``, and anything
    else is ``metadata``. A frame that carries both ``sources`` and ``done`` is a
    ``done`` frame -- which is exactly the question :class:`ClientPolicy` lets a
    client get wrong.
    """
    if "error" in data:
        return "error"
    if data.get("done"):
        return "done"
    if "chunk" in data:
        return "chunk"
    return "metadata"


def to_frames(events: Iterable[Event]) -> tuple[tuple[Frame, ...], int]:
    """Parse each event's data as a JSON object. Returns the frames and how many were not."""
    frames: list[Frame] = []
    dropped = 0
    for event in events:
        try:
            data = json.loads(event.data)
        except json.JSONDecodeError:
            dropped += 1
            continue
        if not isinstance(data, dict):
            dropped += 1
            continue
        frames.append(Frame(kind=kind_of(data), data=data))
    return tuple(frames), dropped


def _texts(reads: Sequence[bytes], decode: str) -> Iterator[str]:
    if decode == "per-read":
        for read in reads:
            yield read.decode("utf-8", errors="replace")
        return
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    for read in reads:
        yield decoder.decode(read)
    tail = decoder.decode(b"", final=True)
    if tail:
        yield tail


def _split_events(texts: Iterable[str], carry: bool) -> tuple[list[Event], str]:
    blocks: list[str] = []
    unterminated = "none"
    if carry:
        buffer = ""
        for text in texts:
            buffer += text
            *complete, buffer = buffer.split("\n\n")
            blocks.extend(complete)
        if buffer.strip():
            blocks.append(buffer)
            unterminated = "kept"
    else:
        for text in texts:
            blocks.extend(text.split("\n\n"))
    events = [
        Event(data=block[len(_PREFIX) :] if block.startswith(_PREFIX) else block)
        for block in blocks
        if block.strip()
    ]
    return events, unterminated


def _line_events(texts: Iterable[str], carry: bool) -> tuple[list[Event], str]:
    lines: list[str] = []
    unterminated = "none"
    if not carry:
        for text in texts:
            lines.extend(text.splitlines())
    else:
        buffer = ""
        trailing_cr = False
        for chunk in texts:
            text = chunk
            if trailing_cr:
                text = "\r" + text
                trailing_cr = False
            if text.endswith("\r"):
                trailing_cr = True
                text = text[:-1]
            if not text:
                continue
            combined = buffer + text
            parts = combined.splitlines()
            if combined[-1] in _SPLITLINES:
                lines.extend(parts)
                buffer = ""
            else:
                lines.extend(parts[:-1])
                buffer = parts[-1]
        if buffer or trailing_cr:
            lines.append(buffer)
            unterminated = "kept" if buffer else "none"
    events = [Event(data=line[len(_PREFIX) :]) for line in lines if line.startswith(_PREFIX)]
    return events, unterminated


@dataclass(frozen=True, slots=True)
class Receiver:
    """A receiver, as one switch per buffer.

    Attributes:
        name: A label.
        decode: One of :data:`DECODES`.
        carry: Whether an unfinished line or event is carried into the next read.
        grammar: One of :data:`GRAMMARS`.
        unnamed_only: Keep only events with no ``event:`` field, the way an
            ``EventSource``'s ``onmessage`` does.
    """

    name: str
    decode: str = "incremental"
    carry: bool = True
    grammar: str = "spec"
    unnamed_only: bool = False

    def __post_init__(self) -> None:
        if self.decode not in DECODES:
            raise ValueError(f"decode must be one of {DECODES}, got {self.decode!r}")
        if self.grammar not in GRAMMARS:
            raise ValueError(f"grammar must be one of {GRAMMARS}, got {self.grammar!r}")

    def receive(self, reads: Sequence[bytes]) -> Reception:
        """Turn a sequence of reads into events and frames."""
        texts = list(_texts(reads, self.decode))
        replaced = sum(text.count("\ufffd") for text in texts)
        if self.grammar == "spec":
            events, unterminated = self._spec(texts)
        elif self.grammar == "split":
            events, unterminated = _split_events(texts, self.carry)
        else:
            events, unterminated = _line_events(texts, self.carry)
        if self.unnamed_only:
            events = [event for event in events if event.type == "message"]
        frames, dropped = to_frames(events)
        return Reception(
            receiver=self.name,
            events=tuple(events),
            frames=frames,
            dropped=dropped,
            replaced=replaced,
            unterminated=unterminated,
        )

    def _spec(self, texts: Sequence[str]) -> tuple[list[Event], str]:
        events: list[Event] = []
        discarded = False
        parser = EventStreamParser()
        for text in texts:
            if not self.carry:
                parser = EventStreamParser()
            events.extend(parser.feed_text(text))
            if not self.carry:
                finished, lost = parser.close()
                events.extend(finished)
                discarded = discarded or lost
        if self.carry:
            finished, lost = parser.close()
            events.extend(finished)
            discarded = lost
        return events, "discarded" if discarded else "none"


PRESETS: Mapping[str, Receiver] = MappingProxyType(
    {
        "naive": Receiver("naive", decode="per-read", carry=False, grammar="split"),
        "decoded": Receiver("decoded", decode="incremental", carry=False, grammar="split"),
        "undecoded": Receiver("undecoded", decode="per-read", carry=True, grammar="spec"),
        "buffered": Receiver("buffered", decode="incremental", carry=True, grammar="split"),
        "lines": Receiver("lines", decode="incremental", carry=True, grammar="lines"),
        "spec": Receiver("spec", decode="incremental", carry=True, grammar="spec"),
        "eventsource": Receiver(
            "eventsource", decode="incremental", carry=True, grammar="spec", unnamed_only=True
        ),
    }
)
"""Seven receivers: each buffer broken on its own, and the browser's own.

``naive`` is the hand-written reader: decode each read, split it, parse each
block. ``decoded`` fixes buffer one and nothing else. ``undecoded`` fixes buffers
two and three and leaves one broken, so its damage is exactly the cuts that land
inside a multi-byte character. ``buffered`` fixes one and two -- and with the
whole body in one read it *is* Part 29's :func:`fsllm.serve.parse`. ``lines`` is
the audited Gradio client's reader. ``spec`` is the grammar, and ``eventsource``
is the grammar behind a handler that only hears unnamed events."""


def split_at(body: bytes, cuts: Iterable[int]) -> tuple[bytes, ...]:
    """Cut a body into reads at the given byte offsets."""
    points = sorted({cut for cut in cuts if 0 < cut < len(body)})
    edges = [0, *points, len(body)]
    return tuple(body[edges[i] : edges[i + 1]] for i in range(len(edges) - 1))


def per_yield(pieces: Iterable[str]) -> tuple[bytes, ...]:
    """The reads a local socket delivers: one per ``yield``, cut exactly between frames."""
    return tuple(piece.encode("utf-8") for piece in pieces)


def bytewise(body: bytes) -> tuple[bytes, ...]:
    """Every byte its own read -- the worst a trickling link can do."""
    return tuple(body[i : i + 1] for i in range(len(body)))


@dataclass(frozen=True, slots=True)
class Damage:
    """Where a read boundary changes what a receiver delivers.

    Attributes:
        receiver: The receiver's name.
        cuts: How many positions were tried: every one, ``len(body) - 1``.
        damaged: The byte offsets at which two reads delivered something other
            than the reference did.
    """

    receiver: str
    cuts: int
    damaged: tuple[int, ...]

    @property
    def rate(self) -> float:
        return len(self.damaged) / self.cuts if self.cuts else 0.0

    def describe(self) -> str:
        return (
            f"{self.receiver}: {len(self.damaged)} of {self.cuts} cut positions damage the stream"
        )


def damage(
    receiver: Receiver, body: bytes, *, against: Sequence[Mapping[str, Any]] | None = None
) -> Damage:
    """Enumerate every two-read split of a body and name the ones that hurt.

    Args:
        receiver: The receiver under test.
        body: The complete response body.
        against: The payloads the stream should deliver. Defaults to what the
            receiver itself delivers with the whole body in one read, which
            isolates the boundary from the grammar; pass the ``spec`` receiver's
            payloads to measure both at once.
    """
    whole = receiver.receive((body,))
    reference = [dict(item) for item in against] if against is not None else list(whole.payloads)
    damaged: list[int] = []
    for cut in range(1, len(body)):
        got = receiver.receive((body[:cut], body[cut:]))
        if list(got.payloads) != reference or got.replaced > whole.replaced:
            damaged.append(cut)
    return Damage(receiver=receiver.name, cuts=max(len(body) - 1, 0), damaged=tuple(damaged))


# ---------------------------------------------------------------------------
# how a stream ended
# ---------------------------------------------------------------------------

ENDINGS: tuple[str, ...] = ("complete", "errored", "cut", "silent")
"""How a stream can end, as a receiver can know it.

``complete`` and ``errored`` -- the application said so with a frame.
``cut`` -- no terminal frame, and the transport saw the body break off.
``silent`` -- no terminal frame, and the body ended cleanly. A finished stream
from a server that never sends a terminator looks exactly like this, which is
Part 29's :func:`fsllm.serve.terminated` seen from the other end.
"""


@dataclass(frozen=True, slots=True)
class Ending:
    """How one stream ended.

    Attributes:
        kind: One of :data:`ENDINGS`.
        decidable: Whether the application itself said how it ended.
        reason: Which signal carries it, or why none does.
    """

    kind: str
    decidable: bool
    reason: str


def ending(frames: Sequence[Frame], *, clean_eof: bool) -> Ending:
    """Classify a stream's end from its frames and the transport's view of the close.

    The first terminal frame wins, because a client stops reading there.
    """
    for frame in frames:
        if frame.kind == "error":
            return Ending("errored", True, "the application sent an error frame")
        if frame.kind == "done":
            return Ending("complete", True, "the application sent a done frame")
    if not clean_eof:
        return Ending(
            "cut",
            False,
            "no terminal frame; the transport saw the body break off, so only a client "
            "that surfaces a broken read can tell",
        )
    return Ending(
        "silent",
        False,
        "no terminal frame and a clean close: indistinguishable from a finished stream "
        "whose server never sends one",
    )


# ---------------------------------------------------------------------------
# what reaches the screen
# ---------------------------------------------------------------------------

CHECKS: tuple[str, ...] = ("error", "done", "chunk", "metadata")
"""The four questions a client asks of a frame. The order is the policy."""

METADATA_TESTS: tuple[str, ...] = ("kind", "sources")
"""How a client recognises metadata: by elimination, or by a ``sources`` key."""

ON_ERROR: tuple[str, ...] = ("keep", "replace")
"""What an error frame does to text already on the screen."""

DISPLAY_STATES: tuple[str, ...] = ("complete", "errored", "partial", "unchanged")
"""What the answer area holds after a stream. ``unchanged`` means the client never
rendered anything, so what the reader sees is the framework's choice: a page that
writes into an element keeps the previous answer, and Gradio 6.27 cleared it --
recorded in Part 31, where the model had predicted the first."""


@dataclass(frozen=True, slots=True)
class ClientPolicy:
    """How a front end turns frames into what is on the screen.

    Attributes:
        name: A label.
        order: The checks from :data:`CHECKS`, asked in this order; the first
            that matches decides what the frame is.
        metadata_test: One of :data:`METADATA_TESTS`.
        on_error: One of :data:`ON_ERROR`.
        done_answer: Whether a ``done`` frame's ``answer`` replaces the text
            accumulated from chunks. It is what repairs Part 29's cached replay,
            which rebuilt the text with single spaces.
        requires_done: Whether the answer is shown as finished only after a
            ``done`` frame. Without it any end of stream looks finished.
    """

    name: str
    order: tuple[str, ...] = CHECKS
    metadata_test: str = "kind"
    on_error: str = "keep"
    done_answer: bool = True
    requires_done: bool = True

    def __post_init__(self) -> None:
        if sorted(self.order) != sorted(CHECKS):
            raise ValueError(f"order must be a permutation of {CHECKS}, got {self.order!r}")
        if self.metadata_test not in METADATA_TESTS:
            raise ValueError(f"metadata_test must be one of {METADATA_TESTS}")
        if self.on_error not in ON_ERROR:
            raise ValueError(f"on_error must be one of {ON_ERROR}")


POLICIES: Mapping[str, ClientPolicy] = MappingProxyType(
    {
        "jamwithai-gradio": ClientPolicy(
            name="jamwithai-gradio",
            order=("error", "metadata", "chunk", "done"),
            metadata_test="sources",
            on_error="replace",
            done_answer=True,
            requires_done=False,
        ),
        "this-product": ClientPolicy(name="this-product"),
    }
)
"""The audited Gradio client's dispatch, and this product's.

The first is re-implemented from ``src/gradio_app.py``'s ``stream_response``: an
error frame returns ``"Error: ..."`` in place of the answer; a frame with a
``sources`` key is metadata and the loop continues to the next frame; then chunk;
then done. The second asks the terminal questions first."""


def _matches(check: str, data: Mapping[str, Any], metadata_test: str) -> bool:
    if check == "error":
        return "error" in data
    if check == "done":
        return bool(data.get("done"))
    if check == "chunk":
        return "chunk" in data
    return "sources" in data if metadata_test == "sources" else True


def _roles(data: Mapping[str, Any]) -> tuple[str, ...]:
    roles = [check for check in ("error", "done", "chunk") if _matches(check, data, "kind")]
    if "answer" in data and "done" not in roles:
        roles.append("answer")
    return tuple(roles)


@dataclass(frozen=True, slots=True)
class Display:
    """What a policy put on the screen for one stream.

    Attributes:
        policy: The policy's name.
        text: The answer area's contents at the end. Empty with ``unchanged``.
        sources: The sources the client last recorded, as the frame carried them.
        state: One of :data:`DISPLAY_STATES`.
        updates: How many times the answer area was rendered.
        lost: ``(frame index, role)`` for every terminal role a frame carried
            that the matching branch did not act on -- a ``done`` read as
            metadata, an ``answer`` nobody used.
        erased: Text that was on the screen and was replaced by an error.
        looks_finished: Whether a person reading the screen would take the
            answer as complete.
    """

    policy: str
    text: str
    sources: tuple[Any, ...]
    state: str
    updates: int
    lost: tuple[tuple[int, str], ...]
    erased: str
    looks_finished: bool


def display(frames: Sequence[Frame], policy: ClientPolicy) -> Display:
    """Replay a frame sequence through a client's dispatch."""
    text = ""
    sources: tuple[Any, ...] = ()
    updates = 0
    lost: list[tuple[int, str]] = []
    erased = ""
    state = ""
    for index, frame in enumerate(frames):
        data = frame.data
        branch = next(
            (check for check in policy.order if _matches(check, data, policy.metadata_test)),
            None,
        )
        roles = _roles(data)
        acted = {branch} if branch else set()
        if branch == "done" and "answer" in data:
            acted.add("answer")
        lost.extend((index, role) for role in roles if role not in acted)
        if branch == "error":
            if policy.on_error == "replace":
                erased = text
                text = f"Error: {data['error']}"
            updates += 1
            state = "errored"
            break
        if branch == "metadata":
            raw = data.get("sources", ())
            sources = tuple(raw) if isinstance(raw, list | tuple) else ()
            continue
        if branch == "chunk":
            text += str(data["chunk"])
            updates += 1
            continue
        if branch == "done":
            if policy.done_answer and "answer" in data:
                text = str(data["answer"])
            updates += 1
            state = "complete"
            break
    if not state:
        state = "unchanged" if updates == 0 else "partial"
    looks_finished = state == "complete" or (state == "partial" and not policy.requires_done)
    return Display(
        policy=policy.name,
        text=text if updates else "",
        sources=sources,
        state=state,
        updates=updates,
        lost=tuple(lost),
        erased=erased,
        looks_finished=looks_finished,
    )


RENDER_MODES: tuple[str, ...] = ("full", "delta")
"""``full`` re-sends the whole answer on every chunk; ``delta`` sends only what is new."""


@dataclass(frozen=True, slots=True)
class Rerender:
    """What a rendering mode sends to the display for one answer.

    Attributes:
        mode: One of :data:`RENDER_MODES`.
        updates: How many renders.
        answer_chars: The answer's length.
        sent_chars: Characters handed to the display across every render.
    """

    mode: str
    updates: int
    answer_chars: int
    sent_chars: int

    @property
    def overhead(self) -> float:
        return self.sent_chars / self.answer_chars if self.answer_chars else 0.0


def rerender(chunks: Sequence[str], *, mode: str, footer_chars: int = 0) -> Rerender:
    """Characters sent to the display, by rendering mode.

    A generator that yields the whole formatted answer on every chunk -- the
    audited Gradio client does, with a sources block under it -- sends the sum of
    every prefix: ``c * n(n+1)/2 + n * footer`` for ``n`` chunks of ``c``
    characters. Quadratic in the answer, which is Part 13's quadratic prompt one
    boundary later. Sending only what is new is linear.

    Raises:
        ValueError: An unknown mode.
    """
    if mode not in RENDER_MODES:
        raise ValueError(f"mode must be one of {RENDER_MODES}, got {mode!r}")
    answer = sum(len(chunk) for chunk in chunks)
    if mode == "delta":
        return Rerender(mode, len(chunks), answer, answer + (footer_chars if chunks else 0))
    sent = 0
    prefix = 0
    for chunk in chunks:
        prefix += len(chunk)
        sent += prefix + footer_chars
    return Rerender(mode, len(chunks), answer, sent)
