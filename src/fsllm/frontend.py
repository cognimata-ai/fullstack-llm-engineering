"""The conversation a front end holds, and the citations it renders.

:mod:`fsllm.receive` is about one stream. A chat product is a sequence of them,
and four things have to survive from one to the next that no single stream
carries.

**The conversation.** Somewhere a list of turns has to live, and somewhere a key
to it. The audited designs put the history nowhere, in a server process, or on a
server's disk behind an id the page forgets on refresh -- and each choice decides
which ordinary event loses it. :func:`survival` computes that from the two
locations rather than asserting a table. Under several workers a history held in
one process survives only while the browser keeps reusing a connection, so
:func:`same_worker` turns "does the chat remember me" into arithmetic over the
gaps between turns and the server's keep-alive timeout.

**What the next turn sends.** A chat window can show ten turns while the request
behind it carries one string. Then the window is scrollback, not memory: a
follow-up whose subject is in the previous turn is retrieved for with no subject.
:func:`followup_reach` scores what reaches retrieval under each choice, on Part
10's five follow-ups, which were built to fail without their history.

**Who wrote the history.** A server that is handed the history by its client is
handed whatever the client typed, assistant turns included. :func:`seal` and
:func:`verify_history` make an assistant turn the client did not receive
unrepresentable -- a bound in Part 28's sense, not a classifier.

**What a citation points at.** A marker in the text and an entry in the metadata
frame are two identifiers for one document, and a renderer has to join them. The
audited service asks its model for ``[arXiv:id]`` with the version in the id, and
sends the sources as URLs with the version removed and in set order.
:func:`join`, :func:`shown` and :func:`resolve` measure what a reader of the
screen can actually follow, and :func:`annotate` renders Part 10's verdicts --
verified, misattributed, unsupported -- as something a person can see.

Authored here. The designs in :data:`DESIGNS` are characterised from the sources
in Part 31's ``REFERENCES.md`` and nothing is copied from them.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import posixpath
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from fsllm.cite import CitationReport
from fsllm.rag import fact_in
from fsllm.rollout import Bucketer, in_canary

# ---------------------------------------------------------------------------
# where the conversation lives
# ---------------------------------------------------------------------------

HISTORY_AT: tuple[str, ...] = (
    "nowhere",
    "page",
    "server-process",
    "server-disk",
    "browser-storage",
)
"""Where the turns are kept. ``nowhere`` is a single-turn product."""

KEY_AT: tuple[str, ...] = ("none", "page", "connection", "browser-storage", "account")
"""Where the thing that finds the turns is kept: nothing, a variable in the page, a
server-side session tied to one connection, the browser's storage, or a login."""

RETRIEVES_WITH: tuple[str, ...] = ("nothing", "question", "history", "rewritten")
"""What reaches retrieval on a follow-up turn. ``nothing`` is a product with no
retrieval, where the model reads the history directly."""

EVENTS: tuple[str, ...] = ("refresh", "restart", "second-worker", "second-device")
"""Ordinary things that happen to a conversation."""

OUTCOMES: tuple[str, ...] = ("kept", "lost", "orphaned", "never")
"""``orphaned`` -- the turns still exist on the server and nothing can reach them
again, which is a storage leak and a retention problem at once. ``never`` -- there
was no conversation to lose."""


@dataclass(frozen=True, slots=True)
class Design:
    """A front end's conversation design, as data.

    Attributes:
        name: A label.
        history: One of :data:`HISTORY_AT`.
        key: One of :data:`KEY_AT`.
        retrieves_with: One of :data:`RETRIEVES_WITH`.
        streams: Whether the answer arrives progressively.
        cites: Whether the answer carries sources a reader can follow.
    """

    name: str
    history: str
    key: str
    retrieves_with: str
    streams: bool
    cites: bool

    def __post_init__(self) -> None:
        if self.history not in HISTORY_AT:
            raise ValueError(f"history must be one of {HISTORY_AT}, got {self.history!r}")
        if self.key not in KEY_AT:
            raise ValueError(f"key must be one of {KEY_AT}, got {self.key!r}")
        if self.retrieves_with not in RETRIEVES_WITH:
            raise ValueError(f"retrieves_with must be one of {RETRIEVES_WITH}")

    @property
    def multi_turn(self) -> bool:
        return self.history != "nowhere"

    @property
    def all_three(self) -> bool:
        """Streaming, multi-turn and citing at once -- what no audited design is."""
        return self.streams and self.multi_turn and self.cites


DESIGNS: Mapping[str, Design] = MappingProxyType(
    {
        "jamwithai": Design(
            name="jamwithai",
            history="nowhere",
            key="none",
            retrieves_with="question",
            streams=True,
            cites=True,
        ),
        "ed-donner-idea": Design(
            name="ed-donner-idea",
            history="nowhere",
            key="none",
            retrieves_with="nothing",
            streams=True,
            cites=False,
        ),
        "ed-donner-twin": Design(
            name="ed-donner-twin",
            history="server-disk",
            key="page",
            retrieves_with="nothing",
            streams=False,
            cites=False,
        ),
        "rasbt-chainlit": Design(
            name="rasbt-chainlit",
            history="server-process",
            key="connection",
            retrieves_with="nothing",
            streams=True,
            cites=False,
        ),
        "this-product": Design(
            name="this-product",
            history="browser-storage",
            key="browser-storage",
            retrieves_with="history",
            streams=True,
            cites=True,
        ),
    }
)
"""Four audited front ends and this product's.

``jamwithai`` -- the Gradio app over ``/stream``: a request carries one query.
``ed-donner-idea`` -- the Next.js page over a ``GET`` ``EventSource``.
``ed-donner-twin`` -- a JSON file per session on the server, keyed by an id held in
React state. ``rasbt-chainlit`` -- a list in Chainlit's per-connection session.
``this-product`` -- the history in browser storage, signed by the server, and the
last :data:`RETRIEVAL_WINDOW` user turns sent to retrieval."""


RETRIEVAL_WINDOW = 2
"""How many of the most recent user turns this product retrieves with.

Part 10's follow-ups are two turns long, so on them this is ``"history"`` exactly --
the row of ``followups.json`` that found all five. A wider window is not measured.
"""


def retrieval_query(questions: Sequence[str], window: int = RETRIEVAL_WINDOW) -> str:
    """The retrieval query for a conversation's latest turn.

    Args:
        questions: The user's turns so far, oldest first, the latest included.
        window: How many of the most recent to join.

    Returns:
        The last ``window`` questions, stripped and joined with single spaces.

    Raises:
        ValueError: No questions, or a window below one.
    """
    if window < 1:
        raise ValueError(f"window must be at least 1, got {window}")
    kept = [q.strip() for q in questions if q.strip()][-window:]
    if not kept:
        raise ValueError("a retrieval query needs at least one question")
    return " ".join(kept)


def _outcome(design: Design, event: str) -> str:
    if design.history == "nowhere":
        return "never"
    server_side = design.history in ("server-process", "server-disk")
    key_dies_with_page = design.key in ("page", "connection")
    if event == "refresh":
        if design.history == "page":
            return "lost"
        return "orphaned" if server_side and key_dies_with_page else "kept"
    if event in ("restart", "second-worker"):
        return "lost" if design.history == "server-process" else "kept"
    if event == "second-device":
        if design.history in ("page", "browser-storage"):
            return "lost"
        return "kept" if design.key == "account" else "lost"
    raise ValueError(f"event must be one of {EVENTS}, got {event!r}")


@dataclass(frozen=True, slots=True)
class Survival:
    """What each ordinary event does to one design's conversation.

    Attributes:
        design: The design's name.
        outcomes: Event name to one of :data:`OUTCOMES`, in :data:`EVENTS` order.
    """

    design: str
    outcomes: Mapping[str, str]

    @property
    def kept(self) -> tuple[str, ...]:
        return tuple(event for event in EVENTS if self.outcomes[event] == "kept")

    def describe(self) -> str:
        return f"{self.design}: " + "  ".join(f"{e}={self.outcomes[e]}" for e in EVENTS)


def survival(design: Design) -> Survival:
    """Compute, from where the history and its key live, what each event does to it.

    A second worker is modelled on one host: a history on disk is shared by every
    worker there and a history in a process is not. Across hosts a disk is a
    process too.
    """
    return Survival(
        design=design.name,
        outcomes=MappingProxyType({event: _outcome(design, event) for event in EVENTS}),
    )


UVICORN_KEEPALIVE_S = 5.0
"""``uvicorn.Config().timeout_keep_alive``, read from uvicorn 0.52.4.

An idle connection is closed after this long. The browser's next request opens a
new one, and under several workers nothing sends that connection back to the
process holding the conversation."""


@dataclass(frozen=True, slots=True)
class Affinity:
    """Whether every turn of a conversation reaches the process that holds it.

    Attributes:
        turns: How many turns.
        workers: How many processes accept connections.
        keepalive_s: How long an idle connection stays open.
        reconnects: Gaps longer than the keep-alive, each of which opens a new
            connection.
        probability: That every turn lands on the first turn's worker, modelling
            a new connection as equally likely to reach any worker.
    """

    turns: int
    workers: int
    keepalive_s: float
    reconnects: int
    probability: float


def same_worker(gaps_s: Sequence[float], *, workers: int, keepalive_s: float) -> Affinity:
    """``(1 / workers) ** reconnects`` -- a process-held history, priced by typing speed.

    Args:
        gaps_s: Seconds between consecutive turns.
        workers: How many processes accept connections.
        keepalive_s: The server's idle-connection timeout.

    Raises:
        ValueError: Fewer than one worker, or a negative gap or timeout.
    """
    if workers < 1:
        raise ValueError(f"need at least one worker, got {workers}")
    if keepalive_s < 0 or any(gap < 0 for gap in gaps_s):
        raise ValueError("gaps and the keep-alive are durations and cannot be negative")
    reconnects = sum(1 for gap in gaps_s if gap > keepalive_s)
    return Affinity(
        turns=len(gaps_s) + 1,
        workers=workers,
        keepalive_s=keepalive_s,
        reconnects=reconnects,
        probability=(1.0 / workers) ** reconnects,
    )


# ---------------------------------------------------------------------------
# what a follow-up sends
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FollowupTurn:
    """One turn of a labelled conversation, with the fact that answers it."""

    question: str
    fact: str
    doc_id: str
    start: int
    end: int
    needs_history: bool


@dataclass(frozen=True, slots=True)
class Followup:
    """A conversation whose last turn cannot be retrieved for on its own.

    Attributes:
        cid: Its id.
        topic: What it is about.
        turns: Every turn, in order.
        resolved: The last turn rewritten to stand alone -- authored, so a ceiling.
    """

    cid: str
    topic: str
    turns: tuple[FollowupTurn, ...]
    resolved: str

    @property
    def key(self) -> str:
        """The conversation so far, the way Part 10's rewrites are keyed."""
        return " | ".join(turn.question for turn in self.turns)


def load_followups(followups: str | Path, rewrites: str | Path) -> tuple[Followup, ...]:
    """Part 10's follow-up conversations, joined to their authored rewrites.

    Raises:
        ValueError: Either file does not declare where it came from, or a
            conversation has no rewrite keyed on its turns.
    """
    conversations = json.loads(Path(followups).read_text(encoding="utf-8"))
    authored = json.loads(Path(rewrites).read_text(encoding="utf-8"))
    for name, raw in (("followups", conversations), ("rewrites", authored)):
        if not raw.get("source"):
            raise ValueError(f"{name} file declares no source; refusing to score against it")
    resolved = {entry["key"]: entry["resolved"] for entry in authored["rewrites"]}
    out: list[Followup] = []
    for raw in conversations["conversations"]:
        turns = tuple(
            FollowupTurn(
                question=turn["question"],
                fact=turn["fact"],
                doc_id=turn["doc_id"],
                start=int(turn["start"]),
                end=int(turn["end"]),
                needs_history=bool(turn["needs_history"]),
            )
            for turn in raw["turns"]
        )
        key = " | ".join(turn.question for turn in turns)
        if key not in resolved:
            raise ValueError(f"{raw['cid']}: no rewrite keyed {key!r}")
        out.append(
            Followup(cid=raw["cid"], topic=raw["topic"], turns=turns, resolved=resolved[key])
        )
    return tuple(out)


def query_for(followup: Followup, retrieves_with: str) -> str:
    """The retrieval query a design builds for a conversation's last turn.

    Raises:
        ValueError: ``"nothing"``, which builds no query, or an unknown mode.
    """
    if retrieves_with == "question":
        return followup.turns[-1].question
    if retrieves_with == "history":
        return " ".join(turn.question for turn in followup.turns)
    if retrieves_with == "rewritten":
        return followup.resolved
    raise ValueError(f"{retrieves_with!r} builds no retrieval query")


@dataclass(frozen=True, slots=True)
class FollowupResult:
    """Whether one design's query put the answering fact in front of the reader."""

    cid: str
    retrieves_with: str
    query: str
    found: bool


def followup_reach(
    followups: Iterable[Followup], retrieve: Callable[[str], str], retrieves_with: str
) -> tuple[FollowupResult, ...]:
    """Score what reaches retrieval, with no model.

    Args:
        followups: The conversations.
        retrieve: Query to the assembled context a reader would be handed.
        retrieves_with: One of :data:`RETRIEVES_WITH` other than ``"nothing"``.
    """
    results: list[FollowupResult] = []
    for followup in followups:
        query = query_for(followup, retrieves_with)
        context = retrieve(query)
        results.append(
            FollowupResult(
                cid=followup.cid,
                retrieves_with=retrieves_with,
                query=query,
                found=fact_in(context, followup.turns[-1].fact),
            )
        )
    return tuple(results)


# ---------------------------------------------------------------------------
# who wrote the history
# ---------------------------------------------------------------------------

CLIENT_ROLES: tuple[str, ...] = ("user", "assistant")
"""The only roles a client may send. A ``system`` turn from a browser is an
instruction a stranger wrote."""


@dataclass(frozen=True, slots=True)
class HistoryTurn:
    """One turn as a client sends it back.

    Attributes:
        role: ``"user"`` or ``"assistant"``.
        content: The text.
        sig: For an assistant turn, the server's signature over it.
    """

    role: str
    content: str
    sig: str = ""


def sign(key: bytes, conversation_id: str, index: int, role: str, content: str) -> str:
    """HMAC-SHA256 over the turn **and its place**.

    Binding the conversation id and the index is what stops a signed turn being
    moved: into another conversation, or to a different position in this one.
    """
    message = json.dumps(
        [conversation_id, index, role, content], ensure_ascii=False, separators=(",", ":")
    )
    return hmac.new(key, message.encode("utf-8"), hashlib.sha256).hexdigest()


def seal(
    key: bytes, conversation_id: str, turns: Sequence[tuple[str, str]]
) -> tuple[HistoryTurn, ...]:
    """Sign the assistant turns of a history the server is about to hand to a client."""
    return tuple(
        HistoryTurn(
            role=role,
            content=content,
            sig=sign(key, conversation_id, index, role, content) if role == "assistant" else "",
        )
        for index, (role, content) in enumerate(turns)
    )


@dataclass(frozen=True, slots=True)
class HistoryCheck:
    """Whether a client-held history is one the server could have written.

    Attributes:
        turns: How many turns arrived.
        forged: Assistant turns whose signature does not verify -- edited,
            moved, invented or unsigned.
        foreign: Turns in a role a client may not send.
    """

    turns: int
    forged: tuple[int, ...]
    foreign: tuple[int, ...]

    @property
    def ok(self) -> bool:
        return not self.forged and not self.foreign


def verify_history(key: bytes, conversation_id: str, turns: Sequence[HistoryTurn]) -> HistoryCheck:
    """Refuse a history containing an assistant turn the server did not sign.

    What it does not refuse, and cannot: a user turn the user edited (they wrote
    it), and a history **truncated** from the end. A client can always forget. It
    cannot put words in the assistant's mouth.
    """
    forged: list[int] = []
    foreign: list[int] = []
    for index, turn in enumerate(turns):
        if turn.role not in CLIENT_ROLES:
            foreign.append(index)
            continue
        if turn.role != "assistant":
            continue
        expected = sign(key, conversation_id, index, turn.role, turn.content)
        if not turn.sig or not hmac.compare_digest(expected, turn.sig):
            forged.append(index)
    return HistoryCheck(turns=len(turns), forged=tuple(forged), foreign=tuple(foreign))


def resent_chars(turn_lengths: Sequence[int]) -> int:
    """Characters a client-held history re-sends across a whole conversation.

    Turn ``k`` carries every turn before it, so the total is the sum of the
    prefixes -- quadratic, the same shape as Part 13's re-sent prompt. It is
    what buys statelessness, and a signature adds a constant 64 characters per
    assistant turn to it.
    """
    total = 0
    prefix = 0
    for length in turn_lengths:
        prefix += length
        total += prefix
    return total


# ---------------------------------------------------------------------------
# session identifiers
# ---------------------------------------------------------------------------

_OPAQUE = re.compile(r"[0-9a-f]{32}")


def valid_id(value: str) -> bool:
    """Whether a conversation id is one this server could have issued: 32 lowercase hex."""
    return _OPAQUE.fullmatch(value) is not None


def escapes(root: str, key: str, *, suffix: str = ".json") -> bool:
    """Whether joining a client-supplied key into a path leaves the directory.

    The audited digital-twin server stores ``MEMORY_DIR / f"{session_id}.json"``
    for a ``session_id`` taken from the request body, so the id is a path as well
    as a bearer credential.
    """
    base = posixpath.normpath(root)
    target = posixpath.normpath(posixpath.join(base, key + suffix))
    return not target.startswith(base.rstrip("/") + "/")


# ---------------------------------------------------------------------------
# the history budget
# ---------------------------------------------------------------------------


def history_budget(context_len: int, max_new_tokens: int) -> int:
    """Tokens left for the prompt once the output reservation is taken.

    The audited Qwen3 chat reserves 38,912 new tokens on a 40,960-token model,
    which leaves 2,048 for the system prompt and every turn of the conversation.

    Raises:
        ValueError: A reservation as large as the context.
    """
    if max_new_tokens >= context_len:
        raise ValueError(f"reserving {max_new_tokens} of {context_len} leaves no prompt at all")
    return context_len - max_new_tokens


@dataclass(frozen=True, slots=True)
class Cut:
    """What a trimming rule kept of a conversation.

    Attributes:
        rule: ``"left"`` or ``"whole-turn"``.
        keep: The token budget.
        total: Tokens before the cut.
        whole: Messages kept intact, by index.
        partial: The message the cut went through, if one did.
        dropped: Messages removed entirely.
    """

    rule: str
    keep: int
    total: int
    whole: tuple[int, ...]
    partial: int | None
    dropped: tuple[int, ...]

    @property
    def system_kept(self) -> bool:
        """Whether message zero -- the system prompt -- survived intact."""
        return 0 in self.whole

    @property
    def starts_mid_message(self) -> bool:
        return self.partial is not None


def left_cut(lengths: Sequence[int], keep: int) -> Cut:
    """Keep the last ``keep`` tokens, wherever that lands.

    What ``trim_input_tensor`` does to a rendered chat prompt. The cut is a token
    count, so it goes through the middle of whichever message straddles it --
    leaving a prompt that opens inside a turn with no role header -- and the first
    thing it removes is always the system prompt.
    """
    total = sum(lengths)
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
    return Cut("left", keep, total, tuple(sorted(whole)), partial, tuple(sorted(dropped)))


def whole_turn_cut(lengths: Sequence[int], keep: int) -> Cut:
    """Keep message zero and the newest messages that fit whole -- Part 05's rule.

    Stops at the first message that does not fit rather than skipping to an older
    one that would, because a conversation with a hole in the middle reads as if
    the missing turn never happened.
    """
    total = sum(lengths)
    if not lengths:
        return Cut("whole-turn", keep, 0, (), None, ())
    remaining = keep - lengths[0]
    if remaining < 0:
        return Cut("whole-turn", keep, total, (), None, tuple(range(len(lengths))))
    whole = [0]
    stopped = False
    dropped: list[int] = []
    for index in range(len(lengths) - 1, 0, -1):
        if not stopped and lengths[index] <= remaining:
            whole.append(index)
            remaining -= lengths[index]
        else:
            stopped = True
            dropped.append(index)
    return Cut("whole-turn", keep, total, tuple(sorted(whole)), None, tuple(sorted(dropped)))


# ---------------------------------------------------------------------------
# citations
# ---------------------------------------------------------------------------

MARKER_STYLES: tuple[str, ...] = ("number", "arxiv")
"""``[2]``, which points into the passages a request was given, and ``[arXiv:id]``,
which names a document and trusts the reader to find it."""

_NUMBER_MARKER = re.compile(r"\[(\d{1,3})\]")
_ARXIV_MARKER = re.compile(r"\[arXiv:\s*([^\]\s]+)\]")
_VERSION = re.compile(r"v\d+$")


@dataclass(frozen=True, slots=True)
class Marker:
    """One citation marker, and where it sits in the text."""

    style: str
    value: str
    start: int
    end: int


def markers(text: str) -> tuple[Marker, ...]:
    """Every marker of either style, in reading order."""
    found = [
        Marker("number", match.group(1), match.start(), match.end())
        for match in _NUMBER_MARKER.finditer(text)
    ]
    found += [
        Marker("arxiv", match.group(1), match.start(), match.end())
        for match in _ARXIV_MARKER.finditer(text)
    ]
    return tuple(sorted(found, key=lambda marker: marker.start))


def published_url(arxiv_id: str) -> str:
    """The audited service's transform from an arXiv id to a PDF link.

    ``arxiv_id.split("v")[0] if "v" in arxiv_id``: right for every modern id, and
    wrong for an old-style one whose archive name contains a ``v`` --
    ``solv-int/9901001v1`` becomes ``sol``.
    """
    clean = arxiv_id.split("v")[0] if "v" in arxiv_id else arxiv_id
    return f"https://arxiv.org/pdf/{clean}.pdf"


def canonical_arxiv(arxiv_id: str) -> str:
    """An arXiv id with its version suffix removed, and nothing else."""
    return _VERSION.sub("", arxiv_id.strip())


def url_id(url: str) -> str:
    """The document id at the end of a PDF link."""
    name = url.rstrip("/").split("/pdf/", 1)[-1]
    return name[: -len(".pdf")] if name.endswith(".pdf") else name


@dataclass(frozen=True, slots=True)
class Join:
    """How many ``[arXiv:id]`` markers a renderer can match to a source link.

    Attributes:
        markers: How many identifier markers the text holds.
        matched: The marker values that found a link.
        unmatched: The marker values that did not.
    """

    markers: int
    matched: tuple[str, ...]
    unmatched: tuple[str, ...]


def join(text: str, urls: Sequence[str], *, normalise: bool) -> Join:
    """Match the text's identifier markers to the frame's links.

    With ``normalise=False`` a marker is compared as written. The model is shown
    versioned ids in its context and asked to cite in that form; the links have
    had the version removed. So the literal join matches nothing.
    """
    ids = {url_id(url) for url in urls}
    matched: list[str] = []
    unmatched: list[str] = []
    found = [marker for marker in markers(text) if marker.style == "arxiv"]
    for marker in found:
        value = canonical_arxiv(marker.value) if normalise else marker.value
        (matched if value in ids else unmatched).append(marker.value)
    return Join(markers=len(found), matched=tuple(matched), unmatched=tuple(unmatched))


@dataclass(frozen=True, slots=True)
class Shown:
    """Which sources a truncated list put on the screen.

    Attributes:
        shown: The links displayed.
        hidden: The links behind "and N more".
        cited_hidden: Documents the answer cites whose links are hidden.
    """

    shown: tuple[str, ...]
    hidden: tuple[str, ...]
    cited_hidden: tuple[str, ...]


def shown(urls: Sequence[str], cited_ids: Iterable[str], *, limit: int = 3) -> Shown:
    """Split a source list at its display limit and name the citations it hides.

    The order matters as much as the limit. When the list was built from a Python
    ``set`` of strings, the order is the per-process hash order, so *which* three
    are shown depends on which worker answered.
    """
    visible = tuple(urls[:limit])
    rest = tuple(urls[limit:])
    hidden_ids = {url_id(url) for url in rest}
    cited = tuple(dict.fromkeys(cid for cid in cited_ids if cid in hidden_ids))
    return Shown(shown=visible, hidden=rest, cited_hidden=cited)


@dataclass(frozen=True, slots=True)
class Source:
    """One passage an answer may cite, as the metadata frame carries it.

    Attributes:
        n: The number a ``[n]`` marker uses for it, from 1.
        doc_id: The document.
        start: Character offset of the passage in the document.
        end: Offset, exclusive.
        title: A label for the screen.
    """

    n: int
    doc_id: str
    start: int
    end: int
    title: str = ""


@dataclass(frozen=True, slots=True)
class Resolution:
    """What a text's numeric markers resolve to.

    Attributes:
        resolved: ``(marker, source)`` for every marker that names a source.
        dangling: Markers naming a source the frame never sent.
        uncited: Sources nothing in the text cites.
    """

    resolved: tuple[tuple[Marker, Source], ...]
    dangling: tuple[Marker, ...]
    uncited: tuple[Source, ...]


def resolve(text: str, sources: Sequence[Source]) -> Resolution:
    """Resolve ``[n]`` markers against the sources the metadata frame carried."""
    by_n = {source.n: source for source in sources}
    resolved: list[tuple[Marker, Source]] = []
    dangling: list[Marker] = []
    for marker in markers(text):
        if marker.style != "number":
            continue
        source = by_n.get(int(marker.value))
        if source is None:
            dangling.append(marker)
        else:
            resolved.append((marker, source))
    cited = {source.n for _, source in resolved}
    return Resolution(
        resolved=tuple(resolved),
        dangling=tuple(dangling),
        uncited=tuple(source for source in sources if source.n not in cited),
    )


def straddles(chunks: Sequence[str]) -> tuple[Marker, ...]:
    """Markers that a chunk boundary cuts in two.

    A renderer that linkifies each chunk as it arrives finds none of these, and a
    marker is short enough that a tokenizer splits ``[`` from ``12]`` routinely.
    The fix is to render the accumulated text, which is what makes
    :func:`fsllm.receive.rerender`'s choice between ``full`` and ``delta`` a
    real trade rather than a free win.
    """
    boundaries: list[int] = []
    offset = 0
    for chunk in chunks[:-1]:
        offset += len(chunk)
        boundaries.append(offset)
    return tuple(
        marker
        for marker in markers("".join(chunks))
        if any(marker.start < boundary < marker.end for boundary in boundaries)
    )


def per_chunk(chunks: Sequence[str]) -> int:
    """Markers a renderer finds when it looks at each chunk on its own."""
    return sum(len(markers(chunk)) for chunk in chunks)


ANNOTATIONS: tuple[str, ...] = ("verified", "misattributed", "unsupported", "uncited", "unchecked")
"""What a sentence of an answer can be shown as, worst first after ``verified``.

``unsupported`` -- a figure or name nowhere in the context: invented.
``misattributed`` -- in the context, not in the passage the marker names.
``uncited`` -- something checkable with no marker on it.
``unchecked`` -- nothing a lexical check can reach, which is not the same as fine.
"""


@dataclass(frozen=True, slots=True)
class Annotation:
    """One sentence of an answer, labelled for the screen."""

    text: str
    markers: tuple[int, ...]
    label: str


def annotate(report: CitationReport) -> tuple[Annotation, ...]:
    """Turn Part 10's per-claim verdicts into one label per sentence.

    The order of the tests is the policy: an invented figure outranks a
    misattributed one, and a sentence with nothing checkable in it is labelled
    ``unchecked`` rather than given the benefit of the doubt.
    """
    labelled: list[Annotation] = []
    for claim in report.claims:
        if claim.missing:
            label = "unsupported"
        elif not claim.checkable:
            label = "unchecked"
        elif not claim.cited:
            label = "uncited"
        elif claim.elsewhere:
            label = "misattributed"
        else:
            label = "verified"
        labelled.append(Annotation(text=claim.text, markers=claim.markers, label=label))
    return tuple(labelled)


# ---------------------------------------------------------------------------
# which release answered, and what a report can carry
# ---------------------------------------------------------------------------

ARM_UNITS: tuple[str, ...] = ("request", "conversation")
"""What a canary assigns: each request on its own, or a whole conversation."""


def arms(
    bucketer: Bucketer,
    conversation_id: str,
    request_ids: Sequence[str],
    share: float,
    *,
    unit: str,
) -> tuple[str, ...]:
    """The arm each turn of a conversation lands in.

    By request, a conversation can be answered by both releases; Part 30 priced
    that at 0.401 of ten-turn conversations at a five per cent canary. By
    conversation, every turn draws the arm the conversation drew.

    Raises:
        ValueError: An unknown unit.
    """
    if unit not in ARM_UNITS:
        raise ValueError(f"unit must be one of {ARM_UNITS}, got {unit!r}")
    if unit == "conversation":
        arm = "canary" if in_canary(bucketer, conversation_id, share) else "control"
        return tuple(arm for _ in request_ids)
    return tuple(
        "canary" if in_canary(bucketer, request_id, share) else "control"
        for request_id in request_ids
    )


@dataclass(frozen=True, slots=True)
class Trail:
    """The releases that answered a conversation, turn by turn.

    Attributes:
        releases: One release per turn.
        switches: How many times consecutive turns were answered by different ones.
        first_switch: The turn index where the first switch landed.
    """

    releases: tuple[str, ...]
    switches: int
    first_switch: int | None

    @property
    def mixed(self) -> bool:
        return self.switches > 0


def trail(releases: Sequence[str]) -> Trail:
    """Read a conversation's releases off its metadata frames.

    Only possible when each turn's frame names the release that answered it --
    otherwise a conversation that crossed a deploy looks like one conversation
    with a model that changed its mind.
    """
    switches = 0
    first: int | None = None
    for index in range(1, len(releases)):
        if releases[index] != releases[index - 1]:
            switches += 1
            if first is None:
                first = index
    return Trail(releases=tuple(releases), switches=switches, first_switch=first)


REPORT_FIELDS: tuple[str, ...] = (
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
"""What a bug report about one answer needs, so that it can be reproduced."""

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
"""The response keys that can supply each report field."""

PUBLISHED_KEYS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "jamwithai-stream": ("sources", "chunks_used", "search_mode", "chunk", "answer", "done"),
        "jamwithai-agentic": (
            "query",
            "answer",
            "sources",
            "chunks_used",
            "search_mode",
            "reasoning_steps",
            "retrieval_attempts",
            "trace_id",
        ),
        "ed-donner-twin": ("response", "session_id"),
    }
)
"""Every key the audited responses carry, read from their schemas and yields."""


def keys_of(payloads: Iterable[Mapping[str, object]]) -> tuple[str, ...]:
    """Every key a stream's frames carry, and ``sources.<key>`` for keys inside a source.

    A span travels inside each source object rather than beside it, so a census of
    top-level keys alone would call it absent when it is not -- and the audited
    service's sources are bare URL strings, which carry nothing inside.
    """
    found: dict[str, None] = {}
    for payload in payloads:
        for key, value in payload.items():
            found.setdefault(key, None)
            if key == "sources" and isinstance(value, list):
                for item in value:
                    if isinstance(item, Mapping):
                        for inner in item:
                            found.setdefault(f"sources.{inner}", None)
    return tuple(found)


@dataclass(frozen=True, slots=True)
class ReportReach:
    """Which report fields a response's keys can fill.

    Attributes:
        name: The response.
        present: Report fields some key supplies.
        absent: Report fields nothing supplies.
    """

    name: str
    present: tuple[str, ...]
    absent: tuple[str, ...]

    @property
    def feedback(self) -> bool:
        """Whether a reader can attach feedback to this answer at all.

        Feedback needs an id that names the run. Without one it is a thumbs-up
        about nothing in particular.
        """
        return "run_id" in self.present


def report_reach(name: str, keys: Iterable[str]) -> ReportReach:
    """Compute which of :data:`REPORT_FIELDS` a set of response keys can fill."""
    have = set(keys)
    present = tuple(f for f in REPORT_FIELDS if any(k in have for k in FIELD_KEYS[f]))
    absent = tuple(f for f in REPORT_FIELDS if f not in present)
    return ReportReach(name=name, present=present, absent=absent)
