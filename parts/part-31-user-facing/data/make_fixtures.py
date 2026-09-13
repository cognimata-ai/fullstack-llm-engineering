"""Derive Part 31's two fixtures, and verify them before writing.

Both regenerate byte-identically.

``conformance.json``
    The corpus both receivers are held to: :mod:`fsllm.receive` in Python and
    ``capstone/web/src/sse.ts`` in TypeScript, so that neither language is the
    source of truth. Fifteen stream bodies, each written the way some real
    server writes them -- this product, the audited service's live and cached
    paths, a server with ``\\r\\n`` separators, one that names its events, one
    that encodes text the way the audited Next.js lesson does -- with whether
    the connection closed cleanly. Every stream carries **hand-labelled facts
    written in this file**: how many frames the grammar delivers, how it ended,
    what each client shows. The script refuses to write unless the library
    reproduces every one, the way Part 29's deadline chains are labelled by
    arithmetic rather than by calling :mod:`fsllm.serve`. Then it records what
    the library computes for everything else, which is what the TypeScript tests
    compare against. Citation cases and a conversation that crosses a deploy
    ride along.

``followups.json``
    Part 10's five follow-up conversations, retrieved for three ways over the
    shared corpus -- the last turn alone, every turn concatenated, the authored
    rewrite -- with BM25 at ``k=5`` and the same chunker Part 10 verified them
    with. The first way is what a single-turn API sends whatever the window above
    it shows.

When the recordings ``measure.py`` produces are present, they are checked against
``conformance.json`` too: a browser's own ``EventSource`` and Node's are two more
implementations of the grammar, and neither of this repository's may be the only
reading of it.

Run it::

    uv run python parts/part-31-user-facing/data/make_fixtures.py
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys
from typing import Any

from fsllm.chunk import CHUNKERS, ChunkPolicy, chunk_corpus, document_text
from fsllm.embed import Bm25Retriever
from fsllm.frontend import (
    Source,
    join,
    load_followups,
    markers,
    per_chunk,
    query_for,
    resolve,
    straddles,
    trail,
)
from fsllm.ingest import ingest
from fsllm.rag import assemble, fact_in
from fsllm.receive import (
    ENDPOINTS,
    POLICIES,
    PRESETS,
    TRANSPORTS,
    Receiver,
    bytewise,
    damage,
    display,
    ending,
    per_yield,
    reachable,
)
from fsllm.serve import parse, replay

HERE = pathlib.Path(__file__).resolve().parent
PARTS = HERE.parents[1]
DATA07 = PARTS / "part-07-chunking-embeddings" / "data"
DATA09 = PARTS / "part-09-naive-rag" / "data"
DATA10 = PARTS / "part-10-production-rag" / "data"

CHECKS: list[tuple[str, bool]] = []


def check(name: str, condition: bool) -> None:
    CHECKS.append((name, bool(condition)))


# ---------------------------------------------------------------------------
# the streams
# ---------------------------------------------------------------------------

CONVERSATION = "7b0e9c1f4a2d4e8b9c3f5a6d7e8f9012"
RELEASE = "sha256:9f2c41d0a7b3"
SOURCES = [
    {
        "n": 1,
        "doc_id": "product-sku-0908",
        "start": 180,
        "end": 247,
        "title": "Northgate HDMI Cable 5m",
    },
    {
        "n": 2,
        "doc_id": "product-sku-0908",
        "start": 910,
        "end": 1009,
        "title": "Warranty and support",
    },
]
OURS_META = {
    "conversation_id": CONVERSATION,
    "turn": 2,
    "release": RELEASE,
    "arm": "control",
    "run_id": "run-0002",
    "model": "fake-echo",
    "sources": SOURCES,
}
JAM_META = {
    "sources": ["https://arxiv.org/pdf/1706.03762.pdf"],
    "chunks_used": 3,
    "search_mode": "hybrid",
}


def sse(payload: dict[str, Any], sep: str = "\n") -> str:
    """One frame the way this product and the audited service write it."""
    return "data: " + json.dumps(payload, ensure_ascii=False) + sep + sep


def ours(chunks: list[str], *, sep: str = "\n") -> list[str]:
    done = {"done": True, "answer": "".join(chunks), "first_text_s": 0.412, "cost_usd": 0.0}
    return [sse(OURS_META, sep), *(sse({"chunk": c}, sep) for c in chunks), sse(done, sep)]


PRICE = ["It sells for 17.49 pounds including VAT [1]", " — and carries a 2-year warranty [2]."]
CACHED_ANSWER = "Two things matter:\n  - the lead time\n  - the certification"
IDEA_DELTAS = [
    "# A support copilot",
    "\n\nIt drafts replies",
    " from your own\nhelp centre.\n",
    "- cites the article\n- never guesses",
]


def donner(delta: str) -> str:
    """How the audited Next.js lesson's backend writes one model delta.

    ``for line in text.split("\\n"): yield f"data: {line}\\n"`` then ``yield "\\n"``
    -- a correct multi-line event, one per delta. The client concatenates
    ``event.data``, so every newline survives.
    """
    return "".join(f"data: {line}\n" for line in delta.split("\n")) + "\n"


CASES: list[dict[str, Any]] = [
    {
        "name": "clean",
        "note": "This product's stream: metadata with numbered sources, two chunks, done.",
        "yields": ours(PRICE),
        "clean_eof": True,
        "label": {"frames": 4, "ending": "complete", "shows": ("complete", "complete")},
    },
    {
        "name": "crlf",
        "note": "The same frames with CRLF line ends, which is sse-starlette's default separator.",
        "yields": ours(PRICE, sep="\r\n"),
        "clean_eof": True,
        "label": {"frames": 4, "ending": "complete", "shows": ("complete", "complete")},
    },
    {
        "name": "wide",
        "note": "Characters of two, three and four bytes, so a cut can land inside one.",
        "yields": ours(["D\u00e9livery is tracked \u2713", " and arrives by van \U0001f69a."]),
        "clean_eof": True,
        "label": {"frames": 4, "ending": "complete", "shows": ("complete", "complete")},
    },
    {
        "name": "multiline",
        "note": "Plain text split into several data lines per event, as the audited Next.js lesson writes it.",
        "yields": [donner(delta) for delta in IDEA_DELTAS],
        "clean_eof": True,
        "label": {"frames": 0, "ending": "silent", "shows": ("unchanged", "unchanged")},
    },
    {
        "name": "no-results",
        "note": "The audited service's reply when retrieval finds nothing: one frame, sources and done together.",
        "yields": [sse({"answer": "No relevant information found.", "sources": [], "done": True})],
        "clean_eof": True,
        "label": {"frames": 1, "ending": "complete", "shows": ("complete", "unchanged")},
    },
    {
        "name": "error-after-chunks",
        "note": "Two chunks, then the error frame the audited service's generator writes from its except branch.",
        "yields": [
            sse(JAM_META),
            sse({"chunk": "Transformers replace recurrence "}),
            sse({"chunk": "with attention"}),
            sse({"error": "OpenSearch cluster unavailable"}),
        ],
        "clean_eof": True,
        "label": {"frames": 4, "ending": "errored", "shows": ("errored", "errored")},
    },
    {
        "name": "cut",
        "note": "Metadata and one chunk, then the connection breaks before a terminator.",
        "yields": [sse(OURS_META), sse({"chunk": "It sells for 17.49"})],
        "clean_eof": False,
        "label": {"frames": 2, "ending": "cut", "shows": ("partial", "partial")},
    },
    {
        "name": "silent",
        "note": "The same two frames, and a clean close with no terminator.",
        "yields": [sse(OURS_META), sse({"chunk": "It sells for 17.49"})],
        "clean_eof": True,
        "label": {"frames": 2, "ending": "silent", "shows": ("partial", "partial")},
    },
    {
        "name": "cached-replay",
        "note": "The audited cached path: chunks rebuilt from whitespace, then the real answer in done.",
        "yields": [
            sse(JAM_META),
            *(sse({"chunk": piece}) for piece in replay(CACHED_ANSWER)),
            sse({"answer": CACHED_ANSWER, "done": True}),
        ],
        "clean_eof": True,
        "label": {
            "frames": 2 + len(replay(CACHED_ANSWER)),
            "ending": "complete",
            "shows": ("complete", "complete"),
        },
    },
    {
        "name": "named-events",
        "note": "Events with an event: field. A plain onmessage handler hears none of them.",
        "yields": [
            "event: metadata\n" + sse(OURS_META),
            "event: chunk\n" + sse({"chunk": "It sells for 17.49 pounds."}),
            "event: done\n" + sse({"done": True}),
        ],
        "clean_eof": True,
        "label": {"frames": 3, "ending": "complete", "shows": ("complete", "complete")},
    },
    {
        "name": "unterminated",
        "note": "The last event never reaches its blank line.",
        "yields": ['data: {"chunk": "a"}\n\n', 'data: {"chunk": "b"}'],
        "clean_eof": True,
        "label": {"frames": 1, "ending": "silent", "shows": ("partial", "partial")},
    },
    {
        "name": "comments-bom",
        "note": "A byte-order mark, a comment, a retry field, ids and a keep-alive ping.",
        "yields": [
            "\ufeff: stream opened\nretry: 3000\n\n",
            'id: 1\ndata: {"chunk": "one"}\n\n',
            ": keep-alive\n\n",
            'id: 2\ndata: {"done": true}\n\n',
        ],
        "clean_eof": True,
        "label": {"frames": 2, "ending": "complete", "shows": ("complete", "complete")},
    },
    {
        "name": "no-space",
        "note": "data: with no space after the colon, which the grammar allows and prefix checks do not.",
        "yields": ['data:{"chunk": "x"}\n\n', 'data:{"done": true}\n\n'],
        "clean_eof": True,
        "label": {"frames": 2, "ending": "complete", "shows": ("complete", "complete")},
    },
    {
        "name": "line-separator",
        "note": "A chunk holding U+2028 unescaped. str.splitlines ends a line there; the grammar does not.",
        "yields": [
            sse(OURS_META),
            sse({"chunk": "first\u2028second"}),
            sse({"done": True, "answer": "first\u2028second"}),
        ],
        "clean_eof": True,
        "label": {"frames": 3, "ending": "complete", "shows": ("complete", "complete")},
    },
    {
        "name": "marker-straddle",
        "note": "A citation marker cut in two by a chunk boundary.",
        "yields": ours(["It sells for 17.49 pounds [", "1] with a 2-year warranty [2]."]),
        "clean_eof": True,
        "label": {"frames": 4, "ending": "complete", "shows": ("complete", "complete")},
    },
]
"""Fifteen streams. ``shows`` is (this product, the audited Gradio client)."""


def body_of(case: dict[str, Any]) -> bytes:
    return "".join(case["yields"]).encode("utf-8")


def interior_cuts(body: bytes) -> list[int]:
    cuts: list[int] = []
    offset = 0
    for char in body.decode("utf-8"):
        width = len(char.encode("utf-8"))
        cuts.extend(range(offset + 1, offset + width))
        offset += width
    return cuts


def reception_json(receiver: Receiver, reads: tuple[bytes, ...]) -> dict[str, Any]:
    got = receiver.receive(reads)
    return {
        "payloads": [dict(p) for p in got.payloads],
        "dropped": got.dropped,
        "replaced": got.replaced,
        "unterminated": got.unterminated,
    }


def build_stream(case: dict[str, Any]) -> dict[str, Any]:
    body = body_of(case)
    spec = PRESETS["spec"]
    one = spec.receive((body,))
    events = [{"data": e.data, "type": e.type, "last_id": e.last_id} for e in one.events]
    frames = one.frames
    label = case["label"]
    name = case["name"]

    check(f"{name}: yields join to the body", "".join(case["yields"]).encode() == body)
    check(
        f"{name}: the grammar delivers {label['frames']} frame(s)", len(frames) == label["frames"]
    )
    found = ending(frames, clean_eof=case["clean_eof"])
    check(f"{name}: ends {label['ending']}", found.kind == label["ending"])
    ours_shown = display(frames, POLICIES["this-product"])
    theirs_shown = display(frames, POLICIES["jamwithai-gradio"])
    check(
        f"{name}: this product shows {label['shows'][0]}, the audited client {label['shows'][1]}",
        (ours_shown.state, theirs_shown.state) == tuple(label["shows"]),
    )
    same = all(
        spec.receive(reads).payloads == one.payloads
        for reads in (per_yield(case["yields"]), bytewise(body))
    )
    check(f"{name}: the grammar is indifferent to how the body was read", same)
    check(f"{name}: no cut position damages the grammar", damage(spec, body).damaged == ())
    whole = [dict(f.data) for f in parse(body.decode("utf-8"), "sse")]
    check(
        f"{name}: the buffered receiver on one read is Part 29's parse",
        list(PRESETS["buffered"].receive((body,)).payloads) == whole,
    )

    receivers: dict[str, Any] = {}
    for preset_name, receiver in PRESETS.items():
        entry = reception_json(receiver, (body,))
        entry["per_yield_frames"] = len(receiver.receive(per_yield(case["yields"])).frames)
        entry["bytewise_frames"] = len(receiver.receive(bytewise(body)).frames)
        entry["damaged_cuts"] = len(damage(receiver, body).damaged)
        receivers[preset_name] = entry

    shows = {}
    for policy_name, policy in POLICIES.items():
        shown = display(frames, policy)
        shows[policy_name] = {
            "state": shown.state,
            "text": shown.text,
            "sources": list(shown.sources),
            "updates": shown.updates,
            "lost": [list(item) for item in shown.lost],
            "erased": shown.erased,
            "looks_finished": shown.looks_finished,
        }

    parser_retry = None
    if name == "comments-bom":
        from fsllm.receive import EventStreamParser

        parser = EventStreamParser()
        for read in per_yield(case["yields"]):
            parser.feed(read)
        parser_retry = parser.retry_ms

    return {
        "name": name,
        "note": case["note"],
        "yields": case["yields"],
        "bytes": len(body),
        "clean_eof": case["clean_eof"],
        "spec": {
            "events": events,
            "payloads": [dict(p) for p in one.payloads],
            "unterminated": one.unterminated,
            "retry_ms": parser_retry,
        },
        "ending": {"kind": found.kind, "decidable": found.decidable},
        "receivers": receivers,
        "shows": shows,
    }


def stream_properties(streams: dict[str, dict[str, Any]]) -> None:
    """The hand-worked facts each stream exists to demonstrate."""
    clean = streams["clean"]
    check(
        "clean: every naive receiver delivers every frame when each yield is its own read",
        all(clean["receivers"][n]["per_yield_frames"] == 4 for n in PRESETS),
    )
    check(
        "clean: the naive receiver is damaged at more than half of all cut positions",
        clean["receivers"]["naive"]["damaged_cuts"] > clean["bytes"] // 2,
    )
    check(
        "clean: a byte-at-a-time trickle starves the naive receiver completely",
        clean["receivers"]["naive"]["bytewise_frames"] == 0,
    )
    for name in ("clean", "wide"):
        body = body_of(next(c for c in CASES if c["name"] == name))
        check(
            f"{name}: buffer one alone damages exactly the cuts inside a character",
            list(damage(PRESETS["undecoded"], body).damaged) == interior_cuts(body),
        )
    wide_body = body_of(next(c for c in CASES if c["name"] == "wide"))
    check(
        "wide: twelve cut positions fall inside a character, each character sent twice",
        len(interior_cuts(wide_body)) == 12,
    )

    crlf = streams["crlf"]["receivers"]
    check(
        "crlf: Part 29's forgiving parser reads nothing; lines and the grammar read all four",
        (
            crlf["buffered"]["payloads"],
            len(crlf["lines"]["payloads"]),
            len(crlf["spec"]["payloads"]),
        )
        == ([], 4, 4),
    )

    multiline = streams["multiline"]
    check(
        "multiline: the grammar returns every delta exactly, newlines included",
        [e["data"] for e in multiline["spec"]["events"]] == IDEA_DELTAS,
    )
    buffered_events = PRESETS["buffered"].receive(
        (body_of(next(c for c in CASES if c["name"] == "multiline")),)
    )
    check(
        "multiline: splitting on blank lines keeps the data: prefixes inside the text",
        [e.data for e in buffered_events.events] != IDEA_DELTAS,
    )

    no_results = streams["no-results"]["shows"]
    check(
        "no-results: the audited client loses the done frame and leaves the screen unchanged",
        no_results["jamwithai-gradio"]["lost"] == [[0, "done"]]
        and no_results["jamwithai-gradio"]["updates"] == 0,
    )
    check(
        "no-results: this product shows the reply",
        no_results["this-product"]["text"] == "No relevant information found.",
    )

    error = streams["error-after-chunks"]["shows"]
    check(
        "error-after-chunks: the audited client erases the partial answer",
        error["jamwithai-gradio"]["erased"] == "Transformers replace recurrence with attention"
        and error["jamwithai-gradio"]["text"].startswith("Error: "),
    )
    check(
        "error-after-chunks: this product keeps it and marks the error",
        error["this-product"]["text"] == "Transformers replace recurrence with attention",
    )

    check(
        "cut: the audited client shows a broken stream as finished; this product does not",
        streams["cut"]["shows"]["jamwithai-gradio"]["looks_finished"] is True
        and streams["cut"]["shows"]["this-product"]["looks_finished"] is False,
    )
    check(
        "cut and silent: the same frames, and only the transport tells them apart",
        streams["cut"]["spec"]["payloads"] == streams["silent"]["spec"]["payloads"]
        and streams["cut"]["ending"]["kind"] != streams["silent"]["ending"]["kind"],
    )

    cached = streams["cached-replay"]["shows"]
    check(
        "cached-replay: the done frame's answer repairs the whitespace replay on both clients",
        cached["this-product"]["text"] == CACHED_ANSWER
        and cached["jamwithai-gradio"]["text"] == CACHED_ANSWER
        and "".join(replay(CACHED_ANSWER)) != CACHED_ANSWER,
    )

    named = streams["named-events"]["receivers"]
    check(
        "named-events: EventSource's onmessage hears none; the grammar and a line reader hear all",
        (len(named["eventsource"]["payloads"]), len(named["spec"]["payloads"])) == (0, 3),
    )

    unterminated = streams["unterminated"]
    check(
        "unterminated: the grammar discards the last event and the forgiving reader keeps it",
        unterminated["spec"]["unterminated"] == "discarded"
        and len(unterminated["receivers"]["buffered"]["payloads"]) == 2,
    )

    bom = streams["comments-bom"]["spec"]
    check(
        "comments-bom: retry is 3000 and the done event carries id 2",
        bom["retry_ms"] == 3000 and bom["events"][-1]["last_id"] == "2",
    )

    no_space = streams["no-space"]["receivers"]
    check(
        "no-space: both prefix readers read nothing; the grammar reads both",
        (len(no_space["buffered"]["payloads"]), len(no_space["lines"]["payloads"])) == (0, 0)
        and len(no_space["spec"]["payloads"]) == 2,
    )

    separator = streams["line-separator"]["receivers"]
    check(
        "line-separator: the line reader drops the chunk and its done frame; the grammar keeps all",
        separator["lines"]["dropped"] >= 1 and len(separator["spec"]["payloads"]) == 3,
    )

    straddle_chunks = ["It sells for 17.49 pounds [", "1] with a 2-year warranty [2]."]
    check(
        "marker-straddle: one of two markers is invisible chunk by chunk",
        [m.value for m in straddles(straddle_chunks)] == ["1"]
        and per_chunk(straddle_chunks) == 1
        and len(markers("".join(straddle_chunks))) == 2,
    )

    jam = reachable(TRANSPORTS["eventsource"], ENDPOINTS["jamwithai-stream"])
    ours_reach = reachable(TRANSPORTS["eventsource"], ENDPOINTS["this-product"])
    check(
        "EventSource cannot read the audited stream three ways, or this product's two ways",
        jam.blocked_by == ("method", "body", "media-type")
        and ours_reach.blocked_by == ("method", "body"),
    )


def build_citations() -> dict[str, Any]:
    sources = [
        Source(1, "product-sku-0908", 180, 247, "Northgate HDMI Cable 5m"),
        Source(2, "product-sku-0908", 910, 1009, "Warranty and support"),
        Source(3, "delivery-standard", 0, 120, "Standard delivery"),
    ]
    text = "It sells for 17.49 pounds [1] with a 2-year warranty [2] and free returns [4]."
    resolution = resolve(text, sources)
    check(
        "citations: [4] dangles and source 3 is never cited",
        [m.value for m in resolution.dangling] == ["4"]
        and [s.n for s in resolution.uncited] == [3],
    )
    arxiv_text = (
        "Attention replaces recurrence [arXiv:1706.03762v7], and BERT pretrains "
        "bidirectionally [arXiv:1810.04805v2]."
    )
    urls = ["https://arxiv.org/pdf/1810.04805.pdf", "https://arxiv.org/pdf/1706.03762.pdf"]
    literal = join(arxiv_text, urls, normalise=False)
    normalised = join(arxiv_text, urls, normalise=True)
    check(
        "citations: the literal join of versioned markers to stripped links matches nothing",
        literal.matched == () and len(normalised.matched) == 2,
    )
    straddle = ["It sells for 17.49 pounds [", "1] with a 2-year warranty [2]."]
    return {
        "resolve": {
            "text": text,
            "sources": [
                {"n": s.n, "doc_id": s.doc_id, "start": s.start, "end": s.end, "title": s.title}
                for s in sources
            ],
            "resolved": [int(m.value) for m, _ in resolution.resolved],
            "dangling": [m.value for m in resolution.dangling],
            "uncited": [s.n for s in resolution.uncited],
        },
        "markers": {
            "text": "See [2] and [arXiv:1706.03762v7] then [10].",
            "expected": [
                {"style": m.style, "value": m.value, "start": m.start, "end": m.end}
                for m in markers("See [2] and [arXiv:1706.03762v7] then [10].")
            ],
        },
        "straddle": {
            "chunks": straddle,
            "straddles": [m.value for m in straddles(straddle)],
            "per_chunk": per_chunk(straddle),
            "markers": len(markers("".join(straddle))),
        },
        "join": {
            "text": arxiv_text,
            "urls": urls,
            "literal": list(literal.matched),
            "normalised": list(normalised.matched),
        },
    }


def build_conversation() -> dict[str, Any]:
    releases = [RELEASE, RELEASE, "sha256:40ad3e11c9f0"]
    found = trail(releases)
    check(
        "conversation: a deploy between turns two and three is visible from the frames alone",
        (found.switches, found.first_switch) == (1, 2),
    )
    return {
        "conversation_id": CONVERSATION,
        "turns": [
            {
                "question": "How long is the warranty on the Northgate HDMI Cable 5m?",
                "release": releases[0],
            },
            {"question": "How much is it?", "release": releases[1]},
            {"question": "Does it ship to Jersey?", "release": releases[2]},
        ],
        "switches": found.switches,
        "first_switch": found.first_switch,
    }


def fingerprint(streams: list[dict[str, Any]]) -> str:
    raw = json.dumps(
        [[s["name"], s["yields"], s["clean_eof"]] for s in streams], ensure_ascii=False
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# the follow-ups
# ---------------------------------------------------------------------------


def corpus_paths() -> list[pathlib.Path]:
    return sorted((DATA07 / "corpus").glob("*.md")) + sorted((DATA09 / "failures").glob("*.md"))


def build_followups() -> dict[str, Any]:
    paths = corpus_paths()
    digest = hashlib.sha256(b"".join(p.read_bytes() for p in sorted(paths))).hexdigest()
    shared = sorted((DATA07 / "corpus").glob("*.md"))
    part10 = hashlib.sha256(b"".join(p.read_bytes() for p in shared)).hexdigest()
    rewrites_meta = json.loads((DATA10 / "rewrites.json").read_text(encoding="utf-8"))
    check(
        "followups: the shared corpus is byte-identical to the one Part 10 fingerprinted",
        part10 == rewrites_meta["corpus_sha256"],
    )
    by_stem = {path.stem: path for path in paths}
    raw = json.loads((DATA10 / "followups.json").read_text(encoding="utf-8"))
    intact = 0
    turns = 0
    for conversation in raw["conversations"]:
        for turn in conversation["turns"]:
            turns += 1
            text = document_text(ingest(by_stem[turn["doc_id"]]).blocks)
            intact += int(text[turn["start"] : turn["end"]] == turn["answer"])
    check(
        f"followups: all {turns} of Part 10's gold spans still hold in the corpus ({intact} intact)",
        intact == turns == 10,
    )
    policy = ChunkPolicy(target_words=70, prepend_heading=True)
    chunks = chunk_corpus(
        [(path.stem, ingest(path).blocks) for path in paths], CHUNKERS["structural"], policy
    )
    retriever = Bm25Retriever()
    retriever.index(chunks)

    def retrieve(query: str) -> tuple[str, list[str]]:
        hits = retriever.search(query, 5)
        return assemble(hits, budget_chars=6000).text, [h.chunk.doc_id for h in hits]

    conversations = load_followups(DATA10 / "followups.json", DATA10 / "rewrites.json")
    rows: list[dict[str, Any]] = []
    totals: dict[str, int] = {"question": 0, "history": 0, "rewritten": 0}
    for followup in conversations:
        last = followup.turns[-1]
        modes: dict[str, Any] = {}
        for mode in ("question", "history", "rewritten"):
            query = query_for(followup, mode)
            context, doc_ids = retrieve(query)
            found = fact_in(context, last.fact)
            totals[mode] += int(found)
            modes[mode] = {
                "query": query,
                "found": found,
                "gold_retrieved": last.doc_id in doc_ids,
                "doc_ids": doc_ids,
            }
        rows.append(
            {
                "cid": followup.cid,
                "topic": followup.topic,
                "fact": last.fact,
                "doc_id": last.doc_id,
                "modes": modes,
            }
        )

    check("followups: five conversations", len(rows) == 5)
    check(
        "followups: the last turn alone finds the answer in none of the five (Part 10's check)",
        totals["question"] == 0,
    )
    check(
        "followups: the authored rewrite finds it in all five",
        totals["rewritten"] == 5,
    )
    check(
        "followups: sending every turn finds it in all five, exactly as the authored rewrite does",
        totals["history"] == 5,
    )
    return {
        "source": "derived: Part 10's authored follow-ups, retrieved with BM25 over the shared corpus",
        "generator": "make_fixtures.py",
        "retriever": "bm25 k=5, structural chunks of 70 words with headings, 6000-character context",
        "corpus_sha256": digest,
        "part10_corpus_sha256": part10,
        "totals": totals,
        "conversations": rows,
    }


# ---------------------------------------------------------------------------
# recordings, when present
# ---------------------------------------------------------------------------


def check_recordings(streams: dict[str, dict[str, Any]], corpus: str) -> list[str]:
    """Hold the browser and Node recordings to the corpus, if they exist."""
    notes: list[str] = []
    for name, label in (("browser.json", "Chromium"), ("node.json", "Node")):
        path = HERE / name
        if not path.is_file():
            notes.append(f"{name}: not recorded yet")
            continue
        recording = json.loads(path.read_text(encoding="utf-8"))
        check(f"{name}: recorded against this corpus", recording.get("corpus_sha256") == corpus)
        heard = recording.get("eventsource", {})
        agree = all(
            heard.get(stream, {}).get("messages")
            == [e["data"] for e in streams[stream]["spec"]["events"] if e["type"] == "message"]
            for stream in streams
            if stream in heard
        )
        check(
            f"{name}: {label}'s EventSource hears exactly what the grammar dispatches",
            agree and bool(heard),
        )
    return notes


def write(name: str, payload: dict[str, Any]) -> None:
    (HERE / name).write_text(
        json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main() -> int:
    built = [build_stream(case) for case in CASES]
    streams = {stream["name"]: stream for stream in built}
    stream_properties(streams)
    corpus = fingerprint(built)
    conformance = {
        "source": "derived: fifteen authored stream bodies, hand-labelled, then run through fsllm.receive",
        "generator": "make_fixtures.py",
        "corpus_sha256": corpus,
        "presets": {
            name: {
                "decode": r.decode,
                "carry": r.carry,
                "grammar": r.grammar,
                "unnamed_only": r.unnamed_only,
            }
            for name, r in PRESETS.items()
        },
        "policies": {
            name: {
                "order": list(p.order),
                "metadata_test": p.metadata_test,
                "on_error": p.on_error,
                "done_answer": p.done_answer,
                "requires_done": p.requires_done,
            }
            for name, p in POLICIES.items()
        },
        "streams": built,
        "citations": build_citations(),
        "conversation": build_conversation(),
    }
    followups = build_followups()
    notes = check_recordings(streams, corpus)

    failed = [name for name, ok in CHECKS if not ok]
    for name, ok in CHECKS:
        print(f"  [{'ok' if ok else 'FAIL'}] {name}")
    for note in notes:
        print(f"  [--] {note}")
    print(f"{len(CHECKS) - len(failed)}/{len(CHECKS)} properties hold")
    if failed:
        print("refusing to write; fix the fixture, not the check", file=sys.stderr)
        return 1
    write("conformance.json", conformance)
    write("followups.json", followups)
    print(f"conformance.json: {len(built)} streams, corpus {corpus[:12]}")
    print(f"followups.json: {followups['totals']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
