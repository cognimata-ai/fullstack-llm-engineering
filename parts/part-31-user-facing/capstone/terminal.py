"""The terminal front end, and the control for the other two.

Run the API, then::

    uv run python parts/part-31-user-facing/capstone/terminal.py
    uv run python parts/part-31-user-facing/capstone/terminal.py --once "How much is it?"

Standard library only, plus :mod:`fsllm.receive`'s parser: an incremental decoder,
a carried line and the event-stream grammar, fed whatever ``read1`` returns. It
holds the conversation in memory -- the history the server signed, sent back
whole every turn -- and prints every chunk the moment it arrives.

It is the control because it has no framework and no browser between it and the
socket. When the page and this client disagree about a stream, the page is wrong.
"""

from __future__ import annotations

import argparse
import http.client
import json
import sys
import urllib.parse
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from fsllm.frontend import Source, resolve
from fsllm.receive import POLICIES, EventStreamParser, display, ending, to_frames
from fsllm.serve import Frame

DEFAULT_URL = "http://127.0.0.1:8031"


@dataclass
class Stream:
    """What one request produced, filled in as it is read."""

    status: int = 0
    clean: bool = True
    error: str = ""
    frames: list[Frame] = field(default_factory=list)


def open_stream(url: str, body: dict[str, Any], stream: Stream) -> Iterator[Frame]:
    """Post a turn and yield frames as the bytes arrive.

    ``http.client`` undoes the chunked transfer encoding and raises
    ``IncompleteRead`` when the body breaks off, which is the one signal that
    separates a cut stream from a clean close without a done frame.
    """
    parts = urllib.parse.urlsplit(url)
    connection = http.client.HTTPConnection(
        parts.hostname or "127.0.0.1", parts.port or 80, timeout=600
    )
    try:
        connection.request(
            "POST",
            "/chat/stream",
            body=json.dumps(body),
            headers={"content-type": "application/json", "accept": "text/event-stream"},
        )
        response = connection.getresponse()
        stream.status = response.status
        if response.status != 200:
            stream.error = response.read().decode("utf-8", errors="replace")
            return
        parser = EventStreamParser()
        try:
            while read := response.read1(65536):
                for item in to_frames(parser.feed(read))[0]:
                    stream.frames.append(item)
                    yield item
        except (http.client.IncompleteRead, OSError) as exc:
            stream.clean = False
            stream.error = f"the stream broke off: {exc!r}"
        finished, _ = parser.close()
        for item in to_frames(finished)[0]:
            stream.frames.append(item)
            yield item
    except OSError as exc:
        stream.clean = False
        stream.error = f"cannot reach {url}: {exc}"
    finally:
        connection.close()


def sources_of(frames: list[Frame]) -> list[Source]:
    for item in frames:
        if item.kind == "metadata":
            raw = item.data.get("sources", [])
            return [
                Source(
                    int(s["n"]),
                    str(s["doc_id"]),
                    int(s["start"]),
                    int(s["end"]),
                    str(s.get("title", "")),
                )
                for s in raw
                if isinstance(s, dict) and "n" in s
            ]
    return []


def field_of(frames: list[Frame], kind: str, key: str) -> Any:
    for item in frames:
        if item.kind == kind and key in item.data:
            return item.data[key]
    return None


def summarise(stream: Stream) -> dict[str, Any]:
    """The turn as data -- what ``--once`` prints and what ``measure.py`` records."""
    shown = display(stream.frames, POLICIES["this-product"])
    return {
        "status": stream.status,
        "clean": stream.clean,
        "error": stream.error,
        "ending": ending(stream.frames, clean_eof=stream.clean).kind,
        "state": shown.state,
        "text": shown.text,
        "frames": [item.kind for item in stream.frames],
        "release": field_of(stream.frames, "metadata", "release"),
        "run_id": field_of(stream.frames, "metadata", "run_id"),
        "arm": field_of(stream.frames, "metadata", "arm"),
        "conversation_id": field_of(stream.frames, "metadata", "conversation_id"),
        "sources": [s.doc_id for s in sources_of(stream.frames)],
        "first_text_s": field_of(stream.frames, "done", "first_text_s"),
        "history": field_of(stream.frames, "done", "history") or [],
    }


class Conversation:
    """The history the server signed, held in memory for the length of the session."""

    def __init__(self) -> None:
        self.id: str | None = None
        self.history: list[dict[str, str]] = []

    def body(self, question: str) -> dict[str, Any]:
        return {"conversation_id": self.id, "question": question, "history": self.history}

    def record(self, summary: dict[str, Any]) -> None:
        if summary["conversation_id"]:
            self.id = summary["conversation_id"]
        if summary["state"] == "complete" and summary["history"]:
            self.history = summary["history"]


ENDINGS = {
    "complete": "",
    "errored": "the server reported an error; what arrived before it is kept",
    "partial": "interrupted: no done frame, so this answer may be incomplete",
    "unchanged": "nothing came back",
}


def ask(url: str, conversation: Conversation, question: str, *, echo: bool) -> dict[str, Any]:
    stream = Stream()
    for item in open_stream(url, conversation.body(question), stream):
        if echo and item.kind == "chunk":
            print(item.data.get("chunk", ""), end="", flush=True)
    summary = summarise(stream)
    conversation.record(summary)
    if not echo:
        return summary
    print()
    if stream.status and stream.status != 200:
        print(f"   HTTP {stream.status}: {stream.error}")
        return summary
    sources = sources_of(stream.frames)
    resolution = resolve(summary["text"], sources)
    for source in sources:
        print(f"   [{source.n}] {source.title} ({source.doc_id}:{source.start}-{source.end})")
    for marker in resolution.dangling:
        print(f"   [{marker.value}] cites a source the server never sent")
    for entry in field_of(stream.frames, "done", "citations") or []:
        if entry.get("label") != "verified":
            print(f"   {entry.get('label')}: {str(entry.get('text'))[:70]}")
    if ENDINGS.get(summary["state"]):
        print(f"   {ENDINGS[summary['state']]}")
    first = summary["first_text_s"]
    timing = f"first text {first:.2f}s" if isinstance(first, int | float) else "no text"
    print(f"   release {summary['release']}  run {summary['run_id']}  {summary['arm']}  {timing}\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--once", metavar="QUESTION", action="append")
    args = parser.parse_args(argv)
    conversation = Conversation()
    if args.once:
        summaries = [ask(args.url, conversation, q, echo=False) for q in args.once]
        print(json.dumps(summaries, indent=1, ensure_ascii=False))
        return 0 if all(s["state"] == "complete" for s in summaries) else 1
    print(f"terminal front end -> {args.url}   /new starts a conversation, ctrl-d quits\n")
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        if line == "/new":
            conversation = Conversation()
            print("   new conversation\n")
            continue
        ask(args.url, conversation, line, echo=True)


if __name__ == "__main__":
    sys.exit(main())
