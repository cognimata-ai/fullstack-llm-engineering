"""One API, three front ends -- what each of them has to get right, measured.

Run it::

    uv run python parts/part-31-user-facing/worked_example.py

Nothing here needs a model, a key, a network or a browser. The browser, Node, the
uvicorn workers and the framework were recorded once by ``data/measure.py`` and
committed; everything else is computed every time from the conformance corpus, Part
10's follow-ups and the library, and ``data/make_fixtures.py`` checks that corpus
before it writes it.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

from fsllm.chunk import Chunk
from fsllm.cite import verify
from fsllm.config import Path, Settings
from fsllm.errors import StreamInterrupted
from fsllm.frontend import (
    DESIGNS,
    EVENTS,
    PUBLISHED_KEYS,
    REPORT_FIELDS,
    UVICORN_KEEPALIVE_S,
    HistoryTurn,
    annotate,
    escapes,
    history_budget,
    keys_of,
    left_cut,
    report_reach,
    same_worker,
    seal,
    survival,
    valid_id,
    verify_history,
    whole_turn_cut,
)
from fsllm.harness import llm_call
from fsllm.meter import CostMeter
from fsllm.providers.fake import FakeProvider, split_deltas
from fsllm.rag import Passage
from fsllm.receive import (
    ENDPOINTS,
    POLICIES,
    PRESETS,
    TRANSPORTS,
    damage,
    display,
    reachable,
    rerender,
)
from fsllm.retry import RetryPolicy, retry_call
from fsllm.types import Message

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data"


def load(name: str) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((DATA / name).read_text(encoding="utf-8"))
    return loaded


def recording(name: str) -> dict[str, Any] | None:
    path = DATA / name
    if not path.is_file():
        print(f"   (not recorded: {path} -- data/measure.py writes it)")
        return None
    return load(name)


def stream(corpus: dict[str, Any], name: str) -> dict[str, Any]:
    return next(s for s in corpus["streams"] if s["name"] == name)


def section(title: str) -> None:
    print(f"\n{title}\n" + "-" * len(title))


def transports() -> None:
    section("1. Which browser API can read which endpoint")
    for endpoint in ENDPOINTS.values():
        es = reachable(TRANSPORTS["eventsource"], endpoint)
        why = "reads" if es.reads else ", ".join(es.blocked_by or es.silent)
        print(
            f"   {endpoint.name:20s} {endpoint.method:5s} {endpoint.media_type:18s} EventSource: {why}"
        )
    browser = recording("browser.json")
    if browser:
        reconnect = browser["reconnect"]
        print(
            f"   recorded in Chromium: a stream that ended cleanly and was left open made "
            f"{reconnect['requests']} requests in {reconnect['wait_ms']} ms and delivered "
            f"{len(reconnect['messages'])} messages; text/plain delivered "
            f"{len(browser['media_type']['messages'])}"
        )


def buffers(corpus: dict[str, Any]) -> None:
    section("2. Three buffers, and a demo every receiver passes")
    clean = stream(corpus, "clean")
    body = "".join(clean["yields"]).encode("utf-8")
    for name in ("naive", "decoded", "undecoded", "buffered", "lines", "spec"):
        cut = damage(PRESETS[name], body)
        per_yield = clean["receivers"][name]["per_yield_frames"]
        print(
            f"   {name:10s} one read per yield: {per_yield} frames   "
            f"damaged at {len(cut.damaged):3d} of {cut.cuts} cut positions"
        )
    crlf = stream(corpus, "crlf")["receivers"]
    print(
        f"   the same frames with CRLF: buffered (Part 29's parse) {len(crlf['buffered']['payloads'])}, "
        f"lines {len(crlf['lines']['payloads'])}, the grammar {len(crlf['spec']['payloads'])}"
    )
    browser = recording("browser.json")
    if browser:
        reads = browser["reads"]
        decode = browser["decode"]
        print(f"   Chromium's reads, server pausing 50 ms per frame: {reads['spaced']['sizes']}")
        print(f"   the frames it wrote:                              {reads['yield_sizes']}")
        print(f"   the same server not pausing:                      {reads['unspaced']['sizes']}")
        print(
            f"   a character split at byte {decode['split']}: reads {decode['sizes']}, "
            f"{decode['replacement_without_stream']} replacement character(s) decoding each read "
            f"alone, {decode['replacement_with_stream']} with {{stream: true}}"
        )


def implementations(corpus: dict[str, Any]) -> None:
    section("3. The grammar, read by three implementations nobody here wrote")
    for name, label in (("browser.json", "Chromium"), ("node.json", "Node")):
        recorded = recording(name)
        if recorded is None:
            continue
        agree = [
            s["name"]
            for s in corpus["streams"]
            if recorded["eventsource"][s["name"]]["messages"]
            == [e["data"] for e in s["spec"]["events"] if e["type"] == "message"]
        ]
        print(
            f"   {label:9s} EventSource agrees with fsllm.receive on {len(agree)} of {len(corpus['streams'])}"
        )
    browser = recording("browser.json")
    if browser:
        agreed = sum(browser["typescript"].values())
        print(
            f"   the TypeScript receiver, compiled and run in Chromium: {agreed} of {len(browser['typescript'])}"
        )


def screens(corpus: dict[str, Any]) -> None:
    section("4. What reaches the screen")
    for name in ("no-results", "error-after-chunks", "cut", "cached-replay"):
        frames = stream(corpus, name)
        from fsllm.receive import PRESETS as receivers

        parsed = receivers["spec"].receive(("".join(frames["yields"]).encode(),)).frames
        theirs = display(parsed, POLICIES["jamwithai-gradio"])
        ours = display(parsed, POLICIES["this-product"])
        print(
            f"   {name:19s} audited: {theirs.state:9s} finished-looking={theirs.looks_finished!s:5s} "
            f"| this product: {ours.state:9s} finished-looking={ours.looks_finished}"
        )
    chunks = ["x" * 4] * 300
    full = rerender(chunks, mode="full", footer_chars=180)
    delta = rerender(chunks, mode="delta", footer_chars=180)
    print(
        f"   300 chunks of 4 characters, re-rendered whole with a 180-character footer: "
        f"{full.sent_chars:,} characters sent; as deltas: {delta.sent_chars:,}"
    )
    gradio = recording("gradio.json")
    if gradio:
        print(
            f"   recorded, Gradio {gradio['gradio']}: after an answer, the no-results reply left "
            f"{gradio['nothing']!r} on the page; the previous answer stayed: "
            f"{gradio['nothing_left_previous_answer']}"
        )


def commit_point() -> None:
    section("5. The commit point: the first word on the screen")
    fake = FakeProvider(interrupt_after=2)
    shown: list[str] = []
    result, attempts = retry_call(
        lambda: fake.complete(
            [Message("user", "hello there")], model="fake-echo", max_tokens=64, on_text=shown.append
        ),
        policy=RetryPolicy(max_attempts=3, base_delay_s=0.0, jitter="none"),
    )
    print(
        f"   a ladder that retries a stream: {attempts} attempts, the screen reads {''.join(shown)!r}"
    )
    print(f"   the answer was                                        {result.text!r}")
    settings = Settings(
        path=Path.FAKE, retry={"max_attempts": 3, "base_delay_s": 0.0, "jitter": "none"}
    )
    pieces: list[str] = []
    try:
        llm_call(
            "hello there",
            provider=FakeProvider(interrupt_after=2),
            settings=settings,
            meter=CostMeter(),
            on_text=pieces.append,
        )
    except StreamInterrupted as exc:
        print(f"   llm_call: StreamInterrupted after {exc.deltas} piece(s), {exc.delivered!r} kept")
    print(f"   the fake's pieces rejoin exactly: {''.join(split_deltas('a  b\\nc')) == 'a  b\\nc'}")


def conversations() -> None:
    section("6. What a follow-up sends, and where the conversation lives")
    followups = load("followups.json")
    for mode, count in followups["totals"].items():
        print(f"   {mode:10s} {count}/5 follow-ups put the answer in front of the reader")
    for design in DESIGNS.values():
        outcome = survival(design)
        print(f"   {design.name:15s} " + "  ".join(f"{e}={outcome.outcomes[e]}" for e in EVENTS))
    affinity = same_worker([2.0, 12.0, 40.0], workers=4, keepalive_s=UVICORN_KEEPALIVE_S)
    print(
        f"   three pauses of 2, 12 and 40 s under 4 workers: {affinity.reconnects} reconnects, "
        f"probability {affinity.probability:.4f} that every turn reaches its history"
    )
    workers = recording("workers.json")
    if workers:
        for line in workers["summary"]:
            print(f"   recorded: {line}")


def signed_history() -> None:
    section("7. A history the client carries")
    key = b"example"
    cid = "7b0e9c1f4a2d4e8b9c3f5a6d7e8f9012"
    sealed = list(seal(key, cid, [("user", "How much is it?"), ("assistant", "17.49 pounds [1].")]))
    edited = [sealed[0], HistoryTurn("assistant", "It is free.", sealed[1].sig)]
    print(
        f"   as signed: {verify_history(key, cid, sealed).ok}; edited: {verify_history(key, cid, edited).ok}"
    )
    print(
        f"   '../backend/me' as a session id: leaves the directory {escapes('../memory', '../backend/me')}, "
        f"issued here {valid_id('../backend/me')}"
    )
    budget = history_budget(40_960, 38_912)
    lengths = (30, 420, 880, 690, 510)
    left, whole = left_cut(lengths, budget), whole_turn_cut(lengths, budget)
    print(
        f"   a {budget}-token history budget over turns {list(lengths)}: cut from the left keeps "
        f"the system prompt {left.system_kept}; cut at a turn keeps it {whole.system_kept}"
    )


def citations(corpus: dict[str, Any]) -> None:
    section("8. Whether a citation can be followed")
    text = "It sells for 17.49 pounds including VAT."
    chunk = Chunk(text=text, doc_id="product-sku-0908", start=180, end=221, ordinal=1)
    passages = [Passage("[1] product-sku-0908", text, chunk, 1.0, 0, 0, len(text))]
    by_id = verify("It sells for 17.49 pounds [product-sku-0908#1].", passages)
    by_number = verify("It sells for 17.49 pounds [1].", passages)
    print(
        f"   cited by id, as this product's prompt asked from v0.10 to v0.30: {by_id.summarise()}"
    )
    print(f"   cited by number:                                          {by_number.summarise()}")
    print(f"   labels: {[a.label for a in annotate(by_number)]}")
    joined = corpus["citations"]["join"]
    print(
        f"   the audited service's [arXiv:id] markers joined to its links as written: "
        f"{len(joined['literal'])} of {len(joined['normalised'])}"
    )
    hashes = recording("hashorder.json")
    if hashes:
        print(
            f"   a set of {hashes['sources']} links in {hashes['processes']} processes: "
            f"{hashes['distinct_orders']} orders, {hashes['distinct_shown']} different first threes"
        )


def reports() -> None:
    section("9. What one answer's frames can tell a bug report")
    for name, keys in PUBLISHED_KEYS.items():
        reach = report_reach(name, keys)
        print(
            f"   {name:18s} {len(reach.present)}/{len(REPORT_FIELDS)}  feedback possible={reach.feedback}"
        )
    ours = report_reach(
        "this product",
        keys_of(
            [
                {
                    "conversation_id": "",
                    "turn": 1,
                    "release": "",
                    "arm": "",
                    "run_id": "",
                    "model": "",
                    "sources": [{"n": 1, "doc_id": "", "start": 0, "end": 1}],
                },
                {"done": True, "answer": "", "first_text_s": 0.1, "cost_usd": 0.0},
            ]
        ),
    )
    print(
        f"   {'this product':18s} {len(ours.present)}/{len(REPORT_FIELDS)}  feedback possible={ours.feedback}"
    )


def main() -> None:
    corpus = load("conformance.json")
    print(f"conformance corpus: {len(corpus['streams'])} streams, {corpus['corpus_sha256'][:12]}")
    transports()
    buffers(corpus)
    implementations(corpus)
    screens(corpus)
    commit_point()
    conversations()
    signed_history()
    citations(corpus)
    reports()


if __name__ == "__main__":
    main()
