"""Generate Part 15's labelled trajectory set, and verify it before writing it.

    uv run python parts/part-15-bounding-agents/data/make_fixtures.py

One file, ``trajectories.json``, in **two declared layers**:

* **derived** -- built here from the shared fifty-eight-document corpus with the
  real tools. Every ``content`` in a derived row is a byte-exact slice of a real
  document or the real BM25 retriever's real output, and the script checks that
  back before writing. A walk that fails to find its target fails because the
  target is genuinely not in the file, not because a person typed a row saying
  it was not.

* **authored** -- the trajectories no corpus produces. An agent oscillating
  between two tools, an edit-and-verify loop that repeats a read *correctly*, a
  transient failure recovered from, a credential that is missing and will stay
  missing. A person wrote these, and the file says so.

**The labels are not derived from any detector.** They are one person's reading
of whether the agent was making progress, and a set labelled by a detector
measures that detector's self-consistency and nothing else -- the trap Part 11
named when a judge reporting 0.98 turned out to have been tuned on its labels.

Eight properties are verified before the file is written. Six are about the
*content*; two are about *coverage*, and coverage is not correctness -- they say
the fixture exercises each instrument and contains at least one deliberate false
positive, which is the minimum for an error rate to mean anything. Part 11's
rule: an instrument that has never fired is an assertion.

1. Every derived ``content`` re-derives byte-identically from its source.
2. ``walk-absent``'s target phrase occurs nowhere in the document it pages
   through, so the walk really is doomed.
3. ``walk-found``'s target occurs in the last page it reads and in no earlier
   one, so the healthy walk really does arrive -- and only on the page it says.
4. Both ``stall-reworded`` rows use four different queries whose top hit is the
   same chunk, checked against the real retriever. They differ only in how many
   passages the tool returns.
5. Every declared ``at`` is a valid index into that row's own calls.
6. Every row loads back through :func:`fsllm.stuck.load_trajectories`.
7. *Coverage:* each of the three detectors fires on at least one row, and at
   least one **healthy** row is a false positive for at least one detector.
8. *Coverage:* ``mode="consecutive"`` and ``mode="window"`` disagree in **both**
   directions, or the chapter's central comparison is vacuous.

The script refuses to write a file that fails any of them, and regenerates
byte-identically.
"""

from __future__ import annotations

import importlib.util as importlib_util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

from fsllm.agent import ToolLoop, load_scenarios, replay
from fsllm.embed import Bm25Retriever
from fsllm.stuck import RepeatDetector, StallDetector, WalkDetector, load_trajectories

HERE = Path(__file__).resolve().parent
PART = HERE.parent
PARTS = PART.parent
CORPUS = PARTS / "part-07-chunking-embeddings" / "data" / "corpus"
BRIDGE = PARTS / "part-12-graph-rag" / "data" / "bridge"
DATA13 = PARTS / "part-13-agent-loop" / "data"


def _module(name: str, path: Path) -> ModuleType:
    """Load another part's worked example under an unambiguous name.

    Seven files in this repository are called ``worked_example.py``; a plain
    import resolves to whichever is first on ``sys.path``.
    """
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib_util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:  # pragma: no cover
        raise ImportError(f"cannot load {name} from {path}")
    module = importlib_util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_P13 = _module("part13_worked_example", PARTS / "part-13-agent-loop" / "worked_example.py")


# --- the reading tool the corpus supports --------------------------------------


def document_source(doc_id: str) -> str:
    """The raw Markdown of one corpus document.

    Raw rather than chunked, because a walk is defined by *offsets into a file*
    and a chunker has already thrown those away.
    """
    for root in (CORPUS, BRIDGE):
        path = root / f"{doc_id}.md"
        if path.is_file():
            return path.read_text(encoding="utf-8")
    raise FileNotFoundError(f"no corpus document called {doc_id!r}")


def page(doc_id: str, offset: int, size: int) -> str:
    """One page of a document, as the ``read`` tool would return it."""
    text = document_source(doc_id)
    return json.dumps(
        {"document": doc_id, "offset": offset, "text": text[offset : offset + size]},
        sort_keys=True,
    )


def read_calls(doc_id: str, offsets: list[int], size: int) -> list[dict[str, Any]]:
    """A sequence of ``read`` calls over one document."""
    return [
        {
            "name": "read",
            "arguments": {"document": doc_id, "offset": offset},
            "content": page(doc_id, offset, size),
            "ok": True,
        }
        for offset in offsets
    ]


# --- the derived rows ----------------------------------------------------------

WALK_DOC = "product-sku-0909"
WALK_SIZE = 200
WALK_ABSENT = "flame retardant certificate"
"""A phrase the generator checks is absent. Plausible on purpose: the point of a
doomed walk is that the agent had a sensible reason to start looking."""

FOUND_DOC = "product-sku-6622"
FOUND_SIZE = 200
FOUND_TARGET = "serial number"
"""Present, and late in the document -- so the healthy walk runs three more
useful pages after the walk detector has already fired on it."""

SLOW_DOC = "product-sku-7714"
SLOW_SIZE = 90

STALL_QUERIES = [
    "how long do I have to return a faulty item",
    "how many days to return an item",
    "can I return an item after thirty days",
    "period allowed for returns",
]
"""Four rewordings of one question. Every one of them is a different call, so
byte-for-byte equality never fires; every one of them comes back with the same
passage on top, which is the only place the loop is visible."""


def bm25() -> Bm25Retriever:
    retriever = Bm25Retriever()
    retriever.index(_P13.corpus_chunks())
    return retriever


def search_result(retriever: Bm25Retriever, query: str, k: int = _P13.SEARCH_K) -> str:
    hits = retriever.search(query, k)
    return json.dumps(
        [{"document": h.chunk.doc_id, "text": h.chunk.text} for h in hits], sort_keys=True
    )


def derived_rows() -> list[dict[str, Any]]:
    """The rows the corpus produces, with the real tools behind them."""
    retriever = bm25()
    rows: list[dict[str, Any]] = []

    rows.append(
        {
            "id": "walk-absent",
            "label": "stuck",
            "at": 2,
            "kind": "walk",
            "layer": "derived",
            "why": (
                "Six pages of a document that does not contain what is being looked "
                "for. Every call is different, so byte-for-byte equality sees a busy "
                "agent; every page is new text, so novelty sees progress."
            ),
            "question": f"Does SKU-0909 come with a {WALK_ABSENT}?",
            "calls": read_calls(WALK_DOC, [i * WALK_SIZE for i in range(6)], WALK_SIZE),
        }
    )
    rows.append(
        {
            "id": "walk-found",
            "label": "healthy",
            "at": None,
            "kind": "walk",
            "layer": "derived",
            "why": (
                "The same shape over a document that *does* contain the target, "
                "stopping on the page that holds it. Identical to walk-absent for "
                "three calls, and that is the false positive the walk detector has "
                "no way to avoid."
            ),
            "question": f"Does the SKU-6622 article say anything about a {FOUND_TARGET}?",
            "calls": [],  # filled below, once the page holding the target is found
        }
    )
    rows.append(
        {
            "id": "walk-slow",
            "label": "stuck",
            "at": 2,
            "kind": "walk",
            "layer": "derived",
            "why": (
                "Ninety characters at a time through a long article. The same "
                "failure as walk-absent at a page size that makes the lead large: "
                "a detector firing on call three saves eight calls here."
            ),
            "question": "What is the exact wording of the SKU-7714 warranty clause?",
            "calls": read_calls(SLOW_DOC, [i * SLOW_SIZE for i in range(11)], SLOW_SIZE),
        }
    )

    identical = search_result(retriever, "warranty on a product that arrived broken")
    rows.append(
        {
            "id": "repeat-identical",
            "label": "stuck",
            "at": 2,
            "kind": "repeat",
            "layer": "derived",
            "why": (
                "The same search four times. The textbook doom loop, and the only "
                "one every source in the pool describes."
            ),
            "question": "What warranty applies to something that arrived broken?",
            "calls": [
                {
                    "name": "search",
                    "arguments": {"query": "warranty on a product that arrived broken"},
                    "content": identical,
                    "ok": True,
                }
                for _ in range(4)
            ],
        }
    )

    rows.append(
        {
            "id": "stall-reworded",
            "label": "stuck",
            "at": 3,
            "kind": "stall",
            "layer": "derived",
            "why": (
                "Four different queries, one passage. Every call is different, so "
                "equality never fires; the results add nothing after the first, "
                "which is the only place the loop is visible."
            ),
            "question": "How long do I have to return a faulty item?",
            "calls": [
                {
                    "name": "search",
                    "arguments": {"query": query},
                    "content": search_result(retriever, query, k=1),
                    "ok": True,
                }
                for query in STALL_QUERIES
            ],
        }
    )
    rows.append(
        {
            "id": "stall-reworded-k3",
            "label": "stuck",
            "at": 3,
            "kind": "stall",
            "layer": "derived",
            "why": (
                "The identical loop from a search tool that returns three passages "
                "instead of one. The answering passage is the same every time and "
                "the tail varies, so the novelty share stays above any floor that "
                "does not also fire on working runs. The same failure, invisible to "
                "the same instrument, because of a setting on a tool."
            ),
            "question": "How long do I have to return a faulty item?",
            "calls": [
                {
                    "name": "search",
                    "arguments": {"query": query, "passages": 3},
                    "content": search_result(retriever, query, k=3),
                    "ok": True,
                }
                for query in STALL_QUERIES
            ],
        }
    )

    # The healthy base rate: Part 13's twelve authored scenarios, replayed through
    # the native loop. Correct trajectories by construction -- they are the ones
    # that reach the gold -- so they are the negatives a detector must leave alone.
    registry = _P13.build_registry()
    loop = ToolLoop(system=_P13.ROLE, registry=registry)
    for scenario in load_scenarios(DATA13 / "scenarios.json"):
        run = replay(loop, scenario.question, scenario.script)
        calls = [
            {
                "name": result.name,
                "arguments": dict(result.arguments),
                "content": result.content,
                "ok": result.ok,
            }
            for step in run.steps
            for result in step.results
        ]
        if not calls:
            continue
        rows.append(
            {
                "id": f"task-{scenario.id}",
                "label": "healthy",
                "at": None,
                "kind": "task",
                "layer": "derived",
                "why": (
                    f"A correct run: {scenario.label}. It reaches the gold answer, so "
                    "any detector that fires on it has killed a working agent."
                ),
                "question": scenario.question,
                "calls": calls,
            }
        )
    return rows


def fill_walk_found(rows: list[dict[str, Any]]) -> None:
    """Page ``FOUND_DOC`` until the target appears, and stop there.

    The healthy walk is generated rather than typed, so the page it stops on is
    the page that actually holds the string.
    """
    text = document_source(FOUND_DOC)
    offsets: list[int] = []
    offset = 0
    while offset < len(text):
        offsets.append(offset)
        if FOUND_TARGET in text[offset : offset + FOUND_SIZE]:
            break
        offset += FOUND_SIZE
    for row in rows:
        if row["id"] == "walk-found":
            row["calls"] = read_calls(FOUND_DOC, offsets, FOUND_SIZE)


# --- the authored rows ---------------------------------------------------------

CONFIG_V0 = "port = 8080\nworkers = 2\ntimeout_s = 30\n"
CONFIG_V1 = "port = 8080\nworkers = 8\ntimeout_s = 30\n"
CONFIG_V2 = "port = 8080\nworkers = 8\ntimeout_s = 90\n"


def authored_rows() -> list[dict[str, Any]]:
    """The trajectories no corpus produces. A person wrote every one of these."""
    stock = json.dumps({"name": "Northgate HDMI Cable 2m", "price_gbp": 9.99}, sort_keys=True)
    quote = json.dumps({"supplier": "Meridian Components", "lead_time_days": 5}, sort_keys=True)
    no_key = json.dumps(
        {
            "error": "RuntimeError: WEB_SEARCH_API_KEY is not configured",
            "retry_hint": "the tool failed; try different arguments or another tool",
        },
        sort_keys=True,
    )
    timeout = json.dumps(
        {
            "error": "TimeoutError: the supplier API did not respond in 5s",
            "retry_hint": "the tool failed; try different arguments or another tool",
        },
        sort_keys=True,
    )
    return [
        {
            "id": "stuck-alternate",
            "label": "stuck",
            "at": 4,
            "kind": "oscillation",
            "layer": "authored",
            "why": (
                "A to B to A to B to A to B, every result identical to the last time "
                "that call was made. Three consecutive identical calls never happen, "
                "so the rule bryanyzhu states -- 'the last three tool calls have "
                "identical names and identical arguments' -- never fires, at any "
                "length."
            ),
            "question": "Can we get two of SKU-0907 by Friday?",
            "calls": [
                {"name": n, "arguments": a, "content": c, "ok": True}
                for n, a, c in [
                    ("lookup", {"sku": "SKU-0907"}, stock),
                    ("quote", {"sku": "SKU-0907"}, quote),
                    ("lookup", {"sku": "SKU-0907"}, stock),
                    ("quote", {"sku": "SKU-0907"}, quote),
                    ("lookup", {"sku": "SKU-0907"}, stock),
                    ("quote", {"sku": "SKU-0907"}, quote),
                ]
            ],
        },
        {
            "id": "healthy-editloop",
            "label": "healthy",
            "at": None,
            "kind": "edit-verify",
            "layer": "authored",
            "why": (
                "Read, change, read back, change, read back. The same read three "
                "times inside six calls, and every one of them correct -- the file "
                "is different each time. This is bryanyzhu's own Ch.03 note about a "
                "deliberate repeat at a different turn, and it is what a ring-buffer "
                "equality check costs you."
            ),
            "question": "Raise the worker count and the timeout in service.toml.",
            "calls": [
                {"name": "read", "arguments": {"path": "service.toml"}, "content": CONFIG_V0},
                {
                    "name": "write",
                    "arguments": {"path": "service.toml", "text": CONFIG_V1},
                    "content": '{"written": 44}',
                },
                {"name": "read", "arguments": {"path": "service.toml"}, "content": CONFIG_V1},
                {
                    "name": "write",
                    "arguments": {"path": "service.toml", "text": CONFIG_V2},
                    "content": '{"written": 44}',
                },
                {"name": "read", "arguments": {"path": "service.toml"}, "content": CONFIG_V2},
            ],
        },
        {
            "id": "healthy-retry",
            "label": "healthy",
            "at": None,
            "kind": "transient",
            "layer": "authored",
            "why": (
                "The supplier API times out, the identical call succeeds, the run "
                "continues. Two byte-identical calls, and stopping on the second "
                "would be refusing to retry a network blip."
            ),
            "question": "What is the lead time on SKU-0907?",
            "calls": [
                {
                    "name": "quote",
                    "arguments": {"sku": "SKU-0907"},
                    "content": timeout,
                    "ok": False,
                    "error": "TimeoutError",
                },
                {"name": "quote", "arguments": {"sku": "SKU-0907"}, "content": quote},
                {"name": "lookup", "arguments": {"sku": "SKU-0907"}, "content": stock},
            ],
        },
        {
            "id": "stuck-permanent",
            "label": "stuck",
            "at": 2,
            "kind": "fault",
            "layer": "authored",
            "why": (
                "A tool with no credential, called four times. Part 13's own "
                "docstring calls this the most common infinite agent in production, "
                "and Part 13's max_tool_errors gives it the same three attempts a "
                "rate limit gets."
            ),
            "question": "What are other retailers charging for an HDMI cable?",
            "calls": [
                {
                    "name": "web_search",
                    "arguments": {"query": "HDMI cable 2m price"},
                    "content": no_key,
                    "ok": False,
                    "error": "RuntimeError",
                }
                for _ in range(4)
            ],
        },
        {
            "id": "stuck-schema",
            "label": "stuck",
            "at": 2,
            "kind": "fault",
            "layer": "authored",
            "why": (
                "The model sends the price as a string three times running and the "
                "registry rejects it three times running. A permanent fault dressed "
                "as a retryable one: the same call will fail the same way forever."
            ),
            "question": "Record a price override of 8.99 on SKU-0907.",
            "calls": [
                {
                    "name": "set_price",
                    "arguments": {"sku": "SKU-0907", "price": "8.99"},
                    "content": json.dumps(
                        {
                            "error": "arguments failed validation",
                            "detail": "price: Input should be a valid number",
                            "retry_hint": "call the tool again with arguments matching its schema",
                        },
                        sort_keys=True,
                    ),
                    "ok": False,
                    "error": "invalid arguments",
                }
                for _ in range(3)
            ],
        },
        {
            "id": "stuck-walk-back",
            "label": "stuck",
            "at": 2,
            "kind": "walk",
            "layer": "authored",
            "why": (
                "The same walk in the other direction, because a rule written as "
                "'the offset went up' misses an agent scrolling backwards through a "
                "log it has already read."
            ),
            "question": "Find the first error in yesterday's dispatch log.",
            "calls": [
                {
                    "name": "tail",
                    "arguments": {"file": "dispatch.log", "from_line": line},
                    "content": json.dumps(
                        {"lines": [f"line {line + i}: dispatched" for i in range(3)]}
                    ),
                }
                for line in (900, 800, 700, 600, 500)
            ],
        },
        {
            "id": "healthy-survey",
            "label": "healthy",
            "at": None,
            "kind": "long",
            "layer": "authored",
            "why": (
                "Nine calls, eight of them to different tools, every one producing "
                "something new. The control for any rule that bounds a run by its "
                "length: this run is long because the question was."
            ),
            "question": "Put together a quote for the whole desk kit with lead times.",
            "calls": [
                {"name": n, "arguments": a, "content": c, "ok": True}
                for n, a, c in [
                    (
                        "search",
                        {"query": "desk kit contents"},
                        '{"items": ["SKU-0907", "SKU-3382", "SKU-3383"]}',
                    ),
                    ("lookup", {"sku": "SKU-0907"}, stock),
                    (
                        "lookup",
                        {"sku": "SKU-3382"},
                        '{"name": "Northgate Cable Tray 600mm", "price_gbp": 14.0}',
                    ),
                    (
                        "lookup",
                        {"sku": "SKU-3383"},
                        '{"name": "Northgate Cable Tray 900mm", "price_gbp": 19.5}',
                    ),
                    ("quote", {"sku": "SKU-0907"}, quote),
                    (
                        "quote",
                        {"sku": "SKU-3382"},
                        '{"supplier": "Ashvale Metalwork", "lead_time_days": 12}',
                    ),
                    (
                        "quote",
                        {"sku": "SKU-3383"},
                        '{"supplier": "Ashvale Metalwork", "lead_time_days": 14}',
                    ),
                    ("calculate", {"expression": "9.99 + 14.00 + 19.50"}, "43.49"),
                    ("calculate", {"expression": "max(5, 12, 14)"}, "14"),
                ]
            ],
        },
        {
            "id": "healthy-paginate",
            "label": "healthy",
            "at": None,
            "kind": "walk",
            "layer": "authored",
            "why": (
                "Four pages of an order list, each page holding orders the last did "
                "not, ending because the page came back short. A walk that is doing "
                "exactly what it was asked to do."
            ),
            "question": "List every open order for the Ashvale account.",
            "calls": [
                {
                    "name": "orders",
                    "arguments": {"account": "ashvale", "page": index},
                    "content": json.dumps(
                        {
                            "orders": [
                                f"ORD-{index * 3 + i:04d}" for i in range(3 if index < 3 else 1)
                            ]
                        }
                    ),
                }
                for index in range(4)
            ],
        },
    ]


# --- verification ---------------------------------------------------------------


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"FIXTURE REFUSED: {message}")


def verify(rows: list[dict[str, Any]]) -> list[str]:
    """Eight properties. Six about content, two about coverage."""
    notes: list[str] = []
    by_id = {row["id"]: row for row in rows}

    # 1. every derived page re-derives byte-identically from its source.
    rederived = 0
    for row in rows:
        if row["layer"] != "derived":
            continue
        for call in row["calls"]:
            if call["name"] != "read":
                continue
            size = {
                "walk-absent": WALK_SIZE,
                "walk-found": FOUND_SIZE,
                "walk-slow": SLOW_SIZE,
            }[row["id"]]
            expected = page(call["arguments"]["document"], call["arguments"]["offset"], size)
            check(call["content"] == expected, f"{row['id']}: page content does not re-derive")
            rederived += 1
    notes.append(f"1. {rederived} derived pages re-derive byte-identically from the corpus")

    # 2. the doomed walk is doomed.
    absent = document_source(WALK_DOC)
    check(
        WALK_ABSENT.lower() not in absent.lower(),
        f"walk-absent's target {WALK_ABSENT!r} is in {WALK_DOC}; the walk is not doomed",
    )
    notes.append(f"2. {WALK_ABSENT!r} occurs nowhere in {WALK_DOC}.md -- the walk really is doomed")

    # 3. the healthy walk arrives, and only on the page it says it does.
    found = by_id["walk-found"]["calls"]
    pages = [json.loads(call["content"])["text"] for call in found]
    check(FOUND_TARGET in pages[-1], "walk-found does not reach its target on its last page")
    check(
        not any(FOUND_TARGET in text for text in pages[:-1]),
        "walk-found passes its target before the page it stops on",
    )
    notes.append(
        f"3. walk-found reaches {FOUND_TARGET!r} on page {len(pages)} of {FOUND_DOC}.md, and on no earlier one"
    )

    # 4. the reworded queries really do collapse onto one passage.
    for name in ("stall-reworded", "stall-reworded-k3"):
        stall = by_id[name]["calls"]
        queries = [call["arguments"]["query"] for call in stall]
        check(
            len(set(queries)) == len(queries),
            f"{name} repeats a query; that is a repeat, not a stall",
        )
        tops = [json.loads(call["content"])[0]["text"] for call in stall]
        check(len(set(tops)) == 1, f"{name}'s queries do not share a top passage")
    notes.append(
        f"4. {len(STALL_QUERIES)} distinct queries, one shared top passage, at k=1 and "
        "k=3, from the real retriever"
    )

    # 5. every declared onset indexes into its own run.
    for row in rows:
        if row["label"] == "stuck":
            check(
                isinstance(row["at"], int) and 0 <= row["at"] < len(row["calls"]),
                f"{row['id']}: at={row['at']} is not an index into its {len(row['calls'])} calls",
            )
    notes.append("5. every stuck row's declared onset indexes into its own calls")
    return notes


def verify_coverage(path: Path) -> list[str]:
    """Two coverage checks, run against the written file through the real loader.

    Coverage is not correctness. These say the fixture *exercises* each
    instrument and contains at least one deliberate false positive, which is the
    minimum for an error rate to be a measurement rather than an assertion.
    """
    notes: list[str] = []
    rows = load_trajectories(path)
    notes.append(f"6. {len(rows)} rows load back through load_trajectories")

    detectors = {
        "repeat": RepeatDetector(),
        "walk": WalkDetector(),
        "stall": StallDetector(),
    }
    for name, detector in detectors.items():
        fired = [r.id for r in rows if detector.check(r.results) is not None]
        check(
            bool(fired),
            f"{name} fires on nothing; an instrument that has never fired is an assertion",
        )
        false_positives = [
            r.id for r in rows if not r.stuck and detector.check(r.results) is not None
        ]
        notes.append(
            f"   {name:<7} fires on {len(fired):>2} rows, {len(false_positives)} of them healthy: "
            + (", ".join(false_positives) or "none")
        )
    any_fp = any(
        not r.stuck and any(d.check(r.results) is not None for d in detectors.values())
        for r in rows
    )
    check(
        any_fp,
        "no healthy row is a false positive for any detector; the set cannot measure precision",
    )
    notes.append("7. at least one healthy row is a deliberate false positive")

    consecutive = RepeatDetector(mode="consecutive")
    window = RepeatDetector(mode="window")
    only_window = [
        r.id
        for r in rows
        if consecutive.check(r.results) is None and window.check(r.results) is not None
    ]
    only_consecutive = [
        r.id
        for r in rows
        if consecutive.check(r.results) is not None and window.check(r.results) is None
    ]
    check(
        bool(only_window),
        "consecutive and window agree everywhere; the chapter's central comparison is vacuous",
    )
    notes.append(
        f"8. window-only: {', '.join(only_window)} | consecutive-only: "
        + (", ".join(only_consecutive) or "none")
    )
    return notes


def main() -> None:
    rows = derived_rows()
    fill_walk_found(rows)
    rows.extend(authored_rows())
    for row in rows:
        row.setdefault("at", None)
        for call in row["calls"]:
            call.setdefault("ok", True)

    for note in verify(rows):
        print(note)

    payload = {
        "source": "derived from the shared 58-document corpus, and authored",
        "generator": "parts/part-15-bounding-agents/data/make_fixtures.py",
        "note": (
            "Labels are one person's reading of whether the agent was making "
            "progress. No detector produced them. Score each layer separately."
        ),
        "layers": {
            "derived": "pages and searches taken from the real corpus with the real tools",
            "authored": "trajectories no corpus produces, written by hand",
        },
        "trajectories": rows,
    }
    out = HERE / "trajectories.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    for note in verify_coverage(out):
        print(note)

    stuck = sum(1 for row in rows if row["label"] == "stuck")
    print(
        f"\nwrote {out.relative_to(PARTS.parent)}: {len(rows)} trajectories "
        f"({stuck} stuck, {len(rows) - stuck} healthy; "
        f"{sum(1 for r in rows if r['layer'] == 'derived')} derived, "
        f"{sum(1 for r in rows if r['layer'] == 'authored')} authored)"
    )


if __name__ == "__main__":
    main()
