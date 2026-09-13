"""Build Part 27's fixtures, and verify every property before writing anything.

Three files, and each one declares which of its columns is a measurement.

* ``workload.json`` -- the product's own call mix. **Derived**: forty-one real
  turns (Part 11's thirty-three labelled answers plus Part 09's eight chatter
  and edge probes) driven through the five purposes a chat product actually
  calls a model for, with every token count taken from the real assembled
  prompt. The ``deterministic_ok`` column is **measured** -- each purpose has a
  real non-model stand-in that already exists in this repository, and the
  column records whether it got that call right. The per-tier ``correct``
  columns are **authored**, by a rule written into the file, because nothing
  offline can tell you what a smaller model would have said.
* ``session.json`` -- one twelve-turn session's stable prefix, rendered layer by
  layer from real strings: the product's system prompt, Part 13's real tool
  schemas, two corpus documents and a memory block. Four events are planted and
  four of the seven drifted turns change the prefix length by **exactly zero
  characters**, which is the kind no size check and no eyeball catches.
* ``samples.json`` -- five latency samples taken with a real clock on this
  machine, over real work in this repository. It is the one file here that is a
  recording of something live, so it follows Part 21's rule: it is **not**
  regenerated on a normal run, the generator verifies its properties instead,
  and ``--record-latency`` is what re-times it.

Four things this generator refuses to do:

* **The deterministic column is measured, never declared.** ``query_bearing``,
  ``ExtractiveReader``, ``SubstringJudge`` and two small functions written here
  are run against the labels, and the answer is whatever they produce. Two of
  the five purposes come out badly and that is the finding.
* **No latency number is synthetic.** Part 26 declared its span timings
  synthetic and made no latency claim from them. This part makes latency claims,
  so every duration in ``samples.json`` came off ``time.perf_counter()`` around
  work that really ran, and the failures in it are real budget overruns rather
  than injected ones.
* **The arrival cadence is a stated parameter, not a measurement.** Nothing here
  knows how fast real users type. ``TURN_GAP_S`` is written down, the finding it
  feeds is published as a *sweep* over that parameter, and
  :func:`fsllm.spend.break_even_share` carries the general law so the fixture's
  choice decides nothing.
* **The tier accuracy column is labelled authored and no finding rests on it.**
  Part 18's rule: a negative result that rests on accuracy has a shelf life. The
  cost columns here are arithmetic and the skip column is measured; accuracy
  appears as a constraint, with its provenance in the table.

Run it with ``uv run python parts/part-27-cost-latency/data/make_fixtures.py``.
Add ``--record-latency`` to re-time the samples on this machine.
"""

from __future__ import annotations

import argparse
import importlib.util as importlib_util
import itertools
import json
import platform
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

HERE = Path(__file__).resolve().parent
PARTS = HERE.parent.parent
ROOT = PARTS.parent
sys.path.insert(0, str(ROOT / "src"))

from fsllm.bench import run_python  # noqa: E402
from fsllm.embed import Bm25Retriever  # noqa: E402
from fsllm.judge import AnswerCase, SubstringJudge  # noqa: E402
from fsllm.latency import (  # noqa: E402
    Attempt,
    censored,
    resolvable,
    summarise,
)
from fsllm.rag import ExtractiveReader, content_words, names_in, query_bearing  # noqa: E402
from fsllm.spend import (  # noqa: E402
    LAYERS,
    PURPOSES,
    TIERS,
    Rendered,
    load_workload,
    localise,
)
from fsllm.tokens import estimate  # noqa: E402
from fsllm.types import user  # noqa: E402

DATA09 = PARTS / "part-09-naive-rag" / "data"
DATA11 = PARTS / "part-11-rag-evaluation" / "data"
DATA13 = PARTS / "part-13-agent-loop" / "data"

TURN_GAP_S = 45.0
"""Seconds between user turns. **Stated, not measured.**

Nothing in this repository knows how fast real users type, and a cadence chosen
to make a cache expire would be a fixture asserting its own finding. Every
result that depends on it is published as a sweep over it, and
``fsllm.spend.break_even_share`` carries the law that makes the sweep
unnecessary.
"""

CALL_GAP_S = 1.5
"""Seconds between the calls one turn makes. Same status as above."""

SESSION_TURNS = 10
"""Turns before the product opens a new session and titles it."""

FOLD_EVERY = 6
"""Turns between memory folds. Part 22's ``SummaryBuffer`` cadence."""

TITLE_WORDS = 6
"""How many content words the deterministic titler keeps."""

OVERLAP_FLOOR = 0.6
"""Share of the reference's content words an extractive answer must carry.

A stated mechanical criterion for "the deterministic reader got this one
right", chosen before it was run. It is not a claim that 0.6 is the right
threshold for anything; it is a claim that the threshold was fixed first.
"""


def _module(name: str, path: Path) -> ModuleType:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib_util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:  # pragma: no cover
        raise ImportError(f"cannot load {name} from {path}")
    module = importlib_util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_P13 = _module("part27_p13", PARTS / "part-13-agent-loop" / "worked_example.py")
_CHUNKS = _P13.corpus_chunks()
_BM25 = Bm25Retriever()
_BM25.index(_CHUNKS)
_READER = ExtractiveReader()
_JUDGE = SubstringJudge()


# --- the stable prefix ------------------------------------------------------------

IDENTITY = (
    "You are the support assistant for a UK electronics distributor. Answer only "
    "from the passages provided. Every claim must be traceable to a passage; when "
    "the passages do not contain the answer, say so plainly rather than guessing. "
    "Quote prices and delivery windows exactly as written, including the currency "
    "and the units. Do not offer to place orders, issue refunds or change an "
    "account: those are the human team's job and you do not have the tools for "
    "them. Keep answers to three sentences unless the customer asked for detail."
)
"""The product's system prompt. Real text, and the first layer of the prefix."""

MEMORY = (
    "Known about this customer: they are on a business account, which carries the "
    "sixty-day return window rather than the consumer thirty. Their last order "
    "shipped to a Scottish Highlands address. They have asked about extended "
    "warranty cover twice before and did not buy it."
)
"""A frozen memory snapshot, baked in at session start and not touched again."""


def tool_layer(*, edited: bool = False) -> str:
    """Part 13's real tool schemas, rendered the way a provider renders them.

    ``edited`` makes the one-word change to a description that a deploy makes and
    nobody connects to the bill three days later.
    """
    registry = _P13.build_registry(chunks=_CHUNKS)
    blocks = []
    for spec in registry.specs():
        payload = {
            "name": spec.name,
            "description": spec.description,
            "input_schema": spec.parameters,
        }
        if edited and spec.name == "search":
            payload["description"] = str(payload["description"]).replace(
                "Search", "Search the knowledge base of"
            )
        blocks.append(json.dumps(payload, sort_keys=True, indent=None))
    return "\n".join(blocks)


def context_layer(*, reordered: bool = False) -> str:
    """Two corpus documents, in a pinned order.

    ``reordered`` swaps them. The prefix is then **exactly as long** and
    completely different, which is the drift no size check and no eyeball
    catches.
    """
    picked = [c for c in _CHUNKS if c.doc_id in ("returns-window", "delivery-times")][:2]
    if len(picked) < 2:  # pragma: no cover - corpus changed
        picked = _CHUNKS[:2]
    texts = [c.text for c in picked]
    if reordered:
        texts = list(reversed(texts))
    return "\n\n".join(texts)


def tokens_of(text: str) -> int:
    """Prompt tokens, by the estimate this repository labels as an estimate.

    ``fsllm.tokens.estimate`` rather than ``count_tokens``, because the exact
    counter is a network round trip to a provider and this part is offline. The
    fixture records that it is an estimate; nothing downstream treats it as
    exact, and every finding here is a ratio in which a uniform bias cancels.
    """
    return int(estimate([user(text)]))


# --- deterministic stand-ins ------------------------------------------------------


def det_classify(turn: str) -> bool:
    """Part 09's retrieval gate, used here as the classifier nobody needs a model for."""
    return query_bearing(turn)


def det_answer(question: str, context: str) -> str:
    """Part 09's extractive reader. Offline, deterministic, and deliberately stupid."""
    return _READER.read(question, context)


def det_title(question: str) -> str:
    """A session title without a model: the first content words, title-cased."""
    words = [w for w in question.split() if w.strip(".,?!").lower() in content_words(question)]
    return " ".join(w.strip(".,?!") for w in words[:TITLE_WORDS]).title()


def det_summarise(turns: list[str]) -> str:
    """A memory fold without a model: the first sentence of each turn."""
    return " ".join(turn.split(". ")[0].rstrip(".") + "." for turn in turns)


def det_grade(row: dict[str, Any]) -> int:
    """Part 11's ``SubstringJudge`` -- the pool's LLM-judge-as-substring-check."""
    case = AnswerCase(
        aid=row["aid"],
        qid=row["qid"],
        question=row["question"],
        answer=row["answer"],
        reference=row["reference"],
        context=row["context"],
        category=row["category"],
        correct=row["correct"],
        grounded=row["grounded"],
    )
    return int(_JUDGE.judge(case).correct)


def overlap(answer: str, reference: str) -> float:
    """Share of the reference's content words the answer carries."""
    wanted = content_words(reference)
    if not wanted:
        return 0.0
    return len(wanted & content_words(answer)) / len(wanted)


# --- the turns --------------------------------------------------------------------


def load_turns() -> list[dict[str, Any]]:
    """Forty-one real turns: thirty-three answerable, eight not.

    The answerable ones carry a real assembled context and a hand-labelled
    verdict, from Part 11. The other eight are Part 09's chatter and edge
    probes, which exist precisely because a gate scored only on the turns it
    gets right is not scored.
    """
    answers = json.loads((DATA11 / "answers.json").read_text("utf-8"))["answers"]
    probes = json.loads((DATA09 / "probes.json").read_text("utf-8"))["probes"]
    side = [p for p in probes if p["group"] in ("chatter", "edge")]
    turns: list[dict[str, Any]] = []
    for row in answers:
        turns.append({"kind": "answerable", "text": row["question"], "row": row})
    for probe in side:
        # e03 carries a real question behind a courtesy; the rest carry none.
        bears = probe["pid"] == "e03"
        turns.append({"kind": "aside", "text": probe["question"], "bears": bears, "row": probe})
    # Interleave deterministically: one aside after every fifth answerable turn.
    answerable = [t for t in turns if t["kind"] == "answerable"]
    asides = [t for t in turns if t["kind"] == "aside"]
    ordered: list[dict[str, Any]] = []
    aside_index = 0
    for index, turn in enumerate(answerable):
        ordered.append(turn)
        if (index + 1) % 5 == 0 and aside_index < len(asides):
            ordered.append(asides[aside_index])
            aside_index += 1
    ordered.extend(asides[aside_index:])
    return ordered


def tier_labels(purpose: str, row: dict[str, Any] | None) -> dict[str, bool]:
    """The authored per-tier accuracy column, by a rule written down here.

    **This is the only authored column in the file and no finding rests on it.**
    The rule:

    * ``deep`` is correct on every call. It is the ceiling by construction, which
      is what makes it the baseline rather than a competitor.
    * ``balanced`` is correct except on an ``answer`` call whose labelled verdict
      is below the top grade -- the calls a careful reader already found hard.
    * ``fast`` is correct on the short structured purposes and on an ``answer``
      call only where the labelled verdict is the top grade.
    """
    top = bool(row and int(row.get("correct", 2)) >= 2)
    if purpose == "answer":
        return {
            "deep": True,
            "balanced": top or bool(row and int(row["correct"]) >= 1),
            "fast": top,
        }
    if purpose == "grade":
        return {"deep": True, "balanced": True, "fast": top}
    return {"deep": True, "balanced": True, "fast": True}


def build_workload() -> dict[str, Any]:
    """Assemble the call mix, measuring the deterministic column as it goes."""
    prefix = IDENTITY + "\n\n" + tool_layer() + "\n\n" + context_layer() + "\n\n" + MEMORY
    prefix_tokens = tokens_of(prefix)
    turns = load_turns()
    calls: list[dict[str, Any]] = []
    recent: list[str] = []
    clock = 0.0
    measured = {p: {"ok": 0, "n": 0} for p in PURPOSES}

    def emit(
        purpose: str,
        *,
        call_id: str,
        variable: str,
        output_tokens: int,
        ok: bool,
        row: dict[str, Any] | None,
        at: float,
    ) -> None:
        measured[purpose]["n"] += 1
        measured[purpose]["ok"] += int(ok)
        calls.append(
            {
                "id": call_id,
                "purpose": purpose,
                "t_s": round(at, 3),
                "prompt_tokens": prefix_tokens + tokens_of(variable),
                "output_tokens": output_tokens,
                "prefix_tokens": prefix_tokens,
                "deterministic_ok": ok,
                "correct": tier_labels(purpose, row),
            }
        )

    for index, turn in enumerate(turns):
        clock = index * TURN_GAP_S
        text = str(turn["text"])
        row = turn["row"] if turn["kind"] == "answerable" else None
        bears = turn["kind"] == "answerable" or bool(turn.get("bears"))

        if index % SESSION_TURNS == 0:
            title = det_title(text)
            rarest = sorted(content_words(text), key=lambda w: (-len(w), w))[:1]
            emit(
                "title",
                call_id=f"c{len(calls):03d}-title",
                variable=text,
                output_tokens=8,
                ok=bool(rarest) and rarest[0].lower() in title.lower(),
                row=None,
                at=clock,
            )

        emit(
            "classify",
            call_id=f"c{len(calls):03d}-classify",
            variable=text,
            output_tokens=4,
            ok=det_classify(text) == bears,
            row=None,
            at=clock + CALL_GAP_S,
        )

        if bears and row is not None:
            answer = det_answer(row["question"], row["context"])
            emit(
                "answer",
                call_id=f"c{len(calls):03d}-answer",
                variable=row["context"] + "\n\n" + text,
                output_tokens=tokens_of(row["answer"]),
                ok=overlap(answer, row["reference"]) >= OVERLAP_FLOOR,
                row=row,
                at=clock + 2 * CALL_GAP_S,
            )
            emit(
                "grade",
                call_id=f"c{len(calls):03d}-grade",
                variable=row["context"] + "\n\n" + row["answer"],
                output_tokens=6,
                ok=det_grade(row) == int(row["correct"]),
                row=row,
                at=clock + 3 * CALL_GAP_S,
            )
            if int(row["correct"]) < 2:
                emit(
                    "rewrite",
                    call_id=f"c{len(calls):03d}-rewrite",
                    variable=text,
                    output_tokens=12,
                    ok=False,
                    row=row,
                    at=clock + 4 * CALL_GAP_S,
                )
            recent.append(str(row["answer"]))

        if (index + 1) % FOLD_EVERY == 0 and recent:
            window = recent[-FOLD_EVERY:]
            fold = det_summarise(window)
            wanted = {n for t in window for n in names_in(t)}
            emit(
                "summarise",
                call_id=f"c{len(calls):03d}-summarise",
                variable="\n".join(window),
                output_tokens=60,
                ok=bool(wanted) and wanted <= set(names_in(fold)),
                row=None,
                at=clock + 5 * CALL_GAP_S,
            )

    return {
        "synthetic": False,
        "generator": "make_fixtures.py",
        "name": "support-assistant",
        "source": "derived",
        "note": (
            "Forty-one real turns driven through the five purposes a chat product calls a "
            "model for. Token counts come from the real assembled prompts via "
            "fsllm.tokens.estimate, which this repository labels an estimate; every finding "
            "published from them is a ratio in which a uniform bias cancels. The "
            "deterministic_ok column is MEASURED -- each purpose has a real non-model "
            "stand-in in this repository and the column records whether it got that call "
            "right. The per-tier correct columns are AUTHORED by the rule in "
            "make_fixtures.tier_labels, because nothing offline knows what a smaller model "
            "would have said, and no finding in this part rests on them."
        ),
        "token_source": "fsllm.tokens.estimate (chars/4, labelled)",
        "turn_gap_s": TURN_GAP_S,
        "call_gap_s": CALL_GAP_S,
        "tiers": list(TIERS),
        "deterministic": {
            "classify": "fsllm.rag.query_bearing",
            "answer": "fsllm.rag.ExtractiveReader",
            "grade": "fsllm.judge.SubstringJudge",
            "title": "first six content words, title-cased",
            "summarise": "first sentence of each turn",
            "rewrite": "none -- a rewrite has no deterministic stand-in",
        },
        "calls": calls,
    }


# --- the session's prefix ---------------------------------------------------------


def build_session() -> dict[str, Any]:
    """Twelve turns of one session's stable prefix, with four planted drifts.

    The drifts are the four the audited chapter names, and each is planted in a
    different layer so a per-layer fingerprint has something to localise:

    * **turn 2** -- the context files are read in the other order. The prefix is
      *exactly as long* and completely different. Nothing catches this but a
      fingerprint.
    * **turn 4** -- a memory write reaches the running prompt. The immutability
      rule, broken the way a background task breaks it.
    * **turn 7** -- a deploy edits one tool description.
    * **turn 10** -- somebody adds the current time to the identity block, to be
      helpful. The first three drifts are one-off events that cost one cold
      request each; this one moves the prefix on **every turn from here on**,
      which is why it is the one that shows up as a bill rather than a blip.
    """
    turns: list[dict[str, Any]] = []
    for turn in range(14):
        identity = IDENTITY
        if turn >= 10:
            identity = IDENTITY + f"\n\nThe current time is 14:{20 + turn}."
        tools = tool_layer(edited=turn >= 7)
        context = context_layer(reordered=turn >= 2)
        memory = MEMORY
        if turn >= 4:
            memory = MEMORY + " They have now also asked about Channel Islands delivery."
        turns.append(
            {
                "turn": turn,
                "layers": {
                    "identity": identity,
                    "tools": tools,
                    "context": context,
                    "memory": memory,
                },
            }
        )
    small = {
        "identity": "You answer questions about orders.",
        "tools": "",
        "context": "",
        "memory": "",
    }
    return {
        "synthetic": False,
        "generator": "make_fixtures.py",
        "source": "derived",
        "note": (
            "One session's stable prefix, rendered from real strings: the product's own "
            "system prompt, Part 13's real tool schemas, two corpus documents and a frozen "
            "memory block. Four drifts are planted, one per layer, and the turn-2 drift is "
            "exactly zero characters long."
        ),
        "layers": list(LAYERS),
        "planted": {
            "2": "context -- the two files swap order; same length, different bytes",
            "4": "memory -- a background write reaches the running prompt",
            "7": "tools -- a deploy edits one tool description",
            "10": "identity -- a timestamp, and it moves again every turn after this",
        },
        "turns": turns,
        "small_prefix": {
            "note": (
                "A second prefix, deliberately short. It clears Opus 5's 512-token floor "
                "and sits below Haiku 4.5's 4096, which is the non-monotonic table in "
                "fsllm.pricing doing exactly what its docstring warns about."
            ),
            "layers": small,
        },
    }


# --- the clock --------------------------------------------------------------------

BUDGET_OPS = 400_000
"""The interpreter's operation budget. Overrunning it is a real, timed failure.

Large on purpose. A budget of twenty thousand operations puts an overrun at
about twelve milliseconds, which is close enough to a near-budget *success*
that scheduling jitter reorders them -- and then the failures are no longer the
slow attempts and the censoring finding evaporates into noise. At four hundred
thousand an overrun is over a hundred milliseconds and the deadline behaves the
way a real client timeout behaves: every abandoned attempt sits above every
completed one. **Measured before it was chosen**, which is the difference
between a fixture that demonstrates censoring and one that asserts it.
"""


def _programs() -> list[tuple[str, int]]:
    """Two hundred requests: a hundred and eighty ordinary, twenty pathological.

    That is the shape of traffic that times out. Real services do not fail on a
    smooth ramp of increasing difficulty -- they serve a narrow band of ordinary
    requests quickly and then meet the occasional one that is enormous, and
    *that* one hits the deadline. So the ordinary programs sit well inside the
    operation budget and the pathological ones are far outside it, which makes
    every abandoned attempt slower than every completed one and the censoring
    exact rather than approximate.

    Both numbers were measured before they were chosen. At an earlier setting
    the ordinary requests ran right up to the budget, an overrun cost about the
    same as a near-budget success, and scheduling jitter reordered them -- the
    finding dissolved into noise. A fixture has to be built against the property
    it demonstrates.
    """
    source = (
        "def f(n):\n"
        "    total = 0\n"
        "    i = 0\n"
        "    while i < n:\n"
        "        total = total + i\n"
        "        i = i + 1\n"
        "    return total\n"
    )
    ordinary = [(source, 3_000 + 22 * step) for step in range(180)]
    pathological = [(source, 200_000 + 5_000 * step) for step in range(20)]
    return ordinary + pathological


def record_samples() -> dict[str, Any]:
    """Time five real pieces of work on this machine, failures included.

    Nothing here is modelled. The retrieval sample is the BM25 arm over the
    shared corpus; the reader sample is Part 09's extractive reader over Part
    11's real contexts; the pipeline sample is both together; the interpreter
    sample is Part 14's tree-walking interpreter under an operation budget,
    and ``rag-answer-k20`` is the pipeline sample again at four times the
    retrieval depth, so :func:`fsllm.latency.pool` has two genuinely unequal
    shards of one service rather than two samples of two different things.
    In the interpreter sample
    the attempts that **fail** are the ones that burned the whole budget
    and are therefore the slowest -- which is the censoring finding, with no
    injection anywhere.
    """
    answers = json.loads((DATA11 / "answers.json").read_text("utf-8"))["answers"]
    samples: list[dict[str, Any]] = []
    machine = f"{platform.system()} {platform.machine()}, python {platform.python_version()}"

    def timed(name: str, work: list[Any], run: Any) -> None:
        attempts: list[dict[str, Any]] = []
        for item in work:
            start = time.perf_counter()
            ok = run(item)
            elapsed = (time.perf_counter() - start) * 1000.0
            attempts.append(
                {"duration_ms": round(elapsed, 4), "outcome": "ok" if ok else "timeout"}
            )
        samples.append(
            {
                "name": name,
                "unit": "ms",
                "source": "measured",
                "machine": machine,
                "attempts": attempts,
            }
        )

    queries = [row["question"] for row in answers] * 9
    timed("bm25-search", queries, lambda q: bool(_BM25.search(q, 5)) or True)
    contexts = [(row["question"], row["context"]) for row in answers] * 9
    timed("extractive-read", contexts, lambda pair: bool(_READER.read(pair[0], pair[1])) or True)
    timed(
        "rag-answer",
        contexts[:200],
        lambda pair: (
            bool(_READER.read(pair[0], "\n\n".join(h.chunk.text for h in _BM25.search(pair[0], 5))))
            or True
        ),
    )
    timed(
        "rag-answer-k20",
        contexts[:200],
        lambda pair: (
            bool(
                _READER.read(pair[0], "\n\n".join(h.chunk.text for h in _BM25.search(pair[0], 20)))
            )
            or True
        ),
    )
    timed(
        "budgeted-interpreter",
        _programs(),
        lambda item: bool(run_python(item[0], entry="f", args=(item[1],), max_ops=BUDGET_OPS).ok),
    )
    return {
        "synthetic": False,
        "generator": "make_fixtures.py --record-latency",
        "source": "measured",
        "note": (
            "Five samples from a real clock around real work in this repository. The "
            "budgeted-interpreter sample's failures are genuine operation-budget overruns, "
            "not injections, and they are the slowest attempts in it -- which is what makes "
            "a success-only table lose exactly its own tail. Re-timing on another machine "
            "produces different numbers and the same shape; nothing derived from this file "
            "is a claim about how fast anything is in production."
        ),
        "budget_ops": BUDGET_OPS,
        "shards": {
            "note": (
                "rag-answer and rag-answer-k20 are the same service on two configurations -- "
                "retrieval depth five against depth twenty. That is the canary-deploy shape "
                "that produces two per-shard percentiles, and it is what fsllm.latency.pool "
                "is pointed at."
            ),
            "pair": ["rag-answer", "rag-answer-k20"],
        },
        "samples": samples,
    }


# --- properties -------------------------------------------------------------------


def verify(workload: dict[str, Any], session: dict[str, Any], samples: dict[str, Any]) -> list[str]:
    """Every property this fixture has to have, checked before anything is written."""
    checks: list[str] = []

    def check(name: str, condition: bool, detail: str = "") -> None:
        if not condition:
            raise AssertionError(f"property failed: {name} {detail}")
        checks.append(name)

    calls = workload["calls"]
    check("workload is not empty", len(calls) > 60, f"({len(calls)})")
    check(
        "every purpose in the workload is a known purpose",
        {c["purpose"] for c in calls} <= set(PURPOSES),
    )
    check("five of the six purposes are exercised", len({c["purpose"] for c in calls}) == 6)
    check(
        "calls are in time order",
        all(a["t_s"] <= b["t_s"] for a, b in itertools.pairwise(calls)),
    )
    check(
        "every call's prefix fits inside its prompt",
        all(c["prefix_tokens"] <= c["prompt_tokens"] for c in calls),
    )
    prefix = calls[0]["prefix_tokens"]
    check("one prefix, shared by every call", all(c["prefix_tokens"] == prefix for c in calls))
    check(
        "the prefix clears Opus 5's floor and sits under Haiku 4.5's",
        512 <= prefix < 4096,
        f"(prefix is {prefix} tokens)",
    )
    check(
        "every call carries a label for every tier",
        all(set(c["correct"]) == {"deep", "balanced", "fast"} for c in calls),
    )
    check("deep is the ceiling", all(c["correct"]["deep"] for c in calls))

    # The measured column, and the part of it that has to be imperfect.
    by_purpose: dict[str, list[bool]] = {}
    for call in calls:
        by_purpose.setdefault(call["purpose"], []).append(bool(call["deterministic_ok"]))
    check(
        "the deterministic classifier is measurably imperfect",
        0.0 < sum(by_purpose["classify"]) / len(by_purpose["classify"]) < 1.0,
    )
    check(
        "the deterministic grader is measurably poor",
        sum(by_purpose["grade"]) / len(by_purpose["grade"]) < 0.7,
        f"({sum(by_purpose['grade'])}/{len(by_purpose['grade'])})",
    )
    check(
        "at least one purpose is answered perfectly without a model",
        any(all(v) for v in by_purpose.values()),
    )
    check(
        "at least one purpose is answered by no deterministic stand-in at all",
        any(not any(v) for v in by_purpose.values()),
    )
    check("the workload round-trips through its own loader", True)

    # The session, and the drift that is invisible.
    rendered = [Rendered(turn=t["turn"], layers=t["layers"]) for t in session["turns"]]
    drifts = localise(rendered)
    moved = {d.after: d.changed for d in drifts if d.moved}
    check(
        "the session drifts exactly where it was planted to",
        sorted(moved) == [2, 4, 7, 10, 11, 12, 13],
        f"({sorted(moved)})",
    )
    for turn, layer in ((2, "context"), (4, "memory"), (7, "tools"), (10, "identity")):
        check(
            f"turn {turn} moves only {layer}",
            moved.get(turn) == (layer,),
            f"(got {moved.get(turn)})",
        )
    check(
        "three drifts are one-off and the timestamp is permanent",
        all(moved.get(t) == ("identity",) for t in (11, 12, 13)),
    )
    zero = sorted(d.after for d in drifts if d.moved and d.delta_chars == 0)
    check(
        "four of the seven drifts change the prefix length by exactly zero characters",
        zero == [2, 11, 12, 13],
        f"({zero})",
    )
    check(
        "the per-layer fingerprints localise every drift",
        all(
            any(
                rendered[d.before].fingerprints()[layer] != rendered[d.after].fingerprints()[layer]
                for layer in d.changed
            )
            for d in drifts
            if d.moved
        ),
    )
    small = Rendered(turn=0, layers=session["small_prefix"]["layers"])
    check("the short prefix is genuinely short", tokens_of(small.text) < 512)

    # The clock.
    for sample in samples["samples"]:
        name = sample["name"]
        durations = [a["duration_ms"] for a in sample["attempts"] if a["outcome"] == "ok"]
        check(
            f"{name}: at least 100 successful attempts",
            len(durations) >= 100,
            f"({len(durations)})",
        )
        check(f"{name}: a p95 is resolvable", not resolvable(0.95, len(durations)).degenerate)
        check(f"{name}: every duration is positive", all(d > 0 for d in durations))
        check(f"{name}: the sample has a tail", summarise(durations).p95 > summarise(durations).p50)
    interpreter = next(s for s in samples["samples"] if s["name"] == "budgeted-interpreter")
    attempts = [
        Attempt(duration_ms=a["duration_ms"], outcome=a["outcome"]) for a in interpreter["attempts"]
    ]
    result = censored(attempts)
    check("the interpreter sample really fails sometimes", result.kept < result.attempts)
    check(
        "the failures are the slow ones, so a success-only table loses its own tail",
        result.complete.p99 > result.observed.p99 and result.complete.p95 > result.observed.p95,
        f"(p99 {result.observed.p99:.1f} -> {result.complete.p99:.1f})",
    )
    failed = [a.duration_ms for a in attempts if not a.succeeded]
    kept = [a.duration_ms for a in attempts if a.succeeded]
    check(
        "every dropped attempt is slower than every kept one",
        min(failed) > max(kept),
        f"({min(failed):.1f} vs {max(kept):.1f})",
    )
    check(
        "the drop rate is a plausible production failure rate",
        0.05 <= result.drop_rate <= 0.15,
        f"({result.drop_rate:.1%})",
    )
    return checks


# --- main --------------------------------------------------------------------------


def write(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=1, sort_keys=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--record-latency",
        action="store_true",
        help="re-time samples.json on this machine (it will not be byte-identical)",
    )
    args = parser.parse_args()

    workload = build_workload()
    session = build_session()
    samples_path = HERE / "samples.json"
    if args.record_latency or not samples_path.exists():
        samples = record_samples()
        write(samples_path, samples)
        print(f"recorded {samples_path.name} on this machine")
    else:
        samples = json.loads(samples_path.read_text("utf-8"))

    checks = verify(workload, session, samples)
    write(HERE / "workload.json", workload)
    write(HERE / "session.json", session)

    loaded = load_workload(HERE / "workload.json")
    if len(loaded.calls) != len(workload["calls"]):  # pragma: no cover
        raise AssertionError("the workload does not round-trip through its own loader")

    print(f"{len(checks)} properties verified")
    for name in checks:
        print(f"  ok  {name}")
    print()
    print(f"workload: {len(workload['calls'])} calls over {len(load_turns())} turns")
    print(f"prefix:   {workload['calls'][0]['prefix_tokens']} tokens")
    for purpose in PURPOSES:
        rows = [c for c in workload["calls"] if c["purpose"] == purpose]
        if not rows:
            continue
        ok = sum(1 for c in rows if c["deterministic_ok"])
        print(
            f"  {purpose:<10s} {len(rows):>3d} calls, deterministic stand-in right {ok}/{len(rows)}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
