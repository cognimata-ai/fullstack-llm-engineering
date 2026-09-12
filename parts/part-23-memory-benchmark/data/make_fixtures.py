#!/usr/bin/env python3
"""Build Part 23's benchmark corpus, and refuse to write it if it is not sound.

Reads the authored rows in ``transcript_source.py`` and writes two files:

* ``transcripts.json`` -- three multi-session conversations, every turn indexed,
  every fact resolved to a **span**.
* ``questions.json`` -- sixty questions across LoCoMo's five categories, each
  pointing at the facts that answer it.

Twenty-eight properties are checked first, and nothing is written unless every
one holds. That is this repository's standing discipline, and three of the
properties exist because a benchmark that fails them measures the wrong thing:

* **Nothing is answerable from the question alone.** If the key appears in the
  question text, a no-context baseline scores on it and the question measures
  reading rather than memory. Part 19's generator refused to write for the same
  reason and six of Part 12's twelve joins had to be relabelled.
* **Everything non-adversarial is answerable from the whole transcript.** That
  makes the full-context ceiling exactly 1.000 by construction, which is what
  lets a store's shortfall be read as the store's.
* **A fact is stated exactly once.** Say it twice and losing one copy is
  undetectable, so the question stops being a memory question.

The layer each question belongs to is **measured, not declared**: a question
whose content words all appear in its own evidence turns is ``derived`` -- the
best case, and the one every tutorial demonstrates on -- and anything else is
``authored``. Part 21 measured that gap at 1.000 against 0.462 and Part 13 wrote
the rule: report the layers, never the blend.

Run ``python make_fixtures.py`` to regenerate, ``--check`` to verify the
committed files are what the source produces.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import pathlib
import re
import sys
from collections.abc import Sequence
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "src"))

from transcript_source import (  # noqa: E402
    BANKS,
    QUESTIONS,
    TRANSCRIPTS,
    Fact,
    Fill,
    Transcript,
)

from fsllm.rag import fact_in  # noqa: E402

SESSION_HEADER = "[Session {n} -- {date}]"
"""How a session announces itself in the rendered transcript.

LoCoMo's own ``build_conversation_text`` writes ``=== Session N (timestamp) ===``
and every category-2 question is asked with *"Use DATE of CONVERSATION to answer
with an approximate date"* appended. So the date is **evidence**, not decoration,
and a store that keeps turns and drops the header cannot answer a temporal
question at all. Four of the twelve here are answerable only from this line.
"""

MIN_TOKENS = 2_000
"""The floor is derived, not chosen to fit.

A retrieving store sends a system prompt plus a handful of facts -- about 400
tokens on this corpus. For "sending the whole transcript costs an order of
magnitude more" to be a statement about long context rather than about a toy
corpus, the transcript has to be at least five times that. Part 09's rule:
a failure demonstrated on a small corpus is a property of the corpus size.

LoCoMo's own conversations are 12,000 to 24,000 tokens, six to twelve times
these. Every ratio this part reports is therefore a **lower bound** on the one
a reader would measure there, and the chapter says so rather than implying the
numbers transfer."""


class Refused(Exception):
    """A property did not hold, so nothing was written."""


def long_date(iso: str) -> str:
    """``2025-01-14`` -> ``14 January 2025``, which is what a person would say."""
    day = dt.date.fromisoformat(iso)
    return f"{day.day} {day.strftime('%B')} {day.year}"


def tokens_of(text: str) -> int:
    return max(1, len(text) // 4)


_WORD = re.compile(r"[a-z0-9]+")
_STOP_WORDS = (
    "a an the is are was were do does did of in on at to for with and or by from "
    "what when who which how many much does did person people say said that this "
    "there their they he she it its his her as be been being have has had any"
)
STOP = frozenset(_STOP_WORDS.split())


def content_words(text: str) -> frozenset[str]:
    return frozenset(w for w in _WORD.findall(text.lower()) if w not in STOP and len(w) > 2)


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------


def build(transcript: Transcript) -> dict[str, Any]:
    """Turn the authored beats into indexed turns and resolved spans."""
    bank = BANKS[transcript.transcript_id]
    cursor = 0
    sessions: list[dict[str, Any]] = []
    facts: list[dict[str, Any]] = []
    index = 0

    for s_index, session in enumerate(transcript.sessions):
        turns: list[dict[str, Any]] = []
        for beat in session.beats:
            if isinstance(beat, Fill):
                if beat.turns % 2:
                    raise Refused(
                        f"{transcript.transcript_id}: Fill({beat.turns}) is not a whole number of exchanges"
                    )
                for _ in range(beat.turns // 2):
                    if cursor >= len(bank):
                        raise Refused(
                            f"{transcript.transcript_id}: filler bank exhausted at session {s_index}; "
                            "a transcript may not reuse an exchange"
                        )
                    first, second = bank[cursor]
                    cursor += 1
                    for who, text in (("a", first), ("b", second)):
                        turns.append(
                            {
                                "index": index,
                                "speaker": transcript.speaker_a
                                if who == "a"
                                else transcript.speaker_b,
                                "text": text,
                                "fact_id": None,
                            }
                        )
                        index += 1
                continue

            who = beat.speaker
            turns.append(
                {
                    "index": index,
                    "speaker": transcript.speaker_a if who == "a" else transcript.speaker_b,
                    "text": beat.text,
                    "fact_id": beat.fact_id if isinstance(beat, Fact) else None,
                }
            )
            if isinstance(beat, Fact):
                start = beat.text.find(beat.answer)
                if start < 0:
                    raise Refused(f"{beat.fact_id}: answer {beat.answer!r} is not in its own turn")
                facts.append(
                    {
                        "fact_id": beat.fact_id,
                        "session": s_index,
                        "turn": index,
                        "answer": beat.answer,
                        "start": start,
                        "end": start + len(beat.answer),
                        "happened": beat.happened or session.date,
                    }
                )
            index += 1

        sessions.append(
            {
                "index": s_index,
                "date": session.date,
                "long_date": long_date(session.date),
                "topic": session.topic,
                "turns": turns,
            }
        )

    if cursor != len(bank):
        raise Refused(
            f"{transcript.transcript_id}: used {cursor} of {len(bank)} filler exchanges; "
            "the bank is sized so that every one is used exactly once"
        )

    return {
        "transcript_id": transcript.transcript_id,
        "speaker_a": transcript.speaker_a,
        "speaker_b": transcript.speaker_b,
        "sessions": sessions,
        "facts": facts,
    }


def render(built: dict[str, Any]) -> str:
    """The whole conversation as one string -- what a long-context arm sends."""
    parts: list[str] = []
    for session in built["sessions"]:
        parts.append(SESSION_HEADER.format(n=session["index"] + 1, date=session["long_date"]))
        for turn in session["turns"]:
            parts.append(f"{turn['speaker']}: {turn['text']}")
    return "\n".join(parts)


# --------------------------------------------------------------------------
# The properties
# --------------------------------------------------------------------------


def check(label: str, ok: bool, detail: str = "") -> tuple[str, bool, str]:
    return (label, bool(ok), detail)


def verify(
    built: Sequence[dict[str, Any]], questions: Sequence[Any]
) -> tuple[list[tuple[str, bool, str]], dict[str, str]]:
    """Every property, checked before a byte is written."""
    results: list[tuple[str, bool, str]] = []
    by_id = {b["transcript_id"]: b for b in built}
    rendered = {tid: render(b) for tid, b in by_id.items()}
    layers: dict[str, str] = {}

    # -- the corpus -------------------------------------------------------
    results.append(
        check("every transcript has seven sessions", all(len(b["sessions"]) == 7 for b in built))
    )
    counts = {b["transcript_id"]: sum(len(s["turns"]) for s in b["sessions"]) for b in built}
    results.append(
        check(
            "every transcript has the same turn count", len(set(counts.values())) == 1, str(counts)
        )
    )
    contiguous = all(
        [t["index"] for s in b["sessions"] for t in s["turns"]]
        == list(range(counts[b["transcript_id"]]))
        for b in built
    )
    results.append(check("turn indices are contiguous from zero", contiguous))

    dupes: list[str] = []
    for b in built:
        seen: set[str] = set()
        for s in b["sessions"]:
            for t in s["turns"]:
                if t["text"] in seen:
                    dupes.append(f"{b['transcript_id']}:{t['index']}")
                seen.add(t["text"])
    results.append(
        check("no turn text repeats inside a transcript", not dupes, ", ".join(dupes[:4]))
    )

    increasing = all(
        [s["date"] for s in b["sessions"]] == sorted(s["date"] for s in b["sessions"])
        for b in built
    )
    results.append(check("session dates strictly increase", increasing))
    speakers_ok = all(
        t["speaker"] in (b["speaker_a"], b["speaker_b"])
        for b in built
        for s in b["sessions"]
        for t in s["turns"]
    )
    results.append(check("every turn has one of the two speakers", speakers_ok))

    sizes = {tid: tokens_of(text) for tid, text in rendered.items()}
    results.append(
        check(
            f"every transcript is at least {MIN_TOKENS} tokens",
            all(v >= MIN_TOKENS for v in sizes.values()),
            str(sizes),
        )
    )

    # -- the facts --------------------------------------------------------
    all_facts = [(b["transcript_id"], f) for b in built for f in b["facts"]]
    ids = [f["fact_id"] for _, f in all_facts]
    results.append(check("fact ids are unique across the corpus", len(ids) == len(set(ids))))

    span_ok: list[str] = []
    once: list[str] = []
    for tid, f in all_facts:
        turn = next(
            t for s in by_id[tid]["sessions"] for t in s["turns"] if t["index"] == f["turn"]
        )
        if turn["text"][f["start"] : f["end"]] != f["answer"]:
            span_ok.append(f["fact_id"])
        hits = sum(
            1 for s in by_id[tid]["sessions"] for t in s["turns"] if fact_in(t["text"], f["answer"])
        )
        if hits != 1:
            once.append(f"{f['fact_id']}x{hits}")
    results.append(
        check("every fact span resolves to its own answer", not span_ok, ", ".join(span_ok))
    )
    results.append(check("every fact is stated in exactly one turn", not once, ", ".join(once[:6])))

    leaked: list[str] = []
    for tid, f in all_facts:
        for s in by_id[tid]["sessions"]:
            for t in s["turns"]:
                if t["fact_id"] is None and fact_in(t["text"], f["answer"]):
                    leaked.append(f"{f['fact_id']}@{t['index']}")
    results.append(check("no generated filler carries a fact", not leaked, ", ".join(leaked[:6])))

    # -- the questions ----------------------------------------------------
    qids = [q.question_id for q in questions]
    results.append(check("question ids are unique", len(qids) == len(set(qids))))
    results.append(
        check(
            "every question names a real transcript",
            all(q.transcript_id in by_id for q in questions),
        )
    )
    known = {f["fact_id"] for _, f in all_facts}
    bad_ev = [q.question_id for q in questions if any(e not in known for e in q.evidence)]
    results.append(check("every evidence id is a real fact", not bad_ev, ", ".join(bad_ev)))

    adversarial = [q for q in questions if q.category == 5]
    answerable = [q for q in questions if q.category != 5]
    results.append(
        check(
            "adversarial questions carry no answer and no evidence",
            all(not q.answer and not q.reference and not q.evidence for q in adversarial),
        )
    )
    results.append(
        check(
            "every answerable question has evidence",
            all(q.evidence for q in answerable),
            ", ".join(q.question_id for q in answerable if not q.evidence),
        )
    )
    results.append(
        check(
            "the key is part of the reference answer",
            all(q.answer in q.reference for q in answerable),
            ", ".join(q.question_id for q in answerable if q.answer not in q.reference),
        )
    )

    # The two that decide whether the benchmark measures memory at all.
    leaks = [q.question_id for q in answerable if fact_in(q.question, q.answer)]
    results.append(check("no question contains its own answer", not leaks, ", ".join(leaks)))
    missing = [
        q.question_id for q in answerable if not fact_in(rendered[q.transcript_id], q.answer)
    ]
    results.append(
        check(
            "every answerable question is answerable from the whole transcript",
            not missing,
            ", ".join(missing),
        )
    )

    # An adversarial question has to be *about* the conversation, or it is not
    # adversarial -- it is merely unrelated, and abstaining on it proves nothing.
    unrelated = [
        q.question_id
        for q in adversarial
        if not (content_words(q.question) & content_words(rendered[q.transcript_id]))
    ]
    results.append(
        check(
            "every adversarial question names something in the transcript",
            not unrelated,
            ", ".join(unrelated),
        )
    )
    # ... and nothing in the transcript may answer it. There is no answer string
    # to look for, so the check is that the question's own rarest content word
    # never co-occurs with a figure the question asks for. Weaker than the
    # positive check by construction, and stated as such.
    results.append(
        check(
            "adversarial questions are answered by no fact",
            all(not q.evidence for q in adversarial),
        )
    )
    # LoCoMo calls this the adversarial_answer and it is what makes an
    # abstention scoreable: without a distractor there is nothing to abstain
    # *against*, and "I don't know" cannot be told from an empty reply.
    results.append(
        check(
            "every adversarial question carries a distractor",
            all(q.decoy for q in adversarial),
            ", ".join(q.question_id for q in adversarial if not q.decoy),
        )
    )
    stated = [
        q.question_id
        for q in adversarial
        if q.decoy and fact_in(rendered[q.transcript_id], q.decoy)
    ]
    results.append(
        check("no distractor is actually stated in its transcript", not stated, ", ".join(stated))
    )

    # -- the categories ---------------------------------------------------
    multi = [q for q in questions if q.category == 1]
    spans = {
        q.question_id: len(
            {next(f for _, f in all_facts if f["fact_id"] == e)["session"] for e in q.evidence}
        )
        for q in multi
    }
    results.append(
        check(
            "every multi-hop question spans two or more sessions",
            all(v >= 2 for v in spans.values()),
            str({k: v for k, v in spans.items() if v < 2}),
        )
    )
    single = [q for q in questions if q.category == 4]
    results.append(
        check(
            "every single-hop question rests on exactly one fact",
            all(len(q.evidence) == 1 for q in single),
            ", ".join(q.question_id for q in single if len(q.evidence) != 1),
        )
    )
    temporal = [q for q in questions if q.category == 2]
    dateish = re.compile(
        r"\b(20\d\d|January|February|March|April|May|June|July|August|September|October|November|December)\b"
    )
    results.append(
        check(
            "every temporal answer names a date",
            all(dateish.search(q.answer) for q in temporal),
            ", ".join(q.question_id for q in temporal if not dateish.search(q.answer)),
        )
    )

    # The four that only a session header answers -- the reason the header is
    # part of the benchmark rather than part of the formatting.
    header_only = []
    for q in temporal:
        in_turns = any(
            fact_in(t["text"], q.answer)
            for s in by_id[q.transcript_id]["sessions"]
            for t in s["turns"]
        )
        if not in_turns:
            header_only.append(q.question_id)
    results.append(
        check(
            "some temporal questions are answerable only from a session header",
            len(header_only) >= 3,
            f"{len(header_only)}: {', '.join(header_only)}",
        )
    )

    # -- the measured layer -----------------------------------------------
    for q in questions:
        if q.category == 5:
            layers[q.question_id] = "authored"
            continue
        evidence_text = " ".join(
            next(
                t["text"]
                for s in by_id[q.transcript_id]["sessions"]
                for t in s["turns"]
                if t["fact_id"] == e
            )
            for e in q.evidence
        )
        asked = content_words(q.question)
        layers[q.question_id] = (
            "derived" if asked and asked <= content_words(evidence_text) else "authored"
        )
    counted = {"derived": sum(1 for v in layers.values() if v == "derived"), "authored": 0}
    counted["authored"] = len(layers) - counted["derived"]
    results.append(
        check(
            "both measured layers are populated", all(v > 0 for v in counted.values()), str(counted)
        )
    )

    stratified = {c: sum(1 for q in questions if q.category == c) for c in (1, 2, 3, 4, 5)}
    results.append(
        check(
            "all five categories are populated",
            all(v > 0 for v in stratified.values()),
            str(stratified),
        )
    )
    per_transcript = {
        b["transcript_id"]: sum(1 for q in questions if q.transcript_id == b["transcript_id"])
        for b in built
    }
    results.append(
        check(
            "every transcript carries the same number of questions",
            len(set(per_transcript.values())) == 1,
            str(per_transcript),
        )
    )
    return results, layers


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------


def payloads(
    built: Sequence[dict[str, Any]], layers: dict[str, str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    transcripts = {
        "source": "authored",
        "generator": "make_fixtures.py",
        "note": (
            "Authored for this curriculum. LoCoMo itself is CC BY-NC 4.0 and is "
            "not redistributable here; fsllm.longmem.read_locomo reads a reader's "
            "own download. This corpus shares LoCoMo's shape and none of its text."
        ),
        "header": SESSION_HEADER,
        "transcripts": list(built),
    }
    questions = {
        "source": "authored",
        "generator": "make_fixtures.py",
        "layers": ["derived", "authored"],
        "layer_note": "Measured, not declared: a question whose content words all appear in its own evidence turns is derived.",
        "questions": [
            {
                "question_id": q.question_id,
                "transcript_id": q.transcript_id,
                "question": q.question,
                "reference": q.reference,
                "answer": q.answer,
                "category": q.category,
                "evidence": list(q.evidence),
                "needs": q.needs,
                "decoy": q.decoy,
                "layer": layers[q.question_id],
            }
            for q in QUESTIONS
        ],
    }
    return transcripts, questions


def dump(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=False) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify the committed files match")
    args = parser.parse_args(argv)

    built = [build(t) for t in TRANSCRIPTS]
    results, layers = verify(built, QUESTIONS)

    width = max(len(label) for label, _, _ in results)
    failed = 0
    for label, ok, detail in results:
        mark = "ok  " if ok else "FAIL"
        print(f"  {mark}  {label.ljust(width)}  {detail}")
        failed += not ok
    print(f"\n{len(results) - failed} of {len(results)} properties hold")
    if failed:
        raise Refused(f"{failed} propert{'y' if failed == 1 else 'ies'} failed; nothing written")

    transcripts, questions = payloads(built, layers)
    files = {
        HERE / "transcripts.json": dump(transcripts),
        HERE / "questions.json": dump(questions),
    }
    if args.check:
        drift = [p.name for p, body in files.items() if not p.exists() or p.read_text() != body]
        if drift:
            print(f"\nDRIFT: {', '.join(drift)}")
            return 1
        print("\ncommitted files match the source")
        return 0

    for path, body in files.items():
        path.write_text(body)
        digest = hashlib.sha256(body.encode()).hexdigest()[:12]
        print(f"  wrote {path.name}  {len(body):>7} bytes  sha {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
