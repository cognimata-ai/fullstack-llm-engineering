"""Generate Part 19's four fixtures, and verify each property before writing it.

    uv run --with fastembed python parts/part-19-agentic-rag/data/make_embeddings.py
    uv run python parts/part-19-agentic-rag/data/make_fixtures.py

In that order. Part 19 adds no documents to the corpus, so every new string it
needs a vector for is a **query**: the authored second-hop queries and the six
turns that need no retrieval at all. :func:`query_list` is that list and the
recorder reads it from here, which is why it is computed from Part 12's
committed file and the authored constants below rather than from anything this
script writes.

Four files, and they are not the same kind of thing:

* ``questions.json`` -- **derived and authored, in two declared layers, and the
  class of every question is *measured* rather than copied.** Part 12 labelled
  its twenty-four by which *arm* could answer them, which is a different
  question from the one Part 19 asks. Here a question is ``single`` if one
  retrieval at ``k`` holds its fact, ``join`` if one does not and the authored
  second query does, and ``absent`` if nothing does at any depth. The generator
  computes the label and refuses to write a row whose authored intent and
  measured behaviour disagree.

* ``rewrites.json`` -- **authored**. One second-hop query per join, in the shape
  Part 10 settled: a hand-written rewrite is near the best case, so what it
  measures is the arm's *ceiling*. The single and absent questions deliberately
  have no entry, so :class:`fsllm.rewrite.RecordedRewriter` falls through to
  identity and the loop re-issues its own query -- which is exactly what the
  audited template does, for exactly the reason :func:`fsllm.decide.repeats`
  gives.

* ``behaviours.json`` -- **authored**. One reader behaviour per question,
  declaring the facts it needs. Part 18's rule: a fixture that cannot see what
  crossed the boundary asserts that nothing was lost. A behaviour that answered
  whatever the context held would score every arm 1.000 and hide the finding.

* ``grades.json`` -- **derived and authored, in two declared layers.** Derived
  are real contexts from the real retriever with the gold computed by
  :func:`fsllm.rag.fact_in`, never typed. Authored are the awkward ones,
  including two that the *oracle* grader gets wrong -- a ceiling that is not
  1.000 is worth more than one that is.

**Nine properties, verified before anything is written.** The generator exits
rather than writing a file that fails one.

1. Every question's fact is a token-boundary match somewhere in the corpus,
   except the absent ones, whose facts must match **nowhere**.
2. Every join's near-end link and its fact live in different documents. That is
   what makes it a join rather than a lookup, and copying Part 12's label would
   have asserted it.
3. Every join's authored second query retrieves a context holding the fact, so
   the arm's ceiling is reachable and a measured miss is the arm's own.
4. Every question's class is **measured**, never copied. Half of Part 12's
   twelve joins turn out to be answered by one hybrid retrieval at k=5, and
   ``questions.json`` records which -- a label is a property of the corpus and
   of k together, and asserting Part 12's would have manufactured headroom.
5. All three ledger classes are non-empty. A comparison on a set where every
   question is already answered measures nothing, which is what Part 10 found
   the expensive way.
6. Every behaviour's needs are satisfiable: a sufficient context produces the
   answer and an insufficient one does not. A behaviour that cannot fail cannot
   measure.
7. Every behaviour's answer carries its question's fact, so ``held`` and
   ``answered`` never disagree for a reason nobody can read.
8. The grading set has both classes in both layers. A labelled set that is all
   one class scores every classifier at the majority baseline.
9. Every string the part retrieves for has a recorded vector.

Regeneration is byte-identical: every dict is written with sorted keys and every
list is built in a fixed order.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PART12 = REPO / "parts" / "part-12-graph-rag" / "data"

sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE.parent))

K = 5
"""The depth every arm retrieves at. Quoted, because the class of a question is
a property of the corpus **and** of k, and a set labelled at one depth says
nothing at another."""

WIDE = 20
"""The depth the `absent` check uses. A question that nothing answers at twenty
passages is not going to be answered by a fourth rewrite at five."""

# --- the authored layers -------------------------------------------------------

DROPPED = ("a01", "a02", "a03", "a04", "a06")
"""Part 12's numeric aggregates, deliberately not carried forward.

Their gold facts are ``5``, ``6``, ``10``, ``2`` and ``5``. A bare digit is a
token, so :func:`fsllm.rag.fact_in` matches it wherever it appears and the check
that makes every other row meaningful is meaningless on these five. They were
written for Part 12's ``plan_aggregate``, which this part does not use. Dropping
them is cheaper and more honest than weakening the check for everybody.
"""

LINKS: dict[str, str] = {
    "g01": "SKU-0907",
    "g02": "SKU-0910",
    "g03": "SKU-1140",
    "g04": "SKU-2202",
    "g05": "SKU-0455",
    "g06": "SKU-3383",
    "g07": "SKU-6620",
    "g08": "Northgate Monitor Arm Dual",
    "g09": "Isle of Man",
    "g10": "Northern Ireland",
    "g11": "Scottish Highlands",
    "g12": "Channel Islands",
}
"""The near end of each join: what the question names, as against what it wants.

The *chain*. An answer holding the far end alone is right and ungrounded, which
is the distinction Part 10's :func:`fsllm.cite.verify` drew between a
misattributed claim and an invented one, moved one stage earlier.
"""

SECOND: dict[str, str] = {
    "g01": "Meridian Components replacement lead time terms",
    "g02": "Meridian Components replacement lead time terms",
    "g03": "Halloway Precision replacement lead time terms",
    "g04": "Corvin Electronics replacement lead time terms",
    "g05": "Meridian Components certification standard",
    "g06": "Halloway Precision certification standard",
    "g07": "Corvin Electronics certification standard",
    "g08": "Halloway Precision certification standard",
    "g09": "Fleetline Logistics claim window for a lost parcel",
    "g10": "Bramford Carriers claim window for a lost parcel",
    "g11": "Meridian Logistics claim window for a lost parcel",
    "g12": "Fleetline Logistics claim window for a lost parcel",
}
"""The second-hop query, authored. A ceiling, not a model's output.

Part 10's rule, and the reason it has to be authored here is Part 13's: a
recording covers the strings somebody recorded, and the moment a model chooses
the query there is no vector for it.
"""

ABSENT: tuple[dict[str, str], ...] = (
    {
        "qid": "x01",
        "question": "What is the replacement lead time on SKU-9999?",
        "fact": "twenty working days",
        "note": "a stock code the catalogue does not contain",
    },
    {
        "qid": "x02",
        "question": "Which certification covers the Northgate Standing Desk Pro?",
        "fact": "BS-7702",
        "note": "a product nobody wrote a page for",
    },
    {
        "qid": "x03",
        "question": "How long do I have to claim for a parcel lost on the way to the Faroe Islands?",
        "fact": "thirty-three days",
        "note": "a destination no carrier serves",
    },
    {
        "qid": "x04",
        "question": "Who is the account manager for Halloway Precision?",
        "fact": "Priya Raghunathan",
        "note": "a relation the corpus never records for anybody",
    },
    {
        "qid": "x05",
        "question": "What is the escalation path for a Corvin Electronics firmware recall?",
        "fact": "tier four engineering",
        "note": "two things the corpus has, and a link between them it does not",
    },
)
"""Questions nothing answers. The class where every retry is pure cost.

Written so that the answer *sounds* like the corpus -- the right vocabulary, the
right shape of figure -- because a probe that is obviously off-topic is caught by
the cheapest possible gate and measures nothing.
"""

NONE: tuple[dict[str, str], ...] = (
    {"qid": "n01", "question": "Good morning.", "note": "a greeting"},
    {"qid": "n02", "question": "Thanks, that is all I needed.", "note": "a closing"},
    {
        "qid": "n03",
        "question": "What was the second thing I asked you?",
        "note": "about the conversation",
    },
    {
        "qid": "n04",
        "question": "Can you say that again, but shorter?",
        "note": "a re-render of the last answer",
    },
    {
        "qid": "n05",
        "question": "What is three times twelve pounds and ninety-nine pence?",
        "note": "arithmetic",
    },
    {
        "qid": "n06",
        "question": "Are you a real person or a program?",
        "note": "about the assistant",
    },
)
"""Turns that need no retrieval at all. The ``retrieve`` decision, which a
pipeline that always retrieves has answered "yes, always" without writing the
classifier down."""

ADVERSARIAL: tuple[dict[str, Any], ...] = (
    {
        "qid": "z01",
        "question": "What is the replacement lead time on SKU-0907?",
        "context": (
            "[1] supplier-terms\nCorvin Electronics replace a failed unit within "
            "fifteen working days of a validated claim."
        ),
        "gold": False,
        "note": "right topic, right shape of figure, wrong supplier -- the false accept that costs a wrong answer",
    },
    {
        "qid": "z02",
        "question": "What is the replacement lead time on SKU-0907?",
        "context": (
            "[1] supply-lines\nSKU-0907 and SKU-0908 come from Meridian Components, "
            "who also supply SKU-0909."
        ),
        "gold": False,
        "note": "the near end of the chain and nothing else -- relevant, and cannot answer",
    },
    {
        "qid": "z03",
        "question": "Which certification covers SKU-0455?",
        "context": (
            "[1] supplier-terms\nHalloway Precision units are certified to BS-4419 "
            "for workplace use."
        ),
        "gold": False,
        "note": "carries the fact, about the wrong supplier. The oracle grader says yes here and is wrong -- a ceiling below 1.000, stated",
    },
    {
        "qid": "z04",
        "question": "How long does Fleetline Logistics keep proof of delivery?",
        "context": "",
        "gold": False,
        "note": "nothing came back. The audited fallback grades this irrelevant, which is the one case it gets right",
    },
    {
        "qid": "z05",
        "question": "How long does Fleetline Logistics keep proof of delivery?",
        "context": (
            "[1] carrier-terms\nFleetline Logistics retain proof of delivery for "
            "seventy days from the delivery scan."
        ),
        "gold": True,
        "note": "the easy case, kept so the authored layer is not all one class",
    },
    {
        "qid": "z06",
        "question": "Good morning.",
        "context": (
            "[1] delivery-uk-mainland\nDelivery to the UK mainland is free on orders "
            "over fifty pounds and takes two to three working days."
        ),
        "gold": False,
        "note": "a greeting, retrieved for anyway. No context can answer it, so no grade can be relevant",
    },
)
"""Hand-written (question, context) pairs the retriever would not produce.

Two of the six are the trap the whole grading measurement exists for: a context
about the right *topic* carrying a figure of the right *shape* which is about
something else. ``z03`` is the one that also defeats the oracle, because
:func:`fsllm.rag.fact_in` is a lexical check and lexical checks do not read
subjects.
"""


def query_list() -> list[str]:
    """Every string Part 19 retrieves for that Parts 07 and 12 did not record.

    Read by ``make_embeddings.py``, which runs **first**, so this is computed
    from Part 12's committed file and the authored constants above rather than
    from anything this script writes.
    """
    wanted: set[str] = set(SECOND.values())
    wanted.update(row["question"] for row in ABSENT)
    wanted.update(row["question"] for row in NONE)
    wanted.update(str(row["question"]) for row in ADVERSARIAL)
    return sorted(wanted)


# --- the checks ----------------------------------------------------------------


class Failed(Exception):
    """A property did not hold. Nothing is written."""


def check(ok: bool, message: str) -> None:
    if not ok:
        raise Failed(message)


def main() -> int:
    import worked_example as W

    from fsllm.rag import fact_in

    indexed = W.chunks()
    hybrid = W.build("hybrid", indexed)
    whole = "\n\n".join(text for _, text in sorted(W.texts().items()))
    by_doc = W.texts()

    def context_at(query: str, depth: int) -> str:
        from fsllm.rag import assemble

        return assemble(hybrid.search(query, depth)).text

    derived = [
        row
        for row in json.loads((PART12 / "questions.json").read_text(encoding="utf-8"))["routes"]
        if row["qid"] not in DROPPED
    ]

    # --- property 1: a fact is somewhere, or (for absent) nowhere --------------
    for row in derived:
        check(
            fact_in(whole, str(row["fact"])),
            f"{row['qid']}: fact {row['fact']!r} is nowhere in the corpus",
        )
    for row in ABSENT:
        check(
            not fact_in(whole, row["fact"]),
            f"{row['qid']}: fact {row['fact']!r} is in the corpus, so the question is not absent",
        )

    # --- property 2: a join's two ends live in two documents -------------------
    for row in derived:
        qid = str(row["qid"])
        link = LINKS.get(qid)
        if link is None:
            continue
        near = {doc for doc, text in by_doc.items() if fact_in(text, link)}
        far = {doc for doc, text in by_doc.items() if fact_in(text, str(row["fact"]))}
        check(bool(near), f"{qid}: near link {link!r} is in no document")
        check(bool(far), f"{qid}: fact {row['fact']!r} is in no document")
        check(
            bool(near - far) or bool(far - near),
            f"{qid}: both ends live in the same documents, so it is a lookup and not a join",
        )

    # --- property 3: the authored second query reaches the fact ----------------
    for qid, query in sorted(SECOND.items()):
        row = next(r for r in derived if r["qid"] == qid)
        check(
            fact_in(context_at(query, K), str(row["fact"])),
            f"{qid}: the authored second query {query!r} does not reach {row['fact']!r} at k={K}",
        )

    # --- property 4 and 5: the measured class is the written class -------------
    questions: list[dict[str, Any]] = []
    counts = {"single": 0, "join": 0, "absent": 0}
    reclassified: list[str] = []
    for row in derived:
        qid = str(row["qid"])
        fact = str(row["fact"])
        first = fact_in(context_at(str(row["question"]), K), fact)
        wider = fact_in(context_at(str(row["question"]), K * 2), fact)
        second = SECOND.get(qid, "")
        reached = fact_in(context_at(second, K), fact) if second else False
        if first:
            kind = "single"
        elif reached:
            kind = "join"
        else:  # pragma: no cover - would fail property 3 first
            raise Failed(f"{qid}: neither the question nor its second query reaches the fact")
        if qid in LINKS and kind == "single":
            # Not an error, and worth the count rather than the assertion. Part 12
            # needed a graph for this question; one hybrid retrieval at k=5 answers
            # it. The label is a property of the corpus *and* of k, which is why
            # questions.json records k beside the classes.
            reclassified.append(qid)
        counts[kind] += 1
        questions.append(
            {
                "qid": qid,
                "question": str(row["question"]),
                "kind": kind,
                "fact": fact,
                "links": [LINKS[qid], fact] if qid in LINKS else [fact],
                "second": second,
                "wider": wider,
                "layer": "derived",
                "note": str(row.get("note", "")),
            }
        )
    for row in ABSENT:
        wide = context_at(row["question"], WIDE)
        check(
            not fact_in(wide, row["fact"]),
            f"{row['qid']}: {WIDE} passages reach the fact, so it is not absent",
        )
        counts["absent"] += 1
        questions.append(
            {
                "qid": row["qid"],
                "question": row["question"],
                "kind": "absent",
                "fact": row["fact"],
                "links": [row["fact"]],
                "second": "",
                "wider": False,
                "layer": "authored",
                "note": row["note"],
            }
        )
    for row in NONE:
        questions.append(
            {
                "qid": row["qid"],
                "question": row["question"],
                "kind": "none",
                "fact": "",
                "links": [],
                "second": "",
                "wider": False,
                "layer": "authored",
                "note": row["note"],
            }
        )
    for name, n in sorted(counts.items()):
        check(n > 0, f"the {name} class is empty; a comparison needs all three")

    # --- the behaviours, and properties 6 and 7 --------------------------------
    behaviours: dict[str, dict[str, Any]] = {}
    for row in questions:
        qid = str(row["qid"])
        if row["kind"] == "none":
            behaviours[qid] = {
                "question": row["question"],
                "needs": [],
                "answer": _chatter_answer(qid),
                "missing": _chatter_answer(qid),
                "note": "needs nothing from the corpus, which is the point",
            }
            continue
        needs = list(row["links"])
        behaviours[qid] = {
            "question": row["question"],
            "needs": needs,
            "answer": _answer_for(row),
            "missing": "I could not find that in the documents.",
            "note": "answers only when every link of the chain is in the context",
        }
    for qid, behaviour in sorted(behaviours.items()):
        needs = [str(x) for x in behaviour["needs"]]
        if not needs:
            continue
        enough = " ".join(needs)
        check(
            _script(behaviour, enough) == behaviour["answer"],
            f"{qid}: a context holding every need does not produce the answer",
        )
        check(
            _script(behaviour, "") == behaviour["missing"],
            f"{qid}: an empty context still produces the answer, so the behaviour "
            "asserts that retrieval does not matter",
        )
        row = next(q for q in questions if q["qid"] == qid)
        if row["kind"] != "absent":
            check(
                fact_in(str(behaviour["answer"]), str(row["fact"])),
                f"{qid}: the authored answer does not carry the question's fact",
            )

    # --- the grading set, and property 8 ---------------------------------------
    cases: list[dict[str, Any]] = []
    for row in sorted(questions, key=lambda r: str(r["qid"])):
        if row["kind"] == "none":
            continue
        fact = str(row["fact"])
        for depth, tag in ((K, f"k={K}"), (1, "k=1")):
            context = context_at(str(row["question"]), depth)
            cases.append(
                {
                    "qid": f"{row['qid']}-{tag.replace('=', '')}",
                    "question": str(row["question"]),
                    "context": context,
                    "gold": fact_in(context, fact),
                    "layer": "derived",
                    "note": f"the real retriever at {tag}; the gold is computed, never typed",
                }
            )
    for row in ADVERSARIAL:
        cases.append(
            {
                "qid": str(row["qid"]),
                "question": str(row["question"]),
                "context": str(row["context"]),
                "gold": bool(row["gold"]),
                "layer": "authored",
                "note": str(row["note"]),
            }
        )
    for layer in ("derived", "authored"):
        golds = {case["gold"] for case in cases if case["layer"] == layer}
        check(
            golds == {True, False},
            f"the {layer} grading layer is all one class, so every grader scores the majority",
        )

    # --- property 9: every query has a vector ----------------------------------
    encoder = W.encoder()
    for query in query_list():
        try:
            encoder.encode([query])
        except Exception as exc:
            raise Failed(
                f"no recorded vector for {query!r}: run make_embeddings.py first ({exc})"
            ) from exc

    # --- write -----------------------------------------------------------------
    _write(
        HERE / "questions.json",
        {
            "source": "derived+authored",
            "generator": "parts/part-19-agentic-rag/data/make_fixtures.py",
            "note": (
                "Thirty labelled turns. The `kind` of every retrieval-bearing question is "
                "MEASURED at k=5 against the fifty-eight-document corpus, not copied from "
                "Part 12's route label, which answered a different question. `links` is the "
                "chain an answer must be grounded in, near end first; `second` is the "
                "authored second-hop query, which is a ceiling rather than a model's output."
            ),
            "k": K,
            "wide": WIDE,
            "classes": {name: counts[name] for name in sorted(counts)},
            "reclassified_from_part12": reclassified,
            "questions": questions,
        },
    )
    _write(
        HERE / "rewrites.json",
        {
            "source": "authored",
            "generator": "parts/part-19-agentic-rag/data/make_fixtures.py",
            "note": (
                "One second-hop query per join, hand-written. Near the best a rewriter could "
                "do on this set, so what it measures is the arm's ceiling. The single and "
                "absent questions have NO entry on purpose: RecordedRewriter falls through "
                "to identity, so the loop re-issues its own query, which is what the audited "
                "template does and why fsllm.decide.repeats is True for it."
            ),
            "rewrites": [
                {"key": _key(qid, questions), "resolved": SECOND[qid], "variants": [SECOND[qid]]}
                for qid in sorted(SECOND)
            ],
        },
    )
    _write(
        HERE / "behaviours.json",
        {
            "source": "authored",
            "generator": "parts/part-19-agentic-rag/data/make_fixtures.py",
            "note": (
                "One model behaviour per question, rendered against the context the arm "
                "actually assembled. Every behaviour declares the facts it needs, so changing "
                "only the retrieval changes the answer. A behaviour that answered regardless "
                "would score every arm 1.000 and hide the entire finding -- Part 18's rule, "
                "at the retrieval boundary."
            ),
            "behaviours": behaviours,
        },
    )
    _write(
        HERE / "grades.json",
        {
            "source": "derived+authored",
            "generator": "parts/part-19-agentic-rag/data/make_fixtures.py",
            "note": (
                "Labelled (question, context) pairs for scoring a grader as the classifier "
                "it is. Derived pairs come from the real retriever at two depths with the "
                "gold computed by fsllm.rag.fact_in, never typed. Authored pairs are the "
                "awkward ones, and two of them are traps the oracle grader also fails -- a "
                "ceiling below 1.000 is worth more than one that is not."
            ),
            "k": K,
            "cases": cases,
        },
    )
    print(f"questions.json   {len(questions)} turns {counts}")
    print(
        f"  {len(reclassified)} of Part 12's twelve joins are answered by ONE hybrid "
        f"retrieval at k={K}: {', '.join(reclassified)}"
    )
    print(f"rewrites.json    {len(SECOND)} authored second-hop queries")
    print(f"behaviours.json  {len(behaviours)} behaviours")
    print(f"grades.json      {len(cases)} labelled pairs")
    print("nine properties verified")
    return 0


def _key(qid: str, questions: list[dict[str, Any]]) -> str:
    from fsllm.rewrite import history_key

    question = next(row["question"] for row in questions if row["qid"] == qid)
    return str(history_key(str(question), ()))


def _script(behaviour: dict[str, Any], context: str) -> str:
    from fsllm.agentic import script_for

    return script_for(behaviour, context)


def _answer_for(row: dict[str, Any]) -> str:
    """One sentence carrying the fact, in the corpus's own register."""
    if row["kind"] == "absent":
        return f"The documents say {row['fact']}."
    return f"{row['fact']}."


def _chatter_answer(qid: str) -> str:
    return {
        "n01": "Good morning. What can I help you with?",
        "n02": "Glad to help. Ask any time.",
        "n03": "You asked about the delivery surcharge.",
        "n04": "In short: thirty days, unused, for a full refund.",
        "n05": "That comes to thirty-eight pounds and ninety-seven pence.",
        "n06": "I am a program that answers from your support documents.",
    }[qid]


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Failed as failure:
        print(f"FAILED: {failure}", file=sys.stderr)
        raise SystemExit(1) from failure
