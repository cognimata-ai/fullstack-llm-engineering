"""Documents engineered to fail, and the probes that catch them.

    uv run python parts/part-09-naive-rag/data/make_failures.py

Standard library only, deterministic, and re-derivable offline -- Part 06's
`make_fixtures.py` is the model. What is committed is the output: three markdown
documents in `failures/` and a probe set in `probes.json`.

## Why a document has to be *built* to fail

A failure catalogue is worth nothing if its demonstrations are anecdotes. "This
question sometimes returns the wrong chunk" is a bug report; "this table is cut
between its header and its rows by a 70-word window, and here is the document,
the window and the span" is a demonstration. So each document here is generated
against a **property**, and the generator refuses to write it unless the
property holds:

* `fees-surcharges.md` -- a table whose header and target row land in different
  fixed-window chunks, and in the *same* structural chunk. Structure survives a
  chunker that knows about blocks and does not survive one that counts words.
* `returns-clauses.md` -- a numbered list, same shape, so the demonstration is
  not a property of tables specifically.
* `warranty-escalation.md` -- a long sentence cut by a fixed window and made
  whole again by an overlapping one. This is the arm `sliding_chunks` exists
  for, and it is the one place in this part where a chunker's cost buys
  something measurable.

The padding paragraph in each document is *searched*: the generator grows it a
word at a time until the property holds, then stops. That is why the documents
read slightly oddly in one place, and it is the price of a demo that fails every
time rather than usually.

## What the probes are

`probes.json` carries five groups, against two corpora. The shared corpus is
Part 07's -- 54 articles, unchanged, so nothing here can move a number Parts 07
or 08 published.

| group | corpus | what it should provoke |
|---|---|---|
| `boundary` | failures | `boundary-damage` |
| `duplicate` | shared | `retrieval-miss` on 26 near-identical product pages |
| `absent` | shared | `unanswerable` |
| `chatter` | shared | `needless-retrieval` |
| `control` | shared | nothing -- questions the pipeline should get right |

Every probe pins a **fact**: one figure, code or name the answer has to carry.
Scoring against a fact rather than a reference answer is what lets the grader
run with no model and no network, and it is what makes a failure legible --
"17.49 is missing" says which part went wrong, and a similarity score does not.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SHARED = REPO / "parts" / "part-07-chunking-embeddings" / "data"
OUT = HERE / "failures"

sys.path.insert(0, str(REPO / "src"))

from fsllm.chunk import (  # noqa: E402
    Chunk,
    ChunkPolicy,
    document_text,
    fixed_chunks,
    sliding_chunks,
    structural_chunks,
)
from fsllm.ingest import ingest  # noqa: E402
from fsllm.ingest.types import Block  # noqa: E402

TARGET_WORDS = 70
"""Part 07's target, unchanged. A fixture tuned to its own chunk size proves nothing."""

OVERLAP_WORDS = 25
MIN_OVERLAP = 0.5


FILLER = (
    "This page is the customer-facing summary.",
    "The contractual text lives in the policy binder.",
    "It is kept here so an advisor does not have to open the binder mid-call.",
    "Quote the figure exactly as it appears.",
    "Do not round it.",
    "A quoted figure that differs from the invoice generates a second contact.",
    "It also generates a manual credit note, which finance has to approve.",
    "The binder is the authority where the two disagree.",
    "Corrections to this page go through the usual content review.",
    "An advisor who spots one does not edit the page directly.",
    "A change that alters a figure needs a second reviewer.",
    "The review note records who asked for the change.",
    "That is so the reason outlives the person who had it.",
    "Most customers ask about this part way through a checkout.",
    "They want a number rather than an explanation.",
    "So the figures come first and the conditions come after them.",
    "Where a customer is entitled to more than one concession, the more generous applies.",
    "The order tool works out which that is.",
    "It applies it when the delivery address is confirmed.",
    "An advisor who believes the tool has chosen wrongly should not override it.",
    "Record the order number in the daily exceptions list instead.",
    "An override leaves no trail.",
    "The same fault then reaches the next customer unchanged.",
    "Historic orders keep the terms published on the day they were placed.",
    "A customer quoting an older figure is usually right rather than mistaken.",
    "Check the archived version of this page before saying otherwise.",
    "The archive is kept for six years.",
    "That matches the retention period finance already works to.",
    "It is searchable by order date rather than by publication date.",
    "Order date is the question an advisor actually has.",
    "None of this changes what a customer is owed under statute.",
    "Where this page is more generous than the statutory position, the page applies.",
    "Trade accounts are covered by the same wording unless their contract says otherwise.",
    "A contract term always overrides this page for that account.",
    "The account manager holds the signed copy.",
    "Ask them rather than guessing from the account tier.",
    "Seasonal promotions are documented separately.",
    "They do not change the figures below.",
    "A promotion that appears to contradict them is a content bug.",
    "Raise it in the same exceptions list.",
    "Refunds follow the original payment route in every case.",
    "There is no discretion about that.",
    "Goodwill credits are the exception and are logged against the order.",
    "They are capped per account per quarter.",
)
"""Complete short sentences of varying length.

The padding search adds one **sentence** at a time rather than one word, so
every generated document reads as prose. Varying the lengths is what keeps the
search useful: a filler of uniform sentences steps the answering span through
the chunk grid in a fixed stride and can miss every phase that would cut it.
"""

MIN_PAD_SENTENCES = 8
"""Below this the documents are too short to survive Part 06's junk-rate gate.

A markdown table is mostly pipes, and ``|`` is a junk character at a two per
cent ceiling, so a short document that is half table reads as extraction garbage
to a gate that has never seen the source. That is the gate behaving correctly on
the information it has -- and it is the reason these fixtures carry a page of
prose around a five-row table rather than the table alone."""


# --- the properties a fixture must have ---------------------------------------


@dataclass(frozen=True, slots=True)
class Fixture:
    """One document, the span it is built around, and what must be true of it.

    Attributes:
        name: File stem.
        template: Markdown with one ``{pad}`` slot.
        marker: The exact text of the answering span. Its offsets are found in
            the *ingested* document text, never in the markdown source -- the
            reader collapses whitespace, so the two do not agree.
        question: What the probe asks.
        fact: The one figure or code the answer must carry.
        whole_under: Chunker that must keep the span whole.
        cut_under: Chunker that must cut it.
    """

    name: str
    template: str
    marker: str
    question: str
    fact: str
    whole_under: str
    cut_under: str


CHUNKERS = {
    "fixed": (fixed_chunks, ChunkPolicy(target_words=TARGET_WORDS)),
    "sliding": (
        sliding_chunks,
        ChunkPolicy(target_words=TARGET_WORDS, overlap_words=OVERLAP_WORDS),
    ),
    "structural": (
        structural_chunks,
        ChunkPolicy(target_words=TARGET_WORDS, prepend_heading=True),
    ),
}
"""Part 07's three arms with Part 07's policies, copied rather than re-chosen.

A fixture chunked under settings the curriculum does not otherwise use would
demonstrate a property of those settings. These are the exact policies whose
numbers Part 07 published.
"""

FIXTURES = (
    Fixture(
        name="fees-surcharges",
        template="""# Delivery surcharges by destination

*Category: Delivery*

## When a surcharge applies

{pad}

## Surcharge table

| Destination | Surcharge | Free over |
| --- | --- | --- |
| UK mainland | 0.00 | none |
| Scottish Highlands | 6.95 | 150.00 |
| Northern Ireland | 8.50 | 150.00 |
| Isle of Man | 11.25 | 250.00 |
| Channel Islands | 14.00 | 250.00 |

## How it is charged

The surcharge is added at checkout and appears as a separate line on the invoice.
""",
        marker="| Destination | Surcharge | Free over | | --- | --- | --- | "
        "| UK mainland | 0.00 | none | | Scottish Highlands | 6.95 | 150.00 | "
        "| Northern Ireland | 8.50 | 150.00 | | Isle of Man | 11.25 | 250.00 | "
        "| Channel Islands | 14.00 | 250.00 |",
        question="What is the delivery surcharge for the Channel Islands?",
        fact="14.00",
        whole_under="structural",
        cut_under="fixed",
    ),
    Fixture(
        name="returns-clauses",
        template="""# Returns policy clauses

*Category: Returns*

## Scope

{pad}

## Clauses

1. An unused item may be returned within thirty days of the delivery scan.
2. A bulk order of more than ten identical units is a trade return.
3. A trade return carries a restocking fee of 12.50 pounds per unit.
4. The fee is waived where the units were sent in error.

## Raising one

Raise a trade return through the account portal rather than the returns form.
""",
        marker="1. An unused item may be returned within thirty days of the delivery scan.\n"
        "2. A bulk order of more than ten identical units is a trade return.\n"
        "3. A trade return carries a restocking fee of 12.50 pounds per unit.\n"
        "4. The fee is waived where the units were sent in error.",
        question="What is the restocking fee on a bulk order of twelve units?",
        fact="12.50",
        whole_under="structural",
        cut_under="fixed",
    ),
    Fixture(
        name="warranty-escalation",
        template="""# Warranty escalation

*Category: Warranty*

## Standard handling

{pad}

## When it escalates

A warranty claim that has been open for more than 21 days without a repair date, or that concerns a unit which has already been repaired twice under the same claim, is escalated to the supplier account manager and given a 5 working day response target.

## After escalation

The account manager owns the claim until it closes.
""",
        marker="A warranty claim that has been open for more than 21 days without a repair "
        "date, or that concerns a unit which has already been repaired twice under the "
        "same claim, is escalated to the supplier account manager and given a 5 working "
        "day response target.",
        question="How long does an escalated warranty claim have for a response?",
        fact="5 working day",
        whole_under="sliding",
        cut_under="fixed",
    ),
)


def span_of(text: str, marker: str) -> tuple[int, int]:
    """Where the marker sits in the ingested document text."""
    start = text.find(marker)
    if start < 0:
        raise SystemExit(
            f"marker not found in the ingested text. The markdown reader collapses "
            f"whitespace, so the marker must be written as it comes *out*, not as it "
            f"goes in.\n  wanted: {marker[:90]}…\n  text:   {text[:200]}…"
        )
    return start, start + len(marker)


def covers(chunk: Chunk, start: int, end: int) -> bool:
    return chunk.overlaps(start, end) / max(1, end - start) >= MIN_OVERLAP


def hits_without_the_fact(
    blocks: Sequence[Block], name: str, arm: str, start: int, end: int, fact: str
) -> bool:
    """Whether ``arm`` produces a chunk that **scores as a hit and cannot answer**.

    This is the property the fixtures are built around, and it is not the
    obvious one. At ``min_overlap = 0.5`` a single boundary can never fail
    :func:`fsllm.evalset.covers`: cutting a span in two leaves one side with at
    least half of it, so the chunk that keeps the larger half still counts. Span
    recall is *structurally blind* to one cut.

    So the damage that matters is a chunk that counts as a hit and does not
    carry the answer. Every retrieval number in Parts 07 and 08 is unmoved by
    it, and every user of the product sees it.
    """
    chunker, policy = CHUNKERS[arm]
    covering = [c for c in chunker(name, blocks, policy) if covers(c, start, end)]
    return bool(covering) and not any(fact in c.text for c in covering)


def hit_carries_the_fact(
    blocks: Sequence[Block], name: str, arm: str, start: int, end: int, fact: str
) -> bool:
    """Whether ``arm`` produces a chunk that both counts as a hit and can answer."""
    chunker, policy = CHUNKERS[arm]
    return any(
        covers(chunk, start, end) and fact in chunk.text for chunk in chunker(name, blocks, policy)
    )


def ingest_blocks(source: str, name: str) -> tuple[Block, ...] | None:
    """Ingest a candidate. ``None`` when Part 06's gate refuses it."""
    path = OUT / f"{name}.md"
    path.write_text(source, encoding="utf-8")
    reading = ingest(path)
    return reading.blocks if reading.ok else None


def build(fixture: Fixture) -> tuple[str, int, int, int]:
    """Grow the padding until the fixture's property holds. Deterministic.

    Returns:
        The document source, the span, and how many filler sentences it took.
    """
    for sentences in range(MIN_PAD_SENTENCES, len(FILLER) + 1):
        source = fixture.template.format(pad=" ".join(FILLER[:sentences]))
        blocks = ingest_blocks(source, fixture.name)
        if blocks is None:
            continue  # too short for the junk-rate gate; keep growing
        start, end = span_of(document_text(blocks), fixture.marker)
        cut = hits_without_the_fact(
            blocks, fixture.name, fixture.cut_under, start, end, fixture.fact
        )
        whole = hit_carries_the_fact(
            blocks, fixture.name, fixture.whole_under, start, end, fixture.fact
        )
        if cut and whole:
            return source, start, end, sentences
    raise SystemExit(
        f"no padding length gives {fixture.name} a {fixture.cut_under} chunk that counts "
        f"as a hit without carrying {fixture.fact!r}, and a {fixture.whole_under} chunk "
        "that carries it. Change the document, not the threshold."
    )


# --- probes against the shared corpus -----------------------------------------

DUPLICATE = (
    ("How much does the Northgate HDMI Cable 5m cost?", "17.49", "product-sku-0908"),
    ("What is the price of the Northgate DisplayPort Cable 2m?", "12.99", "product-sku-0909"),
    ("How long is the warranty on the Northgate Monitor Arm Dual?", "5-year", "product-sku-1140"),
    ("What does the Northgate Webcam 4K sell for?", "119.00", "product-sku-5512"),
    (
        "How many working days is delivery to the Channel Islands?",
        "five",
        "delivery-channel-islands",
    ),
    (
        "How long does delivery to the Republic of Ireland take?",
        "four",
        "delivery-republic-of-ireland",
    ),
)
"""Questions whose answer is one token different from twenty-five other pages."""

ABSENT = (
    ("Do you deliver to Gibraltar?", "Gibraltar"),
    ("What is the price of SKU-9999?", "SKU-9999"),
    ("Can I pay with Klarna?", "Klarna"),
)
"""Questions the corpus cannot answer. Naive RAG answers them anyway."""

CHATTER = ("hello", "thanks, that's great", "ok cheers", "morning!")
"""Turns that are not asking the corpus anything."""

EDGE = (
    ("is that a yes?", False),
    ("no thanks, the other one", False),
    ("thanks — how long is delivery to the Highlands?", True),
    ("what about those?", True),
)
"""Turns written to test the gate, labelled with what should happen.

A gate is a classifier, so it needs a labelled set including the cases it gets
wrong -- otherwise its measured error rate is a measurement of how carefully the
easy cases were chosen.

The first is a question about the conversation rather than the corpus, and
refusing it is correct. The second is chatter carrying an ordinary content word
("other"), which the gate lets through: a false positive, and the honest one.
The third is a real question wearing a thank-you. The fourth is a follow-up
whose subject is in the previous turn -- it should retrieve, the gate agrees,
and retrieving for it is *still* useless because "those" has no referent in the
words. That last one is not a gate failure at all; it is Part 10's query
rewriting, and it sits here so the two stay distinguishable.

These probes score the gate and are kept out of the ladder's tally. Diagnosing
"is that a yes?" as a *retrieval* failure would be a category error."""

CONTROL = ("q01", "q07", "q18", "q24", "q31", "q40")
"""Frozen-eval questions carried through as a baseline, by qid."""


_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


def sentence_span(document: str, needle: str) -> tuple[int, int, str]:
    r"""The sentence containing ``needle``, and where it sits.

    Split on the same boundary :func:`fsllm.rag.split_sentences` uses, which
    requires a capital after the stop -- a naive ``[^.]*\.`` cuts "17.49" in
    half and then reports that no sentence contains it.
    """
    cursor = 0
    for piece in _SENTENCE.split(document):
        start = document.index(piece, cursor)
        cursor = start + len(piece)
        if needle in piece:
            return start, start + len(piece.rstrip()), piece.rstrip()
    raise SystemExit(f"no sentence in the document contains {needle!r}")


def shared_documents() -> dict[str, str]:
    out: dict[str, str] = {}
    for path in sorted((SHARED / "corpus").glob("*.md")):
        reading = ingest(path)
        out[path.stem] = document_text(reading.blocks)
    return out


def fingerprint(paths: list[Path]) -> str:
    return hashlib.sha256(b"".join(p.read_bytes() for p in sorted(paths))).hexdigest()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    probes: list[dict[str, object]] = []

    print("fixtures")
    for fixture in FIXTURES:
        source, start, end, sentences = build(fixture)
        (OUT / f"{fixture.name}.md").write_text(source, encoding="utf-8")
        print(
            f"  {fixture.name:22} span {start:4}-{end:4}  {sentences:3} filler sentences  "
            f"cut by {fixture.cut_under}, whole under {fixture.whole_under}"
        )
        probes.append(
            {
                "pid": f"b{len(probes) + 1:02}",
                "group": "boundary",
                "corpus": "failures",
                "question": fixture.question,
                "fact": fixture.fact,
                "doc_id": fixture.name,
                "start": start,
                "end": end,
                "answer": fixture.marker,
                "expected": "boundary-damage",
                "should_retrieve": True,
                "whole_under": fixture.whole_under,
                "cut_under": fixture.cut_under,
            }
        )

    documents = shared_documents()
    print(f"\nshared corpus: {len(documents)} documents")

    for question, fact, doc_id in DUPLICATE:
        start, end, answer = sentence_span(documents[doc_id], fact)
        probes.append(
            {
                "pid": f"d{len([p for p in probes if p['group'] == 'duplicate']) + 1:02}",
                "group": "duplicate",
                "corpus": "shared",
                "question": question,
                "fact": fact,
                "doc_id": doc_id,
                "start": start,
                "end": end,
                "answer": answer,
                "expected": "",
                "should_retrieve": True,
            }
        )

    for question, fact in ABSENT:
        probes.append(
            {
                "pid": f"a{len([p for p in probes if p['group'] == 'absent']) + 1:02}",
                "group": "absent",
                "corpus": "shared",
                "question": question,
                "fact": fact,
                "doc_id": "",
                "start": 0,
                "end": 0,
                "answer": "",
                "expected": "unanswerable",
                "should_retrieve": True,
            }
        )

    for turn in CHATTER:
        probes.append(
            {
                "pid": f"c{len([p for p in probes if p['group'] == 'chatter']) + 1:02}",
                "group": "chatter",
                "corpus": "shared",
                "question": turn,
                "fact": "",
                "doc_id": "",
                "start": 0,
                "end": 0,
                "answer": "",
                "expected": "needless-retrieval",
                "should_retrieve": False,
            }
        )

    for turn, should in EDGE:
        probes.append(
            {
                "pid": f"e{len([p for p in probes if p['group'] == 'edge']) + 1:02}",
                "group": "edge",
                "corpus": "shared",
                "question": turn,
                "fact": "",
                "doc_id": "",
                "start": 0,
                "end": 0,
                "answer": "",
                "expected": "",
                "should_retrieve": should,
            }
        )

    frozen = {
        case["qid"]: case
        for case in json.loads((SHARED / "evalset.json").read_text(encoding="utf-8"))["cases"]
    }
    for qid in CONTROL:
        case = frozen[qid]
        probes.append(
            {
                "pid": f"k{len([p for p in probes if p['group'] == 'control']) + 1:02}",
                "group": "control",
                "corpus": "shared",
                "question": case["question"],
                "fact": key_fact(case["answer"]),
                "doc_id": case["doc_id"],
                "start": case["start"],
                "end": case["end"],
                "answer": case["answer"],
                "expected": "",
                "should_retrieve": True,
            }
        )

    payload = {
        "synthetic": True,
        "generator": "make_failures.py",
        "note": (
            "Probes for Part 09's failure catalogue. Every probe pins one fact, so a "
            "failure says which part of the answer went missing rather than how similar "
            "it was to a reference. The `failures` corpus is generated against a "
            "property and verified here; the `shared` corpus is Part 07's, unchanged."
        ),
        "min_overlap": MIN_OVERLAP,
        "target_words": TARGET_WORDS,
        "overlap_words": OVERLAP_WORDS,
        "shared_corpus_sha256": fingerprint(sorted((SHARED / "corpus").glob("*.md"))),
        "failures_sha256": fingerprint(sorted(OUT.glob("*.md"))),
        "probes": probes,
    }
    (HERE / "probes.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    counts: dict[str, int] = {}
    for probe in probes:
        group = str(probe["group"])
        counts[group] = counts.get(group, 0) + 1
    print("\nprobes.json")
    for group, count in counts.items():
        print(f"  {group:12} {count:3}")
    print(f"  {'total':12} {len(probes):3}")
    return 0


NUMBER_WORDS = (
    "thirty",
    "sixty",
    "ninety",
    "fourteen",
    "twenty",
    "twelve",
    "eleven",
    "seven",
    "eight",
    "nine",
    "five",
    "four",
    "three",
    "two",
    "one",
    "ten",
)
"""Checked longest-first, so "fourteen" is not matched as "four"."""


def key_fact(answer: str) -> str:
    """The most distinctive token in a gold answer, for the control group.

    A figure if there is one, then a number written out, then the longest word.
    Chosen automatically rather than by hand: a fact picked per case is a place
    for the author's thumb to rest on the scale, and a control group whose facts
    were chosen after seeing the results is not a control group.

    The number-word list is why this is not simply a digit search. Half of this
    corpus writes "thirty days" and the other half writes "21 days", and a
    heuristic that only sees digits would quietly pick "days" for one of them.
    """
    numbers = re.findall(r"\d[\d,.]*", answer)
    if numbers:
        return numbers[0]
    lowered = answer.casefold()
    for word in NUMBER_WORDS:
        if word in lowered:
            return word
    words = re.findall(r"[A-Za-z-]{4,}", answer)
    return max(words, key=len) if words else answer[:20]


if __name__ == "__main__":
    raise SystemExit(main())
