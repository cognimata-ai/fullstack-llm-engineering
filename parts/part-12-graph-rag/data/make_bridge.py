"""Generate the bridge corpus, the labelled questions and the gold triples.

    uv run python parts/part-12-graph-rag/data/make_bridge.py

Four documents, twenty-four labelled questions, one hand-read gold standard and
one set of labelled entity pairs. Everything here is committed, so the numbers in
the chapter are reproducible with no network and no model.

**What the documents are for.** Part 07's fifty-four articles answer every
question from one passage, which is why five parts of measurement have never
needed a graph. These four add relations that span documents: which supplier
ships which SKU, and what that supplier's terms are; which carrier serves which
destination, and what that carrier's terms are. The two halves never mention each
other's keys -- ``supplier-terms`` contains no SKU and ``carrier-terms`` contains
no destination -- so an answer about a SKU's lead time exists in no single
passage and no chunker can produce one.

**The property this script verifies, and the one it deliberately does not.**

It verifies that every question labelled ``graph`` really is a join: the fact it
pins does not appear in any document holding an entity the question names. That
is checkable without running a retriever, and a question failing it is not a
multi-hop question however it is phrased. This is Part 10's discipline --
``make_rewrites.py`` refusing a conversation whose second turn already worked --
applied to a corpus rather than a conversation.

It does **not** filter on whether the vector arm answers the question. That would
be circular: dropping the questions the cheap arm gets right guarantees the cheap
arm scores zero, and the number would be about the filter. The BM25 diagnostic
below is *reported*, not enforced.

**Phrasing is varied on purpose.** Every relation in the bridge documents is
stated twice in the obvious way and once in an unobvious one -- "is the source
for" rather than "supplies", "replaces a faulty unit in" rather than "quotes a
replacement lead time of", "are covered by" rather than "serves". The lexical
extractor in :mod:`fsllm.graph` has a pattern for the obvious phrasings only.
That is not a straw man: it is what happens to every pattern set the first time
it meets a document a different person wrote, and the size of the gap is this
part's measurement of why the audited pool reaches for a model here.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SHARED = REPO / "parts" / "part-07-chunking-embeddings" / "data" / "corpus"
BRIDGE = HERE / "bridge"

sys.path.insert(0, str(REPO / "src"))

from fsllm.chunk import CHUNKERS, ChunkPolicy, chunk_corpus, document_text  # noqa: E402
from fsllm.embed import Bm25Retriever  # noqa: E402
from fsllm.graph import (  # noqa: E402
    PatternExtractor,
    Triple,
    score_extraction,
    sentence_at,
)
from fsllm.ingest import ingest  # noqa: E402
from fsllm.rag import fact_in  # noqa: E402

TARGET_WORDS = 70
"""Part 07's chosen chunk size, so the bridge documents chunk like the rest."""

# --- the documents ------------------------------------------------------------

DOCUMENTS: dict[str, str] = {
    "supply-lines": """# Supply lines: who makes what

*Category: Supply*

## Cables and small parts

Meridian Components Ltd supplies SKU-0907, SKU-0908 and SKU-0909.

SKU-0910 and SKU-0455 come from the same supplier and are ordered on the same weekly schedule.

## Arms, trays and spines

Halloway Precision is the source for the monitor arms, the cable trays and the spine: SKU-1140, SKU-1141, SKU-1142, SKU-3382, SKU-3383 and SKU-3384.

## Docks, cameras, audio and switches

Corvin Electronics supplies SKU-2201, SKU-2202, SKU-2203, SKU-5510, SKU-5511, SKU-5512, SKU-5513, SKU-6620, SKU-6621 and SKU-6622.

## Direct

SKU-7712, SKU-7713 and SKU-7714 are bought direct and have no external supplier, so a fault on one of them is handled entirely in house.
""",
    "supplier-terms": """# Supplier terms

*Category: Supply*

## Meridian Components

Meridian Components quotes a replacement lead time of nine working days.

Meridian Components holds certification BS-4419.

A recall notice from this supplier is raised through the components desk rather than through the returns queue.

## Halloway Precision

Halloway Precision replaces a faulty unit in eleven working days.

Halloway Precision holds certification BS-6218.

This supplier will not accept a return without the batch label, which is printed inside the packaging rather than on it.

## Corvin Electronics

Corvin Electronics quotes a replacement lead time of fifteen working days.

Corvin Electronics holds certification BS-9004.

Firmware for this supplier's units is published on our own site rather than theirs, so a customer should never be sent to a vendor download page.
""",
    "carrier-routes": """# Carrier routes

*Category: Delivery*

## Islands

Fleetline Logistics serves the Isle of Man and the Channel Islands.

## Ireland

Northern Ireland and the Republic of Ireland are covered by Bramford Carriers.

## Mainland and highlands

Meridian Logistics serves UK mainland and the Scottish Highlands.

A destination is served by exactly one carrier, so the route follows the delivery address and is never the customer's choice.
""",
    "carrier-terms": """# Carrier terms

*Category: Delivery*

## Fleetline Logistics

Fleetline Logistics accepts a loss claim within twenty-one days.

Proof of delivery is retained by this carrier for seventy days and is available on request through the portal.

## Bramford Carriers

Bramford Carriers accepts a loss claim within twenty-eight days.

Proof of delivery is retained by this carrier for one hundred and eighty days, which is the longest of the three.

## Meridian Logistics

Meridian Logistics accepts a loss claim within forty-five days.

Proof of delivery is retained by this carrier for one hundred days, after which a claim needs the depot's own scan record.
""",
}

# --- the gold standard --------------------------------------------------------
# Located by an exact sentence fragment rather than by an offset, so a change to
# a document breaks this generator loudly instead of mislabelling a span
# silently. Part 11's authored qrels use the same rule for the same reason.

GOLD: tuple[tuple[str, str, str, str, str], ...] = (
    # doc_id, sentence fragment, subject, predicate, object
    # --- the bridge documents (layer: derived) ---
    ("supply-lines", "*Category: Supply*", "supply-lines", "in_category", "Supply"),
    (
        "supply-lines",
        "Meridian Components Ltd supplies",
        "Meridian Components Ltd",
        "supplies",
        "SKU-0907",
    ),
    (
        "supply-lines",
        "Meridian Components Ltd supplies",
        "Meridian Components Ltd",
        "supplies",
        "SKU-0908",
    ),
    (
        "supply-lines",
        "Meridian Components Ltd supplies",
        "Meridian Components Ltd",
        "supplies",
        "SKU-0909",
    ),
    (
        "supply-lines",
        "come from the same supplier",
        "Meridian Components Ltd",
        "supplies",
        "SKU-0910",
    ),
    (
        "supply-lines",
        "come from the same supplier",
        "Meridian Components Ltd",
        "supplies",
        "SKU-0455",
    ),
    ("supply-lines", "is the source for", "Halloway Precision", "supplies", "SKU-1140"),
    ("supply-lines", "is the source for", "Halloway Precision", "supplies", "SKU-1141"),
    ("supply-lines", "is the source for", "Halloway Precision", "supplies", "SKU-1142"),
    ("supply-lines", "is the source for", "Halloway Precision", "supplies", "SKU-3382"),
    ("supply-lines", "is the source for", "Halloway Precision", "supplies", "SKU-3383"),
    ("supply-lines", "is the source for", "Halloway Precision", "supplies", "SKU-3384"),
    ("supply-lines", "Corvin Electronics supplies", "Corvin Electronics", "supplies", "SKU-2201"),
    ("supply-lines", "Corvin Electronics supplies", "Corvin Electronics", "supplies", "SKU-2202"),
    ("supply-lines", "Corvin Electronics supplies", "Corvin Electronics", "supplies", "SKU-2203"),
    ("supply-lines", "Corvin Electronics supplies", "Corvin Electronics", "supplies", "SKU-5510"),
    ("supply-lines", "Corvin Electronics supplies", "Corvin Electronics", "supplies", "SKU-5511"),
    ("supply-lines", "Corvin Electronics supplies", "Corvin Electronics", "supplies", "SKU-5512"),
    ("supply-lines", "Corvin Electronics supplies", "Corvin Electronics", "supplies", "SKU-5513"),
    ("supply-lines", "Corvin Electronics supplies", "Corvin Electronics", "supplies", "SKU-6620"),
    ("supply-lines", "Corvin Electronics supplies", "Corvin Electronics", "supplies", "SKU-6621"),
    ("supply-lines", "Corvin Electronics supplies", "Corvin Electronics", "supplies", "SKU-6622"),
    ("supplier-terms", "*Category: Supply*", "supplier-terms", "in_category", "Supply"),
    (
        "supplier-terms",
        "Meridian Components quotes",
        "Meridian Components",
        "lead_time",
        "nine working days",
    ),
    (
        "supplier-terms",
        "Meridian Components holds",
        "Meridian Components",
        "certified_as",
        "BS-4419",
    ),
    (
        "supplier-terms",
        "Halloway Precision replaces",
        "Halloway Precision",
        "lead_time",
        "eleven working days",
    ),
    ("supplier-terms", "Halloway Precision holds", "Halloway Precision", "certified_as", "BS-6218"),
    (
        "supplier-terms",
        "Corvin Electronics quotes",
        "Corvin Electronics",
        "lead_time",
        "fifteen working days",
    ),
    ("supplier-terms", "Corvin Electronics holds", "Corvin Electronics", "certified_as", "BS-9004"),
    ("carrier-routes", "*Category: Delivery*", "carrier-routes", "in_category", "Delivery"),
    (
        "carrier-routes",
        "Fleetline Logistics serves",
        "Fleetline Logistics",
        "serves",
        "the Isle of Man",
    ),
    (
        "carrier-routes",
        "Fleetline Logistics serves",
        "Fleetline Logistics",
        "serves",
        "the Channel Islands",
    ),
    (
        "carrier-routes",
        "are covered by Bramford Carriers",
        "Bramford Carriers",
        "serves",
        "Northern Ireland",
    ),
    (
        "carrier-routes",
        "are covered by Bramford Carriers",
        "Bramford Carriers",
        "serves",
        "the Republic of Ireland",
    ),
    ("carrier-routes", "Meridian Logistics serves", "Meridian Logistics", "serves", "UK mainland"),
    (
        "carrier-routes",
        "Meridian Logistics serves",
        "Meridian Logistics",
        "serves",
        "the Scottish Highlands",
    ),
    ("carrier-terms", "*Category: Delivery*", "carrier-terms", "in_category", "Delivery"),
    (
        "carrier-terms",
        "Fleetline Logistics accepts",
        "Fleetline Logistics",
        "claim_window",
        "twenty-one days",
    ),
    (
        "carrier-terms",
        "Bramford Carriers accepts",
        "Bramford Carriers",
        "claim_window",
        "twenty-eight days",
    ),
    (
        "carrier-terms",
        "Meridian Logistics accepts",
        "Meridian Logistics",
        "claim_window",
        "forty-five days",
    ),
    # --- eight shared documents, read by hand (layer: authored) ---
    ("product-sku-0907", "*Category: Products*", "product-sku-0907", "in_category", "Products"),
    (
        "product-sku-0907",
        "It is stocked as SKU-0907",
        "Northgate HDMI Cable 2m",
        "stocked_as",
        "SKU-0907",
    ),
    (
        "product-sku-0907",
        "It is stocked as SKU-0907",
        "Northgate HDMI Cable 2m",
        "priced_at",
        "9.99",
    ),
    (
        "product-sku-0907",
        "carries a 2-year warranty",
        "Northgate HDMI Cable 2m",
        "warranty_term",
        "2-year",
    ),
    ("product-sku-0910", "*Category: Products*", "product-sku-0910", "in_category", "Products"),
    (
        "product-sku-0910",
        "It is stocked as SKU-0910",
        "Northgate USB-C Cable 1m",
        "stocked_as",
        "SKU-0910",
    ),
    (
        "product-sku-0910",
        "It is stocked as SKU-0910",
        "Northgate USB-C Cable 1m",
        "priced_at",
        "21.00",
    ),
    (
        "product-sku-0910",
        "carries a 2-year warranty",
        "Northgate USB-C Cable 1m",
        "warranty_term",
        "2-year",
    ),
    ("product-sku-1140", "*Category: Products*", "product-sku-1140", "in_category", "Products"),
    (
        "product-sku-1140",
        "It is stocked as SKU-1140",
        "Northgate Monitor Arm Dual",
        "stocked_as",
        "SKU-1140",
    ),
    (
        "product-sku-1140",
        "It is stocked as SKU-1140",
        "Northgate Monitor Arm Dual",
        "priced_at",
        "54.50",
    ),
    (
        "product-sku-1140",
        "carries a 5-year warranty",
        "Northgate Monitor Arm Dual",
        "warranty_term",
        "5-year",
    ),
    (
        "delivery-isle-of-man",
        "*Category: Delivery*",
        "delivery-isle-of-man",
        "in_category",
        "Delivery",
    ),
    (
        "delivery-isle-of-man",
        "Standard delivery to the Isle of Man",
        "the Isle of Man",
        "transit_time",
        "three working days",
    ),
    (
        "delivery-northern-ireland",
        "*Category: Delivery*",
        "delivery-northern-ireland",
        "in_category",
        "Delivery",
    ),
    (
        "delivery-northern-ireland",
        "Standard delivery to Northern Ireland",
        "Northern Ireland",
        "transit_time",
        "three working days",
    ),
    (
        "delivery-uk-highlands",
        "*Category: Delivery*",
        "delivery-uk-highlands",
        "in_category",
        "Delivery",
    ),
    (
        "delivery-uk-highlands",
        "Standard delivery to the Scottish Highlands",
        "the Scottish Highlands and Islands",
        "transit_time",
        "three working days",
    ),
    ("returns-window", "*Category: Returns*", "returns-window", "in_category", "Returns"),
    ("warranty-standard", "*Category: Warranty*", "warranty-standard", "in_category", "Warranty"),
)

DERIVED_DOCS = frozenset(DOCUMENTS)

ALIASES: dict[str, str] = {
    "Meridian Components Ltd": "meridian components",
    "Meridian Components": "meridian components",
    "the Scottish Highlands": "scottish highlands and islands",
    "the Scottish Highlands and Islands": "scottish highlands and islands",
}
"""Knowledge that cannot be derived from the strings.

Two entries earn their place and the third and fourth are their partners.
"Meridian Components Ltd" and "Meridian Components" are one company, which
:func:`fsllm.graph.normalise_entity` gets right on its own by dropping the
company-form suffix -- the alias is here so the fixture states the fact rather
than relying on a normalisation rule to keep behaving. "The Scottish Highlands"
and "the Scottish Highlands and Islands" are one destination and **no rule gets
that right**: it is a fact about the world, written down by a person, and
without it the graph holds two nodes and the join to the carrier never happens.
"""

PAIRS: tuple[tuple[str, str, bool, str], ...] = (
    ("Meridian Components Ltd", "Meridian Components", True, "company-form suffix"),
    ("Meridian Components", "Meridian Logistics", False, "different companies, shared first word"),
    ("Meridian Components Ltd", "Meridian Logistics", False, "different companies"),
    (
        "the Scottish Highlands",
        "the Scottish Highlands and Islands",
        True,
        "one destination, two names",
    ),
    ("the Isle of Man", "the Channel Islands", False, "two destinations"),
    (
        "Northgate HDMI Cable 2m",
        "Northgate HDMI Cable 5m",
        False,
        "two products, two SKUs, two prices",
    ),
    ("Northgate HDMI Cable 2m", "Northgate HDMI Cable 2m", True, "identical"),
    ("Northgate Monitor Arm Dual", "Northgate Monitor Arm Single", False, "two products, two SKUs"),
    ("Northgate Monitor Arm Dual", "Northgate Monitor Arm Heavy", False, "two products, two SKUs"),
    ("Northgate Webcam 4K", "Northgate Webcam 1440p", False, "two products, two prices"),
    ("Northgate USB-C Dock 4K", "Northgate USB-C Dock 8K", False, "two products, 89.99 and 159.99"),
    ("Northgate KVM Switch", "Northgate KVM Switch Quad", False, "two products, 78.00 and 142.00"),
    ("Halloway Precision", "Halloway Precision", True, "identical"),
    ("Fleetline Logistics", "Bramford Carriers", False, "two carriers"),
    ("Corvin Electronics", "Corvin Electronics", True, "identical"),
    ("SKU-0907", "SKU-0908", False, "two SKUs one digit apart"),
)
"""Sixteen labelled pairs, and the mix is the point.

Five true merges and eleven true splits, chosen so that both directions of the
resolver's error are *reachable*. Seven of the eleven splits are product names
differing only in a trailing size or variant token, which is exactly the pattern
an aggressive normaliser collapses -- so ``strip_variant=True`` scores a
recall of 1.000 and a false-merge rate that the chapter can quote.
"""

# --- the questions ------------------------------------------------------------
# `route` is the arm that can answer, labelled by hand. `fact` is what the answer
# must contain. `docs` names the documents the answer needs, in order.

QUESTIONS: tuple[dict[str, object], ...] = (
    # --- joins: the answer needs two documents -------------------------------
    {
        "qid": "g01",
        "question": "What is the replacement lead time on SKU-0907?",
        "route": "graph",
        "fact": "nine working days",
        "docs": ["supply-lines", "supplier-terms"],
        "hops": 2,
        "via": "Meridian Components",
    },
    {
        "qid": "g02",
        "question": "What is the replacement lead time on SKU-0910?",
        "route": "graph",
        "fact": "nine working days",
        "docs": ["supply-lines", "supplier-terms"],
        "hops": 2,
        "via": "Meridian Components",
        "note": "the supplies edge for this SKU is stated as 'come from the same supplier'",
    },
    {
        "qid": "g03",
        "question": "What is the replacement lead time on SKU-1140?",
        "route": "graph",
        "fact": "eleven working days",
        "docs": ["supply-lines", "supplier-terms"],
        "hops": 2,
        "via": "Halloway Precision",
    },
    {
        "qid": "g04",
        "question": "What is the replacement lead time on SKU-2202?",
        "route": "graph",
        "fact": "fifteen working days",
        "docs": ["supply-lines", "supplier-terms"],
        "hops": 2,
        "via": "Corvin Electronics",
    },
    {
        "qid": "g05",
        "question": "Which certification covers SKU-0455?",
        "route": "graph",
        "fact": "BS-4419",
        "docs": ["supply-lines", "supplier-terms"],
        "hops": 2,
        "via": "Meridian Components",
    },
    {
        "qid": "g06",
        "question": "Which certification covers SKU-3383?",
        "route": "graph",
        "fact": "BS-6218",
        "docs": ["supply-lines", "supplier-terms"],
        "hops": 2,
        "via": "Halloway Precision",
    },
    {
        "qid": "g07",
        "question": "Which certification covers SKU-6620?",
        "route": "graph",
        "fact": "BS-9004",
        "docs": ["supply-lines", "supplier-terms"],
        "hops": 2,
        "via": "Corvin Electronics",
    },
    {
        "qid": "g08",
        "question": "Which certification covers the Northgate Monitor Arm Dual?",
        "route": "graph",
        "fact": "BS-6218",
        "docs": ["product-sku-1140", "supply-lines", "supplier-terms"],
        "hops": 3,
        "via": "Halloway Precision",
        "note": "three hops: product name, SKU, supplier, mark",
    },
    {
        "qid": "g09",
        "question": "How long do I have to claim for a parcel lost on the way to the Isle of Man?",
        "route": "graph",
        "fact": "twenty-one days",
        "docs": ["carrier-routes", "carrier-terms"],
        "hops": 2,
        "via": "Fleetline Logistics",
    },
    {
        "qid": "g10",
        "question": "How long do I have to claim for a parcel lost on the way to Northern Ireland?",
        "route": "graph",
        "fact": "twenty-eight days",
        "docs": ["carrier-routes", "carrier-terms"],
        "hops": 2,
        "via": "Bramford Carriers",
        "note": "the serves edge is stated as 'are covered by'",
    },
    {
        "qid": "g11",
        "question": "How long do I have to claim for a parcel lost on the way to the Scottish Highlands and Islands?",
        "route": "graph",
        "fact": "forty-five days",
        "docs": ["carrier-routes", "carrier-terms"],
        "hops": 2,
        "via": "Meridian Logistics",
        "note": "needs the declared alias; the two documents name the destination differently",
    },
    {
        "qid": "g12",
        "question": "How long do I have to claim for a parcel lost on the way to the Channel Islands?",
        "route": "graph",
        "fact": "twenty-one days",
        "docs": ["carrier-routes", "carrier-terms"],
        "hops": 2,
        "via": "Fleetline Logistics",
    },
    # --- aggregates: the answer is a property of the collection ---------------
    {
        "qid": "a01",
        "question": "How many SKUs does Meridian Components supply?",
        "route": "aggregate",
        "fact": "5",
        "docs": ["supply-lines"],
        "hops": 1,
    },
    {
        "qid": "a02",
        "question": "How many SKUs does Halloway Precision supply?",
        "route": "aggregate",
        "fact": "6",
        "docs": ["supply-lines"],
        "hops": 1,
    },
    {
        "qid": "a03",
        "question": "How many SKUs does Corvin Electronics supply?",
        "route": "aggregate",
        "fact": "10",
        "docs": ["supply-lines"],
        "hops": 1,
    },
    {
        "qid": "a04",
        "question": "How many destinations does Fleetline Logistics serve?",
        "route": "aggregate",
        "fact": "2",
        "docs": ["carrier-routes"],
        "hops": 1,
    },
    {
        "qid": "a05",
        "question": "Which carrier serves the Channel Islands?",
        "route": "aggregate",
        "fact": "Fleetline Logistics",
        "docs": ["carrier-routes"],
        "hops": 1,
    },
    {
        "qid": "a06",
        "question": "How many products carry a 3-year warranty?",
        "route": "aggregate",
        "fact": "5",
        "docs": ["product-sku-2201"],
        "hops": 1,
        "note": "answerable only by counting the corpus; no passage states it",
    },
    # --- controls: one passage answers, and the router must not escalate ------
    {
        "qid": "v01",
        "question": "How is a recall notice from Meridian Components raised?",
        "route": "vector",
        "fact": "components desk",
        "docs": ["supplier-terms"],
        "hops": 1,
    },
    {
        "qid": "v02",
        "question": "What does Halloway Precision need before it will accept a return?",
        "route": "vector",
        "fact": "batch label",
        "docs": ["supplier-terms"],
        "hops": 1,
    },
    {
        "qid": "v03",
        "question": "Where is firmware for Corvin Electronics units published?",
        "route": "vector",
        "fact": "our own site",
        "docs": ["supplier-terms"],
        "hops": 1,
    },
    {
        "qid": "v04",
        "question": "How long does Fleetline Logistics keep proof of delivery?",
        "route": "vector",
        "fact": "seventy days",
        "docs": ["carrier-terms"],
        "hops": 1,
    },
    {
        "qid": "v05",
        "question": "How long does Bramford Carriers keep proof of delivery?",
        "route": "vector",
        "fact": "one hundred and eighty days",
        "docs": ["carrier-terms"],
        "hops": 1,
    },
    {
        "qid": "v06",
        "question": "Can a customer choose which carrier delivers their order?",
        "route": "vector",
        "fact": "delivery address",
        "docs": ["carrier-routes"],
        "hops": 1,
    },
)


def sha256_of(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def main() -> int:
    BRIDGE.mkdir(parents=True, exist_ok=True)
    for doc_id, body in DOCUMENTS.items():
        (BRIDGE / f"{doc_id}.md").write_text(body, encoding="utf-8")
    print(f"wrote {len(DOCUMENTS)} bridge documents to {BRIDGE.relative_to(REPO)}")

    paths = sorted(SHARED.glob("*.md")) + sorted(BRIDGE.glob("*.md"))
    texts = {path.stem: document_text(ingest(path).blocks) for path in paths}
    print(f"corpus: {len(texts)} documents ({len(DOCUMENTS)} new)")

    # --- gold triples, located by exact sentence -----------------------------
    triples: list[Triple] = []
    for doc_id, fragment, subject, predicate, obj in GOLD:
        text = texts.get(doc_id)
        if text is None:
            raise SystemExit(f"gold names {doc_id}, which is not in the corpus")
        count = text.count(fragment)
        if count != 1:
            raise SystemExit(
                f"gold fragment {fragment!r} occurs {count} times in {doc_id}; "
                "a gold located by a fragment that is not unique is a gold that "
                "will silently label the wrong span"
            )
        at = text.index(fragment)
        # The fragment locates; the *sentence* is the evidence. An edge whose
        # evidence is the locator carries half a clause, and a reader answering
        # from the edge then returns half a clause -- which is exactly how this
        # part's first run had the hand-read graph scoring below the extracted
        # one. See fsllm.graph.sentence_at.
        start, end, sentence = sentence_at(text, at, at + len(fragment))
        triples.append(
            Triple(
                subject=subject,
                predicate=predicate,
                obj=obj,
                doc_id=doc_id,
                start=start,
                end=end,
                sentence=sentence,
            )
        )
    print(f"gold: {len(triples)} triples over {len({t.doc_id for t in triples})} documents")

    # --- the property: a join question's fact is not where its entities are ---
    for question in QUESTIONS:
        if question["route"] != "graph":
            continue
        fact = str(question["fact"])
        docs = [str(d) for d in question["docs"]]  # type: ignore[union-attr]
        entry = docs[0]
        if fact_in(texts[entry], fact):
            raise SystemExit(
                f"{question['qid']}: the fact {fact!r} is already in {entry}, the document "
                "the question's own entity lives in. That is not a join."
            )
        holders = [doc for doc, text in texts.items() if fact_in(text, fact)]
        if holders != [docs[-1]]:
            raise SystemExit(
                f"{question['qid']}: the fact {fact!r} appears in {holders}, expected "
                f"only {docs[-1]}. A fact in two documents cannot pin an answer."
            )
    joins = sum(1 for q in QUESTIONS if q["route"] == "graph")
    print(f"verified: {joins} join questions pin a fact no entry document holds")

    # --- diagnostic, reported and not enforced -------------------------------
    documents = [(path.stem, ingest(path).blocks) for path in paths]
    chunks = chunk_corpus(
        documents,  # type: ignore[arg-type]
        CHUNKERS["structural"],
        ChunkPolicy(target_words=TARGET_WORDS, prepend_heading=True),
    )
    bm25 = Bm25Retriever()
    bm25.index(chunks)
    lucky = 0
    for question in QUESTIONS:
        if question["route"] != "graph":
            continue
        hits = bm25.search(str(question["question"]), 5)
        if any(fact_in(hit.chunk.text, str(question["fact"])) for hit in hits):
            lucky += 1
    print(
        f"diagnostic: BM25 at k=5 already retrieves the answering text for "
        f"{lucky}/{joins} join questions. Reported, not filtered on -- dropping "
        "them would guarantee the cheap arm scored zero."
    )

    # --- what the pattern extractor finds ------------------------------------
    extractor = PatternExtractor()
    got: list[Triple] = []
    for doc_id in sorted({t.doc_id for t in triples}):
        got.extend(extractor.extract(doc_id, texts[doc_id]))
    score = score_extraction(triples, got)
    print(f"pattern extractor over the gold's documents: {score.summarise()}")
    for predicate, (found, total) in score.by_predicate.items():
        print(f"    {predicate:<14} {found}/{total}")
    if score.recall >= 1.0:
        raise SystemExit(
            "the pattern extractor scores perfect recall on the gold, so this part "
            "cannot measure what extraction costs. Vary the phrasing."
        )

    # --- write ----------------------------------------------------------------
    (HERE / "triples.json").write_text(
        json.dumps(
            {
                "source": "authored + derived",
                "generator": "make_bridge.py",
                "note": (
                    "The gold relations for sixteen documents. `derived` is the four "
                    "bridge documents, whose text and relations were written together; "
                    "`authored` is eight of Part 07's articles, read by hand. The two "
                    "layers support different claims and the file says which is which: a "
                    "derived gold measures a pattern against the pattern that produced "
                    "it, so only the authored layer says anything about a corpus nobody "
                    "wrote for this extractor."
                ),
                "layers": {
                    "derived": sorted(DERIVED_DOCS),
                    "authored": sorted({t.doc_id for t in triples} - DERIVED_DOCS),
                },
                "aliases": ALIASES,
                "shared_corpus_sha256": sha256_of(sorted(SHARED.glob("*.md"))),
                "bridge_sha256": sha256_of(sorted(BRIDGE.glob("*.md"))),
                "triples": [
                    {
                        "subject": t.subject,
                        "predicate": t.predicate,
                        "object": t.obj,
                        "doc_id": t.doc_id,
                        "start": t.start,
                        "end": t.end,
                        "sentence": t.sentence,
                        "layer": "derived" if t.doc_id in DERIVED_DOCS else "authored",
                    }
                    for t in triples
                ],
                "pairs": [
                    {"left": left, "right": right, "same": same, "note": note}
                    for left, right, same, note in PAIRS
                ],
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    (HERE / "questions.json").write_text(
        json.dumps(
            {
                "source": "authored",
                "generator": "make_bridge.py",
                "note": (
                    "Twenty-four labelled questions over the fifty-eight-document corpus. "
                    "`route` is the arm that can answer, labelled by hand; `fact` is what "
                    "the answer must contain, matched on token boundaries by "
                    "fsllm.rag.fact_in. Part 07's frozen fifty are all `vector` by "
                    "construction -- they were written to be answerable from one span -- "
                    "and the worked example adds them rather than restating them here."
                ),
                "min_overlap": 0.5,
                "target_words": TARGET_WORDS,
                "shared_corpus_sha256": sha256_of(sorted(SHARED.glob("*.md"))),
                "bridge_sha256": sha256_of(sorted(BRIDGE.glob("*.md"))),
                "bm25_already_retrieves": lucky,
                "routes": list(QUESTIONS),
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    print("wrote triples.json and questions.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
