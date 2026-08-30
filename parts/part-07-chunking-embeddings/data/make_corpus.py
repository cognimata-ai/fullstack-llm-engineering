"""Generate the knowledge base and the frozen eval set Parts 07-11 measure against.

**Synthetic, and saying so is the point** -- the third time this repository has
made that call, for the same reason as Parts 03, 05 and 06: every number the
chapter quotes has to be re-derivable by a reader with no key, no model and no
network.

There is a second reason here, and it is a licensing one. The table of contents
nominates `ai_tutor_knowledge.jsonl` and
`rag_eval_dataset_question_context_subset_50.json` from
`towardsai/ai-tutor-rag-system`. That repository has **no licence**, which is
the most restrictive state and not the least: without a grant, default copyright
reserves all rights, and that covers the data as much as the code. So the corpus
is written here.

    uv run python parts/part-07-chunking-embeddings/data/make_corpus.py

Deterministic -- no randomness anywhere -- so the files are byte-identical on
every machine.

## What it produces

* `corpus/*.md` -- 44 knowledge-base articles for the shop Parts 05 and 06 have
  been about. Markdown, so Part 06's `ingest()` reads them and Part 07 consumes
  real `Document.blocks` rather than a bag of strings.
* `evalset.json` -- 50 questions, each pinned to the **span of the sentence that
  answers it**, in the document text as `ingest()` returns it.

## The one design decision that matters

**Gold is a span in a document, never a chunk id.** That is what lets a single
eval set survive every chunking arm, and it is why the eval set can be frozen
once and reused for the whole of Stage 2. Label against chunks and the labels
die the moment the chunker changes -- which is exactly why the audited pool's
eval sets, whose gold is a chunk, cannot compare two chunkers at all.

A retrieved chunk counts as relevant when it covers at least
`MIN_OVERLAP` of the gold span. That is the standard span-overlap rule, and it
has a useful property: a chunker that cuts the answering sentence in half is
*partially* penalised rather than let off, which is the boundary damage Part 09
comes back to.

## The corpus is built to be hard in three specific ways

**Near-duplicate articles.** Consumer returns and business returns say similar
things with different numbers. Fourteen product pages differ only in their
specifications. A retriever that matches on topic rather than on detail gets
these wrong, and a real knowledge base is full of them.

**Half the questions are paraphrases.** Twenty-five questions reuse the
article's own wording (`kind="lexical"`); twenty-five deliberately avoid it
(`kind="paraphrase"`). An eval set made only of the first kind measures string
overlap and reports it as retrieval quality -- which flatters BM25 and hides
what a dense encoder is for. Reporting the split is the point.

**Facts are single sentences.** Every answer is one sentence in one article, and
the generator asserts it appears exactly once in the whole corpus. A question
with two valid answers makes recall unmeasurable, and finding that out after the
bake-off is too late.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from fsllm.ingest import ingest

HERE = Path(__file__).parent
CORPUS = HERE / "corpus"

MIN_OVERLAP = 0.5
"""Share of the gold span a chunk must cover to count as relevant."""


@dataclass(frozen=True, slots=True)
class Article:
    slug: str
    title: str
    category: str
    sections: list[tuple[str, list[str]]] = field(default_factory=list)

    def markdown(self) -> str:
        lines = [f"# {self.title}", "", f"*Category: {self.category}*", ""]
        for heading, paragraphs in self.sections:
            lines += [f"## {heading}", ""]
            for paragraph in paragraphs:
                lines += [paragraph, ""]
        return "\n".join(lines).rstrip() + "\n"


@dataclass(frozen=True, slots=True)
class Question:
    qid: str
    text: str
    fact: str
    kind: str


# --- the shop -----------------------------------------------------------------
# Northgate Electronics, the retailer Part 05's support session and Part 06's
# document corpus are both about. Reusing it is not decoration: the capstone is
# that shop's support agent, and by Part 09 it answers from these articles.

PRODUCTS: list[tuple[str, str, str, str, str, str]] = [
    # sku, name, headline spec, second spec, warranty years, price
    (
        "SKU-2201",
        "Northgate USB-C Dock 4K",
        "two 4K displays at 60Hz",
        "100W power delivery",
        "3",
        "89.99",
    ),
    (
        "SKU-2202",
        "Northgate USB-C Dock 8K",
        "one 8K display at 30Hz",
        "140W power delivery",
        "3",
        "159.99",
    ),
    (
        "SKU-1140",
        "Northgate Monitor Arm Dual",
        "two screens up to 32 inches",
        "a 9kg limit per arm",
        "5",
        "54.50",
    ),
    (
        "SKU-1141",
        "Northgate Monitor Arm Single",
        "one screen up to 34 inches",
        "a 12kg limit",
        "5",
        "34.00",
    ),
    (
        "SKU-0907",
        "Northgate HDMI Cable 2m",
        "8K at 60Hz over HDMI 2.1",
        "48Gbps bandwidth",
        "2",
        "9.99",
    ),
    (
        "SKU-0908",
        "Northgate HDMI Cable 5m",
        "4K at 120Hz over HDMI 2.1",
        "an active signal booster",
        "2",
        "17.49",
    ),
    (
        "SKU-3382",
        "Northgate Cable Tray 600mm",
        "a 600mm usable width",
        "a 4kg cable load",
        "2",
        "14.00",
    ),
    (
        "SKU-3383",
        "Northgate Cable Tray 900mm",
        "a 900mm usable width",
        "a 6kg cable load",
        "2",
        "19.50",
    ),
    (
        "SKU-7712",
        "Northgate Laptop Riser",
        "six height positions",
        "an 8kg laptop limit",
        "2",
        "22.00",
    ),
    ("SKU-7713", "Northgate Footrest", "a 12 degree tilt range", "a non-slip base", "2", "26.00"),
    (
        "SKU-0455",
        "Northgate Desk Grommet 80mm",
        "an 80mm cut-out",
        "a brush seal insert",
        "1",
        "3.25",
    ),
    (
        "SKU-5510",
        "Northgate Webcam 1440p",
        "1440p at 30 frames per second",
        "a 78 degree field of view",
        "2",
        "64.00",
    ),
    (
        "SKU-5511",
        "Northgate Headset Wired",
        "a 32 ohm impedance",
        "an inline microphone mute",
        "2",
        "39.00",
    ),
    (
        "SKU-6620",
        "Northgate KVM Switch",
        "two computers on one display",
        "USB 3.2 Gen 2 passthrough",
        "3",
        "78.00",
    ),
    (
        "SKU-6621",
        "Northgate KVM Switch Quad",
        "four computers on two displays",
        "a wired desktop selector",
        "3",
        "142.00",
    ),
    (
        "SKU-2203",
        "Northgate Thunderbolt Dock",
        "three 4K displays at 60Hz",
        "96W power delivery",
        "3",
        "229.00",
    ),
    (
        "SKU-1142",
        "Northgate Monitor Arm Heavy",
        "one screen up to 49 inches",
        "a 20kg limit",
        "5",
        "72.00",
    ),
    (
        "SKU-0909",
        "Northgate DisplayPort Cable 2m",
        "4K at 165Hz over DisplayPort 1.4",
        "Display Stream Compression",
        "2",
        "12.99",
    ),
    (
        "SKU-0910",
        "Northgate USB-C Cable 1m",
        "40Gbps data over USB4",
        "240W charging",
        "2",
        "21.00",
    ),
    (
        "SKU-3384",
        "Northgate Cable Spine",
        "a 1200mm vertical run",
        "a 3kg cable load",
        "2",
        "28.00",
    ),
    (
        "SKU-7714",
        "Northgate Standing Desk Mat",
        "a 20mm cushioned deck",
        "a bevelled non-trip edge",
        "1",
        "44.00",
    ),
    (
        "SKU-5512",
        "Northgate Webcam 4K",
        "4K at 30 frames per second",
        "a 90 degree field of view",
        "2",
        "119.00",
    ),
    (
        "SKU-5513",
        "Northgate Headset Wireless",
        "a 28 hour battery life",
        "a dual-device Bluetooth link",
        "2",
        "89.00",
    ),
    (
        "SKU-6622",
        "Northgate Presentation Remote",
        "a 30 metre wireless range",
        "a rechargeable cell",
        "2",
        "31.00",
    ),
]

REGIONS: list[tuple[str, str, str, str]] = [
    # slug, region, working days, note
    (
        "uk-mainland",
        "UK mainland",
        "one",
        "orders placed before 4pm are dispatched the same working day",
    ),
    (
        "uk-highlands",
        "the Scottish Highlands and Islands",
        "three",
        "the carrier adds a rural surcharge of four pounds",
    ),
    (
        "northern-ireland",
        "Northern Ireland",
        "three",
        "a customs declaration is raised automatically",
    ),
    (
        "channel-islands",
        "the Channel Islands",
        "five",
        "VAT is removed at checkout and local import charges may apply on arrival",
    ),
    (
        "isle-of-man",
        "the Isle of Man",
        "three",
        "the order is treated as a UK domestic shipment for VAT",
    ),
    (
        "republic-of-ireland",
        "the Republic of Ireland",
        "four",
        "duty is prepaid at checkout under the delivered-duty-paid terms",
    ),
]


def product_articles() -> list[Article]:
    """Fourteen product pages that differ only in their specifications.

    The hard case for retrieval, and the ordinary case for a shop. A retriever
    that matches on topic returns the dock page for a question about the other
    dock; only the detail separates them.
    """
    out: list[Article] = []
    for sku, name, first, second, years, price in PRODUCTS:
        out.append(
            Article(
                slug=f"product-{sku.lower()}",
                title=f"{name} ({sku})",
                category="Products",
                sections=[
                    (
                        "Specification",
                        [
                            f"The {name} supports {first} and is rated for {second}.",
                            f"It is stocked as {sku} and sells for {price} pounds including VAT.",
                        ],
                    ),
                    (
                        "In the box",
                        [
                            f"Every {name} ships with a printed quick-start card and the mounting "
                            "or connection hardware it needs; no separate accessory kit is "
                            "required for a standard desk installation.",
                            "Packaging is plastic-free and is collected for recycling on a "
                            "later delivery if it is left flat beside the parcel.",
                        ],
                    ),
                    (
                        "Compatibility",
                        [
                            f"The {name} is tested against Windows, macOS and Ubuntu on the "
                            "hardware we sell, and needs no vendor driver on any of them.",
                            "Behaviour on a laptop that limits what a single port can carry is "
                            "covered in the troubleshooting articles rather than here, because "
                            "the limit is the laptop's rather than the product's.",
                        ],
                    ),
                    (
                        "Warranty and support",
                        [
                            f"The {name} carries a {years}-year warranty from the delivery date.",
                            "Register the serial number in your account to speed up any later claim, "
                            "though registration is not a condition of the warranty.",
                        ],
                    ),
                ],
            )
        )
    return out


def region_articles() -> list[Article]:
    out: list[Article] = []
    for slug, region, days, note in REGIONS:
        out.append(
            Article(
                slug=f"delivery-{slug}",
                title=f"Delivery to {region}",
                category="Delivery",
                sections=[
                    (
                        "Standard service",
                        [
                            f"Standard delivery to {region} takes {days} working days from dispatch.",
                            f"For this destination {note}.",
                        ],
                    ),
                    (
                        "What can delay it",
                        [
                            "A parcel can sit at a depot over a weekend or a bank holiday without "
                            "any scan appearing, which is normal and not a sign that it is lost.",
                            f"Severe weather affecting {region} suspends the service-level "
                            "guarantee for as long as the carrier's own disruption notice "
                            "stands, and the delivery estimate on the order page is updated "
                            "rather than removed.",
                        ],
                    ),
                    (
                        "Returns from this destination",
                        [
                            f"A return from {region} uses the same prepaid label as the rest of "
                            "the network, and the refund is issued when the parcel is booked in "
                            "at Bristol rather than when it is collected.",
                            "Collection is arranged through the carrier's own portal, and the "
                            "reference on the label is the order number without its prefix.",
                        ],
                    ),
                ],
            )
        )
    return out


WRITTEN: list[Article] = [
    Article(
        slug="returns-window",
        title="Returns: the thirty-day window",
        category="Returns",
        sections=[
            (
                "How long you have",
                [
                    "A customer may return any unused item within thirty days of delivery for a "
                    "full refund.",
                    "The thirty days run from the delivery scan rather than from the order date, "
                    "because a parcel that sat in a depot for a week is not the customer's problem.",
                ],
            ),
            (
                "Condition",
                [
                    "The item must be unused and in its original packaging, although opening the "
                    "box to inspect the contents does not count as use.",
                    "Software, downloadable licences and opened consumables are outside the "
                    "window once the licence key has been revealed.",
                ],
            ),
            (
                "Small items",
                [
                    "Cables, adapters and consumables under twenty pounds do not need to be sent "
                    "back at all; refund them and tell the customer to keep or recycle the item.",
                ],
            ),
        ],
    ),
    Article(
        slug="returns-business",
        title="Returns: business accounts",
        category="Returns",
        sections=[
            (
                "A different window",
                [
                    "Business accounts have sixty days to return an unused item rather than the "
                    "thirty consumers get.",
                    "The longer window exists because procurement teams often order ahead of a "
                    "fit-out and open the boxes weeks later.",
                ],
            ),
            (
                "Restocking",
                [
                    "A business return of more than ten identical units is subject to a ten per "
                    "cent restocking fee.",
                    "The fee is waived when the return is caused by a picking error on our side.",
                ],
            ),
        ],
    ),
    Article(
        slug="returns-damaged",
        title="Returns: items that arrive damaged",
        category="Returns",
        sections=[
            (
                "Replacement first",
                [
                    "Never ask a customer to return a damaged item before the replacement is "
                    "sent; send the replacement first and collect the damaged one afterwards.",
                    "A photograph of the damage is enough evidence to raise the replacement, and "
                    "no return label needs to be issued before it ships.",
                ],
            ),
            (
                "Damage found later",
                [
                    "Damage reported more than fourteen days after delivery is handled under the "
                    "warranty rather than as a delivery claim.",
                ],
            ),
        ],
    ),
    Article(
        slug="refunds-timing",
        title="Refunds: when the money arrives",
        category="Refunds",
        sections=[
            (
                "Card refunds",
                [
                    "A card refund is issued the same working day the return is booked in and "
                    "reaches the account in three to five working days.",
                    "The delay is the card scheme's, not ours, and it cannot be shortened by "
                    "reissuing the refund.",
                ],
            ),
            (
                "Other methods",
                [
                    "A refund to a bank transfer is paid within one working day of the return "
                    "being booked in.",
                    "Store credit is available immediately and does not expire.",
                ],
            ),
        ],
    ),
    Article(
        slug="refunds-approval",
        title="Refunds: approval and escalation",
        category="Refunds",
        sections=[
            (
                "The threshold",
                [
                    "A refund above two hundred pounds must be approved by a supervisor before "
                    "it is issued.",
                    "The approval is recorded against the order with the reason and the name of "
                    "the supervisor who gave it.",
                ],
            ),
            (
                "Second refunds",
                [
                    "A second refund on an order that has already been refunded once always goes "
                    "to a supervisor, whatever the amount.",
                ],
            ),
        ],
    ),
    Article(
        slug="delivery-tracking",
        title="Tracking: what the scans mean",
        category="Delivery",
        sections=[
            (
                "Reading the history",
                [
                    "A tracking history with four or more scans generates a support contact about "
                    "twelve per cent of the time, against three per cent for a history with two.",
                    "Customers do not mind a parcel taking three days; they mind not knowing "
                    "where it is.",
                ],
            ),
            (
                "Stale data",
                [
                    "The order lookup tool refuses to answer when its data is more than fifteen "
                    "minutes old, and shows the age of what it returns.",
                ],
            ),
        ],
    ),
    Article(
        slug="delivery-missing",
        title="A parcel that has not arrived",
        category="Delivery",
        sections=[
            (
                "Before raising a claim",
                [
                    "A parcel is not treated as lost until seven working days have passed since "
                    "the last carrier scan.",
                    "Check with neighbours and any safe place nominated at checkout first, "
                    "because most parcels marked delivered are found within a few hours.",
                ],
            ),
            (
                "Raising the claim",
                [
                    "Once the parcel is declared lost we ship a replacement immediately and "
                    "recover the cost from the carrier ourselves.",
                    "Never promise a delivery date that the carrier has not confirmed.",
                ],
            ),
        ],
    ),
    Article(
        slug="delivery-collection",
        title="Click and collect",
        category="Delivery",
        sections=[
            (
                "How it works",
                [
                    "A click-and-collect order is held at the Bristol counter for fourteen days "
                    "before it is returned to stock and refunded.",
                    "Collection requires the order number and any photographic identification in "
                    "the name on the order.",
                ],
            ),
        ],
    ),
    Article(
        slug="warranty-standard",
        title="Warranty: what is covered",
        category="Warranty",
        sections=[
            (
                "Cover",
                [
                    "The warranty covers manufacturing defects and component failure under normal "
                    "office use.",
                    "It does not cover accidental damage, liquid ingress, or a cable that has "
                    "been cut or crushed.",
                ],
            ),
            (
                "What we do",
                [
                    "A warranty claim inside the first year is settled by replacement; after the "
                    "first year it is settled by repair where a repair is possible.",
                ],
            ),
        ],
    ),
    Article(
        slug="warranty-claim",
        title="Warranty: making a claim",
        category="Warranty",
        sections=[
            (
                "What we need",
                [
                    "A warranty claim needs the order number, the serial number and a short "
                    "description of the fault.",
                    "A proof of purchase from a third-party reseller is accepted provided the "
                    "serial number matches a unit we distributed.",
                ],
            ),
            (
                "How long it takes",
                [
                    "A warranty replacement is dispatched within two working days of the faulty "
                    "unit being received.",
                ],
            ),
        ],
    ),
    Article(
        slug="warranty-extended",
        title="Extended warranty",
        category="Warranty",
        sections=[
            (
                "Buying it",
                [
                    "An extended warranty may be bought within ninety days of the original "
                    "delivery and adds two years to the standard cover.",
                    "It costs twelve per cent of the item price and is not available on cables or "
                    "consumables.",
                ],
            ),
        ],
    ),
    Article(
        slug="account-vat",
        title="VAT receipts and invoices",
        category="Billing",
        sections=[
            (
                "Getting one",
                [
                    "A VAT invoice is available from the order page as soon as the order has "
                    "shipped, and is not issued before dispatch.",
                    "Our VAT registration number is 428 7719 03 and appears on every invoice.",
                ],
            ),
            (
                "Corrections",
                [
                    "A company name or address on an invoice can be corrected once, within "
                    "thirty days of the invoice date.",
                ],
            ),
        ],
    ),
    Article(
        slug="account-business",
        title="Business account terms",
        category="Billing",
        sections=[
            (
                "Payment terms",
                [
                    "Approved business accounts are invoiced on thirty-day terms from the "
                    "invoice date rather than paying at checkout.",
                    "Late payment interest is charged at eight per cent above base rate under the "
                    "Late Payment of Commercial Debts Act.",
                ],
            ),
            (
                "Credit limits",
                [
                    "A new business account starts with a two thousand pound credit limit, "
                    "reviewed after three settled invoices.",
                ],
            ),
        ],
    ),
    Article(
        slug="billing-payment-methods",
        title="How you can pay",
        category="Billing",
        sections=[
            (
                "Accepted methods",
                [
                    "We accept Visa, Mastercard, American Express, Apple Pay, Google Pay and bank "
                    "transfer.",
                    "American Express is not available on business accounts settled on invoice.",
                ],
            ),
            (
                "Authorisation",
                [
                    "A card is authorised at checkout and charged at dispatch, so the amount "
                    "shows as pending until the parcel leaves the warehouse.",
                ],
            ),
        ],
    ),
    Article(
        slug="billing-failed-payment",
        title="A payment that did not go through",
        category="Billing",
        sections=[
            (
                "What happens",
                [
                    "A failed payment holds the order for forty-eight hours before it is "
                    "cancelled and the stock released.",
                    "The most common cause is an address mismatch between the card and the "
                    "billing address rather than a lack of funds.",
                ],
            ),
        ],
    ),
    Article(
        slug="troubleshoot-dock-no-display",
        title="Dock: no display on one screen",
        category="Troubleshooting",
        sections=[
            (
                "First checks",
                [
                    "A dock that drives one screen but not the second is almost always a laptop "
                    "limitation rather than a fault in the dock.",
                    "Check whether the laptop supports two external displays over a single "
                    "USB-C port before replacing anything.",
                ],
            ),
            (
                "If both screens are dead",
                [
                    "Unplug the dock from power for thirty seconds before reconnecting it, which "
                    "clears the internal controller state.",
                ],
            ),
        ],
    ),
    Article(
        slug="troubleshoot-dock-power",
        title="Dock: the laptop is not charging",
        category="Troubleshooting",
        sections=[
            (
                "Power budget",
                [
                    "A dock delivers less power to the laptop when several bus-powered devices "
                    "are attached, so remove them before testing charging.",
                    "A laptop that needs more than the dock's rated output will charge slowly or "
                    "only while asleep, which is expected behaviour and not a fault.",
                ],
            ),
        ],
    ),
    Article(
        slug="troubleshoot-monitor-arm-drift",
        title="Monitor arm: the screen sags",
        category="Troubleshooting",
        sections=[
            (
                "Tension",
                [
                    "A monitor arm that sags needs its gas spring tension increased with the "
                    "supplied hex key, turning clockwise.",
                    "Set the tension with the screen mounted, because an unloaded arm cannot be "
                    "adjusted accurately.",
                ],
            ),
        ],
    ),
    Article(
        slug="troubleshoot-hdmi-flicker",
        title="HDMI: the picture flickers",
        category="Troubleshooting",
        sections=[
            (
                "Cable length",
                [
                    "Flicker at high refresh rates over a run longer than three metres is usually "
                    "signal loss and needs an active cable.",
                    "Reducing the refresh rate from 120Hz to 60Hz confirms the diagnosis in "
                    "under a minute.",
                ],
            ),
        ],
    ),
    Article(
        slug="troubleshoot-firmware",
        title="Firmware updates",
        category="Troubleshooting",
        sections=[
            (
                "When to update",
                [
                    "Firmware should only be updated when a support agent has identified a fault "
                    "that a specific release fixes.",
                    "An interrupted firmware update can leave a dock unusable, and that is not "
                    "covered by the warranty.",
                ],
            ),
        ],
    ),
    Article(
        slug="recycling-weee",
        title="Recycling old equipment",
        category="Sustainability",
        sections=[
            (
                "Take-back",
                [
                    "We take back any old item of the same type free of charge when a replacement "
                    "is delivered, under the WEEE regulations.",
                    "Packaging is collected for recycling on the same visit if it is left flat "
                    "beside the parcel.",
                ],
            ),
        ],
    ),
    Article(
        slug="price-match",
        title="Price matching",
        category="Policy",
        sections=[
            (
                "What we match",
                [
                    "We match a lower price from a UK retailer holding stock, for seven days "
                    "after the order date.",
                    "Marketplace listings, auction sites and clearance stock are excluded from "
                    "price matching.",
                ],
            ),
        ],
    ),
    Article(
        slug="security-account",
        title="Account security",
        category="Policy",
        sections=[
            (
                "Verifying a caller",
                [
                    "An agent must verify the order number and the postcode before discussing any "
                    "order detail on a call.",
                    "Never read a full card number back to a customer, and never accept one in a "
                    "chat message.",
                ],
            ),
        ],
    ),
    Article(
        slug="escalation",
        title="When to escalate to a supervisor",
        category="Policy",
        sections=[
            (
                "Always escalate",
                [
                    "Escalate whenever the customer asks for a human, whenever a refund would "
                    "exceed two hundred pounds, and whenever the same order has been refunded "
                    "before.",
                    "An escalation that is not recorded against the order did not happen, and the "
                    "next agent starts from nothing.",
                ],
            ),
        ],
    ),
]


# --- the questions ------------------------------------------------------------
# Fifty, and the split matters as much as the count. `lexical` reuses the
# article's own words; `paraphrase` deliberately does not. An eval set made only
# of the first kind measures string overlap and calls it retrieval quality.

QUESTIONS: list[Question] = [
    Question(
        "q01",
        "How many days do I have to return an unused item?",
        "A customer may return any unused item within thirty days of delivery for a full refund.",
        "lexical",
    ),
    Question(
        "q02",
        "If a courier leaves my parcel sitting in a warehouse for a week, does that eat into my window to send it back?",
        "The thirty days run from the delivery scan rather than from the order date, because a parcel that sat in a depot for a week is not the customer's problem.",
        "paraphrase",
    ),
    Question(
        "q03",
        "Does opening the box to look at something count as using it?",
        "The item must be unused and in its original packaging, although opening the box to inspect the contents does not count as use.",
        "paraphrase",
    ),
    Question(
        "q04",
        "Do I have to post back a cheap cable?",
        "Cables, adapters and consumables under twenty pounds do not need to be sent back at all; refund them and tell the customer to keep or recycle the item.",
        "paraphrase",
    ),
    Question(
        "q05",
        "How long do business accounts have to return an item?",
        "Business accounts have sixty days to return an unused item rather than the thirty consumers get.",
        "lexical",
    ),
    Question(
        "q06",
        "Is there a charge for sending back a large quantity of the same thing?",
        "A business return of more than ten identical units is subject to a ten per cent restocking fee.",
        "paraphrase",
    ),
    Question(
        "q07",
        "When is the restocking fee waived?",
        "The fee is waived when the return is caused by a picking error on our side.",
        "lexical",
    ),
    Question(
        "q08",
        "Something turned up broken. Do I have to send it back before you replace it?",
        "Never ask a customer to return a damaged item before the replacement is sent; send the replacement first and collect the damaged one afterwards.",
        "paraphrase",
    ),
    Question(
        "q09",
        "What evidence do you need to raise a replacement for damage?",
        "A photograph of the damage is enough evidence to raise the replacement, and no return label needs to be issued before it ships.",
        "lexical",
    ),
    Question(
        "q10",
        "I only noticed the dent three weeks later. How is that handled?",
        "Damage reported more than fourteen days after delivery is handled under the warranty rather than as a delivery claim.",
        "paraphrase",
    ),
    Question(
        "q11",
        "How long does a card refund take to arrive?",
        "A card refund is issued the same working day the return is booked in and reaches the account in three to five working days.",
        "lexical",
    ),
    Question(
        "q12",
        "Can you make the money come back faster by doing it again?",
        "The delay is the card scheme's, not ours, and it cannot be shortened by reissuing the refund.",
        "paraphrase",
    ),
    Question(
        "q13",
        "How quickly is a bank transfer refund paid?",
        "A refund to a bank transfer is paid within one working day of the return being booked in.",
        "lexical",
    ),
    Question(
        "q14",
        "Does shop credit run out after a while?",
        "Store credit is available immediately and does not expire.",
        "paraphrase",
    ),
    Question(
        "q15",
        "Above what amount does a refund need sign-off?",
        "A refund above two hundred pounds must be approved by a supervisor before it is issued.",
        "paraphrase",
    ),
    Question(
        "q16",
        "What gets written down when a supervisor approves a refund?",
        "The approval is recorded against the order with the reason and the name of the supervisor who gave it.",
        "lexical",
    ),
    Question(
        "q17",
        "The customer has already had money back once on this order and wants more. What now?",
        "A second refund on an order that has already been refunded once always goes to a supervisor, whatever the amount.",
        "paraphrase",
    ),
    Question(
        "q18",
        "Does the number of tracking scans affect how often people contact support?",
        "A tracking history with four or more scans generates a support contact about twelve per cent of the time, against three per cent for a history with two.",
        "lexical",
    ),
    Question(
        "q19",
        "What actually annoys customers about slow delivery?",
        "Customers do not mind a parcel taking three days; they mind not knowing where it is.",
        "paraphrase",
    ),
    Question(
        "q20",
        "What does the order lookup tool do when its information is old?",
        "The order lookup tool refuses to answer when its data is more than fifteen minutes old, and shows the age of what it returns.",
        "lexical",
    ),
    Question(
        "q21",
        "How long before you treat a parcel as lost?",
        "A parcel is not treated as lost until seven working days have passed since the last carrier scan.",
        "paraphrase",
    ),
    Question(
        "q22",
        "It says delivered but nothing is here. What should I do first?",
        "Check with neighbours and any safe place nominated at checkout first, because most parcels marked delivered are found within a few hours.",
        "paraphrase",
    ),
    Question(
        "q23",
        "Who chases the courier for the money when a parcel goes missing?",
        "Once the parcel is declared lost we ship a replacement immediately and recover the cost from the carrier ourselves.",
        "paraphrase",
    ),
    Question(
        "q24",
        "How long is a click and collect order held?",
        "A click-and-collect order is held at the Bristol counter for fourteen days before it is returned to stock and refunded.",
        "lexical",
    ),
    Question(
        "q25",
        "What do I need to bring to pick an order up?",
        "Collection requires the order number and any photographic identification in the name on the order.",
        "paraphrase",
    ),
    Question(
        "q26",
        "Is spilling coffee on it covered?",
        "It does not cover accidental damage, liquid ingress, or a cable that has been cut or crushed.",
        "paraphrase",
    ),
    Question(
        "q27",
        "Do you replace or repair a faulty unit?",
        "A warranty claim inside the first year is settled by replacement; after the first year it is settled by repair where a repair is possible.",
        "lexical",
    ),
    Question(
        "q28",
        "What information do you need for a warranty claim?",
        "A warranty claim needs the order number, the serial number and a short description of the fault.",
        "lexical",
    ),
    Question(
        "q29",
        "I bought it from another shop. Is it still covered?",
        "A proof of purchase from a third-party reseller is accepted provided the serial number matches a unit we distributed.",
        "paraphrase",
    ),
    Question(
        "q30",
        "How soon does a warranty replacement ship?",
        "A warranty replacement is dispatched within two working days of the faulty unit being received.",
        "lexical",
    ),
    Question(
        "q31",
        "Can I buy longer cover later on?",
        "An extended warranty may be bought within ninety days of the original delivery and adds two years to the standard cover.",
        "paraphrase",
    ),
    Question(
        "q32",
        "What does extended cover cost?",
        "It costs twelve per cent of the item price and is not available on cables or consumables.",
        "paraphrase",
    ),
    Question(
        "q33",
        "When can I download the VAT invoice?",
        "A VAT invoice is available from the order page as soon as the order has shipped, and is not issued before dispatch.",
        "lexical",
    ),
    Question(
        "q34",
        "What is your VAT number?",
        "Our VAT registration number is 428 7719 03 and appears on every invoice.",
        "lexical",
    ),
    Question(
        "q35",
        "I put the wrong company name on an order. Can that be fixed?",
        "A company name or address on an invoice can be corrected once, within thirty days of the invoice date.",
        "paraphrase",
    ),
    Question(
        "q36",
        "How long do approved business accounts get to pay?",
        "Approved business accounts are invoiced on thirty-day terms from the invoice date rather than paying at checkout.",
        "lexical",
    ),
    Question(
        "q37",
        "What happens if a company pays an invoice late?",
        "Late payment interest is charged at eight per cent above base rate under the Late Payment of Commercial Debts Act.",
        "paraphrase",
    ),
    Question(
        "q38",
        "How much can a new company spend before paying?",
        "A new business account starts with a two thousand pound credit limit, reviewed after three settled invoices.",
        "paraphrase",
    ),
    Question(
        "q39",
        "Which cards do you take?",
        "We accept Visa, Mastercard, American Express, Apple Pay, Google Pay and bank transfer.",
        "paraphrase",
    ),
    Question(
        "q40",
        "When is my card actually charged?",
        "A card is authorised at checkout and charged at dispatch, so the amount shows as pending until the parcel leaves the warehouse.",
        "lexical",
    ),
    Question(
        "q41",
        "My payment was declined. How long do I have before the order goes?",
        "A failed payment holds the order for forty-eight hours before it is cancelled and the stock released.",
        "paraphrase",
    ),
    Question(
        "q42",
        "Why do card payments usually fail here?",
        "The most common cause is an address mismatch between the card and the billing address rather than a lack of funds.",
        "paraphrase",
    ),
    Question(
        "q43",
        "Only one of my two monitors works through the dock. Is the dock broken?",
        "A dock that drives one screen but not the second is almost always a laptop limitation rather than a fault in the dock.",
        "paraphrase",
    ),
    Question(
        "q44",
        "Neither screen is showing anything through the dock. What now?",
        "Unplug the dock from power for thirty seconds before reconnecting it, which clears the internal controller state.",
        "paraphrase",
    ),
    Question(
        "q45",
        "My laptop charges very slowly through the dock. Is that a fault?",
        "A laptop that needs more than the dock's rated output will charge slowly or only while asleep, which is expected behaviour and not a fault.",
        "paraphrase",
    ),
    Question(
        "q46",
        "The monitor arm keeps drooping. How do I fix it?",
        "A monitor arm that sags needs its gas spring tension increased with the supplied hex key, turning clockwise.",
        "paraphrase",
    ),
    Question(
        "q47",
        "The picture keeps dropping out on a long cable run.",
        "Flicker at high refresh rates over a run longer than three metres is usually signal loss and needs an active cable.",
        "paraphrase",
    ),
    Question(
        "q48",
        "Should I install the latest firmware to be safe?",
        "Firmware should only be updated when a support agent has identified a fault that a specific release fixes.",
        "paraphrase",
    ),
    Question(
        "q49",
        "Will you take away my old one?",
        "We take back any old item of the same type free of charge when a replacement is delivered, under the WEEE regulations.",
        "paraphrase",
    ),
    Question(
        "q50",
        "Do you match prices from auction sites?",
        "Marketplace listings, auction sites and clearance stock are excluded from price matching.",
        "lexical",
    ),
]


def articles() -> list[Article]:
    """Every article, in a stable order."""
    return sorted(
        [*WRITTEN, *product_articles(), *region_articles()],
        key=lambda article: article.slug,
    )


def main() -> int:
    CORPUS.mkdir(parents=True, exist_ok=True)
    for stale in CORPUS.glob("*.md"):
        stale.unlink()

    written = articles()
    for article in written:
        (CORPUS / f"{article.slug}.md").write_text(article.markdown(), encoding="utf-8")

    # Read them back through Part 06's router, so the offsets the eval set pins
    # are offsets into exactly what the rest of Stage 2 will see.
    texts: dict[str, str] = {}
    for article in written:
        document = ingest(CORPUS / f"{article.slug}.md")
        assert document.ok, f"{article.slug} did not survive its own ingestion"
        texts[article.slug] = document.text()

    cases = []
    for question in QUESTIONS:
        found = [
            (slug, text.index(question.fact))
            for slug, text in sorted(texts.items())
            if question.fact in text
        ]
        assert len(found) == 1, (
            f"{question.qid}: the answering sentence appears in {len(found)} documents "
            f"({[slug for slug, _ in found]}). A question with two valid answers makes "
            "recall unmeasurable."
        )
        slug, start = found[0]
        cases.append(
            {
                "qid": question.qid,
                "question": question.text,
                "kind": question.kind,
                "doc_id": slug,
                "start": start,
                "end": start + len(question.fact),
                "answer": question.fact,
            }
        )

    lexical = sum(1 for case in cases if case["kind"] == "lexical")
    corpus_hash = hashlib.sha256(
        b"".join((CORPUS / f"{article.slug}.md").read_bytes() for article in written)
    ).hexdigest()
    payload = {
        "synthetic": True,
        "generator": "make_corpus.py",
        "note": (
            "Gold is a character span in the document text as fsllm.ingest returns it, "
            "never a chunk id. That is what lets one eval set survive every chunking "
            "arm, and it is the whole reason this set can be frozen once."
        ),
        "min_overlap": MIN_OVERLAP,
        "documents": len(written),
        "corpus_sha256": corpus_hash,
        "cases": cases,
    }
    (HERE / "evalset.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    words = sum(len(text.split()) for text in texts.values())
    print(f"  {len(written)} articles, {words:,} words")
    print(f"  {len(cases)} questions: {lexical} lexical, {len(cases) - lexical} paraphrase")
    print(f"  corpus sha256 {corpus_hash[:16]}…")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
