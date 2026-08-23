"""Generate `support_session.json` — the 60-turn session the part measures.

**Synthetic, and saying so is the point**, for the same reason as Part 03's eval
log: every token count and every dollar figure in this part has to be
re-derivable by a reader with no key and no model, and a recording of a real
session is only as reproducible as the weights that produced it.

What is fabricated is the conversation. What is not fabricated is anything
downstream of it — the token counts are measured from these exact bytes, and the
costs come from `fsllm.pricing`.

The session is built to have the shape that makes context management necessary
rather than theoretical:

* **It is long.** Sixty turns is an afternoon of support chat, not a stress test.
* **The important thing is early.** The order id arrives in turn 3 and is never
  repeated. A trimmer that drops the opening loses it, which is the argument for
  `keep_first` and the argument against naive sliding windows.
* **The middle is mostly filler.** Status chit-chat and pleasantries, which is
  what real transcripts are made of and what makes the middle the right thing to
  drop.
* **A commitment is made in the middle.** Turn 28 promises a callback. A trimmer
  that drops the middle loses it, which is the argument for compaction over
  dropping — the summary keeps the commitment, the drop does not.

That last pair is deliberate: neither strategy is right, and the part says so.

Regenerate with:

    uv run python parts/part-05-context-and-caching/data/make_session.py

Deterministic — no randomness at all — so the file is byte-identical every time.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent

ORDER_ID = "ORD-4417"

OPENING: list[tuple[str, str]] = [
    ("user", "Hi, I need help with an order that hasn't turned up."),
    (
        "assistant",
        "I can help with that. Could you give me the order id, and I'll pull up "
        "the current status?",
    ),
    (
        "user",
        f"It's {ORDER_ID}. I ordered a monitor arm and a USB-C dock on the 3rd, "
        "and the confirmation email says both shipped together.",
    ),
    (
        "assistant",
        f"Thanks — I have {ORDER_ID} here. Both items are on one shipment and "
        "the carrier last scanned it four days ago. Let me check what that scan "
        "means.",
    ),
]

# The filler. Real transcripts are mostly this: long, courteous, and carrying
# almost no information you would miss. That is why the middle is the right
# thing to give up, and why giving it up looks so harmless.
FILLER: list[tuple[str, str]] = [
    (
        "user",
        "Okay, thanks. Any idea how long that usually takes? I only ask because "
        "I took the afternoon off on Thursday specifically to be in for it, and "
        "if it is going to be next week instead I would rather know now and "
        "make other arrangements than sit here waiting again. The building has "
        "no concierge and the courier will not leave anything with a neighbour, "
        "so a missed slot genuinely means starting the whole thing over.",
    ),
    (
        "assistant",
        "Completely understood, and I am sorry you have already lost an "
        "afternoon to this. A scan gap of this kind normally clears within two "
        "working days, because the parcel is usually sitting in a depot that "
        "has not reported its inbound scan rather than genuinely lost. I am "
        "watching the tracking from my side as well and I will not need you to "
        "keep checking it. If it has not moved by Thursday morning I will treat "
        "it as lost in the network rather than delayed, which changes what I "
        "am allowed to offer you without escalating.",
    ),
    (
        "user",
        "Right. And is there anything I need to do at my end? I have had a "
        "couple of deliveries before where the driver said nobody answered, "
        "which was not true, and then the parcel went back to the depot and I "
        "had to book a redelivery through a system that did not recognise the "
        "tracking number for two days. By the time it did recognise it, the "
        "parcel had already been sent back to the sender, and nobody could tell "
        "me that had happened until I called.",
    ),
    (
        "assistant",
        "Nothing for now, and if a carded-not-in event does show up on this one "
        "I will raise it rather than asking you to book the redelivery "
        "yourself. If the carrier asks for a delivery instruction I will pass "
        "on whatever is already on your account. You do not need to be in for "
        "any redelivery we arrange from this end, and if the driver does card "
        "you without knocking, forward me a photo of the card and I will put "
        "it on the case as evidence for the claim.",
    ),
    (
        "user",
        "Understood. Should I keep the confirmation email? I have a habit of "
        "clearing my inbox out on Fridays and I do not want to throw away "
        "something that turns out to matter later, especially if this ends up "
        "as a claim rather than a delivery. I have been through one of those "
        "with a different retailer and they asked for the original order "
        "confirmation three separate times.",
    ),
    (
        "assistant",
        "Please do keep it. It is the fastest way to re-open this if anything "
        "changes after the case is closed, and it carries the item-level "
        "breakdown that our case notes summarise rather than reproduce. If you "
        "would rather not keep it in your inbox, a screenshot of the order "
        "summary is enough for our purposes. What we cannot reconstruct from "
        "our side is the delivery instruction you selected at checkout, which "
        "only appears on your copy.",
    ),
    (
        "user",
        "Sure. Is the dock the same model as the one on the product page? The "
        "photo in the listing looked slightly different from the one in the "
        "email confirmation, and I want to be certain I am getting the version "
        "with the two DisplayPort outputs rather than the older one. I have two "
        "1440p panels to drive and the single-output version would be no use "
        "to me at all.",
    ),
    (
        "assistant",
        "Yes, the listing and the shipped item are the same revision, and it is "
        "the version with two DisplayPort outputs. Nothing was substituted on "
        "this order. The product photography was refreshed last month, which is "
        "the difference you noticed; the part number on your invoice matches "
        "the current listing exactly. For two 1440p panels at 60Hz you are well "
        "within what that revision handles over a single upstream cable, so "
        "you should not need a second power supply either.",
    ),
    (
        "user",
        "Good, that is a relief. I did wonder because the photo looked slightly "
        "different and I have been caught out before by a retailer quietly "
        "changing a model number while keeping the same listing title. Is the "
        "warranty the standard two years on both items, and does it run from "
        "the order date or from whenever this thing finally arrives?",
    ),
    (
        "assistant",
        "Two years on the dock and three on the monitor arm, both from the "
        "delivery date rather than the order date, which works in your favour "
        "here given the delay. Neither warranty is affected by anything that "
        "happens to the parcel in transit -- if it arrives damaged that is a "
        "separate process and does not consume any of the warranty period. "
        "Registration is not required for either -- the invoice is the proof "
        "of purchase, which is the other reason to keep that email.",
    ),
]

# What actually fills a context window is not chat, it is the thing somebody
# pastes into it. A confirmation email and a tracking history are both ordinary,
# both long, and both almost entirely redundant after the first read -- which
# makes them the highest-value target for compaction and the clearest
# illustration of why dropping and compacting are not the same trade.

LINE_ITEMS: list[tuple[str, str, str]] = [
    ("MON-ARM-2X", "Dual monitor arm, desk clamp, silver", "89.00"),
    ("DOCK-USBC-14", "USB-C dock, 14-port, dual DisplayPort", "179.00"),
    ("CBL-DP-2M-A", "DisplayPort 1.4 cable, 2m, braided", "14.50"),
    ("CBL-DP-2M-B", "DisplayPort 1.4 cable, 2m, braided", "14.50"),
    ("PSU-135W-EU", "135W power supply, EU plug", "39.00"),
    ("MNT-VESA-100", "VESA 100x100 adapter plate", "11.25"),
    ("CLP-DESK-XL", "Reinforced desk clamp, up to 90mm", "18.00"),
    ("CBL-TIE-10", "Cable management sleeve, 1m, pack of 10", "8.75"),
    ("HUB-USB3-4", "USB 3.0 hub, 4-port, bus powered", "22.40"),
    ("CBL-C-C-1M", "USB-C to USB-C cable, 1m, 100W", "12.00"),
    ("ADP-HDMI-DP", "HDMI to DisplayPort active adapter", "26.90"),
    ("WRN-EXT-3Y", "Extended warranty, 3 years, dock only", "34.00"),
]

TRACKING_EVENTS: list[tuple[str, str]] = [
    ("03 Mar 14:02", "Order placed, payment authorised"),
    ("03 Mar 14:04", "Order confirmed, awaiting picking"),
    ("04 Mar 08:11", "Picked at Warehouse 3, Coventry"),
    ("04 Mar 09:47", "Packed, 2 parcels consolidated to 1"),
    ("04 Mar 16:30", "Collected by carrier, manifest CV-88213"),
    ("04 Mar 22:05", "Arrived at national hub, Rugby"),
    ("05 Mar 01:18", "Sorted, outbound to regional depot"),
    ("05 Mar 04:52", "Departed national hub"),
    ("05 Mar 07:30", "Arrived at regional depot, Bristol"),
    ("05 Mar 07:31", "Inbound scan recorded"),
    ("05 Mar 11:15", "Loaded to delivery round BS-14"),
    ("05 Mar 17:42", "Returned to depot, round not completed"),
    ("06 Mar 07:28", "Loaded to delivery round BS-11"),
    ("06 Mar 18:03", "Returned to depot, round not completed"),
    ("07 Mar 06:55", "Held at depot, awaiting rescan"),
    ("07 Mar 06:56", "Exception: location scan missing"),
    ("08 Mar 07:02", "No movement recorded"),
    ("09 Mar 07:02", "No movement recorded"),
    ("10 Mar 07:02", "No movement recorded"),
    ("11 Mar 07:02", "No movement recorded"),
]


def confirmation_email() -> str:
    """The order confirmation, as the customer would paste it."""
    lines = [
        "Here is the confirmation email, pasted in full so you can see exactly what I was sent:",
        "",
        "--- ORDER CONFIRMATION -------------------------------------------",
        f"Order:            {ORDER_ID}",
        "Placed:           3 March, 14:02",
        "Payment:          Visa ending 8823, authorised",
        "Delivery address: 14 Ashcombe Terrace, Flat 3, Bristol BS6 5PQ",
        "Delivery option:  Standard, 3-5 working days, leave with neighbour NO",
        "",
        f"{'SKU':<14} {'Item':<42} {'Price':>8}",
    ]
    total = 0.0
    for sku, name, price in LINE_ITEMS:
        lines.append(f"{sku:<14} {name:<42} {price:>8}")
        total += float(price)
    lines += [
        f"{'':<14} {'Subtotal':<42} {total:>8.2f}",
        f"{'':<14} {'Delivery':<42} {'0.00':>8}",
        f"{'':<14} {'VAT included':<42} {total / 6:>8.2f}",
        f"{'':<14} {'TOTAL':<42} {total:>8.2f}",
        "------------------------------------------------------------------",
    ]
    return "\n".join(lines)


def tracking_history(stalled_days: int) -> str:
    """The carrier's tracking page, pasted in.

    ``stalled_days`` extends the tail of daily "no movement" scans. A parcel
    stuck in a depot really does accumulate one of these every morning, and it
    is the most literally redundant content a context window ever holds --
    which is what makes it the right thing to compact and the wrong thing to
    re-read at full price on every turn.
    """
    lines = [
        "And this is the whole tracking history from the carrier's site. I do "
        "not understand what half of it means but you might:",
        "",
        "--- TRACKING CV-88213 --------------------------------------------",
    ]
    lines += [f"{when:<14} {what}" for when, what in TRACKING_EVENTS]
    for day in range(stalled_days):
        stamp = f"{12 + day // 24:02d} Mar {(7 + day) % 24:02d}:02"
        lines.append(f"{stamp:<14} No movement recorded; awaiting depot rescan")
    lines.append("------------------------------------------------------------------")
    return "\n".join(lines)


STALLED_DAYS = 26
"""A parcel genuinely stuck in a depot for most of a month. Longer than that and
the fixture stops being a support session and starts being a stress test."""


def prior_transcript(exchanges: int) -> str:
    """The chat the customer had last week, pasted in wholesale.

    The single most ordinary way a context window fills up, and the single best
    argument for compaction: it is long, it is nearly all redundant, and the two
    facts worth keeping out of it fit in a sentence.
    """
    lines = [
        "Before we go further -- here is the entire chat I had with your "
        "colleague last week. I was told it was all noted on the case but "
        "nothing seems to have carried over, so I am pasting it:",
        "",
        "--- PREVIOUS CHAT, 6 MARCH ---------------------------------------",
    ]
    beats = [
        (
            "me",
            "The parcel has not moved for three days and the tracking has "
            "stopped updating entirely. Can you find out where it actually is?",
        ),
        (
            "agent",
            "I have raised a trace with the carrier. These usually come back "
            "within 48 hours and I will email you the moment it does.",
        ),
        (
            "me",
            "You said 48 hours yesterday as well. Is the trace actually open, "
            "or is it queued behind something?",
        ),
        (
            "agent",
            "It is open, reference TR-40188. I can see it was acknowledged by "
            "the depot this morning, so somebody has picked it up at their end.",
        ),
        (
            "me",
            "And if the trace comes back saying they cannot find it, what "
            "happens then? Do I get a replacement or a refund?",
        ),
        (
            "agent",
            "Either, at your choice. A replacement ships same day if the stock "
            "is there; a refund takes three to five working days to clear.",
        ),
    ]
    for index in range(exchanges):
        who, what = beats[index % len(beats)]
        lines.append(f"[{who}] {what}")
    lines.append("------------------------------------------------------------------")
    return "\n".join(lines)


def pasted_block(prior_exchanges: int, stalled_days: int = STALLED_DAYS) -> list[tuple[str, str]]:
    """Six turns: three pastes and three acknowledgements."""
    return [
        ("user", confirmation_email()),
        (
            "assistant",
            "Thank you, that is helpful. I can see all twelve lines and the "
            "delivery option you chose, including the instruction not to leave "
            "with a neighbour, which explains why the driver did not attempt "
            "that. Everything on your copy matches what I have on the case.",
        ),
        ("user", tracking_history(stalled_days)),
        (
            "assistant",
            "That is the missing piece. Two rounds were loaded and returned "
            "without a delivery attempt being recorded against your address, "
            "and then the location scan drops out entirely on the 7th. That "
            "pattern usually means the parcel is physically in the depot and "
            "has fallen out of the scanning system rather than being lost.",
        ),
        ("user", prior_transcript(prior_exchanges)),
        (
            "assistant",
            "I can see all of that, and I am sorry it did not carry over -- the "
            "trace reference TR-40188 is on the case but the replacement-or-"
            "refund offer was not written down, which is why I did not repeat "
            "it back to you. It stands, and I have noted it properly now.",
        ),
    ]


# The commitment. Loses nothing to a summariser and everything to a slice.
COMMITMENT: list[tuple[str, str]] = [
    (
        "user",
        "This is getting frustrating. Can someone actually call me about it?",
    ),
    (
        "assistant",
        "That is fair. I have scheduled a callback for tomorrow between 09:00 "
        "and 11:00 on the number ending 4192, and noted on the case that a "
        "replacement is pre-approved if the carrier cannot locate the parcel.",
    ),
]

CLOSING: list[tuple[str, str]] = [
    ("user", "Has anything moved since we started talking?"),
    (
        "assistant",
        "Not yet — the tracking still shows the same scan. The callback I "
        "arranged is still booked.",
    ),
    ("user", "And you have the right number for me?"),
    (
        "assistant",
        "Yes, the one ending 4192, as noted on the case.",
    ),
    ("user", "Okay. What's the order id again, so I have it to hand?"),
    (
        "assistant",
        "It is on the case notes and I will include it in the confirmation "
        "email I send when we finish here.",
    ),
]


def build(target_turns: int = 60, *, prior_exchanges: int = 6) -> list[dict[str, str]]:
    """Opening, filler, the commitment *in the middle*, more filler, closing.

    The commitment has to land in the middle rather than at the end, because the
    middle is exactly what a keep-the-ends trimmer throws away. Putting it at the
    end would make dropping look harmless, which is the opposite of the lesson.
    """
    pasted = pasted_block(prior_exchanges)
    room = target_turns - len(OPENING) - len(pasted) - len(COMMITMENT) - len(CLOSING)
    filler = [FILLER[i % len(FILLER)] for i in range(room)]
    half = (room // 2) // 2 * 2  # keep the user/assistant pairing intact
    turns: list[tuple[str, str]] = [
        *OPENING,
        *pasted,
        *filler[:half],
        *COMMITMENT,
        *filler[half:],
        *CLOSING,
    ]
    assert len(turns) == target_turns, f"built {len(turns)}, wanted {target_turns}"
    assert turns[0][0] == "user" and turns[-1][0] == "assistant"
    return [{"role": role, "content": content} for role, content in turns]


TARGET_TOKENS = 9000
"""Comfortably past an 8192-token window minus 1024 reserved for the reply.

Sized rather than hoped for: the generator grows the stalled-scan tail until the
session actually overflows, and asserts that it did. A fixture for "the budget
binds" that quietly fits is the one defect this file cannot be allowed to have.
"""


def main() -> None:
    # Grow the redundant tail until the session is genuinely too big. Characters
    # over four is the same estimate the harness uses, so the fixture and the
    # measurement agree by construction.
    prior_exchanges = 6
    while prior_exchanges < 200:
        candidate = build(prior_exchanges=prior_exchanges)
        if sum(len(t["content"]) for t in candidate) / 4 >= TARGET_TOKENS:
            break
        prior_exchanges += 2
    turns = build(prior_exchanges=prior_exchanges)
    # The two facts the part leans on. Assert them rather than trust them: a
    # later edit to the filler could quietly move either one.
    order_turn = next(i for i, t in enumerate(turns) if ORDER_ID in t["content"])
    callback_turn = next(i for i, t in enumerate(turns) if "callback" in t["content"])
    assert order_turn < 6, f"the order id must be early, found at {order_turn}"
    assert 20 < callback_turn < len(turns) - 8, (
        f"the commitment must be in the middle, found at {callback_turn}"
    )
    approx_tokens = sum(len(t["content"]) for t in turns) // 4
    assert approx_tokens >= TARGET_TOKENS, (
        f"the session is only ~{approx_tokens} tokens; it must overflow an "
        f"8192-token window or the whole part demonstrates nothing"
    )

    payload = {
        "meta": {
            "synthetic": True,
            "why": (
                "Generated by make_session.py so every token count and dollar "
                "figure in Part 05 is re-derivable offline. The conversation is "
                "fabricated; the measurements taken from it are not."
            ),
            "turns": len(turns),
            "approx_tokens": approx_tokens,
            "stalled_days": STALLED_DAYS,
            "prior_transcript_exchanges": prior_exchanges,
            "order_id": ORDER_ID,
            "order_id_at_turn": order_turn,
            "commitment_at_turn": callback_turn,
            "shape": (
                "The order id arrives early and is never repeated; a callback "
                "commitment sits in the middle. Dropping the opening loses the "
                "first, dropping the middle loses the second, and neither "
                "strategy is right -- which is the point."
            ),
        },
        "turns": turns,
    }
    out = HERE / "support_session.json"
    with out.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=1, ensure_ascii=False)
        handle.write("\n")
    print(
        f"wrote {out.name}: {len(turns)} turns, ~{approx_tokens} tokens "
        f"({prior_exchanges} pasted prior exchanges), order id at {order_turn}, "
        f"commitment at {callback_turn}"
    )


if __name__ == "__main__":
    main()
