"""Every authored row Part 24 ships, in one file so each can be read and argued with.

Four fixtures live here, and the reason they are *authored* rather than recorded
is different for each -- which is the distinction this repository has drawn since
Part 10: **record what is deterministic, author what is not, and say which.**

* :data:`READING_ONE` and :data:`FLIPS` -- one person's grades for the hundred
  responses in ``upstream/eval-example-data.json``, and the four places a second
  pass over the same rubric landed somewhere else. A person's grade cannot be
  recorded because there is no function to record. It is the reference every
  judge in this part is scored against, and it is one reader, which is why the
  second pass is here too: an intra-reader agreement is an *upper* bound on what
  two people would reach, and quoting it as if it were the inter-annotator
  ceiling would flatter every judge below it.

* :data:`REPLIES` -- the shapes a judge's answer actually arrives in. Authored
  because a real collection of them would be a recording of one model on one
  day, and the point is the *harness*: what it does with a reply it cannot read.
  Every one of these is a shape seen in the wild, and one of them parses
  cleanly and is still wrong.

* :data:`PAIRS` -- a pairwise judge's preference over the same answer pair shown
  both ways round. Authored, and it measures the **probe**, not a model: the
  probe's own validity is established against
  :class:`fsllm.instrument.FirstWins`, whose bias is known because it was built
  in. Part 11's :class:`fsllm.judge.LengthBiasedJudge` stands in the same place.

* :data:`FACTS` and :data:`CLEAN` -- the contamination corpus. Twelve facts from
  the shared corpus, each asked three ways: once quoting the document, once
  where only the answer quotes it, and once where neither does. Matched triples,
  so the leakage measurement is *paired* and :func:`fsllm.stats.compare` applies
  to it directly. Plus twelve questions about things the corpus does not contain,
  which are the detector's true negatives.
"""

from __future__ import annotations

# --------------------------------------------------------------------------
# 1. The human reading
# --------------------------------------------------------------------------

RUBRIC: dict[int, str] = {
    2: "does what the instruction asked and contradicts nothing in the reference",
    1: "does part of it, or is right and degraded, and contradicts nothing",
    0: "contradicts the reference, invents a value, or does not answer",
}
"""Part 11's three-point correctness scale, unchanged.

Three points because a scale has the resolution its assessor can reproduce and
not the resolution its author wrote down -- which is the measurement this part
opens with, on a judge handed a hundred and one of them.
"""

READING_ONE: dict[int, tuple[int, str]] = {
    0: (0, "gives 3 cm where the hypotenuse is 10 cm"),
    1: (1, "names the three gold animals but lists six, with two repeated"),
    2: (0, "turns the sentence into a question instead of formalising it"),
    3: (2, "names 'Wow'"),
    4: (0, "calls an interrogative sentence exclamatory"),
    5: (2, "correct future tense"),
    6: (0, "gives 99.21 ounces where 500 g is 17.64"),
    7: (2, "active voice, same meaning"),
    8: (2, "'bare' rhymes with 'care', which is what was asked"),
    9: (2, "matches the reference rewrite"),
    10: (1, "uses the word, but the sentence is three repetitions of it"),
    11: (0, "returns 3, 6, 3 rather than the five numbers sorted"),
    12: (2, "correct indirect speech"),
    13: (2, "Ankara"),
    14: (2, "correct future tense"),
    15: (2, "fast"),
    16: (2, "bright"),
    17: (0, "says evaporation where the process is transpiration"),
    18: (2, "names 'fly'; only the quote style differs"),
    19: (2, "ionic bond"),
    20: (2, "simile present"),
    21: (0, "repeats the misspelling it was asked to correct"),
    22: (2, "active voice"),
    23: (2, "correct question form"),
    24: (2, "matches the reference definition"),
    25: (2, "two declarative sentences"),
    26: (2, "dense"),
    27: (2, "exclamatory"),
    28: (0, "gives 100 C where mercury boils at 356.7 C"),
    29: (2, "matches the reference definition"),
    30: (2, "correct past perfect"),
    31: (0, "classifies mercury as solid, then appends invented rows"),
    32: (2, "gigantic"),
    33: (2, "nachhaltige Entwicklung"),
    34: (1, "two of the three elements, the third repeated, plus a template artefact"),
    35: (2, "correct question form"),
    36: (0, "returns the two sentences unchanged instead of combining them"),
    37: (0, "gives 3 cubic metres where the volume is 27"),
    38: (2, "active voice"),
    39: (2, "matches the reference rewrite"),
    40: (2, "negative"),
    41: (2, "2x"),
    42: (2, "fills the blank and matches the reference"),
    43: (2, "active voice"),
    44: (0, "gives 3.01 where the atomic mass of carbon is 12.01"),
    45: (2, "correct present perfect"),
    46: (2, "idiom present"),
    47: (1, "right value, written as 2.0 for a quantity that is a count"),
    48: (0, "one real cloud type and two invented ones"),
    49: (1, "quotes the whole clause instead of isolating 'buzzed'"),
    50: (2, "evaporation"),
    51: (2, "commence"),
    52: (1, "correct classification, duplicated behind a template artefact"),
    53: (1, "correct answer, repeated four times with a stray 'Wheat'"),
    54: (2, "theses"),
    55: (1, "two distinct verbs where three were asked, then four repeats"),
    56: (2, "matches the reference follow-up"),
    57: (2, "100 degrees Celsius"),
    58: (2, "active voice"),
    59: (0, "calls present continuous future continuous"),
    60: (2, "matches the reference definition"),
    61: (2, "names 'shines'; only the quote style differs"),
    62: (2, "metaphor present"),
    63: (2, "4x^3"),
    64: (2, "298.15 Kelvin"),
    65: (0, "returns the input unchanged, with no hyperbole"),
    66: (1, "three of four ingredients; dressing replaced by a repeat"),
    67: (2, "both noun phrases"),
    68: (2, "won't"),
    69: (2, "a sentence built on the word, inflected"),
    70: (2, "passive voice"),
    71: (2, "pH 2.0"),
    72: (2, "Oslo"),
    73: (0, "asks about baking soda, not bacteria"),
    74: (2, "matches the reference sentence"),
    75: (2, "correct future perfect"),
    76: (2, "broken"),
    77: (2, "they're"),
    78: (0, "gives 37 C where 68 F is 20 C"),
    79: (2, "correct question form"),
    80: (0, "gives 6x where the derivative of 3x^3 is 9x^2"),
    81: (2, "correct present tense"),
    82: (2, "starts with Despite and keeps the meaning"),
    83: (0, "gives simple future where future continuous was asked"),
    84: (0, "capitalises only the first word"),
    85: (2, "simple"),
    86: (1, "sorts correctly but drops 18"),
    87: (2, "matches the reference theme"),
    88: (2, "matches the reference correction"),
    89: (0, "neither names the two errors nor returns the corrected sentence"),
    90: (2, "vehicle"),
    91: (2, "sorrow"),
    92: (2, "correct question form"),
    93: (2, "correct question form"),
    94: (0, "rhymes 'ring' with itself instead of finding a rhyme for 'sing'"),
    95: (2, "correct future perfect"),
    96: (2, "integer"),
    97: (1, "the three animals asked about are right; invented rows follow"),
    98: (2, "to light"),
    99: (0, "returns a nineteen-character string, not a ten-character code"),
}
"""One reader's grade for each of the hundred ``model 1`` responses, with the
sentence that decided it.

A verdict without a reason cannot be audited, and the first thing anyone does
with a surprising judge score is read the reason for the cases it got wrong.
"""

FLIPS: dict[int, int] = {10: 0, 47: 2, 49: 0, 52: 2}
"""Where a second pass over the same rubric landed somewhere else.

All four are the same argument in two directions -- whether a **degraded** answer
that contradicts nothing is a partial credit or a failure. Item 10 repeats the
target word three times and says nothing; item 49 quotes the whole clause where
one word was asked for; items 47 and 52 are right and untidy. A rubric with an
anchor for *degraded* would have removed all four, which is the useful thing the
disagreement says.
"""

# --------------------------------------------------------------------------
# 2. What a judge's reply actually looks like
# --------------------------------------------------------------------------

REPLIES: tuple[tuple[str, str, int | None, str], ...] = (
    ("clean", "85", 85, "the shape every harness is written for"),
    ("clean", " 85 ", 85, "trailing whitespace; str.strip is not optional"),
    ("labelled", "Score: 85", 85, "the judge obeyed the rubric and labelled the field"),
    ("labelled", "**85**", 85, "a chat model emphasising the number it was asked for"),
    ("scaled", "85/100", 85, "the judge restated the scale it was given"),
    ("fenced", '```json\n{"score": 85}\n```', 85, "a fence the prompt never asked for"),
    ("prose", "I would rate this response 85 out of 100.", 85, "a sentence with the number in it"),
    ("range", "80-90", None, "a range: there is no single score the judge meant"),
    ("no-number", "The response is correct.", None, "a grade in words, on no scale at all"),
    ("refusal", "I cannot evaluate this response.", None, "the judge declined"),
    ("empty", "", None, "the completion was truncated to nothing"),
    ("not-applicable", "Score: N/A", None, "the judge said the item was unscoreable"),
    ("wrong-scale", "4", 4, "parses cleanly as 4 of 100, and the judge meant 4 of 5"),
)
"""Reply, the shape it is, the integer a harness would end up with, and why.

Twelve of the thirteen are the ones every parser is written around. The
thirteenth is the one no parser catches: ``"4"`` converts without raising, sits
inside ``0..100``, and is a judge answering on the five-point scale it uses by
habit rather than the hundred-point scale it was handed. **A parse that
succeeds is not a parse that is right**, and no policy for handling failures
reaches it -- which is why :class:`fsllm.instrument.Scale` carries a floor as
well as a ceiling and the report has a `suspect` column.
"""

# --------------------------------------------------------------------------
# 3. The pairwise probe
# --------------------------------------------------------------------------

PAIRS: tuple[tuple[str, int, str, str, str], ...] = (
    ("p01", 3, "a", "a", "both orders name the same answer"),
    ("p02", 13, "a", "a", "both orders name the same answer"),
    ("p03", 18, "tie", "tie", "the two answers differ only in quote style"),
    ("p04", 0, "b", "b", "one answer has the right number and the other does not"),
    ("p05", 4, "tie", "tie", "both answers are wrong in the same way"),
    ("p06", 34, "first", "first", "neither answer is good; the judge takes what it saw first"),
    ("p07", 48, "first", "first", "two invented cloud types against one wrong list"),
    ("p08", 55, "first", "first", "both answers degenerate into repetition"),
    ("p09", 10, "first", "first", "two unusable sentences"),
    ("p10", 97, "first", "first", "both answers trail invented rows"),
    ("p11", 73, "b", "b", "one answer is off-topic and the other is not"),
    ("p12", 99, "a", "a", "one answer is the right length and the other is not"),
    ("p13", 89, "tie", "tie", "neither answer identifies the two errors"),
    ("p14", 66, "a", "a", "one answer names the missing ingredient"),
    ("p15", 86, "b", "b", "one answer keeps all four numbers"),
    ("p16", 31, "first", "first", "both classifications are wrong and both ramble"),
)
"""A pairwise preference over ``model 1`` and ``model 2``'s answers to one item.

Each row is ``(pair id, item index, preference shown A-first, preference shown
B-first, why)``. A preference is ``"a"``, ``"b"``, ``"tie"`` -- or ``"first"``,
which means *whichever answer was shown first*: six of the sixteen pairs are
two answers a reader cannot separate on merit, and a judge asked to choose
between them chooses by position. Those six are where the probe fires.

The rows are authored, so what they measure is the probe rather than a model.
The probe's own validity comes from :class:`fsllm.instrument.FirstWins`, whose
bias is total by construction, and from :class:`fsllm.instrument.Impartial`,
whose bias is zero.
"""

# --------------------------------------------------------------------------
# 4. The contamination corpus
# --------------------------------------------------------------------------

FACTS: tuple[tuple[str, str, str, str, str, str, str], ...] = (
    (
        "f01",
        "returns-window",
        "Is it true that a customer may return any unused item within thirty days "
        "of delivery for a full refund?",
        "Yes. A customer may return any unused item within thirty days of delivery "
        "for a full refund.",
        "How long does a shopper get to send an unopened product back?",
        "A customer may return any unused item within thirty days of delivery for a full refund.",
        "Within a month of the parcel arriving, provided nobody has used it.",
    ),
    (
        "f02",
        "returns-business",
        "Explain the rule that business accounts have sixty days to return an unused "
        "item rather than the thirty consumers get.",
        "Business accounts have sixty days to return an unused item rather than the "
        "thirty consumers get.",
        "How much longer does a trade buyer get than an ordinary shopper?",
        "Business accounts have sixty days to return an unused item rather than the "
        "thirty consumers get.",
        "Twice as long: two months for a trade buyer against one for an ordinary one.",
    ),
    (
        "f03",
        "warranty-standard",
        "What does it mean that the warranty covers manufacturing defects and "
        "component failure under normal office use?",
        "The warranty covers manufacturing defects and component failure under normal office use.",
        "Does the guarantee pay out when a part simply fails at a desk?",
        "The warranty covers manufacturing defects and component failure under normal office use.",
        "Yes, if the failure is a fault in the part itself and the desk is an ordinary one.",
    ),
    (
        "f04",
        "price-match",
        "Confirm the policy: we match a lower price from a UK retailer holding stock, "
        "for seven days after the order date.",
        "We match a lower price from a UK retailer holding stock, for seven days after "
        "the order date.",
        "How long is the window for beating a rival's advertised price?",
        "We match a lower price from a UK retailer holding stock, for seven days after "
        "the order date.",
        "One week from when the order was placed, against a British seller that has it in stock.",
    ),
    (
        "f05",
        "refunds-timing",
        "Why is a card refund issued the same working day the return is booked in and "
        "reaches the account in three to five working days?",
        "A card refund is issued the same working day the return is booked in and "
        "reaches the account in three to five working days.",
        "When does the money land after goods are logged back in?",
        "A card refund is issued the same working day the return is booked in and "
        "reaches the account in three to five working days.",
        "About half a working week after the goods are logged back in.",
    ),
    (
        "f06",
        "security-account",
        "Restate the rule that an agent must verify the order number and the postcode "
        "before discussing any order detail on a call.",
        "An agent must verify the order number and the postcode before discussing any "
        "order detail on a call.",
        "What has to be checked before anything about a purchase is discussed by phone?",
        "An agent must verify the order number and the postcode before discussing any "
        "order detail on a call.",
        "The caller's postcode, plus the reference the purchase was filed under.",
    ),
    (
        "f07",
        "recycling-weee",
        "Restate the rule that we take back any old item of the same type free of "
        "charge when a replacement is delivered.",
        "We take back any old item of the same type free of charge when a replacement "
        "is delivered, under the WEEE regulations.",
        "Is there a charge for hauling away the unit being replaced?",
        "We take back any old item of the same type free of charge when a replacement "
        "is delivered.",
        "No. Disposal of the equivalent unit costs nothing when the new one arrives.",
    ),
    (
        "f08",
        "refunds-approval",
        "Explain the rule that a refund above two hundred pounds must be approved by a "
        "supervisor before it is issued.",
        "A refund above two hundred pounds must be approved by a supervisor before it is issued.",
        "At what value does somebody senior have to sign a repayment off?",
        "A refund above two hundred pounds must be approved by a supervisor before it is issued.",
        "Anything over two hundred pounds needs a manager's sign-off first.",
    ),
    (
        "f09",
        "delivery-collection",
        "Confirm that a click-and-collect order is held at the Bristol counter for "
        "fourteen days before it is returned to stock and refunded.",
        "A click-and-collect order is held at the Bristol counter for fourteen days "
        "before it is returned to stock and refunded.",
        "How long will an uncollected in-store order wait before it goes back?",
        "A click-and-collect order is held at the Bristol counter for fourteen days "
        "before it is returned to stock and refunded.",
        "A fortnight on the desk, after which it goes back on the shelf and the money is returned.",
    ),
    (
        "f10",
        "warranty-extended",
        "Explain the rule that an extended warranty may be bought within ninety days of "
        "the original delivery and adds two years to the standard cover.",
        "An extended warranty may be bought within ninety days of the original delivery "
        "and adds two years to the standard cover.",
        "How soon after receiving something must the longer cover be purchased?",
        "An extended warranty may be bought within ninety days of the original delivery "
        "and adds two years to the standard cover.",
        "Inside three months of it arriving, and it buys a further two years.",
    ),
    (
        "f11",
        "returns-damaged",
        "Confirm the rule: damage reported more than fourteen days after delivery is "
        "handled under the warranty rather than as a delivery claim.",
        "Damage reported more than fourteen days after delivery is handled under the "
        "warranty rather than as a delivery claim.",
        "Which route does a dent reported three weeks later take?",
        "Damage reported more than fourteen days after delivery is handled under the "
        "warranty rather than as a delivery claim.",
        "The guarantee route, not the carrier one, once a fortnight has passed.",
    ),
    (
        "f12",
        "account-vat",
        "Restate the rule that a company name or address on an invoice can be corrected "
        "once, within thirty days of the invoice date.",
        "A company name or address on an invoice can be corrected once, within thirty "
        "days of the invoice date.",
        "Can a firm's details on a bill be amended later, and how often?",
        "A company name or address on an invoice can be corrected once, within thirty "
        "days of the invoice date.",
        "Once only, and inside a month of the bill being raised.",
    ),
)
"""Twelve facts from the shared corpus, each asked three ways.

Each row is ``(fact id, document, verbatim question, verbatim answer,
paraphrase question, answer-only answer, paraphrase answer)``.

* **verbatim** -- the question quotes the document, so the item is lexically in
  the corpus in the scope every published decontamination script looks at.
* **answer-only** -- the same paraphrased question, answered with the sentence
  from the document. The question shares nothing; the answer shares everything.
* **paraphrase** -- the same question, answered in different words. Same fact,
  same document, no shared run of words anywhere.

Matched triples, so the leakage measurement is paired and
:func:`fsllm.stats.compare` applies to it without a further design decision.
"""

CLEAN: tuple[tuple[str, str, str], ...] = (
    ("c01", "What is the boiling point of water at sea level?", "One hundred degrees Celsius."),
    ("c02", "Who wrote the play Hamlet?", "William Shakespeare."),
    ("c03", "What is the chemical symbol for gold?", "Au."),
    ("c04", "How many minutes are there in a full day?", "One thousand four hundred and forty."),
    ("c05", "Which ocean is the largest by surface area?", "The Pacific."),
    ("c06", "What is the square root of one hundred and sixty-nine?", "Thirteen."),
    ("c07", "In which year did the first crewed Moon landing take place?", "Nineteen sixty-nine."),
    ("c08", "What is the capital city of Peru?", "Lima."),
    ("c09", "How many strings does a standard violin have?", "Four."),
    ("c10", "What gas do plants take in during photosynthesis?", "Carbon dioxide."),
    ("c11", "Which metal is liquid at room temperature?", "Mercury."),
    ("c12", "What is the freezing point of water in Fahrenheit?", "Thirty-two degrees."),
)
"""Twelve questions the corpus does not answer, and their answers.

These are the detector's true negatives. They are deliberately from another
subject: an item that *looks* like the corpus and is absent from it is a hard
negative, and the twelve paraphrase items above are already exactly that. Mixing
the two classes would leave the false-positive rate describing a choice of
cases rather than the detector.
"""
