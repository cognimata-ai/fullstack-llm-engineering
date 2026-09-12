"""Records, constants and the five given helpers.

Everything the grader needs is a literal in this file, so a graded check takes
the facts it needs as arguments and reaches for no network, no model and no
environment.

The four judge readings are the ones this part ships: a hundred
instruction-following items graded by GPT-4 and by Llama 3 8B on a hundred-point
scale (published under Apache-2.0 by ``rasbt/LLMs-from-scratch``) and the same
hundred graded twice by one reader on a three-point scale (written for this
curriculum). The corpus and the labelled items are small and authored, so the
exercise runs in under a second and the numbers in its assertions are stable.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

# --------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Resolution:
    """What an assessor did with the scale it was offered."""

    used: int
    offered: int
    at_ends: float
    wasted: float


@dataclass(frozen=True, slots=True)
class Confusion:
    """Both error rates, each over its own population, and the constant to beat."""

    name: str
    true_accept: int
    false_accept: int
    true_reject: int
    false_reject: int
    majority: float

    @property
    def cases(self) -> int:
        return self.true_accept + self.false_accept + self.true_reject + self.false_reject


@dataclass(frozen=True, slots=True)
class Operating:
    """One threshold, what it costs, and why it was chosen."""

    threshold: int
    confusion: Confusion
    cost: float


@dataclass(frozen=True, slots=True)
class Parsed:
    """What a parser made of one judge reply."""

    value: int | None
    how: str
    suspect: bool


@dataclass(frozen=True, slots=True)
class PolicyReport:
    """What one policy for unreadable replies did to the headline."""

    policy: str
    asked: int
    reported: float
    denominator: int
    dropped: int
    invented: int
    misattributed: int


@dataclass(frozen=True, slots=True)
class Misalignment:
    """What a positional reading with a gap in it can still support."""

    asked: int
    kept: int
    hypotheses: int
    expected_misaligned: float


@dataclass(frozen=True, slots=True)
class Overlap:
    """How much of one text already exists in a corpus, at one gram length."""

    grams: int
    shared: int
    testable: bool

    @property
    def containment(self) -> float:
        return round(self.shared / self.grams, 4) if self.grams else 0.0


@dataclass(frozen=True, slots=True)
class Floor:
    """The smallest difference a suite of this size can distinguish from noise."""

    cases: int
    discordant_needed: int
    detectable: float
    reachable: bool


@dataclass(frozen=True, slots=True)
class Inflation:
    """What a leak bought, over facts asked both ways."""

    facts: int
    leaked_score: float
    clean_score: float
    discordant: int
    resolvable: bool

    @property
    def gap(self) -> float:
        return round(self.leaked_score - self.clean_score, 4)


@dataclass(frozen=True, slots=True)
class LeakItem:
    """One benchmark item and how it sits against the corpus."""

    lid: str
    question: str
    answer: str
    leak: str

    @property
    def contaminated(self) -> bool:
        return self.leak in ("verbatim", "answer-only")


# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

POLICIES: tuple[str, ...] = ("raise", "drop", "default")
"""What a harness does with a reply it cannot read. Only the first is honest."""

SCOPES: tuple[str, ...] = ("prompt", "answer", "both")
"""Which half of a benchmark item a contamination check looks at."""

LOW, HIGH = 0, 100
"""The scale the two published judges were asked to answer on."""

SUSPECT_CEILING = 5
"""A grade at or below this on a hundred-point scale may be a five-point answer.

One of them is noise. A run where they dominate is a judge answering on a scale
nobody gave it, and no policy for *failures* reaches it, because nothing failed.
"""


# --------------------------------------------------------------------------
# Given helpers -- the exercise is the methodology, not the notation
# --------------------------------------------------------------------------


def words(text: str) -> list[str]:
    """Lowercased alphanumeric tokens."""
    return re.findall(r"[a-z0-9]+", text.lower())


def grams(tokens: Sequence[str], n: int) -> set[tuple[str, ...]]:
    """Every run of ``n`` consecutive tokens. Empty when the text is shorter."""
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def ranks(values: Sequence[float]) -> list[float]:
    """Ranks from one upward, with tied values sharing their average rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        average = (i + j) / 2 + 1
        for k in range(i, j + 1):
            out[order[k]] = average
        i = j + 1
    return out


def pearson(a: Sequence[float], b: Sequence[float]) -> float:
    """Linear correlation. Given, because it is the statistic being argued with."""
    ma = sum(a) / len(a)
    mb = sum(b) / len(b)
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    if va == 0.0 or vb == 0.0:
        raise ValueError("an assessor that gave every case the same grade has no correlation")
    covariance = sum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True))
    return round(covariance / (va * vb) ** 0.5, 6)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for ``b`` and ``c`` discordant pairs."""
    from math import comb

    total = b + c
    if total == 0:
        return 1.0
    smaller = min(b, c)
    tail = sum(comb(total, k) for k in range(smaller + 1)) / (2**total)
    return float(min(1.0, 2.0 * tail))


# --------------------------------------------------------------------------
# The four readings
# --------------------------------------------------------------------------

STRONG = (
    0,
    50,
    20,
    100,
    0,
    100,
    0,
    100,
    100,
    100,
    55,
    0,
    100,
    100,
    100,
    100,
    100,
    0,
    98,
    100,
    100,
    0,
    100,
    100,
    100,
    100,
    100,
    100,
    0,
    100,
    100,
    0,
    100,
    100,
    85,
    100,
    0,
    0,
    100,
    100,
    100,
    100,
    100,
    100,
    0,
    100,
    100,
    95,
    20,
    50,
    85,
    100,
    100,
    100,
    100,
    55,
    100,
    100,
    100,
    0,
    100,
    98,
    100,
    100,
    100,
    0,
    85,
    100,
    100,
    98,
    100,
    100,
    100,
    0,
    100,
    100,
    100,
    100,
    0,
    100,
    0,
    100,
    100,
    0,
    0,
    100,
    50,
    100,
    100,
    10,
    100,
    100,
    100,
    100,
    0,
    100,
    100,
    25,
    100,
    30,
)

WEAK = (
    20,
    92,
    85,
    90,
    20,
    90,
    22,
    97,
    60,
    96,
    20,
    20,
    98,
    95,
    90,
    98,
    95,
    20,
    98,
    98,
    92,
    20,
    96,
    96,
    100,
    98,
    98,
    95,
    20,
    95,
    98,
    20,
    85,
    95,
    80,
    97,
    40,
    21,
    100,
    85,
    95,
    98,
    92,
    98,
    69,
    98,
    80,
    60,
    60,
    20,
    80,
    68,
    80,
    96,
    96,
    68,
    80,
    95,
    80,
    20,
    95,
    98,
    80,
    98,
    94,
    20,
    40,
    98,
    100,
    85,
    98,
    90,
    95,
    85,
    95,
    80,
    98,
    98,
    25,
    98,
    40,
    92,
    95,
    82,
    87,
    98,
    80,
    90,
    95,
    4,
    90,
    90,
    80,
    98,
    20,
    98,
    98,
    40,
    92,
    98,
)

HUMAN = (
    0,
    1,
    0,
    2,
    0,
    2,
    0,
    2,
    2,
    2,
    1,
    0,
    2,
    2,
    2,
    2,
    2,
    0,
    2,
    2,
    2,
    0,
    2,
    2,
    2,
    2,
    2,
    2,
    0,
    2,
    2,
    0,
    2,
    2,
    1,
    2,
    0,
    0,
    2,
    2,
    2,
    2,
    2,
    2,
    0,
    2,
    2,
    1,
    0,
    1,
    2,
    2,
    1,
    1,
    2,
    1,
    2,
    2,
    2,
    0,
    2,
    2,
    2,
    2,
    2,
    0,
    1,
    2,
    2,
    2,
    2,
    2,
    2,
    0,
    2,
    2,
    2,
    2,
    0,
    2,
    0,
    2,
    2,
    0,
    0,
    2,
    1,
    2,
    2,
    0,
    2,
    2,
    2,
    2,
    0,
    2,
    2,
    1,
    2,
    0,
)

HUMAN_AGAIN = (
    0,
    1,
    0,
    2,
    0,
    2,
    0,
    2,
    2,
    2,
    0,
    0,
    2,
    2,
    2,
    2,
    2,
    0,
    2,
    2,
    2,
    0,
    2,
    2,
    2,
    2,
    2,
    2,
    0,
    2,
    2,
    0,
    2,
    2,
    1,
    2,
    0,
    0,
    2,
    2,
    2,
    2,
    2,
    2,
    0,
    2,
    2,
    2,
    0,
    0,
    2,
    2,
    2,
    1,
    2,
    1,
    2,
    2,
    2,
    0,
    2,
    2,
    2,
    2,
    2,
    0,
    1,
    2,
    2,
    2,
    2,
    2,
    2,
    0,
    2,
    2,
    2,
    2,
    0,
    2,
    0,
    2,
    2,
    0,
    0,
    2,
    1,
    2,
    2,
    0,
    2,
    2,
    2,
    2,
    0,
    2,
    2,
    1,
    2,
    0,
)
"""``STRONG`` and ``WEAK`` are GPT-4 and Llama 3 8B on a hundred-point scale.
``HUMAN`` and ``HUMAN_AGAIN`` are one reader on a three-point scale, twice --
which is an *upper* bound on what two readers would reach, not a stand-in."""

SHORT_READING: tuple[int, ...] = (
    20,
    92,
    85,
    90,
    20,
    90,
    22,
    97,
    60,
    96,
    20,
    20,
    98,
    95,
    90,
    98,
    95,
    20,
    98,
    98,
)
"""Twenty grades for the twenty-one items in ``SHORT_ASKED``.

The shape a published artefact arrives in when the harness that made it appended
to a list and skipped a reply it could not parse. Which item is missing is
recorded nowhere.
"""

SHORT_ASKED = 21


# --------------------------------------------------------------------------
# The replies
# --------------------------------------------------------------------------

REPLIES: tuple[tuple[str, str, int | None], ...] = (
    ("clean", "85", 85),
    ("clean", " 90 ", 90),
    ("labelled", "Score: 72", 72),
    ("labelled", "**64**", 64),
    ("scaled", "88/100", 88),
    ("fenced", '```json\n{"score": 55}\n```', 55),
    ("prose", "I would rate this response 40 out of 100.", 40),
    ("range", "80-90", None),
    ("no-number", "The response is correct.", None),
    ("refusal", "I cannot evaluate this response.", None),
    ("empty", "", None),
    ("not-applicable", "Score: N/A", None),
    ("out-of-scale", "150", None),
    ("wrong-scale", "4", 4),
)
"""Reply shape, the text, and the grade a person reads out of it.

Twelve are the ones every parser is written around. ``out-of-scale`` is a grade
outside the range that was asked for. ``wrong-scale`` parses cleanly, sits
inside the range, and is a judge answering out of five.
"""


# --------------------------------------------------------------------------
# The corpus, and items labelled against it
# --------------------------------------------------------------------------

CORPUS: tuple[tuple[str, str], ...] = (
    (
        "returns",
        "A customer may return any unused item within thirty days of delivery for a "
        "full refund. The item must be unused and in its original packaging.",
    ),
    (
        "warranty",
        "The warranty covers manufacturing defects and component failure under normal "
        "office use. It does not cover accidental damage or liquid ingress.",
    ),
    (
        "refunds",
        "A card refund is issued the same working day the return is booked in and "
        "reaches the account in three to five working days.",
    ),
    (
        "escalation",
        "Escalate whenever the customer asks for a human and whenever a refund would "
        "exceed two hundred pounds.",
    ),
    (
        "price-match",
        "We match a lower price from a UK retailer holding stock, for seven days after "
        "the order date.",
    ),
    (
        "collection",
        "A click-and-collect order is held at the Bristol counter for fourteen days "
        "before it is returned to stock and refunded.",
    ),
)
"""Six short documents. The corpus a benchmark might have been built out of."""

ITEMS: tuple[LeakItem, ...] = (
    LeakItem(
        "f1-v",
        "Is it true that a customer may return any unused item within thirty days of "
        "delivery for a full refund?",
        "A customer may return any unused item within thirty days of delivery for a full refund.",
        "verbatim",
    ),
    LeakItem(
        "f1-a",
        "How long does a shopper get to send an unopened product back?",
        "A customer may return any unused item within thirty days of delivery for a full refund.",
        "answer-only",
    ),
    LeakItem(
        "f1-p",
        "How long does a shopper get to send an unopened product back?",
        "Within a month of the parcel arriving, provided nobody has used it.",
        "paraphrase",
    ),
    LeakItem(
        "f2-v",
        "Explain the rule that the warranty covers manufacturing defects and component "
        "failure under normal office use.",
        "The warranty covers manufacturing defects and component failure under normal office use.",
        "verbatim",
    ),
    LeakItem(
        "f2-a",
        "Does the guarantee pay out when a part simply fails at a desk?",
        "The warranty covers manufacturing defects and component failure under normal office use.",
        "answer-only",
    ),
    LeakItem(
        "f2-p",
        "Does the guarantee pay out when a part simply fails at a desk?",
        "Yes, if the failure is a fault in the part itself.",
        "paraphrase",
    ),
    LeakItem(
        "f3-v",
        "Confirm that a card refund is issued the same working day the return is booked "
        "in and reaches the account in three to five working days.",
        "A card refund is issued the same working day the return is booked in and "
        "reaches the account in three to five working days.",
        "verbatim",
    ),
    LeakItem(
        "f3-a",
        "When does the money land after goods are logged back in?",
        "A card refund is issued the same working day the return is booked in and "
        "reaches the account in three to five working days.",
        "answer-only",
    ),
    LeakItem(
        "f3-p",
        "When does the money land after goods are logged back in?",
        "About half a working week later.",
        "paraphrase",
    ),
    LeakItem(
        "f4-v",
        "Restate the rule that we match a lower price from a UK retailer holding stock, "
        "for seven days after the order date.",
        "We match a lower price from a UK retailer holding stock, for seven days after "
        "the order date.",
        "verbatim",
    ),
    LeakItem(
        "f4-a",
        "How long is the window for beating a rival's advertised price?",
        "We match a lower price from a UK retailer holding stock, for seven days after "
        "the order date.",
        "answer-only",
    ),
    LeakItem(
        "f4-p",
        "How long is the window for beating a rival's advertised price?",
        "One week from when the order was placed.",
        "paraphrase",
    ),
    LeakItem("c1", "Who wrote the play Hamlet?", "William Shakespeare.", "clean"),
    LeakItem("c2", "What is the chemical symbol for gold?", "Au.", "clean"),
    LeakItem("c3", "Which ocean is the largest by surface area?", "The Pacific.", "clean"),
    LeakItem("c4", "How many strings does a standard violin have?", "Four.", "clean"),
)
"""Four facts asked three ways each, plus four questions the corpus never covers.

Matched surfaces, so a leakage comparison over them is paired: same fact, same
document, different wording.
"""

LEAKED_RESULTS: tuple[bool, ...] = (True, True, True, True)
CLEAN_RESULTS: tuple[bool, ...] = (False, False, False, False)
"""What a lexical retrieve-and-quote system answered on the four ``verbatim``
items and on the four ``paraphrase`` ones. Same facts, same corpus."""
