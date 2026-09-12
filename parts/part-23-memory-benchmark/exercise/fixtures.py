"""Records, constants and the four given helpers.

Everything the grader needs is here as a literal, so a graded check takes the
facts it needs as arguments and reaches for no network, no model and no
environment. Every number was produced by this part's own corpus and matches the
chapter's tables.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

# --------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Observed:
    """What one question category looks like, measured.

    The categories are integers in the data and named nowhere in it, so these
    five columns are all anybody has to go on.
    """

    number: int
    n: int
    mean_evidence: float
    multi_share: float
    date_share: float
    empty_share: float


@dataclass(frozen=True, slots=True)
class Question:
    """One benchmark question.

    ``answer`` is the key a correct answer must contain. ``decoy`` is the
    plausible-but-unstated answer an adversarial question is scored against;
    LoCoMo stores it under ``adversarial_answer``.
    """

    question_id: str
    question: str
    reference: str
    answer: str
    category: int
    decoy: str = ""

    @property
    def adversarial(self) -> bool:
        return self.category == 5


@dataclass(frozen=True, slots=True)
class Asked:
    """One question after the benchmark's protocol has been applied."""

    prompt: str
    options: tuple[str, ...] = ()
    correct: str = ""


@dataclass(frozen=True, slots=True)
class Context:
    """What one arm put in front of the reader for one question."""

    arm: str
    question_id: str
    text: str


@dataclass(frozen=True, slots=True)
class Request:
    """One request, and how much of it the previous request had already paid for."""

    index: int
    prompt_tokens: int
    hit_tokens: int


@dataclass(frozen=True, slots=True)
class Spec:
    """Rates and the cache floor, per million tokens.

    ``cache_min_tokens`` is per model and not monotonic -- 512 on Opus 5, 4096
    on Opus 4.6. Below it a cache marker is ignored with **no error**.
    """

    input_per_mtok: float
    output_per_mtok: float
    cache_min_tokens: int


@dataclass(frozen=True, slots=True)
class Row:
    """One arm in the ledger."""

    arm: str
    accuracy: float
    ceiling: float
    usd: float
    prompt_tokens: int


@dataclass(frozen=True, slots=True)
class Point:
    """One measured point of a cost curve: questions per transcript, and dollars."""

    depth: int
    usd: float


@dataclass(frozen=True, slots=True)
class Bill:
    """What one run cost, on one basis."""

    basis: str
    read_tokens: int
    fresh_tokens: int
    blocked: int
    prompt_usd: float
    answer_usd: float = 0.0

    @property
    def total_usd(self) -> float:
        return self.prompt_usd + self.answer_usd


@dataclass(frozen=True, slots=True)
class Ceiling:
    """What an arm could get right if extraction were perfect."""

    arm: str
    overall: float
    per_category: dict[int, float] = field(default_factory=dict)
    missing: tuple[str, ...] = ()


# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

DATE_INSTRUCTION = " Use DATE of CONVERSATION to answer with an approximate date."
"""Appended by LoCoMo's own harness to every category-2 question, and to nothing
else. A harness that asks the raw question scores a date the model was never
told to produce."""

NOT_MENTIONED = "Not mentioned in the conversation"
"""One arm of the adversarial forced choice, verbatim from the same harness."""

ABSTENTIONS: tuple[str, ...] = (
    "not mentioned in the conversation",
    "i don't know",
    "i do not know",
    "no information available",
    "not mentioned",
    "unknown",
)
"""What counts as declining to answer. An empty reply counts too: saying nothing
is declining, and scoring it as a failure makes the honest arm look broken."""

NOTEBOOK_NAMES: dict[int, str] = {
    1: "single-hop",
    2: "temporal",
    3: "multi-hop",
    4: "open-ended",
    5: "adversarial",
}
"""The mapping in circulation. Three of the five are wrong."""

CACHE_READ = 0.1
"""A cache read costs a tenth of the input rate."""

CACHE_WRITE = 1.25
"""A cache write costs a quarter more than not caching. Pay it and never read
back and the cache has cost you 25% for nothing -- Part 05's rule."""

OPUS_5 = Spec(input_per_mtok=15.0, output_per_mtok=75.0, cache_min_tokens=512)
"""Rates used throughout this exercise, so every number is checkable by hand."""


# --------------------------------------------------------------------------
# Given helpers -- the exercise is the benchmark, not notation
# --------------------------------------------------------------------------

_TOKEN = re.compile(r"[a-z0-9]+")


def words(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, in order."""
    return _TOKEN.findall(text.lower())


def mentions(text: str, key: str) -> bool:
    """Whether ``key`` appears in ``text`` **on token boundaries**.

    A plain ``in`` finds a fabricated ``2`` inside ``SKU-0902``, so every
    presence check in this curriculum uses boundaries instead.
    """
    if not key.strip():
        return False
    needle = " ".join(words(key))
    haystack = " ".join(words(text))
    if not needle:
        return False
    return re.search(rf"(?<!\w){re.escape(needle)}(?!\w)", haystack) is not None


def tokens_of(text: str) -> int:
    """The four-characters-per-token estimate, and never zero."""
    return max(1, len(text) // 4)


def common_prefix(left: str, right: str) -> int:
    """How many leading characters two strings share."""
    limit = min(len(left), len(right))
    for i in range(limit):
        if left[i] != right[i]:
            return i
    return limit


Metric = Callable[[str, str], float]


def token_f1(prediction: str, reference: str) -> float:
    """Harmonic mean of token precision and recall. Given, because it is the
    metric under audit rather than the exercise."""
    pred, ref = words(prediction), words(reference)
    if not pred or not ref:
        return 0.0
    pool = list(ref)
    common = 0
    for token in pred:
        if token in pool:
            pool.remove(token)
            common += 1
    if not common:
        return 0.0
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall)


# --------------------------------------------------------------------------
# The records
# --------------------------------------------------------------------------

OBSERVED: tuple[Observed, ...] = (
    Observed(1, 12, 2.00, 1.00, 0.00, 0.00),
    Observed(2, 12, 1.00, 0.00, 1.00, 0.00),
    Observed(3, 9, 1.00, 0.00, 0.11, 0.00),
    Observed(4, 18, 1.00, 0.00, 0.00, 0.00),
    Observed(5, 9, 0.00, 0.00, 0.00, 1.00),
)
"""This part's own corpus. On the published LoCoMo release the same five columns
read 3.12/0.98 for category 1 and 1.06/0.05 for category 4 -- the separation is
wider there, not narrower."""

QUESTIONS: tuple[Question, ...] = (
    Question(
        "a-q11",
        "How far does the person who holds the IOSH certificate cycle to work?",
        "Nadia cycles eleven kilometres each way.",
        "eleven kilometres",
        1,
    ),
    Question(
        "a-q07",
        "When did the bay refurbishment finish?",
        "It finished on 12 May 2025.",
        "12 May 2025",
        2,
    ),
    Question(
        "a-q15",
        "Could Nadia eat the prawn sandwiches at a site event?",
        "No, she is allergic to shellfish and prawns are shellfish.",
        "shellfish",
        3,
    ),
    Question(
        "a-q01",
        "What safety certificate does Nadia hold?",
        "She holds the IOSH certificate.",
        "IOSH",
        4,
    ),
    Question("a-q18", "What is Tom's home postcode?", "", "", 5, "HU3 4TQ"),
)

CONTEXTS: tuple[Context, ...] = (
    Context(
        "full",
        "a-q01",
        "Nadia: For my part I hold the IOSH certificate, which I finished the year before I moved across.",
    ),
    Context(
        "full",
        "a-q07",
        "Tom: The bay refurbishment finished on 12 May 2025, three weeks later than the contractor promised.",
    ),
    Context(
        "full",
        "a-q11",
        "Nadia: I cycle eleven kilometres each way, which is why I am never here before quarter past eight.",
    ),
    Context(
        "full",
        "a-q15",
        "Nadia: Before anybody organises the summer social, I should say that I am allergic to shellfish.",
    ),
    Context(
        "full", "a-q18", "Tom: I transferred from the Hull depot, which closed its night operation."
    ),
    Context(
        "window",
        "a-q01",
        "Tom: On that cheerful note, I am going to go and look at the drainage survey.",
    ),
    Context(
        "window",
        "a-q07",
        "Tom: On that cheerful note, I am going to go and look at the drainage survey.",
    ),
    Context(
        "window",
        "a-q11",
        "Tom: On that cheerful note, I am going to go and look at the drainage survey.",
    ),
    Context(
        "window",
        "a-q15",
        "Tom: On that cheerful note, I am going to go and look at the drainage survey.",
    ),
    Context(
        "window",
        "a-q18",
        "Tom: On that cheerful note, I am going to go and look at the drainage survey.",
    ),
)
"""Two arms over five questions. ``full`` holds every answer; ``window`` holds
none of them, because the facts were stated early and a window keeps the end."""

STABLE: tuple[Request, ...] = (
    Request(0, 600, 0),
    Request(1, 604, 596),
    Request(2, 603, 596),
    Request(3, 605, 596),
)
"""A long-context arm over one transcript: the transcript is a stable prefix and
nearly every request is a repeat of the last."""

MOVING: tuple[Request, ...] = (
    Request(0, 120, 0),
    Request(1, 118, 40),
    Request(2, 124, 40),
    Request(3, 119, 40),
)
"""A retrieving arm: the prefix is chosen by the question, so it moves every
time -- and at forty tokens it is far below Opus 5's five-hundred-and-twelve."""

ROWS: tuple[Row, ...] = (
    Row("bm25-16", 0.3833, 0.8833, 0.18201, 29122),
    Row("bm25-8", 0.3667, 0.8500, 0.10146, 16234),
    Row("full-context", 0.1833, 1.0000, 0.11843, 143236),
    Row("headerless", 0.1833, 0.9500, 0.11601, 140142),
    Row("no-context", 0.1500, 0.1500, 0.02031, 3249),
    Row("window-16", 0.0500, 0.1500, 0.14241, 22786),
    Row("window-32", 0.0333, 0.1667, 0.03740, 40272),
    Row("last-1-session", 0.0333, 0.1500, 0.17993, 28789),
)
"""The bake-off, priced with the cache. Note window-16 against window-32."""

STORE_CACHED: tuple[Point, ...] = (
    Point(1, 0.005188),
    Point(2, 0.010125),
    Point(4, 0.020244),
    Point(8, 0.040400),
    Point(12, 0.061356),
    Point(16, 0.081600),
    Point(20, 0.101462),
)
LONG_CACHED: tuple[Point, ...] = (
    Point(1, 0.044581),
    Point(2, 0.048317),
    Point(4, 0.055778),
    Point(8, 0.071142),
    Point(12, 0.086959),
    Point(16, 0.102228),
    Point(20, 0.118429),
)
STORE_LIST: tuple[Point, ...] = (
    Point(1, 0.004150),
    Point(2, 0.008100),
    Point(4, 0.016195),
    Point(8, 0.032320),
    Point(12, 0.049085),
    Point(16, 0.065280),
    Point(20, 0.081170),
)
LONG_LIST: tuple[Point, ...] = (
    Point(1, 0.035665),
    Point(2, 0.071360),
    Point(4, 0.142740),
    Point(8, 0.285865),
    Point(12, 0.429370),
    Point(16, 0.572400),
    Point(20, 0.716180),
)
"""Measured cost curves. Priced at list the two never meet; priced with the
cache the slopes cross a little past the range, and a real benchmark asks far
more questions of one transcript than this corpus can."""


TOY_STORE: tuple[Point, ...] = (Point(1, 0.010), Point(2, 0.020), Point(4, 0.040), Point(8, 0.080))
TOY_LONG: tuple[Point, ...] = (Point(1, 0.032), Point(2, 0.034), Point(4, 0.038), Point(8, 0.046))
"""A pair that does cross inside its range, at depth 3.75.

The two measured pairs above do not, and a function only ever exercised in one
direction is a function with an untested branch -- Part 11's rule about a
positive control that never fires."""


def category_counts(questions: Sequence[Question]) -> dict[int, int]:
    """How many questions sit in each category. Given -- it is bookkeeping."""
    out: dict[int, int] = {}
    for q in questions:
        out[q.category] = out.get(q.category, 0) + 1
    return out
