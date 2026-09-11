"""Records, given helpers and the committed fixtures for exercise 22.

Nothing here is part of the exercise. The records are the shapes the thirteen
functions take and return; the helpers are the two or three things it would be
tedious rather than instructive to write again; the loaders read this part's
own committed data so every check runs offline with no model and no network.

The conversation is eighty messages in four sessions with ten facts stated
exactly once each. The similarity table is **recorded** from
``BAAI/bge-small-en-v1.5`` so the threshold measurement is a real measurement
without a download -- see ``../data/make_embeddings.py``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"

DUPLICATE_AT = 0.85
"""At or above this, the audited semantic store calls a new statement a
duplicate and returns **before** any contradiction test runs."""

CONTRADICTION_FROM = 0.50
"""Between this and :data:`DUPLICATE_AT` is the only band where the audited store
asks whether two statements conflict."""

CACHE_FLOOR = 512
"""``ModelSpec.cache_min_tokens`` for Opus 5. Below it a ``cache_control`` marker
is ignored with **no error** and nothing is cached. It is 4096 on Opus 4.6 and on
Haiku 4.5, so it is read from the spec and never remembered."""

CACHE_READ = 0.1
"""Multiplier on the input rate for a cached read."""

CACHE_WRITE = 1.25
"""Multiplier for writing a five-minute cache entry."""


# --- records ------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Turn:
    """One message. ``index`` is what a retention function is a function of."""

    index: int
    role: str
    text: str
    session: int

    def render(self) -> str:
        return f"{self.role.upper()}: {self.text}"


@dataclass(frozen=True, slots=True)
class Fact:
    """A fact stated once, so that forgetting it is detectable.

    ``answer`` must be matched on **token boundaries**. A plain ``in`` finds
    ``47`` inside ``18,470``.
    """

    fact_id: str
    turn: int
    answer: str
    statement: str


@dataclass(frozen=True, slots=True)
class Request:
    """One assembled request, as a policy produced it.

    Attributes:
        turn: Which turn it answered.
        text: The serialised request. Cache matching is a prefix match over
            this, so comparing two of them character by character is the
            measurement rather than a proxy for it.
        maintenance_in: Prompt tokens spent on maintenance calls at this turn.
        maintenance_out: Output tokens likewise. Zero for a buffer policy and
            not zero for anything that remembers across a window.
    """

    turn: int
    text: str
    maintenance_in: int = 0
    maintenance_out: int = 0


@dataclass(frozen=True, slots=True)
class Spec:
    """What a model charges and how short a prefix it will bother to cache."""

    input_per_mtok: float
    output_per_mtok: float
    cache_min_tokens: int = CACHE_FLOOR


OPUS5 = Spec(input_per_mtok=15.0, output_per_mtok=75.0, cache_min_tokens=512)
"""Opus 5's published rates, and its cache floor."""


@dataclass(frozen=True, slots=True)
class Cost:
    """A priced run.

    ``controlled`` is prompt plus maintenance -- everything a memory policy
    decides. It is deliberately not the total: output is most of an answering
    call's bill and no policy changes a token of it, so ranking on the total
    compresses every difference between policies by a factor of four.
    """

    basis: str
    prompt_tokens: int
    read_tokens: int
    fresh_tokens: int
    answer_tokens: int
    floor_blocked: int
    read_usd: float
    fresh_usd: float
    answer_usd: float
    maintenance_usd: float

    @property
    def prompt_usd(self) -> float:
        return self.read_usd + self.fresh_usd

    @property
    def controlled_usd(self) -> float:
        return self.prompt_usd + self.maintenance_usd

    @property
    def total_usd(self) -> float:
        return self.controlled_usd + self.answer_usd

    @property
    def hit_rate(self) -> float:
        return self.read_tokens / self.prompt_tokens if self.prompt_tokens else 0.0


@dataclass(frozen=True, slots=True)
class Keep:
    """Whether a store's read-side saving covered its write-side cost."""

    store: str
    baseline: str
    saved_usd: float
    maintenance_usd: float

    @property
    def net_usd(self) -> float:
        return self.saved_usd - self.maintenance_usd

    @property
    def earns(self) -> bool:
        return self.net_usd > 0.0


@dataclass(frozen=True, slots=True)
class Verdict:
    """What a store decided about an arriving statement, and whether it looked.

    ``checked`` is the field the audited implementation has no equivalent of. A
    ``"duplicate"`` with ``checked=False`` means the contradiction test never
    ran, because the similarity was above the duplicate threshold and the code
    took the early return.
    """

    outcome: str
    against: str | None
    similarity: float
    checked: bool


@dataclass(frozen=True, slots=True)
class Band:
    """Which labelled conflicts a threshold pair can and cannot see."""

    pairs: int
    absorbed: tuple[tuple[str, str], ...]
    checked: tuple[tuple[str, str], ...]
    distant: tuple[tuple[str, str], ...]

    @property
    def blind_rate(self) -> float:
        return (len(self.absorbed) + len(self.distant)) / self.pairs if self.pairs else 0.0


@dataclass(frozen=True, slots=True)
class Episode:
    """A closed stretch of conversation. ``at`` is a clock reading in seconds."""

    episode_id: str
    first: int
    last: int
    summary: str
    at: float


@dataclass(frozen=True, slots=True)
class Case:
    """One labelled (probe, answer) pair.

    ``layer`` is ``"verbatim"`` when the answer came out of an extractive reader
    and ``"paraphrase"`` when it is what a model would say. Score them
    separately; a grader's error rates are completely different on the two.
    """

    probe_id: str
    answer: str
    token: str
    remembered: bool
    layer: str


@dataclass(frozen=True, slots=True)
class Score:
    """A grader's confusion matrix and both error rates.

    ``false_recall`` says the memory kept a fact it lost; ``false_forget`` says
    it lost one it has. They belong to different populations and neither is the
    cheap direction.
    """

    grader: str
    layer: str
    true_recall: int
    false_recall: int
    true_forget: int
    false_forget: int
    kappa: float

    @property
    def cases(self) -> int:
        return self.true_recall + self.false_recall + self.true_forget + self.false_forget

    @property
    def accuracy(self) -> float:
        return (self.true_recall + self.true_forget) / self.cases if self.cases else 0.0

    @property
    def false_recall_rate(self) -> float:
        population = self.false_recall + self.true_forget
        return self.false_recall / population if population else 0.0

    @property
    def false_forget_rate(self) -> float:
        population = self.false_forget + self.true_recall
        return self.false_forget / population if population else 0.0


@dataclass(frozen=True, slots=True)
class Row:
    """One policy's row: how complete it is, and what it controls of the bill."""

    policy: str
    ceiling: float
    controlled_usd: float


# --- given helpers ------------------------------------------------------------

_PUNCT = re.compile(r"[^\w\s:./-]+")
_SPACE = re.compile(r"\s+")


def normalise(text: str) -> str:
    """Casefold, drop thousands separators and currency marks, collapse space.

    So ``"18,400"``, ``"£18,400"`` and ``"18400"`` compare equal. Deliberately
    narrow: it normalises *notation*, never wording.
    """
    out = text.replace(",", "").replace("£", "").replace("$", "")
    out = _PUNCT.sub(" ", out.casefold())
    return _SPACE.sub(" ", out).strip()


def tokens_of(text: str, *, chars_per_token: float = 4.0) -> int:
    """The character estimate, and it is an estimate. Never returns zero."""
    return max(1, int(len(text) / chars_per_token))


def cohen_kappa(said: Sequence[int], truth: Sequence[int]) -> float:
    """Chance-corrected agreement. Report this rather than accuracy.

    On a set where four labels in five are positive, a grader that says positive
    every time scores 0.80 accuracy and a kappa of exactly zero, and only one of
    those two numbers has noticed that it learned nothing.
    """
    if len(said) != len(truth):
        raise ValueError("need one label per case")
    if not said:
        return 0.0
    observed = sum(1 for a, b in zip(said, truth, strict=True) if a == b) / len(said)
    expected = 0.0
    for label in (0, 1):
        expected += (
            sum(1 for a in said if a == label)
            / len(said)
            * sum(1 for b in truth if b == label)
            / len(truth)
        )
    if expected >= 1.0:
        return 0.0
    return (observed - expected) / (1.0 - expected)


# --- loaders ------------------------------------------------------------------


def load_turns() -> tuple[Turn, ...]:
    """The committed eighty-message conversation."""
    payload = json.loads((DATA / "conversation.json").read_text(encoding="utf-8"))
    return tuple(
        Turn(
            index=int(row["index"]),
            role=str(row["role"]),
            text=str(row["text"]),
            session=int(row["session"]),
        )
        for row in payload["turns"]
    )


def load_facts() -> tuple[Fact, ...]:
    """The ten planted facts."""
    payload = json.loads((DATA / "conversation.json").read_text(encoding="utf-8"))
    return tuple(
        Fact(
            fact_id=str(row["fact_id"]),
            turn=int(row["turn"]),
            answer=str(row["answer"]),
            statement=str(row["statement"]),
        )
        for row in payload["planted"]
    )


def load_summaries() -> Mapping[str, str]:
    """Authored rolling summaries, keyed by the span folded.

    Authored rather than recorded, because a summariser is a generative call. So
    every number computed with them is a **ceiling**.
    """
    payload = json.loads((DATA / "summaries.json").read_text(encoding="utf-8"))
    if payload.get("source") != "authored":
        raise ValueError("summaries.json must declare itself authored")
    return dict(payload["summaries"])


def load_conflicts() -> tuple[tuple[str, str], ...]:
    """Statement pairs a person labelled as contradicting."""
    payload = json.loads((DATA / "conflicts.json").read_text(encoding="utf-8"))
    return tuple((str(a), str(b)) for a, b in payload["conflicts"])


SIMILARITY: Mapping[tuple[str, str], float] = {
    (
        "The user's courier is Marlingford Freight.",
        "The user's courier is Westbrook Logistics.",
    ): 0.8160,
    ("The user prefers dark mode.", "The user prefers light mode."): 0.9335,
    (
        "The delivery bay closes at 15:30 on weekdays.",
        "The delivery bay closes at 17:00 on weekdays.",
    ): 0.8783,
    ("The user's site is the Doncaster office.", "The user's site is the London office."): 0.8054,
    (
        "The floor has a headcount of 47 positions.",
        "The floor has a headcount of 62 positions.",
    ): 0.8476,
    (
        "The approved ceiling for the fit-out is 18,400 pounds.",
        "The approved ceiling for the fit-out is 24,000 pounds.",
    ): 0.8437,
    (
        "Purchase orders are signed off by Devereux in finance.",
        "Purchase orders are signed off by Hollingsworth in finance.",
    ): 0.8598,
    (
        "The loading dock has a height limit of 1.12 metres.",
        "The loading dock has no height limit.",
    ): 0.8278,
    (
        "The user wants under-desk drawers for about half the positions.",
        "The user wants under-desk drawers for every position.",
    ): 0.8637,
    (
        "Structural items must carry BS-4419 certification.",
        "Structural items must carry BS-7671 certification.",
    ): 0.9025,
    (
        "There are no deliveries on the last Friday of each month.",
        "There are no deliveries on the first Monday of each month.",
    ): 0.8443,
    (
        "Storage goes to whichever quote arrives soonest.",
        "Storage goes to whichever quote is cheapest.",
    ): 0.8756,
    # A few unrelated pairs, recorded the same way, so a store can hold more than
    # one statement and the argmax has something to choose between.
    ("Structural items must carry BS-7671 certification.", "The user prefers dark mode."): 0.4659,
    ("Structural items must carry BS-4419 certification.", "The user prefers dark mode."): 0.4529,
    (
        "The user's courier is Westbrook Logistics.",
        "The floor has a headcount of 47 positions.",
    ): 0.5601,
    (
        "The user's courier is Marlingford Freight.",
        "The floor has a headcount of 47 positions.",
    ): 0.5382,
    ("The user's site is the Doncaster office.", "The user prefers dark mode."): 0.4958,
    (
        "The delivery bay closes at 17:00 on weekdays.",
        "The user's site is the Doncaster office.",
    ): 0.4735,
}
"""Cosine similarity, **recorded** from ``BAAI/bge-small-en-v1.5``.

Real numbers, reproducible offline. Every one of the twelve keeps its side of
0.85 when the vectors are stored as float16, which is checked in
``make_embeddings.py`` -- so nothing below is an artefact of the file format.
"""


def similarity(left: str, right: str) -> float:
    """Look up a recorded cosine, either way round.

    Raises ``KeyError`` rather than returning a plausible number. A silently
    invented vector is a silently wrong result four stages later.
    """
    if (left, right) in SIMILARITY:
        return SIMILARITY[(left, right)]
    if (right, left) in SIMILARITY:
        return SIMILARITY[(right, left)]
    raise KeyError(f"no recorded similarity for {left[:40]!r} / {right[:40]!r}")


def load_cases() -> tuple[Case, ...]:
    """The hundred and eleven labelled (probe, answer) pairs, in two layers."""
    grades = json.loads((DATA / "grades.json").read_text(encoding="utf-8"))
    probes = json.loads((DATA / "probes.json").read_text(encoding="utf-8"))
    token = {row["probe_id"]: row["answer"] for row in probes["probes"]}
    return tuple(
        Case(
            probe_id=str(row["probe_id"]),
            answer=str(row["answer"]),
            token=str(token[row["probe_id"]]),
            remembered=bool(row["remembered"]),
            layer=str(row["layer"]),
        )
        for row in grades["cases"]
    )
