"""The bake-off the pool is missing, and the bill it never sends.

:mod:`fsllm.longmem` holds the benchmark and the three things wrong with it.
This runs arms against it and compares them on the two axes a memory decision
actually turns on, which are accuracy **and** what the accuracy cost.

The arms are deliberately the ones the pool's notebook already has, plus the
ones it says it has. ``full-context`` sends the whole transcript with every
question -- that is the column the notebook labels *Memory* -- and
``no-context`` sends nothing, which is the column it labels *No-Memory*. Between
them sit the things an actual memory system does: keep a window, keep the last
session, retrieve. Nobody in the pool has run that middle column, and its own
closing exercise asks the reader to.

Three results come out, and the order they come out in matters.

**The "Memory" column is not even an upper bound.** It is natural to assume that
sending the whole transcript is the best any arm can do, and it is -- for
*information*. It is not for answers. :func:`ceiling` measures the first: is the
answer in this arm's context at all, by set membership, with no model. Full
context reaches **1.000** of it by construction and scores **0.183**; eight
retrieved turns reach 0.850 and score **0.367**. The gap between an arm's
ceiling and its score is the **reader's** loss rather than the memory's, and it
is not a constant -- it grows with the amount of context handed over, because a
fixed reader ranking four hundred candidate sentences is choosing among four
hundred distractors. So "more context" and "better answers" are two axes, and
the notebook's two columns bracket nothing: the middle column it never runs
beats its top one, twice over, at a ninth of the tokens.

**Whether a store is cheaper than long context depends on the prompt cache, and
the answer flips.** A benchmark asks many questions of one frozen transcript, so
that transcript is a *stable prefix* shared by every question on it -- the best
case a cache has. A store injects different turns per question, so its prefix
moves every time and, being short, sits below
:attr:`fsllm.pricing.ModelSpec.cache_min_tokens` and cannot cache at all. Priced
at list, the store is **8.8x** cheaper and never crosses. Priced with the cache,
the same runs put it **1.17x** ahead at the twenty questions this corpus asks,
and the slopes cross at about **thirty-nine**. LoCoMo asks around two hundred per
conversation. **A benchmark's cost profile is not a product's cost profile**,
because a product's conversation grows and is never asked twice. Run both bases
and :func:`crossing` says where the answer changes.

**And the order you ask the questions in changes the bill.** Group them by
transcript and each question has the previous one's context as a prefix;
interleave them and no two consecutive requests share anything. No benchmark in
the pool specifies an order, and the difference is not small. :func:`order_cost`
measures it. Same family as Part 13's unstable prefix at 1.24x, arriving from a
direction nobody looks in.

The framework side is measured and not run. mem0, Letta, Zep and Graphiti each
need a network and a model to do the thing being compared, so none of them can
be an arm in an offline bake-off and none of them is a dependency here --
:func:`dependency_verdict` gives the reasoning as a value. What *is* measurable
without a key is what each one costs to install and which of Part 13's and
Part 22's numbers it can report at all, which is Part 17's :func:`absent` in a
fifth costume.

Adapted from ``NirDiamant/Agent_Memory_Techniques`` (Apache-2.0), techniques
24-27 and 29, and ``Shubhamsaboo/awesome-llm-apps`` (Apache-2.0). See
``parts/part-23-memory-benchmark/REFERENCES.md``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

from fsllm.chunk import Chunk
from fsllm.embed import Bm25Retriever
from fsllm.errors import ConfigError
from fsllm.longmem import (
    CATEGORIES,
    Question,
    Scores,
    Transcript,
    ask,
    score,
    tokens_of,
)
from fsllm.memory import BASES, Bill, Sent, Trace, common_prefix, price
from fsllm.rag import ExtractiveReader, fact_in

__all__ = [
    "ARMS",
    "ORDERS",
    "REPORTABLE",
    "Arm",
    "ArmRun",
    "BenchLedger",
    "BenchRow",
    "Bm25Store",
    "Ceiling",
    "Context",
    "Crossing",
    "Footprint",
    "FullContext",
    "Headerless",
    "LastSessions",
    "NoContext",
    "OrderCost",
    "Prediction",
    "Reach",
    "Verdict",
    "Window",
    "absent",
    "arm_named",
    "ceiling",
    "compare_arms",
    "cost_curve",
    "crossing",
    "dependency_verdict",
    "load_footprints",
    "order_cost",
    "ordered",
    "run",
]

SYSTEM = (
    "You are answering questions about a conversation you have seen before. "
    "Answer only from what you are given. If it is not there, say so."
)
"""The instruction block, identical for every arm.

Short on purpose and the same for all of them, because it is the *only* prefix a
no-context or retrieving arm has. That it sits below every current model's cache
floor is not an accident of this file -- it is the position a retrieving store
is in, and pretending otherwise would hide the finding."""


# --------------------------------------------------------------------------
# The arms
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Context:
    """What one arm decided to put in front of the reader for one question.

    Attributes:
        text: The context block, without the system prompt and without the
            question. Part 22 learned this the hard way: hand
            :class:`fsllm.rag.ExtractiveReader` an assembled request and it
            answers *with the question*, because it ranks by overlap with it.
        turns: How many transcript turns are in there. The unit a memory policy
            actually controls.
        retrievals: Retrieval operations performed. Zero for an arm that keeps
            everything, which is the honest way to show that long context has no
            retrieval cost to amortise.
    """

    text: str
    turns: int
    retrievals: int = 0

    @property
    def tokens(self) -> int:
        return tokens_of(self.text) if self.text else 0


@runtime_checkable
class Arm(Protocol):
    """A way of deciding what the reader sees. Three methods, like Part 22's policy.

    The seam is deliberately the same shape as :class:`fsllm.memory.Policy` so
    that a policy written there can be benchmarked here without being rewritten.
    It is *not* the same protocol, because a benchmark question is not a
    conversation turn: it arrives after the whole transcript is known, and it is
    asked of a transcript that never changes.
    """

    @property
    def name(self) -> str: ...

    @property
    def kind(self) -> str: ...

    def prepare(self, transcript: Transcript) -> None: ...

    def context(self, question: str) -> Context: ...


@dataclass(slots=True)
class FullContext:
    """The whole transcript, every time. The pool's *Memory* column.

    This is also the **ceiling**: with the reader held fixed, no arm can be
    handed more than everything. Reporting it as the treatment and ``no-context``
    as the control leaves the entire interesting interval unmeasured, which is
    the state the pool is in.
    """

    name: str = "full-context"
    kind: str = "long-context"
    _text: str = field(default="", repr=False)
    _turns: int = field(default=0, repr=False)

    def prepare(self, transcript: Transcript) -> None:
        self._text = transcript.render()
        self._turns = len(transcript.turns)

    def context(self, question: str) -> Context:
        return Context(self._text, self._turns)


@dataclass(slots=True)
class Headerless:
    """The whole transcript with the session dates stripped out.

    An ablation rather than a policy, and the cheapest way to show that a
    session header is evidence. Every temporal question is asked with an
    instruction to answer from the date of the conversation; drop the line that
    carries it and that category has nothing to read. Dropping it is the
    commonest thing a memory store does to a transcript, because a store
    remembers *what was said* and a date is metadata.
    """

    name: str = "headerless"
    kind: str = "long-context"
    _text: str = field(default="", repr=False)
    _turns: int = field(default=0, repr=False)

    def prepare(self, transcript: Transcript) -> None:
        self._text = transcript.render(headers=False)
        self._turns = len(transcript.turns)

    def context(self, question: str) -> Context:
        return Context(self._text, self._turns)


@dataclass(slots=True)
class NoContext:
    """Nothing at all. The pool's *No-Memory* column, and the floor.

    Its score is not zero and that is the point: a question whose answer a model
    could guess is a question the benchmark should not be counting. This corpus
    is generated so that no question contains its own answer, so the floor here
    is a real floor.
    """

    name: str = "no-context"
    kind: str = "none"

    def prepare(self, transcript: Transcript) -> None:
        return None

    def context(self, question: str) -> Context:
        return Context("", 0)


@dataclass(slots=True)
class Window:
    """The last ``turns`` turns, which is what every tutorial means by memory.

    Evicts from the front, so it drops the beginning of the conversation --
    where, in a conversation between two people, they say who they are. Part 22
    measured that and it holds here: four of five audited policies evict from
    the front and none of them keeps turn zero.
    """

    turns: int = 16
    name: str = ""
    kind: str = "working"
    _kept: list[str] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        if self.turns <= 0:
            raise ConfigError("a window must keep at least one turn")
        if not self.name:
            self.name = f"window-{self.turns}"

    def prepare(self, transcript: Transcript) -> None:
        self._kept = [t.render() for t in transcript.turns][-self.turns :]

    def context(self, question: str) -> Context:
        return Context("\n".join(self._kept), len(self._kept))


@dataclass(slots=True)
class LastSessions:
    """The last ``sessions`` whole sittings, headers and all.

    A session boundary is the one segmentation a conversation gives you for
    free, and keeping whole sessions is the only bounded arm here that keeps a
    date. That is why it is in the table: it is the cheapest way to *not* lose
    the temporal category.
    """

    sessions: int = 1
    name: str = ""
    kind: str = "episodic"
    _text: str = field(default="", repr=False)
    _turns: int = field(default=0, repr=False)

    def __post_init__(self) -> None:
        if self.sessions <= 0:
            raise ConfigError("must keep at least one session")
        if not self.name:
            self.name = f"last-{self.sessions}-session" + ("s" if self.sessions > 1 else "")

    def prepare(self, transcript: Transcript) -> None:
        kept = transcript.sessions[-self.sessions :]
        parts: list[str] = []
        turns = 0
        for s in kept:
            parts.append(s.header(transcript.header))
            parts.extend(t.render() for t in s.turns)
            turns += len(s.turns)
        self._text = "\n".join(parts)
        self._turns = turns

    def context(self, question: str) -> Context:
        return Context(self._text, self._turns)


@dataclass(slots=True)
class Bm25Store:
    """Retrieve ``k`` turns per question. A memory store, and a serious one.

    Lexical rather than dense on purpose. Part 07's rule says to pick the
    cheapest of the arms that tie, and the cost column here is a property of how
    many turns an arm sends rather than of how it chose them -- so a dense arm
    would change the accuracy column and not the bill. Reporting a store at all
    is the contribution; which retriever it uses is a Part 08 question that has
    already been answered.

    Every retrieved turn carries its session header, because dropping it is
    exactly what :class:`Headerless` is there to price.
    """

    k: int = 8
    name: str = ""
    kind: str = "retrieval"
    _retriever: Bm25Retriever = field(default_factory=Bm25Retriever, repr=False)
    _headers: dict[int, str] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.k <= 0:
            raise ConfigError("must retrieve at least one turn")
        if not self.name:
            self.name = f"bm25-{self.k}"

    def prepare(self, transcript: Transcript) -> None:
        self._retriever = Bm25Retriever()
        self._headers = {}
        chunks: list[Chunk] = []
        for session in transcript.sessions:
            header = session.header(transcript.header)
            for turn in session.turns:
                self._headers[turn.index] = header
                chunks.append(
                    Chunk(
                        text=turn.render(),
                        doc_id=transcript.transcript_id,
                        start=turn.index,
                        end=turn.index + 1,
                        ordinal=turn.index,
                    )
                )
        self._retriever.index(chunks)

    def context(self, question: str) -> Context:
        hits = self._retriever.search(question, self.k)
        ordered_hits = sorted(hits, key=lambda h: h.chunk.ordinal)
        parts = [
            f"{self._headers.get(h.chunk.ordinal, '')} {h.chunk.text}".strip() for h in ordered_hits
        ]
        return Context("\n".join(parts), len(ordered_hits), retrievals=1)


ARMS: Mapping[str, str] = MappingProxyType(
    {
        "no-context": "nothing at all -- the pool's No-Memory column, and the floor",
        "full-context": "the whole transcript -- the pool's Memory column, and the ceiling",
        "headerless": "the whole transcript with the session dates removed",
        "window-16": "the last sixteen turns",
        "window-32": "the last thirty-two turns",
        "last-1-session": "the last whole session, header included",
        "bm25-8": "eight retrieved turns",
        "bm25-16": "sixteen retrieved turns",
    }
)
"""The arms this part reports, and what each one is."""


def arm_named(name: str) -> Arm:
    """Build one of :data:`ARMS` by name, so a capstone or an exercise can take a string."""
    table: dict[str, Arm] = {
        "no-context": NoContext(),
        "full-context": FullContext(),
        "headerless": Headerless(),
        "window-16": Window(16),
        "window-32": Window(32),
        "last-1-session": LastSessions(1),
        "bm25-8": Bm25Store(8),
        "bm25-16": Bm25Store(16),
    }
    if name not in table:
        raise ConfigError(f"unknown arm {name!r}; known arms are {', '.join(sorted(table))}")
    return table[name]


# --------------------------------------------------------------------------
# Running an arm
# --------------------------------------------------------------------------

ORDERS: tuple[str, ...] = ("grouped", "interleaved")
"""The two orders a benchmark's questions can be asked in.

``grouped`` keeps every question about one transcript together, which is what
sorting by question id happens to do and therefore what everybody does by
accident. ``interleaved`` rotates between transcripts. No benchmark in the pool
says which it means, and :func:`order_cost` shows that the bill is not the same.
"""


def ordered(questions: Sequence[Question], how: str = "grouped") -> tuple[Question, ...]:
    """Put the questions in one of :data:`ORDERS`."""
    if how not in ORDERS:
        raise ConfigError(f"order must be one of {ORDERS}, not {how!r}")
    if how == "grouped":
        return tuple(sorted(questions, key=lambda q: (q.transcript_id, q.question_id)))
    buckets: dict[str, list[Question]] = {}
    for q in sorted(questions, key=lambda q: q.question_id):
        buckets.setdefault(q.transcript_id, []).append(q)
    out: list[Question] = []
    while any(buckets.values()):
        for tid in sorted(buckets):
            if buckets[tid]:
                out.append(buckets[tid].pop(0))
    return tuple(out)


@dataclass(frozen=True, slots=True)
class Prediction:
    """One arm's answer to one question, and what asking cost.

    Attributes:
        prompt_tokens: The whole request -- system, context and question.
        hit_tokens: Tokens this request shares as a **prefix** with the previous
            one, which is exactly what a prompt cache can read back. Measured by
            comparing the two rendered requests rather than inferred from the
            arm's name, for the reason Part 22 gives: a constant system prompt is
            necessary for a cache and nowhere near sufficient.
    """

    question_id: str
    arm: str
    category: int
    layer: str
    prediction: str
    context_turns: int
    retrievals: int
    prompt_tokens: int
    hit_tokens: int
    scores: Scores

    @property
    def correct(self) -> bool:
        return self.scores.correct


@dataclass(frozen=True, slots=True)
class ArmRun:
    """Everything one arm did over one question set."""

    arm: str
    kind: str
    order: str
    predictions: tuple[Prediction, ...]

    @property
    def n(self) -> int:
        return len(self.predictions)

    @property
    def correct(self) -> int:
        return sum(1 for p in self.predictions if p.correct)

    @property
    def accuracy(self) -> float:
        return self.correct / self.n if self.n else 0.0

    @property
    def prompt_tokens(self) -> int:
        return sum(p.prompt_tokens for p in self.predictions)

    @property
    def retrievals(self) -> int:
        return sum(p.retrievals for p in self.predictions)

    def by_category(self) -> Mapping[int, float]:
        out: dict[int, float] = {}
        for number in sorted(CATEGORIES):
            rows = [p for p in self.predictions if p.category == number]
            if rows:
                out[number] = sum(1 for p in rows if p.correct) / len(rows)
        return MappingProxyType(out)

    def by_layer(self) -> Mapping[str, float]:
        """Accuracy per measured layer. **Never report the blend.**"""
        out: dict[str, float] = {}
        for layer in sorted({p.layer for p in self.predictions}):
            rows = [p for p in self.predictions if p.layer == layer]
            out[layer] = sum(1 for p in rows if p.correct) / len(rows)
        return MappingProxyType(out)

    def trace(self) -> Trace:
        """This run as a :class:`fsllm.memory.Trace`, so Part 22 prices it.

        The handoff into this part was explicit that the cost model is not to be
        re-derived, and it is not: every dollar in :func:`compare_arms` comes out
        of :func:`fsllm.memory.price`, cache floor and both bases included. What
        is new here is only the shape of the thing being priced -- a set of
        independent questions rather than a growing conversation.
        """
        return Trace(
            policy=self.arm,
            kind=self.kind,
            sent=tuple(
                Sent(
                    turn=i,
                    prompt_tokens=p.prompt_tokens,
                    prefix_sha=self.arm,
                    hit_tokens=p.hit_tokens,
                    carried=p.context_turns,
                    injected_tokens=0,
                )
                for i, p in enumerate(self.predictions)
            ),
        )


def _request(context: Context, prompt: str) -> str:
    """What actually gets sent. One place, so every arm is measured the same way."""
    body = f"{SYSTEM}\n\n{context.text}" if context.text else SYSTEM
    return f"{body}\n\nQuestion: {prompt}"


def run(
    arm: Arm,
    transcripts: Sequence[Transcript],
    questions: Sequence[Question],
    *,
    reader: ExtractiveReader | None = None,
    protocol: bool = True,
    order: str = "grouped",
) -> ArmRun:
    """Ask one arm every question, and measure what it cost to ask.

    The reader is :class:`fsllm.rag.ExtractiveReader` -- offline, deterministic
    and deliberately stupid. Part 09's rule and the reason every number here is
    reproducible: a frontier reader would measure the reader and the memory at
    once and would move when a vendor ships a checkpoint. Its ceiling is below
    1.000 and :func:`ceiling` reports where, so nobody reads the reader's limit
    as the arm's.

    Args:
        protocol: Apply the benchmark's own question rewriting -- the date
            instruction on temporal, the forced choice on adversarial. ``False``
            asks the raw question, which is what the pool's notebook does.
        order: One of :data:`ORDERS`. It changes the bill and nothing else.
    """
    engine = reader or ExtractiveReader()
    by_id = {t.transcript_id: t for t in transcripts}
    rows = ordered(questions, order)

    predictions: list[Prediction] = []
    prepared: str | None = None
    previous = ""
    for q in rows:
        transcript = by_id.get(q.transcript_id)
        if transcript is None:
            raise ConfigError(f"{q.question_id}: no transcript {q.transcript_id!r} was supplied")
        if prepared != q.transcript_id:
            arm.prepare(transcript)
            prepared = q.transcript_id

        prompt = ask(q, protocol=protocol).prompt
        context = arm.context(q.question)
        request = _request(context, prompt)
        answer = engine.read(q.question, context.text) if context.text else ""
        predictions.append(
            Prediction(
                question_id=q.question_id,
                arm=arm.name,
                category=q.category,
                layer=q.layer,
                prediction=answer,
                context_turns=context.turns,
                retrievals=context.retrievals,
                prompt_tokens=tokens_of(request),
                hit_tokens=tokens_of(request[: common_prefix(previous, request)])
                if previous
                else 0,
                scores=score(q, answer),
            )
        )
        previous = request

    return ArmRun(arm=arm.name, kind=arm.kind, order=order, predictions=tuple(predictions))


# --------------------------------------------------------------------------
# The ceiling
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Ceiling:
    """What an arm could get right if extraction were perfect. No model, no reader.

    Part 22's :func:`fsllm.memory.reach` and Part 19's
    :func:`fsllm.decide.headroom` at a third boundary, and the same argument
    each time: an upgrade is worth exactly the headroom the stage before it
    left, and a score published without its ceiling cannot say whose shortfall
    it is. It is **set membership** -- is the answer in the context at all --
    so it costs nothing and cannot move when a vendor ships a checkpoint.

    It is computed **per arm**, which is the part that matters. Every arm has
    its own information ceiling, because every arm throws away something
    different, and the distance from an arm's ceiling to its score is the
    *reader's* loss rather than the memory's.

    That second number turns out not to be a constant, which is the thing this
    instrument exists to catch. Hand a fixed extractive reader the whole
    transcript and it has some four hundred candidate sentences to rank; hand it
    eight retrieved turns and it has a dozen. The ceiling goes **up** with
    context and the score goes **down**, so "more context" and "better answers"
    are two axes rather than one, and a benchmark that reports the second alone
    cannot tell you which one moved.

    Attributes:
        reachable: Questions whose answer is in this arm's context, plus every
            adversarial question -- abstaining is always available.
        missing: The ones that are not. For an answerable question this is
            memory loss and nothing downstream can recover it.
    """

    arm: str
    overall: float
    per_category: Mapping[int, float]
    missing: tuple[str, ...]

    def summarise(self) -> str:
        rows = ", ".join(
            f"{CATEGORIES[c].name} {v:.3f}" for c, v in sorted(self.per_category.items())
        )
        return f"{self.arm}: ceiling {self.overall:.3f} ({rows}); {len(self.missing)} unreachable"


def ceiling(
    arm: Arm,
    transcripts: Sequence[Transcript],
    questions: Sequence[Question],
) -> Ceiling:
    """Is each question's answer in this arm's context at all?

    No reader is run. :func:`fsllm.rag.fact_in` matches on token boundaries --
    sixth reuse, and the reason a fabricated ``2`` inside ``SKU-0902`` has never
    been counted as a hit anywhere in this repository.

    An adversarial question counts as reachable for every arm, because the
    correct answer is an abstention and nothing in any context prevents one.
    That is not generosity: it means an arm that scores badly on the adversarial
    category has no excuse, which is the point of having the category.
    """
    by_id = {t.transcript_id: t for t in transcripts}
    rows = ordered(questions, "grouped")
    prepared: str | None = None
    hits: list[tuple[int, bool, str]] = []
    for q in rows:
        transcript = by_id.get(q.transcript_id)
        if transcript is None:
            raise ConfigError(f"{q.question_id}: no transcript {q.transcript_id!r} was supplied")
        if prepared != q.transcript_id:
            arm.prepare(transcript)
            prepared = q.transcript_id
        if q.adversarial:
            hits.append((q.category, True, q.question_id))
            continue
        text = arm.context(q.question).text
        hits.append((q.category, bool(q.answer) and fact_in(text, q.answer), q.question_id))

    per: dict[int, float] = {}
    for number in sorted(CATEGORIES):
        rows_in = [h for h in hits if h[0] == number]
        if rows_in:
            per[number] = sum(1 for h in rows_in if h[1]) / len(rows_in)
    return Ceiling(
        arm=arm.name,
        overall=sum(1 for h in hits if h[1]) / len(hits) if hits else 0.0,
        per_category=MappingProxyType(per),
        missing=tuple(h[2] for h in hits if not h[1]),
    )


# --------------------------------------------------------------------------
# The ledger
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BenchRow:
    """One arm, on both axes.

    Attributes:
        controlled_usd: Prompt cost only. Part 22's rule: output is the same for
            every arm and no memory decision changes a token of it, so including
            it compresses every difference between the arms by a constant. Rank
            on what the arm controls; report the total beside it.
    """

    arm: str
    kind: str
    n: int
    correct: int
    per_category: Mapping[int, float]
    per_layer: Mapping[str, float]
    prompt_tokens: int
    retrievals: int
    bill: Bill
    ceiling: Ceiling | None = None

    @property
    def accuracy(self) -> float:
        return self.correct / self.n if self.n else 0.0

    @property
    def reachable(self) -> float:
        """This arm's information ceiling: what it could get right at best."""
        return self.ceiling.overall if self.ceiling else 0.0

    @property
    def extraction_gap(self) -> float:
        """Ceiling minus score -- the reader's loss, not the memory's.

        It is not a constant across arms, and that is the finding. It grows with
        the amount of context handed over, so an arm can raise its ceiling and
        lower its score at the same time.
        """
        return self.reachable - self.accuracy

    @property
    def controlled_usd(self) -> float:
        return self.bill.prompt_usd

    @property
    def total_usd(self) -> float:
        return self.bill.total_usd

    @property
    def usd_per_question(self) -> float:
        return self.controlled_usd / self.n if self.n else 0.0

    @property
    def hit_rate(self) -> float:
        """The **realised** rate, after the model's cache floor has had its say."""
        return self.bill.hit_rate


@dataclass(frozen=True, slots=True)
class BenchLedger:
    """Every arm, on one basis, with the refusal to mix bases made explicit."""

    rows: tuple[BenchRow, ...]
    model: str
    basis: str

    def comparable(self) -> str | None:
        """Why these rows may not be averaged, or ``None`` if they may.

        Part 14 refuses across ``tools``, Part 18 across ``bound``, Part 19
        across ``budget``, Part 22 across the pricing basis. This refuses across
        the basis too, and returns the refusal as a *string* rather than raising,
        because the right answer is usually "compare them anyway and put this in
        the caption".
        """
        bases = {r.bill.basis for r in self.rows}
        if len(bases) > 1:
            return f"rows priced on {len(bases)} different bases ({', '.join(sorted(bases))}); totals are not comparable"
        models = {r.bill.model for r in self.rows}
        if len(models) > 1:
            return f"rows priced against {len(models)} different models; totals are not comparable"
        return None

    @property
    def cheapest(self) -> BenchRow | None:
        return min(self.rows, key=lambda r: r.controlled_usd) if self.rows else None

    @property
    def most_accurate(self) -> BenchRow | None:
        return max(self.rows, key=lambda r: r.accuracy) if self.rows else None

    def dominated(self) -> tuple[tuple[str, str], ...]:
        """``(loser, winner)`` where the winner is at least as accurate and cheaper.

        Part 22's honest form of "which should I use". An arm that appears in no
        pair is on the frontier; an arm that appears as a loser is beaten
        outright and there is no argument for it.
        """
        out: list[tuple[str, str]] = []
        for loser in self.rows:
            for winner in self.rows:
                if winner.arm == loser.arm:
                    continue
                if (
                    winner.accuracy >= loser.accuracy
                    and winner.controlled_usd < loser.controlled_usd
                ):
                    out.append((loser.arm, winner.arm))
                    break
        return tuple(out)

    def table(self) -> str:
        head = (
            f"{'arm':<16}{'kind':<13}{'score':>6}{'ceil':>6}{'gap':>6}{'prompt':>9}"
            f"{'hit':>6}{'usd':>10}{'per q':>10}"
        )
        lines = [head, "-" * len(head)]
        for r in sorted(self.rows, key=lambda r: -r.accuracy):
            lines.append(
                f"{r.arm:<16}{r.kind:<13}{r.accuracy:>6.3f}{r.reachable:>6.3f}"
                f"{r.extraction_gap:>6.3f}{r.prompt_tokens:>9,}"
                f"{r.hit_rate:>6.2f}{r.controlled_usd:>10.5f}{r.usd_per_question:>10.6f}"
            )
        note = self.comparable()
        if note:
            lines.append(f"! {note}")
        return "\n".join(lines)


def compare_arms(
    runs: Sequence[ArmRun],
    *,
    model: str = "claude-opus-5",
    basis: str = "cached",
    path: str = "frontier",
    answer_tokens: int = 120,
    ceilings: Mapping[str, Ceiling] | None = None,
) -> BenchLedger:
    """Put every arm in one table, on one basis, with the ceiling beside it.

    Run it on both of :data:`fsllm.memory.BASES`. On this benchmark the two
    orderings differ, and they differ in the direction nobody expects: the arm
    that sends the most tokens is the arm with a stable prefix, so it is the one
    the cache can read back. See this module's own docstring for why that is a
    fact about benchmarks rather than about memory.
    """
    if basis not in BASES:
        raise ConfigError(f"basis must be one of {BASES}, not {basis!r}")
    rows = tuple(
        BenchRow(
            arm=r.arm,
            kind=r.kind,
            n=r.n,
            correct=r.correct,
            per_category=r.by_category(),
            per_layer=r.by_layer(),
            prompt_tokens=r.prompt_tokens,
            retrievals=r.retrievals,
            bill=price(r.trace(), model=model, path=path, basis=basis, answer_tokens=answer_tokens),
            ceiling=(ceilings or {}).get(r.arm),
        )
        for r in runs
    )
    return BenchLedger(rows=rows, model=model, basis=basis)


# --------------------------------------------------------------------------
# The crossing, and the order
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Crossing:
    """Where a store stops beating long context, measured rather than fitted.

    Part 19's :func:`fsllm.decide.break_even` transferred, and the same shape of
    argument: one arm pays a large price once and a small price per question
    after it, the other pays a small price every time, so there is a number of
    questions at which they cost the same and everybody quotes neither side of it.

    The arithmetic nobody does. Long context sends the whole transcript with the
    first question and, on every question after that, re-sends a request whose
    first few thousand tokens the previous request already paid for -- so the
    cache reads them back at a tenth of the rate. A store sends a short request
    whose prefix is *chosen by the question*, so consecutive requests share
    almost nothing, and on a prefix that short nothing caches at all: it is below
    :attr:`fsllm.pricing.ModelSpec.cache_min_tokens` and the marker is ignored
    with no error. The store therefore pays full rate on every question forever.

    The consequence is the finding: **the more questions a benchmark asks of one
    transcript, the better long context looks**, and a benchmark exists to ask
    many questions of one transcript.

    Attributes:
        curve: ``(questions_per_transcript, usd)`` for each arm, measured.
        at: Questions per transcript where the two curves cross, interpolated
            between the two measured points that bracket it. ``None`` when they
            do not cross in the range measured.
        measured: What the benchmark actually asks per transcript.
    """

    store: str
    long_context: str
    store_curve: tuple[tuple[int, float], ...]
    long_curve: tuple[tuple[int, float], ...]
    at: float | None
    implied: float | None
    measured: int

    @property
    def ratio(self) -> float:
        """How far apart they are at the depth the benchmark actually runs."""
        s = dict(self.store_curve).get(self.measured)
        c = dict(self.long_curve).get(self.measured)
        return c / s if s and c else 0.0

    @property
    def store_wins(self) -> bool:
        """Whether the store is ahead at the depth the benchmark actually runs."""
        s = dict(self.store_curve).get(self.measured)
        c = dict(self.long_curve).get(self.measured)
        return s is not None and c is not None and s < c

    def summarise(self) -> str:
        side = "the store" if self.store_wins else "long context"
        if self.at is not None:
            where = f"they cross at {self.at:.1f} questions per transcript"
        elif self.implied is not None:
            where = f"no crossing inside the range; the slopes imply one at ~{self.implied:.0f} (extrapolated)"
        else:
            where = "no crossing, and the slopes do not imply one"
        return (
            f"{self.store} vs {self.long_context}: {where}; the benchmark asks "
            f"{self.measured}, where {side} is ahead by {self.ratio:.2f}x"
        )


def cost_curve(
    arm: Arm,
    transcripts: Sequence[Transcript],
    questions: Sequence[Question],
    *,
    depths: Sequence[int],
    model: str = "claude-opus-5",
    basis: str = "cached",
    reader: ExtractiveReader | None = None,
) -> tuple[tuple[int, float], ...]:
    """Price one arm at several questions-per-transcript depths.

    Measured at each depth by actually running it, rather than fitted from one
    run and a guess about the shape. The shape is the thing in question.
    """
    by_transcript: dict[str, list[Question]] = {}
    for q in sorted(questions, key=lambda q: q.question_id):
        by_transcript.setdefault(q.transcript_id, []).append(q)

    out: list[tuple[int, float]] = []
    for depth in sorted(set(depths)):
        if depth <= 0:
            continue
        subset = [q for rows in by_transcript.values() for q in rows[:depth]]
        if not subset:
            continue
        got = run(arm, transcripts, subset, reader=reader, order="grouped")
        out.append((depth, price(got.trace(), model=model, basis=basis).prompt_usd))
    return tuple(out)


def crossing(
    store: Arm,
    long_context: Arm,
    transcripts: Sequence[Transcript],
    questions: Sequence[Question],
    *,
    depths: Sequence[int] = (1, 2, 4, 8, 12, 16, 20),
    model: str = "claude-opus-5",
    basis: str = "cached",
    reader: ExtractiveReader | None = None,
) -> Crossing:
    """Measure both arms' cost against benchmark depth and find where they cross."""
    kwargs: dict[str, Any] = {"model": model, "basis": basis, "reader": reader, "depths": depths}
    s_curve = cost_curve(store, transcripts, questions, **kwargs)
    l_curve = cost_curve(long_context, transcripts, questions, **kwargs)

    at: float | None = None
    pairs = [(d, dict(s_curve)[d], dict(l_curve)[d]) for d in dict(s_curve) if d in dict(l_curve)]
    pairs.sort()
    for (d0, s0, c0), (d1, s1, c1) in pairwise(pairs):
        before, after = s0 - c0, s1 - c1
        if before == 0:
            at = float(d0)
            break
        if before < 0 <= after or before > 0 >= after:
            at = d0 + (d1 - d0) * abs(before) / (abs(before) + abs(after))
            break

    # If they have not crossed inside the range, the slopes still say whether
    # they ever will. Extrapolating the last measured segment is a projection and
    # is labelled as one -- but it is the number that matters, because a real
    # benchmark asks far more questions of one transcript than this corpus can.
    # LoCoMo asks about two hundred per conversation.
    implied: float | None = None
    if at is None and len(pairs) >= 2:
        (d0, s0, c0), (d1, s1, c1) = pairs[-2], pairs[-1]
        span = d1 - d0
        if span:
            gap_slope = (s1 - s0) / span - (c1 - c0) / span
            if gap_slope > 1e-15:
                projected = d1 + (c1 - s1) / gap_slope
                if projected > d1:
                    implied = projected

    per = max(
        (len([q for q in questions if q.transcript_id == t.transcript_id]) for t in transcripts),
        default=0,
    )
    return Crossing(
        store=store.name,
        long_context=long_context.name,
        store_curve=s_curve,
        long_curve=l_curve,
        at=at,
        implied=implied,
        measured=per,
    )


@dataclass(frozen=True, slots=True)
class OrderCost:
    """What asking the same questions in a different order costs.

    Nothing about the benchmark changed -- same arms, same questions, same
    answers, same accuracy. Only the sequence changed, and with it how much of
    each request the previous request had already paid for.
    """

    arm: str
    grouped_usd: float
    interleaved_usd: float
    grouped_hit_rate: float
    interleaved_hit_rate: float

    @property
    def ratio(self) -> float:
        return self.interleaved_usd / self.grouped_usd if self.grouped_usd else 0.0

    def summarise(self) -> str:
        return (
            f"{self.arm}: grouped {self.grouped_usd:.5f} (hit {self.grouped_hit_rate:.2f}) vs "
            f"interleaved {self.interleaved_usd:.5f} (hit {self.interleaved_hit_rate:.2f}) "
            f"= {self.ratio:.2f}x"
        )


def order_cost(
    arm: Arm,
    transcripts: Sequence[Transcript],
    questions: Sequence[Question],
    *,
    model: str = "claude-opus-5",
    basis: str = "cached",
    reader: ExtractiveReader | None = None,
) -> OrderCost:
    """Price the same arm on the same questions in both of :data:`ORDERS`.

    A benchmark specifies its questions and its metrics and says nothing about
    the sequence they are asked in, which is fine for accuracy -- the answers do
    not move -- and is not fine for cost. Whoever sorts by question id gets one
    bill; whoever shuffles gets another. Neither is wrong and they are not the
    same number, which is why a cost figure from a benchmark needs its order
    quoted beside it.
    """
    out: dict[str, tuple[float, float]] = {}
    for how in ORDERS:
        got = run(arm, transcripts, questions, reader=reader, order=how)
        bill = price(got.trace(), model=model, basis=basis)
        out[how] = (bill.prompt_usd, bill.hit_rate)
    return OrderCost(
        arm=arm.name,
        grouped_usd=out["grouped"][0],
        interleaved_usd=out["interleaved"][0],
        grouped_hit_rate=out["grouped"][1],
        interleaved_hit_rate=out["interleaved"][1],
    )


# --------------------------------------------------------------------------
# The frameworks, measured rather than run
# --------------------------------------------------------------------------

REPORTABLE: tuple[str, ...] = (
    "prompt_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "maintenance_tokens",
    "cost_usd",
    "latency_ms",
)
"""The accounting vocabulary a memory system would need to be priced.

Assembled from what this repository already measures: :class:`fsllm.memory.Sent`
needs the first four, :class:`fsllm.memory.Write` needs ``maintenance_tokens``,
and :class:`fsllm.memory.Bill` needs a rate to turn them into ``cost_usd``.
:func:`absent` reports which a framework cannot give you -- Part 17's
:func:`fsllm.contract.absent` in a fifth costume, after a runtime's contract, a
graph's checkpoint, an MCP tool result and a published manifest.
"""


@dataclass(frozen=True, slots=True)
class Footprint:
    """What one framework costs to install, and what it can tell you afterwards.

    Attributes:
        size_mb: Megabytes under ``lib/`` after installing the pin into an empty
            environment, measured before anything else is added.
        needs: The external service the framework requires to function. This is
            the column that makes ``size_mb`` misleading on its own.
        imports_clean: Whether ``import <package>`` succeeds on a clean install.
        reports: Which of :data:`REPORTABLE` its own types carry.
    """

    name: str
    pin: str
    version: str
    wheels: int
    size_mb: int
    pulls: tuple[str, ...]
    needs: str
    free: bool
    imports_clean: bool
    import_error: str
    reports: tuple[str, ...]
    accounting_types: Mapping[str, tuple[str, ...]]
    note: str

    @property
    def absent(self) -> tuple[str, ...]:
        return tuple(f for f in REPORTABLE if f not in self.reports)

    @property
    def priceable(self) -> bool:
        """Whether you could compute a bill from what it hands back.

        Needs the prompt and output sides at a minimum. None of the four
        reports ``cost_usd`` itself, so "priceable" is always *by you, from the
        token counts and a rate table*, never by the framework.
        """
        return "prompt_tokens" in self.reports and "output_tokens" in self.reports


def load_footprints(path: Path | str) -> tuple[Footprint, ...]:
    """Read the recorded install measurements.

    A recording of PyPI at a moment, and it says so. Versions move, so this file
    carries a ``recorded`` date rather than pretending to regenerate
    byte-identically -- Part 21's rule about recording a live service. What is
    *derived* from it here is deterministic, which is the half that matters.
    """
    payload = json.loads(Path(path).read_text())
    if payload.get("source") != "authored":
        raise ConfigError(f"{path}: fixture does not declare its provenance")
    return tuple(
        Footprint(
            name=row["name"],
            pin=row["pin"],
            version=row["version"],
            wheels=int(row["wheels"]),
            size_mb=int(row["size_mb"]),
            pulls=tuple(row.get("pulls", ())),
            needs=row.get("needs", ""),
            free=bool(row.get("free", True)),
            imports_clean=bool(row.get("imports_clean", True)),
            import_error=row.get("import_error", ""),
            reports=tuple(row.get("reports", ())),
            accounting_types=MappingProxyType(
                {k: tuple(v) for k, v in (row.get("accounting_types") or {}).items()}
            ),
            note=row.get("note", ""),
        )
        for row in payload["frameworks"]
    )


@dataclass(frozen=True, slots=True)
class Reach:
    """Which of :data:`REPORTABLE` each framework can give you.

    The table's own finding is that it does not follow popularity. The most
    widely used of the four reports nothing; the one that reports everything is
    the one whose client is 10 MB and whose server is 596.
    """

    rows: tuple[Footprint, ...]

    @property
    def universal_gap(self) -> tuple[str, ...]:
        """Fields **no** framework reports.

        Part 21's :func:`fsllm.manifest.universal_gap`, computed rather than
        written down, so a fifth framework updates the answer instead of leaving
        a stale sentence in a chapter.
        """
        if not self.rows:
            return ()
        return tuple(f for f in REPORTABLE if all(f not in r.reports for r in self.rows))

    def table(self) -> str:
        head = f"{'framework':<11}{'ver':<9}{'wheels':>7}{'MB':>6}{'imports':>9}  reports"
        lines = [head, "-" * len(head)]
        for r in sorted(self.rows, key=lambda r: -len(r.reports)):
            got = ", ".join(r.reports) if r.reports else "(nothing)"
            lines.append(
                f"{r.name:<11}{r.version:<9}{r.wheels:>7}{r.size_mb:>6}"
                f"{'yes' if r.imports_clean else 'NO':>9}  {got}"
            )
        gap = self.universal_gap
        if gap:
            lines.append(f"no framework reports: {', '.join(gap)}")
        return "\n".join(lines)


def absent(footprint: Footprint) -> tuple[str, ...]:
    """Which of :data:`REPORTABLE` this framework cannot give you.

    Not hidden -- absent. The same distinction Part 16 drew about a checkpoint
    and Part 20 about a tool result: a number that has no field to live in
    cannot be recovered by reading the documentation more carefully.
    """
    return footprint.absent


@dataclass(frozen=True, slots=True)
class Verdict:
    """Whether a framework can be a dependency here, and why not.

    The three standing reasons, applied in the order this repository has always
    applied them. ``langgraph`` failed one of three and was admitted as an extra
    that CI installs; ``mcp`` the same; ``crewai`` failed two and was refused.
    """

    framework: str
    inference_runtime: bool
    untestable_in_ci: bool
    dirties_import: bool
    detail: Mapping[str, str]

    @property
    def reasons(self) -> int:
        return sum((self.inference_runtime, self.untestable_in_ci, self.dirties_import))

    @property
    def admit(self) -> bool:
        return self.reasons == 0

    def summarise(self) -> str:
        why = "; ".join(f"{k}: {v}" for k, v in self.detail.items())
        return f"{self.framework}: {self.reasons} of 3 reasons apply -- {why}"


def dependency_verdict(footprint: Footprint) -> Verdict:
    """Apply this repository's three standing exclusion reasons, as a value.

    The three are an inference runtime or external service in the tree, a check
    that ``uv sync --all-extras`` in CI could not actually make real, and a
    dirtied ``import fsllm``. They are applied here as a computation rather than
    a paragraph so that the answer for a fifth framework is derived rather than
    argued.

    The second one is the interesting one and it points the opposite way from
    Part 16 and Part 20. ``langgraph`` and ``mcp`` were **admitted** as extras
    precisely because installing them in CI made a conformance check real: both
    are pure Python, and the thing being checked -- graph semantics, wire frames
    -- runs with no network and no key. None of these four is like that. Every
    one of them needs a live model to do the thing a memory bake-off compares,
    because the write path *is* a model call. Admitting one would not make a
    check real; it would make CI require somebody's credit card.
    """
    detail: dict[str, str] = {}
    inference = bool(footprint.pulls) or "server" in footprint.needs.lower() or not footprint.free
    if inference:
        detail["service"] = (
            footprint.needs.split(".")[0] if footprint.needs else ", ".join(footprint.pulls)
        )
    detail["ci"] = "the write path is a model call, so no offline check of it can be real"
    detail["import"] = "lazily imported behind a gate, so import fsllm stays clean"
    return Verdict(
        framework=footprint.name,
        inference_runtime=inference,
        untestable_in_ci=True,
        dirties_import=False,
        detail=MappingProxyType(detail),
    )
