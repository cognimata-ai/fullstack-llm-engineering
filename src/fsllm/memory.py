"""Four kinds of memory, one interface, and the bill nobody itemises.

Every source in the pool teaches memory the same way: here is a class, here is
`chat()`, watch it remember your name. What none of them does is say what the
remembering **cost**, and the arithmetic is not close.

Three things are worth separating before any of it.

**Working memory is not a store, and this repo already built it.** Part 05's
:func:`fsllm.context.fit` trims a conversation to a budget, cuts only where a
tool result keeps its call, and takes the smallest cut that *works* rather than
the smallest possible. The four policies every tutorial reimplements -- full
buffer, sliding window, rolling summary, summary-plus-buffer -- are four
*configurations* of that, not four data structures. They are written here as
four :class:`Policy` objects over the existing trimmer so the comparison is
between policies rather than between four people's for-loops. Episodic,
semantic and graph memory **are** stores: they hold what the window gave up.

**The policy that sends the most tokens is the only one that caches.** This is
the finding, it needs no model, and it inverts the premise of the sources. A
full buffer is append-only, so every request has the previous request as its
prefix and the prompt cache reads it at a tenth of the price. A sliding window
evicts from the *front*, so the prefix moves every single turn and nothing ever
hits. A rolling summary is worse again, because the summary goes in the system
prompt -- the first bytes of the request -- so every compaction invalidates
everything. And retrieved memory is worst of all: the injected facts are
chosen by the *query*, so the prefix is different on every turn by
construction. :func:`price` runs both columns. Ordering four policies by tokens
sent and ordering them by dollars spent are not the same ordering.

**Every source prices the read and none prices the write.** A semantic memory
that runs an extraction call per turn spends a model call per turn -- the same
order as the conversation it is compressing. :class:`Write` records it,
:func:`earns_its_keep` puts it against what the store saved, and on a
forty-turn conversation the answer is usually no. Part 19 found the same shape
one layer up: a loop that decides is cheaper than a loop that reads more
exactly when it is rarely needed.

What is deliberately **not** here: nothing decides which policy is best. That
needs a benchmark and Part 23 is the benchmark. This module builds and
instruments; :mod:`fsllm.recall` measures what survives.

Two smaller results fall out of writing the sources down honestly.

*The contradiction band checks the wrong contradictions.* The audited semantic
memory calls a new fact a **duplicate** above cosine 0.85 and only asks whether
it contradicts an existing one in the band ``[0.50, 0.85)``. Measured with
``BAAI/bge-small-en-v1.5``, *"User prefers dark mode"* and *"User prefers light
mode"* sit at **0.929** -- so a flat reversal is absorbed as a confirmation and
the stored fact's confidence goes **up**. :func:`band_blind` reports the pairs
a threshold pair cannot see. Part 12's rule, one domain over: a false merge is
worse than a missed merge, and no retrieval metric can see it.

*A rolling summary's fact retention is a power, not a rate.* A fact stated at
turn 1 must survive every compaction between then and now, so if one round
keeps it with probability ``p``, ``r`` rounds keep it with ``p**r`` -- and
``r`` grows with the conversation. Part 12 found the same exponent in a
two-hop join.

Adapted from ``NirDiamant/Agent_Memory_Techniques`` (Apache-2.0), techniques
01-05, 08-10 and 20, and ``langchain-ai/langchain-academy`` (MIT), module-5.
See ``parts/part-22-agent-memory/REFERENCES.md`` for what changed and why.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

from fsllm.context import ContextPolicy, fit
from fsllm.embed import Encoder, cosine
from fsllm.errors import ConfigError
from fsllm.pricing import CACHE_READ_MULTIPLIER, CACHE_WRITE_MULTIPLIER, ModelSpec, spec_for
from fsllm.rag import fact_in
from fsllm.tokens import DEFAULT_CHARS_PER_TOKEN
from fsllm.types import Message

__all__ = [
    "BASES",
    "BOUNDARY_PROMPT_TOKENS",
    "CONTRADICTION_PROMPT_TOKENS",
    "DEFAULT_SYSTEM",
    "EXTRACTION_PROMPT_TOKENS",
    "FACT_CHARS",
    "FACT_HEADER_CHARS",
    "KINDS",
    "LAYERS",
    "MEMORY_PREDICATES",
    "SUMMARY_CHARS",
    "SUMMARY_HEADER_CHARS",
    "Bill",
    "Blind",
    "Contradicts",
    "Conversation",
    "Drift",
    "Episode",
    "EpisodicMemory",
    "Fact",
    "FullBuffer",
    "GraphMemory",
    "Keep",
    "KeepEnds",
    "Planted",
    "Policy",
    "Reach",
    "Recalled",
    "RecordedRelations",
    "RecordedStatements",
    "RecordedSummariser",
    "Relation",
    "Retention",
    "SemanticMemory",
    "Sent",
    "Shape",
    "SlidingWindow",
    "Summariser",
    "SummaryBuffer",
    "Trace",
    "Turn",
    "Verdict",
    "Write",
    "band_blind",
    "cachable",
    "common_prefix",
    "earns_its_keep",
    "folds",
    "load_conflicts",
    "load_conversation",
    "load_relations",
    "load_statements",
    "load_summaries",
    "price",
    "reach",
    "recency_drift",
    "recency_scores",
    "relation_of",
    "replay",
    "retention",
    "shape",
    "tokens_of",
]

KINDS: tuple[str, ...] = ("working", "episodic", "semantic", "graph")
"""The four kinds of memory this part builds.

``working`` lives in the request and is bounded by the window. The other three
live outside it and are bounded by nothing, which is why each of them needs a
retrieval step and a write cost.
"""

LAYERS: tuple[str, ...] = ("derived", "authored")
"""Declared provenance for every fixture row. A file that declares neither is
refused rather than blended -- Part 13's rule, and Part 21 measured the gap at
1.000 against 0.462."""


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------
# The conversation
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Turn:
    """One message, with the two coordinates a memory policy reasons about.

    Attributes:
        index: Position in the whole conversation, zero-based. This is what a
            retention function is a function *of*.
        role: ``"user"`` or ``"assistant"``.
        text: What was said.
        session: Which sitting it belongs to. Episodic memory needs a boundary
            and a session is the only one that is not a guess.
    """

    index: int
    role: str
    text: str
    session: int

    @property
    def message(self) -> Message:
        return Message("user" if self.role == "user" else "assistant", self.text)

    def render(self) -> str:
        return f"{self.role.upper()}: {self.text}"


@dataclass(frozen=True, slots=True)
class Planted:
    """A fact deliberately stated once, so that forgetting it is detectable.

    Attributes:
        fact_id: Stable identifier.
        turn: The index where it was said. The whole measurement is a question
            about this number against a policy's retention function.
        answer: The token a probe's answer must contain, checked on token
            boundaries by :func:`fsllm.rag.fact_in`. It must appear exactly
            once in the conversation or a policy that dropped the turn can
            still answer, which would make the fixture measure nothing.
        statement: The fact in one sentence, as a store would hold it.
        supersedes: The ``fact_id`` this one corrects, when the user changed
            their mind. A conversation without one of these cannot exercise a
            semantic memory's contradiction path at all.
    """

    fact_id: str
    turn: int
    answer: str
    statement: str
    supersedes: str | None = None


@dataclass(frozen=True, slots=True)
class Conversation:
    """A fixed conversation and the facts planted in it.

    Attributes:
        turns: Every message, oldest first, index matching position.
        planted: The facts, each pinned to a turn.
        source: ``"authored"`` or ``"derived"``. :func:`load_conversation`
            refuses a file that declares neither -- same rule as
            :func:`fsllm.rewrite.load_rewrites` and for the same reason.
    """

    turns: tuple[Turn, ...]
    planted: tuple[Planted, ...]
    source: str = "authored"

    def __post_init__(self) -> None:
        for position, turn in enumerate(self.turns):
            if turn.index != position:
                raise ConfigError(f"turn {position} declares index {turn.index}")

    def __len__(self) -> int:
        return len(self.turns)

    @property
    def sessions(self) -> tuple[int, ...]:
        seen: list[int] = []
        for turn in self.turns:
            if turn.session not in seen:
                seen.append(turn.session)
        return tuple(seen)

    def upto(self, index: int) -> tuple[Turn, ...]:
        """Every turn at or before ``index``. What a policy has observed."""
        return self.turns[: index + 1]

    def fact(self, fact_id: str) -> Planted:
        for planted in self.planted:
            if planted.fact_id == fact_id:
                return planted
        raise KeyError(fact_id)

    @property
    def fingerprint(self) -> str:
        """Hashes the turns, so a probe set cannot be scored against a
        conversation that has moved underneath it. Part 07's rule, and Part 11
        found four of fifty cases had rotted against a one-sentence edit."""
        return _sha("\n".join(turn.render() for turn in self.turns))

    def text(self) -> str:
        return "\n".join(turn.render() for turn in self.turns)


def load_conversation(path: Path | str) -> Conversation:
    """Read a conversation fixture, refusing one with no declared source.

    Raises:
        ConfigError: The file declares no ``source``, or a planted fact's
            ``answer`` does not appear exactly once in the conversation. The
            second is the property that makes the whole measurement mean
            something, so it is checked on every load rather than only in the
            generator.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    source = payload.get("source")
    if source not in LAYERS:
        raise ConfigError(
            f"{path} declares source {source!r}; a conversation must say whether "
            f"it was authored or derived, one of {LAYERS}"
        )
    turns = tuple(
        Turn(
            index=int(row["index"]),
            role=str(row["role"]),
            text=str(row["text"]),
            session=int(row["session"]),
        )
        for row in payload["turns"]
    )
    planted = tuple(
        Planted(
            fact_id=str(row["fact_id"]),
            turn=int(row["turn"]),
            answer=str(row["answer"]),
            statement=str(row["statement"]),
            supersedes=row.get("supersedes"),
        )
        for row in payload["planted"]
    )
    conversation = Conversation(turns=turns, planted=planted, source=str(source))
    for fact in planted:
        hits = sum(1 for turn in turns if _mentions(turn.text, fact.answer))
        if hits != 1:
            raise ConfigError(
                f"planted fact {fact.fact_id} answer {fact.answer!r} appears in "
                f"{hits} turns; it must appear in exactly one or a policy that "
                f"dropped turn {fact.turn} could still answer"
            )
    return conversation


def _mentions(text: str, answer: str) -> bool:
    """Token-boundary containment, and it is :func:`fsllm.rag.fact_in` exactly.

    A plain ``in`` finds ``47`` inside ``18,470``. Part 09 shipped that bug and
    ``fact_in`` is the fix; this is the same rule applied to a conversation
    rather than to a retrieved passage, which makes it the fifth occurrence.

    It *delegates* rather than reimplementing. Part 21 shipped two functions
    answering "are these the same string" with two notions of same, and the
    resulting table was unreadable until one ``_normalise`` was shared. The same
    trap is here: ``fact_in`` also normalises notation, so it matches ``18,400``
    against ``£18,400``, and a private copy that skipped that step would
    disagree with every other check in the repository on the same fixture.
    """
    return fact_in(text, answer)


# --------------------------------------------------------------------------
# What a policy hands the model, and what it spent doing so
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Recalled:
    """One request, as a policy assembled it.

    Attributes:
        system: The system prompt. **This is where every source in the pool
            puts long-term memory**, and it is the first thing in the request,
            so anything mutable here costs the whole cache.
        messages: The verbatim history that survived.
        carried: How many of the observed turns are in ``messages``.
        injected: The memory text folded into ``system``, or ``None``.
        via: Where the answer could come from -- ``"verbatim"``, ``"summary"``,
            ``"retrieved"`` or ``"absent"``.
        question: The turn being answered. It is part of the request, so it is
            part of the token count and part of the prefix comparison -- and it
            is held here rather than pushed into ``messages`` because every
            policy has to carry it and none of them gets to decide whether to.
    """

    system: str
    messages: tuple[Message, ...]
    carried: int
    injected: str | None = None
    via: str = "verbatim"
    question: str = ""

    @property
    def prefix_sha(self) -> str:
        """Fingerprint of the part that is supposed to never move."""
        return _sha(self.system)

    def context(self) -> str:
        """Everything the model was given **except** the question.

        This is what a recall measurement reads, and the distinction is not
        pedantic. The first run of this part's measurement handed the whole
        request to :class:`fsllm.rag.ExtractiveReader`, which ranks candidate
        sentences by content-word overlap with the question -- so the sentence it
        chose was the question, on twenty probes out of twenty. A reader answering
        with the question scores zero and looks like a memory failure. Found by
        running the fixture generator and reading its output; a demonstration is
        a test, and this is the ninth time that has been the way a defect
        surfaced here.
        """
        body = "\n".join(f"{m.role.upper()}: {m.content}" for m in self.messages)
        return "\n".join(part for part in (f"SYSTEM: {self.system}", body) if part)

    def render(self) -> str:
        """The whole request, in wire order: system, then turns, then the question.

        Cache matching is a prefix match over the serialised request, so the
        order here is not cosmetic -- it is what :func:`common_prefix` compares,
        and the question belongs at the end because that is where it goes and
        because everything before it is what a cache can read.
        """
        tail = f"USER: {self.question}" if self.question else ""
        return "\n".join(part for part in (self.context(), tail) if part)


@dataclass(frozen=True, slots=True)
class Write:
    """A model call a policy made to *maintain* its memory, not to answer.

    Every audited implementation makes these and none of them counts them. A
    rolling summary makes one per compaction; the audited semantic memory makes
    one extraction call per turn plus one contradiction check per near match;
    ``langchain-academy``'s profile agent makes one per turn unconditionally.

    Attributes:
        turn: When it happened.
        reason: ``"summarise"``, ``"extract"``, ``"contradiction"``,
            ``"boundary"`` or ``"episode"``.
        prompt_tokens: What the maintenance call sent.
        output_tokens: What it produced. Output is the dear half and a summary
            is mostly output.
    """

    turn: int
    reason: str
    prompt_tokens: int
    output_tokens: int


@dataclass(frozen=True, slots=True)
class Sent:
    """One turn's request, measured.

    Attributes:
        turn: Index of the user turn this answered.
        prompt_tokens: The whole request.
        prefix_sha: Fingerprint of the system block.
        hit_tokens: Tokens of this request that are a prefix of the previous
            one, which is exactly what a prompt cache can read back. Measured
            by comparing the two rendered requests, not asserted from the
            policy's name.
        carried: Verbatim turns included.
        injected_tokens: Tokens the memory added to the system block.
    """

    turn: int
    prompt_tokens: int
    prefix_sha: str
    hit_tokens: int
    carried: int
    injected_tokens: int


@dataclass(frozen=True, slots=True)
class Trace:
    """Everything one policy did over one conversation.

    Attributes:
        policy: Its name.
        kind: One of :data:`KINDS`.
        sent: One :class:`Sent` per answered turn.
        writes: The maintenance calls, which is the column the sources drop.
        final: The request assembled for the probe, when one was asked. This is
            the object the recall measurement reads, and it is kept rather than
            recomputed because reassembling it would replay every write.
    """

    policy: str
    kind: str
    sent: tuple[Sent, ...]
    writes: tuple[Write, ...] = ()
    final: Recalled | None = None

    @property
    def prompt_tokens(self) -> int:
        return sum(s.prompt_tokens for s in self.sent)

    @property
    def hit_tokens(self) -> int:
        return sum(s.hit_tokens for s in self.sent)

    @property
    def write_calls(self) -> int:
        return len(self.writes)

    @property
    def write_tokens(self) -> int:
        return sum(w.prompt_tokens + w.output_tokens for w in self.writes)

    @property
    def prefix_stable(self) -> bool:
        """Whether the system block ever changed.

        ``True`` is necessary for a cache and not sufficient: a sliding window
        keeps a constant system prompt and still never hits, because the turns
        *after* it move. That is why :attr:`hit_tokens` is measured separately
        rather than inferred from this.
        """
        return len({s.prefix_sha for s in self.sent}) <= 1

    @property
    def hit_rate(self) -> float:
        total = self.prompt_tokens
        return self.hit_tokens / total if total else 0.0


# --------------------------------------------------------------------------
# The one interface
# --------------------------------------------------------------------------

DEFAULT_SYSTEM = "You are a procurement assistant. Answer from what you know."
"""The base system prompt. Short on purpose: everything a policy adds to it is
measurable against this floor, and every byte of it is prefix."""


def tokens_of(text: str, *, chars_per_token: float = DEFAULT_CHARS_PER_TOKEN) -> int:
    """The character estimate, and it is an estimate.

    :mod:`fsllm.tokens` is the part of this that was already written -- Part 05
    shipped ``count_tokens`` exact on the frontier path and a *labelled*
    estimate elsewhere, which is the "tokenizer-agnostic budget layer" the
    curriculum plan assigned to this part. Nothing here re-derives it. What this
    wrapper buys is determinism: every number in this module has to be the same
    offline and in CI, and a network round trip per turn is neither.
    """
    return max(1, int(len(text) / chars_per_token))


@runtime_checkable
class Policy(Protocol):
    """What a memory policy has to do, and it is only three things.

    ``observe`` is the write path, ``recall`` is the read path, and the
    separation is the whole point: the sources measure the second and pay for
    the first. A policy that makes a model call inside ``observe`` must record
    it in :meth:`maintenance`, or :func:`earns_its_keep` will flatter it.

    ``name`` is declared as a property rather than an attribute deliberately. A
    ``Protocol`` member written ``name: str`` demands a *settable* attribute, so
    every frozen implementation fails the check at the call site while the
    module itself type-checks clean.
    """

    @property
    def name(self) -> str: ...

    @property
    def kind(self) -> str: ...

    def observe(self, turn: Turn) -> None: ...

    def recall(self, question: str) -> Recalled: ...

    def maintenance(self) -> tuple[Write, ...]: ...

    def reset(self) -> None: ...


class Summariser(Protocol):
    """Folds new turns into a running summary.

    Takes the previous summary as well as the new turns, because that is what
    the audited implementations do and it is why retention is a power rather
    than a rate: a fact stated once has to survive *every* subsequent fold.
    """

    def __call__(self, previous: str, turns: Sequence[Turn]) -> str: ...


@dataclass(slots=True)
class RecordedSummariser:
    """Authored summaries, replayed. The ceiling, and labelled as one.

    A summariser is a generative call, so it is **authored** rather than
    recorded -- Part 10's rule. That makes every number computed with it a
    *ceiling*: a person folding ten turns into three sentences keeps more than a
    model will. A ceiling that does not move when a vendor ships a checkpoint is
    more useful than a number that does.

    Raises on a miss rather than inventing one, for the same reason
    :class:`fsllm.rerank.RecordedCrossEncoder` does. Keyed on the folded
    **span** rather than the full index list, so a fixture stays valid when a
    policy's cadence is retuned by a turn.
    """

    entries: Mapping[str, str]
    calls: int = 0

    def __call__(self, previous: str, turns: Sequence[Turn]) -> str:
        if not turns:
            raise ConfigError("a summariser was handed no turns to fold")
        key = f"{turns[0].index}-{turns[-1].index}"
        if key not in self.entries:
            raise KeyError(
                f"no authored summary for span {key}; regenerate the fixture "
                f"rather than letting the summariser invent one"
            )
        self.calls += 1
        return self.entries[key]


def load_summaries(path: Path | str) -> RecordedSummariser:
    """Read authored summaries, refusing a file that does not declare itself."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("source") != "authored":
        raise ConfigError(
            f'{path} must declare "source": "authored" -- a summary is a '
            f"generative call, and a recording that does not say so will be read "
            f"as a measurement"
        )
    return RecordedSummariser(entries=dict(payload["summaries"]))


# --------------------------------------------------------------------------
# Working memory: four policies over Part 05's trimmer
# --------------------------------------------------------------------------


@dataclass(slots=True)
class FullBuffer:
    """Keep everything. Quadratic in turns, and the only one that caches.

    Technique 01 in the source, and every source calls it the naive baseline.
    It is the naive baseline on tokens -- a conversation re-sent in full every
    turn is ``O(T**2)`` -- and it is the *best* baseline on prefix stability,
    because nothing before the newest turn ever moves. :func:`price` is where
    those two facts meet.
    """

    system: str = DEFAULT_SYSTEM
    observed: list[Turn] = field(default_factory=list)

    @property
    def name(self) -> str:
        return "full-buffer"

    @property
    def kind(self) -> str:
        return "working"

    def observe(self, turn: Turn) -> None:
        self.observed.append(turn)

    def recall(self, question: str) -> Recalled:
        return Recalled(
            system=self.system,
            messages=tuple(t.message for t in self.observed),
            carried=len(self.observed),
            via="verbatim",
            question=question,
        )

    def maintenance(self) -> tuple[Write, ...]:
        return ()

    def reset(self) -> None:
        self.observed = []


@dataclass(slots=True)
class SlidingWindow:
    """Keep the last ``window`` messages, or the last that fit. Both modes.

    Technique 02 keeps a fixed *count* (``deque(maxlen=k)``); technique 05
    replaces the count with a token budget and calls the count a poor proxy.
    Both are here under one class because the difference between them is worth
    measuring rather than asserting -- the same reason
    :class:`fsllm.stuck.RepeatDetector` carries two modes.

    Two defects of the source survive into ``by="messages"`` on purpose, and
    both are reported rather than fixed here:

    * An odd ``window`` splits a user/assistant pair, so the oldest surviving
      message can be an answer to a question that is gone.
    * Eviction is from the front, which is where a conversation's facts are
      stated. Part 05's :func:`~fsllm.context.fit` keeps the first two turns for
      exactly this reason; see :class:`KeepEnds`.

    And one the source's own code cannot express: the audited token-budget loop
    is ``while total > limit and len(messages) > 1``, so a single message larger
    than the budget is left in place and the request goes out **over budget with
    no error**. This raises instead.
    """

    window: int = 10
    budget_tokens: int = 600
    by: str = "messages"
    system: str = DEFAULT_SYSTEM
    observed: list[Turn] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.by not in ("messages", "tokens"):
            raise ConfigError(f"by must be 'messages' or 'tokens', not {self.by!r}")
        if self.window < 1:
            raise ConfigError("window must be at least 1 message")

    @property
    def name(self) -> str:
        return f"sliding-{self.by}"

    @property
    def kind(self) -> str:
        return "working"

    def observe(self, turn: Turn) -> None:
        self.observed.append(turn)

    def _kept(self) -> list[Turn]:
        if self.by == "messages":
            return self.observed[-self.window :]
        kept = list(self.observed)
        while kept and tokens_of("\n".join(t.render() for t in kept)) > self.budget_tokens:
            if len(kept) == 1:
                raise ConfigError(
                    f"turn {kept[0].index} is {tokens_of(kept[0].render())} tokens "
                    f"against a budget of {self.budget_tokens}; the audited loop "
                    f"stops here and sends it anyway"
                )
            kept.pop(0)
        return kept

    def recall(self, question: str) -> Recalled:
        kept = self._kept()
        return Recalled(
            system=self.system,
            messages=tuple(t.message for t in kept),
            carried=len(kept),
            via="verbatim",
            question=question,
        )

    def maintenance(self) -> tuple[Write, ...]:
        return ()

    def reset(self) -> None:
        self.observed = []


@dataclass(slots=True)
class KeepEnds:
    """Part 05's trimmer, as a policy. The only one that keeps turn one.

    :func:`fsllm.context.fit` protects ``keep_first`` turns and ``keep_last``,
    and removes from the middle outward until the count fits. No audited source
    does this -- all four drop from the front -- and the difference is not
    stylistic: the opening turns are where a user says who they are and what
    they want, which is precisely the information a recall probe asks for.

    It is here to be measured against the other four, not to win. What it gives
    up is the middle, and a conversation whose facts are in the middle will
    score worse under it than under a window. The point is that *which* turns a
    policy protects is a design decision with a measurable consequence, and
    four of the five policies in the pool make it by accident.
    """

    budget_tokens: int = 600
    keep_first: int = 2
    keep_last: int = 6
    system: str = DEFAULT_SYSTEM
    observed: list[Turn] = field(default_factory=list)

    @property
    def name(self) -> str:
        return "keep-ends"

    @property
    def kind(self) -> str:
        return "working"

    def observe(self, turn: Turn) -> None:
        self.observed.append(turn)

    def recall(self, question: str) -> Recalled:
        messages = [t.message for t in self.observed]
        reserve = 128
        policy = ContextPolicy(
            limit_tokens=self.budget_tokens + reserve,
            reserve_output=reserve,
            keep_first=min(self.keep_first, max(0, len(messages) - 1)),
            keep_last=min(self.keep_last, max(1, len(messages))),
        )
        try:
            fitted = fit(messages, policy, system=self.system)
            kept = tuple(fitted.messages)
        except ConfigError:
            # Protected turns alone exceed the budget. fit() is explicit that
            # this is not a trimming problem; keeping the tail is the honest
            # fallback and it is recorded by `carried` being short.
            kept = tuple(messages[-self.keep_last :])
        return Recalled(
            system=self.system,
            messages=kept,
            carried=len(kept),
            via="verbatim",
            question=question,
        )

    def maintenance(self) -> tuple[Write, ...]:
        return ()

    def reset(self) -> None:
        self.observed = []


@dataclass(slots=True)
class SummaryBuffer:
    """A running summary plus the last ``keep`` turns verbatim.

    Techniques 03 and 04 with one knob between them: ``keep=0`` is the rolling
    summary, ``keep=6`` is the summary-buffer. The summary goes in the **system
    prompt**, which is where all three sources put it -- ``langchain-academy``'s
    profile agent included -- and which is the single most expensive place in a
    request to put something that changes.

    The fold is recursive: ``summarise(previous, new_turns)``. So a fact stated
    at turn 1 has to survive every fold between then and now, and the number of
    folds grows with the conversation. :func:`folds` counts them.
    """

    summarise: Summariser
    keep: int = 6
    every: int = 8
    system: str = DEFAULT_SYSTEM
    observed: list[Turn] = field(default_factory=list)
    summary: str = ""
    pending: list[Turn] = field(default_factory=list)
    _writes: list[Write] = field(default_factory=list)

    @property
    def name(self) -> str:
        return "rolling-summary" if self.keep == 0 else "summary-buffer"

    @property
    def kind(self) -> str:
        return "working"

    def observe(self, turn: Turn) -> None:
        self.observed.append(turn)
        self.pending.append(turn)
        if len(self.pending) >= self.every + self.keep:
            fold = self.pending[: len(self.pending) - self.keep]
            previous = self.summary
            self.summary = self.summarise(previous, fold)
            self.pending = self.pending[len(self.pending) - self.keep :]
            self._writes.append(
                Write(
                    turn=turn.index,
                    reason="summarise",
                    prompt_tokens=tokens_of(previous)
                    + tokens_of("\n".join(t.render() for t in fold)),
                    output_tokens=tokens_of(self.summary),
                )
            )

    def recall(self, question: str) -> Recalled:
        kept = self.pending[-self.keep :] if self.keep else []
        system = self.system
        if self.summary:
            system = f"{self.system}\n\nConversation summary so far:\n{self.summary}"
        return Recalled(
            system=system,
            messages=tuple(t.message for t in kept),
            carried=len(kept),
            injected=self.summary or None,
            via="summary" if self.summary else "verbatim",
            question=question,
        )

    def maintenance(self) -> tuple[Write, ...]:
        return tuple(self._writes)

    def reset(self) -> None:
        self.observed = []
        self.pending = []
        self.summary = ""
        self._writes = []


def folds(*, turns: int, every: int, keep: int) -> int:
    """How many times a rolling summary is re-summarised over ``turns`` turns.

    This is the exponent. If one fold keeps a given fact with probability ``p``,
    the fact survives to the end with ``p ** folds``. Part 12 found the same
    shape in a two-hop join -- 0.817 per edge is 0.667 over two -- and the
    remedy there was the same as here: report the per-step number and the
    power, never only the end-to-end rate.
    """
    if every < 1 or keep < 0 or turns < 0:
        raise ConfigError("every >= 1, keep >= 0, turns >= 0")
    count = 0
    pending = 0
    for _ in range(turns):
        pending += 1
        if pending >= every + keep:
            count += 1
            pending = keep
    return count


# --------------------------------------------------------------------------
# Semantic memory: facts, and the band that cannot see a reversal
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Fact:
    """One stored statement, with the bookkeeping the sources keep on it.

    Attributes:
        fact_id: Stable identifier.
        text: The statement, third person, as the extractor produced it.
        turn: Where it came from.
        confidence: The audited implementation starts every fact at 0.8 and adds
            0.05 per repeat, capped at 1.0. **There is no path down.** Saying the
            same wrong thing twice raises it; nothing lowers it.
        mentions: How many times it was seen again.
        archived: Superseded by a later statement. Excluded from retrieval and
            kept, which is right -- a fact you stopped believing is evidence.
    """

    fact_id: str
    text: str
    turn: int
    confidence: float = 0.8
    mentions: int = 1
    archived: bool = False


@dataclass(frozen=True, slots=True)
class Verdict:
    """What a store decided about an arriving fact, and whether it looked.

    ``checked`` is the field the audited implementation has no equivalent of,
    and it is the one that matters. A ``"duplicate"`` verdict with
    ``checked=False`` means the contradiction test was never run -- the
    similarity was above ``duplicate_at`` and the code took the early return.

    Attributes:
        outcome: ``"new"``, ``"duplicate"`` or ``"contradiction"``.
        against: The stored fact it was compared with, if any.
        similarity: Cosine against that fact.
        checked: Whether a contradiction test was actually performed.
    """

    outcome: str
    against: str | None
    similarity: float
    checked: bool


Contradicts = Callable[[str, str], bool]
"""Whether two statements conflict. A model call in the source; authored here,
so that what is being measured is the *band*, not the judge inside it."""


@dataclass(slots=True)
class SemanticMemory:
    """Extracted facts, deduplicated by cosine, with the source's thresholds.

    The audited flow, kept intact so the defect is measurable rather than
    described:

    1. Embed the arriving statement.
    2. Find the single most similar stored fact.
    3. If that similarity is at or above ``duplicate_at`` (0.85), call it a
       **duplicate**: bump the stored fact's ``mentions`` and *raise* its
       confidence.
    4. Else if it is at or above ``contradiction_from`` (0.50), ask whether the
       two conflict, and archive the old one if they do.
    5. Else store it as new.

    Step 3 returns before step 4 can run. Measured with
    ``BAAI/bge-small-en-v1.5``, two statements that differ only in the word that
    reverses them sit at **0.929** -- comfortably inside step 3. So the store
    absorbs the correction as a confirmation of the thing being corrected, and
    the confidence it reports for the stale fact goes **up**. :func:`band_blind`
    counts how many of a labelled set of conflicts land there.

    Only the nearest stored fact is consulted, which is the second half of the
    same defect: a statement can duplicate one fact and contradict another, and
    the argmax only ever sees one of them.

    Attributes:
        encoder: A recording, normally. Cosines here have to be reproducible.
        extract: Turns to statements. Held **authored and perfect** on purpose,
            the way Part 09 holds its reader fixed and stupid: extraction
            quality is Part 12's measurement, and mixing it in here would make
            every failure ambiguous between the extractor and the store.
        contradicts: The conflict oracle. ``None`` means never conflict, which
            is what a store with no contradiction handling does.
    """

    encoder: Encoder
    extract: Callable[[Sequence[Turn]], Sequence[str]]
    contradicts: Contradicts | None = None
    duplicate_at: float = 0.85
    contradiction_from: float = 0.50
    k: int = 5
    system: str = DEFAULT_SYSTEM
    facts: list[Fact] = field(default_factory=list)
    verdicts: list[Verdict] = field(default_factory=list)
    observed: list[Turn] = field(default_factory=list)
    _vectors: dict[str, Sequence[float]] = field(default_factory=dict)
    _writes: list[Write] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not 0.0 <= self.contradiction_from <= self.duplicate_at <= 1.0:
            raise ConfigError(
                "thresholds must satisfy 0 <= contradiction_from <= duplicate_at <= 1"
            )

    @property
    def name(self) -> str:
        return "semantic"

    @property
    def kind(self) -> str:
        return "semantic"

    @property
    def active(self) -> tuple[Fact, ...]:
        return tuple(f for f in self.facts if not f.archived)

    def classify(self, text: str) -> Verdict:
        """The source's three-way decision, with ``checked`` made explicit."""
        vector = self.encoder.encode([text])[0]
        best: Fact | None = None
        best_similarity = 0.0
        for fact in self.active:
            similarity = cosine(vector, self._vectors[fact.fact_id])
            if similarity > best_similarity:
                best, best_similarity = fact, similarity
        if best is not None and best_similarity >= self.duplicate_at:
            # The early return. Nothing below this line ever runs for the
            # statements that are most similar to what is already stored.
            return Verdict("duplicate", best.fact_id, best_similarity, checked=False)
        if best is not None and best_similarity >= self.contradiction_from:
            conflict = bool(self.contradicts and self.contradicts(best.text, text))
            return Verdict(
                "contradiction" if conflict else "new",
                best.fact_id,
                best_similarity,
                checked=True,
            )
        return Verdict("new", best.fact_id if best else None, best_similarity, checked=False)

    def observe(self, turn: Turn) -> None:
        self.observed.append(turn)
        statements = list(self.extract([turn]))
        self._writes.append(
            Write(
                turn=turn.index,
                reason="extract",
                prompt_tokens=tokens_of(turn.render()) + EXTRACTION_PROMPT_TOKENS,
                output_tokens=sum(tokens_of(s) for s in statements) or 1,
            )
        )
        for statement in statements:
            verdict = self.classify(statement)
            self.verdicts.append(verdict)
            if verdict.checked and self.contradicts is not None:
                self._writes.append(
                    Write(
                        turn=turn.index,
                        reason="contradiction",
                        prompt_tokens=tokens_of(statement) + CONTRADICTION_PROMPT_TOKENS,
                        output_tokens=1,
                    )
                )
            if verdict.outcome == "duplicate" and verdict.against is not None:
                self._bump(verdict.against)
                continue
            if verdict.outcome == "contradiction" and verdict.against is not None:
                self._archive(verdict.against)
            self._store(statement, turn.index)

    def _store(self, text: str, turn: int) -> None:
        fact_id = f"m{len(self.facts):03d}"
        self._vectors[fact_id] = self.encoder.encode([text])[0]
        self.facts.append(Fact(fact_id=fact_id, text=text, turn=turn))

    def _bump(self, fact_id: str) -> None:
        for position, fact in enumerate(self.facts):
            if fact.fact_id == fact_id:
                self.facts[position] = Fact(
                    fact_id=fact.fact_id,
                    text=fact.text,
                    turn=fact.turn,
                    confidence=min(1.0, fact.confidence + 0.05),
                    mentions=fact.mentions + 1,
                    archived=fact.archived,
                )
                return

    def _archive(self, fact_id: str) -> None:
        for position, fact in enumerate(self.facts):
            if fact.fact_id == fact_id:
                self.facts[position] = Fact(
                    fact_id=fact.fact_id,
                    text=fact.text,
                    turn=fact.turn,
                    confidence=fact.confidence,
                    mentions=fact.mentions,
                    archived=True,
                )
                return

    def retrieve(self, question: str, k: int | None = None) -> tuple[Fact, ...]:
        vector = self.encoder.encode([question])[0]
        scored = [(cosine(vector, self._vectors[f.fact_id]), f.fact_id, f) for f in self.active]
        scored.sort(key=lambda row: (-row[0], row[1]))
        return tuple(fact for _, _, fact in scored[: k or self.k])

    def recall(self, question: str) -> Recalled:
        hits = self.retrieve(question)
        system = self.system
        injected: str | None = None
        if hits:
            injected = "\n".join(f"- {f.text} (confidence {f.confidence:.2f})" for f in hits)
            system = f"{self.system}\n\nWhat you know about the user:\n{injected}"
        # No verbatim history at all. That is the audited design -- the facts go
        # in the system prompt and `conversation_history` is an optional extra --
        # and it is the purest form of the thing being measured: this arm's
        # ceiling is entirely a property of retrieval.
        return Recalled(
            system=system,
            messages=(),
            carried=0,
            injected=injected,
            via="retrieved" if hits else "absent",
            question=question,
        )

    def maintenance(self) -> tuple[Write, ...]:
        return tuple(self._writes)

    def reset(self) -> None:
        self.facts = []
        self.verdicts = []
        self.observed = []
        self._vectors = {}
        self._writes = []


EXTRACTION_PROMPT_TOKENS = 96
"""Size of the audited extraction instruction, measured from the source's own
``EXTRACTION_PROMPT``. It is paid on every turn, which is the point."""

CONTRADICTION_PROMPT_TOKENS = 28
"""The audited ``CONTRADICTION_PROMPT``, likewise."""


@dataclass(frozen=True, slots=True)
class Blind:
    """Which labelled conflicts a threshold pair can and cannot see.

    Attributes:
        pairs: How many conflicting pairs went in.
        absorbed: Pairs at or above ``duplicate_at``. The store calls these
            duplicates, bumps the **stale** fact's confidence, and never runs
            the conflict test. This is the dangerous bucket.
        checked: Pairs inside the band, where the test actually runs.
        distant: Pairs below ``contradiction_from``. Stored side by side as
            unrelated facts, so the store now holds both and will retrieve
            whichever the query happens to be nearer.
    """

    pairs: int
    absorbed: tuple[tuple[str, str], ...]
    checked: tuple[tuple[str, str], ...]
    distant: tuple[tuple[str, str], ...]

    @property
    def blind_rate(self) -> float:
        """Share of real conflicts the band never tests."""
        if not self.pairs:
            return 0.0
        return (len(self.absorbed) + len(self.distant)) / self.pairs

    def summarise(self) -> str:
        return (
            f"{self.pairs} conflicting pairs: {len(self.absorbed)} absorbed as "
            f"duplicates, {len(self.checked)} tested, {len(self.distant)} stored "
            f"side by side -- blind on {self.blind_rate:.3f}"
        )


def band_blind(
    pairs: Sequence[tuple[str, str]],
    encoder: Encoder,
    *,
    duplicate_at: float = 0.85,
    contradiction_from: float = 0.50,
) -> Blind:
    """Score a threshold pair against statements labelled as conflicting.

    The store's own thresholds decide which conflicts it is capable of noticing,
    and the answer is available with no model and no store -- two cosines and a
    comparison. Run it before choosing thresholds, not after shipping them.
    """
    absorbed: list[tuple[str, str]] = []
    checked: list[tuple[str, str]] = []
    distant: list[tuple[str, str]] = []
    for left, right in pairs:
        a, b = encoder.encode([left, right])
        similarity = cosine(a, b)
        if similarity >= duplicate_at:
            absorbed.append((left, right))
        elif similarity >= contradiction_from:
            checked.append((left, right))
        else:
            distant.append((left, right))
    return Blind(
        pairs=len(pairs),
        absorbed=tuple(absorbed),
        checked=tuple(checked),
        distant=tuple(distant),
    )


# --------------------------------------------------------------------------
# Episodic memory: sessions, and a recency term that is not about time
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Episode:
    """A bounded stretch of conversation, summarised once and kept.

    Attributes:
        episode_id: Stable identifier.
        session: The sitting it came from.
        first: First turn index, inclusive.
        last: Last turn index, inclusive.
        summary: What the fold kept. The episode's *only* retrievable content in
            the audited design -- the messages are stored and never searched.
        at: A monotonic clock reading, in seconds. The audited ``Episode``
            carries two ISO timestamps and the retrieval scorer reads neither.
    """

    episode_id: str
    session: int
    first: int
    last: int
    summary: str
    at: float

    @property
    def span(self) -> tuple[int, int]:
        return (self.first, self.last)


@dataclass(slots=True)
class EpisodicMemory:
    """Session-bounded episodes, retrieved by similarity blended with recency.

    Two knobs, both carrying a defect of the source so that it is measurable.

    ``boundary`` is ``"session"`` or ``"topic"``. The session boundary is free
    and is not a guess. The topic boundary asks a model, once per turn, whether
    the last message changed the subject -- so it is a **classifier costing a
    call per turn**, and its errors are not symmetric: a missed boundary welds
    two topics into one summary, and a spurious one leaves single-message
    episodes that summarise nothing. It is not scored here and so is not the
    numbered occurrence; the one this part scores against labels is
    :func:`fsllm.recall.score_grader`, the eighth. The reason it is unscored is
    worth stating: labelling topic shifts is a second annotation pass over the
    same conversation, and a boundary detector nobody scored is a boundary
    detector nobody should default to -- which is why ``"session"`` is the
    default here.

    ``recency`` is ``"index"`` or ``"time"``. ``"index"`` is the source's:
    ``i / (n - 1)`` over the episode list, so an episode's recency is a function
    of **how many episodes exist**, not of when it happened. Adding one unrelated
    episode re-scores every older one, so the same episode's score is different
    in a two-episode store and a hundred-episode store and the blended score is
    not comparable across sessions. Part 08's rule -- anything compared across
    queries has to be on a scale that does not move -- one altitude up.
    :func:`recency_drift` prices it.

    The blend itself is the same mistake in miniature: a cosine against
    ``bge-small`` sits in roughly ``[0.3, 0.95]`` on English prose, and the
    recency term spans the full ``[0, 1]``, so the weights do not mean what they
    look like they mean.
    """

    summarise: Summariser
    encoder: Encoder
    boundary: str = "session"
    recency: str = "index"
    k: int = 2
    weight_semantic: float = 0.7
    weight_recency: float = 0.3
    system: str = DEFAULT_SYSTEM
    episodes: list[Episode] = field(default_factory=list)
    observed: list[Turn] = field(default_factory=list)
    pending: list[Turn] = field(default_factory=list)
    _vectors: dict[str, Sequence[float]] = field(default_factory=dict)
    _writes: list[Write] = field(default_factory=list)
    _clock: float = 0.0

    def __post_init__(self) -> None:
        if self.boundary not in ("session", "topic"):
            raise ConfigError(f"boundary must be 'session' or 'topic', not {self.boundary!r}")
        if self.recency not in ("index", "time"):
            raise ConfigError(f"recency must be 'index' or 'time', not {self.recency!r}")

    @property
    def name(self) -> str:
        return f"episodic-{self.recency}"

    @property
    def kind(self) -> str:
        return "episodic"

    def observe(self, turn: Turn) -> None:
        self._clock += 1.0
        if self.boundary == "topic" and self.pending:
            self._writes.append(
                Write(
                    turn=turn.index,
                    reason="boundary",
                    prompt_tokens=BOUNDARY_PROMPT_TOKENS
                    + tokens_of("\n".join(t.render() for t in self.pending[-4:])),
                    output_tokens=1,
                )
            )
        if self.pending and self.pending[-1].session != turn.session:
            self._close()
        self.observed.append(turn)
        self.pending.append(turn)

    def _close(self) -> Episode | None:
        if not self.pending:
            return None
        previous = self.episodes[-1].summary if self.episodes else ""
        summary = self.summarise(previous, self.pending)
        episode = Episode(
            episode_id=f"e{len(self.episodes):02d}",
            session=self.pending[0].session,
            first=self.pending[0].index,
            last=self.pending[-1].index,
            summary=summary,
            at=self._clock,
        )
        self._vectors[episode.episode_id] = self.encoder.encode([summary])[0]
        self.episodes.append(episode)
        self._writes.append(
            Write(
                turn=self.pending[-1].index,
                reason="episode",
                prompt_tokens=tokens_of("\n".join(t.render() for t in self.pending)),
                output_tokens=tokens_of(summary),
            )
        )
        self.pending = []
        return episode

    def end_session(self) -> Episode | None:
        """Close the open episode. The only honest boundary, and it is manual."""
        return self._close()

    def score(self, question: str) -> tuple[tuple[Episode, float], ...]:
        if not self.episodes:
            return ()
        vector = self.encoder.encode([question])[0]
        recency = recency_scores(self.episodes, mode=self.recency)
        scored = [
            (
                episode,
                self.weight_semantic * cosine(vector, self._vectors[episode.episode_id])
                + self.weight_recency * recency[position],
            )
            for position, episode in enumerate(self.episodes)
        ]
        scored.sort(key=lambda row: (-row[1], row[0].episode_id))
        return tuple(scored)

    def recall(self, question: str) -> Recalled:
        hits = self.score(question)[: self.k]
        system = self.system
        injected: str | None = None
        if hits:
            injected = "\n\n".join(
                f"--- episode {e.episode_id} (turns {e.first}-{e.last}) ---\n{e.summary}"
                for e, _ in hits
            )
            system = f"{self.system}\n\nRelevant past episodes:\n{injected}"
        current = self.pending
        return Recalled(
            system=system,
            messages=tuple(t.message for t in current),
            carried=len(current),
            injected=injected,
            via="retrieved" if hits else "verbatim",
            question=question,
        )

    def maintenance(self) -> tuple[Write, ...]:
        return tuple(self._writes)

    def reset(self) -> None:
        self.episodes = []
        self.observed = []
        self.pending = []
        self._vectors = {}
        self._writes = []
        self._clock = 0.0


BOUNDARY_PROMPT_TOKENS = 54
"""The audited topic-shift instruction. Paid per turn once the buffer passes
four messages, which makes a boundary detector cost more than the summaries it
is deciding the shape of."""


def recency_scores(episodes: Sequence[Episode], *, mode: str = "index") -> tuple[float, ...]:
    """Recency per episode, either way, so the difference is a number.

    ``"index"`` reproduces the source: position in the list, normalised. The
    oldest is always exactly 0.0 and the newest always exactly 1.0, **whatever
    the actual gap**, and every score changes when an episode is appended.

    ``"time"`` reads the clock the episode already carries and decays with a
    half-life, so an episode's recency is a property of the episode. Two
    episodes ten seconds apart are then both recent, which is what the word
    means.
    """
    if not episodes:
        return ()
    if mode == "index":
        count = len(episodes)
        return tuple(position / max(count - 1, 1) for position in range(count))
    if mode != "time":
        raise ConfigError(f"mode must be 'index' or 'time', not {mode!r}")
    newest = max(e.at for e in episodes)
    half_life = 20.0
    return tuple(0.5 ** ((newest - e.at) / half_life) for e in episodes)


@dataclass(frozen=True, slots=True)
class Drift:
    """How much an episode's recency moved because other episodes arrived.

    Attributes:
        mode: Which scorer.
        position: The episode whose score was watched.
        before: Its recency before the additions.
        after: Its recency after.
        added: How many unrelated episodes arrived.
    """

    mode: str
    position: int
    before: float
    after: float
    added: int

    @property
    def moved(self) -> float:
        return abs(self.after - self.before)

    @property
    def stable(self) -> bool:
        return self.moved < 1e-9


def recency_drift(
    episodes: Sequence[Episode],
    *,
    position: int = 0,
    added: int = 2,
    mode: str = "index",
) -> Drift:
    """Store ``added`` unrelated episodes at the same instant, and watch an old one.

    A retrieval score that changes when an unrelated item is stored cannot be
    thresholded, ranked against another session's, or reported as a property of
    the episode at all. Under ``"index"`` it changes; under ``"time"`` it does
    not, because under ``"time"`` it is about the episode.
    """
    if not episodes:
        raise ConfigError("need at least one episode")
    if not 0 <= position < len(episodes):
        raise ConfigError(f"position {position} outside 0..{len(episodes) - 1}")
    before = recency_scores(episodes, mode=mode)[position]
    clock = max(e.at for e in episodes)
    # The added episodes arrive at the **same instant** as the newest one. That
    # isolates the thing being measured: no time has passed, so nothing about how
    # recent the watched episode is has changed. A score that moves anyway is
    # scoring the size of the store.
    grown = [
        *episodes,
        *(
            Episode(
                episode_id=f"x{offset:02d}",
                session=-1,
                first=-1,
                last=-1,
                summary="unrelated",
                at=clock,
            )
            for offset in range(added)
        ),
    ]
    after = recency_scores(grown, mode=mode)[position]
    return Drift(mode=mode, position=position, before=before, after=after, added=added)


# --------------------------------------------------------------------------
# Graph memory: Part 12's structure, a different vocabulary
# --------------------------------------------------------------------------

MEMORY_PREDICATES: tuple[str, ...] = (
    "is_named",
    "sized_at",
    "located_in",
    "prefers",
    "budget_of",
    "contact_is",
    "requires",
    "limited_by",
)
"""The relation vocabulary a *conversation* needs, and it is not Part 12's.

Part 20 made a habit of asking whether an instrument transfers and reporting the
"no". Here is one: :class:`fsllm.graph.KnowledgeGraph`, :func:`~fsllm.graph.resolve`,
:class:`~fsllm.graph.Mention`, :meth:`~fsllm.graph.KnowledgeGraph.walk` and
:func:`~fsllm.graph.link` transfer **unchanged** -- the structure of a graph does
not care what the edges mean. :data:`fsllm.graph.PREDICATES` does **not**: it is
ten relations chosen for a catalogue of products (``priced_at``, ``lead_time``,
``certified_as``) and a conversation states none of them. Neither does
:func:`fsllm.graph.predicate_of`, whose cue words are about the same catalogue,
which is why :func:`relation_of` exists here.

Part 12's closed-vocabulary rule is kept rather than relaxed. An open vocabulary
is how a graph ends up with ``prefers``, ``likes`` and ``favours`` as three
relations and no walk that crosses all three.
"""

_CUES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "is_named": ("name", "called", "who am i"),
        "sized_at": ("headcount", "positions", "how many", "people"),
        "located_in": ("office", "located", "based", "site", "where"),
        "prefers": ("prefer", "favourite", "courier", "carrier"),
        "budget_of": ("budget", "ceiling", "spend", "cap"),
        "contact_is": ("contact", "finance", "who signs", "approver"),
        "requires": ("require", "need", "certification", "standard"),
        "limited_by": ("limit", "height", "closes", "constraint", "window"),
    }
)


def relation_of(question: str) -> str | None:
    """Which relation a question is about, by cue word. Lexical, and says so.

    Returns ``None`` rather than guessing, because a walk aimed at the wrong
    relation answers confidently from the wrong edge -- and Part 12 measured that
    a partial graph reports wrong counts rather than partial ones.
    """
    lowered = question.lower()
    best: tuple[int, str] | None = None
    for predicate, cues in _CUES.items():
        for cue in cues:
            if cue in lowered:
                length = len(cue)
                if best is None or length > best[0]:
                    best = (length, predicate)
    return best[1] if best else None


def _turn_of(doc_id: str) -> int:
    """The turn index an edge's ``doc_id`` encodes. ``turn-46`` is 46."""
    try:
        return int(doc_id.rsplit("-", 1)[1])
    except (IndexError, ValueError):
        return -1


@dataclass(frozen=True, slots=True)
class Relation:
    """One relation read out of one turn, with the turn kept as its evidence.

    ``sentence`` is the whole turn rather than a fragment. Part 12 shipped the
    fragment once and its hand-read gold scored *below* the extracted graph,
    because the reader then answered half a clause. A locator is not evidence.
    """

    subject: str
    predicate: str
    obj: str
    turn: int
    sentence: str

    def __post_init__(self) -> None:
        if self.predicate not in MEMORY_PREDICATES:
            raise ConfigError(
                f"unknown relation {self.predicate!r}; the vocabulary is "
                f"{', '.join(MEMORY_PREDICATES)}"
            )


@dataclass(slots=True)
class GraphMemory:
    """Relations between the things a user mentioned, walked rather than ranked.

    Built on Part 12's graph, and inheriting its warning without dilution: **a
    false merge is worse than a missed merge and no retrieval metric can see
    it.** In a product catalogue a false merge gives one cable two prices. In a
    conversation it is worse, because the entities are people: merge *"my sister
    Anna"* with *"Anna in accounting"* and the assistant discloses one person's
    business to the other, fluently, with a citation.

    ``strip_variant`` is therefore **off** here, where Part 12 could at least
    measure the trade. :meth:`resolution` returns the grouping so
    :func:`fsllm.graph.score_resolution` can score it in both directions against
    labelled pairs, which is the only column that sees a false merge.

    Attributes:
        aliases: Declared equivalences. The place knowledge that cannot be
            derived from the strings belongs.
    """

    relations: list[Relation] = field(default_factory=list)
    aliases: Mapping[str, str] | None = None
    hops: int = 2
    system: str = DEFAULT_SYSTEM
    observed: list[Turn] = field(default_factory=list)
    extract: Callable[[Sequence[Turn]], Sequence[Relation]] | None = None
    _writes: list[Write] = field(default_factory=list)
    _graph: Any = None
    _resolution: Any = None

    @property
    def name(self) -> str:
        return "graph"

    @property
    def kind(self) -> str:
        return "graph"

    def observe(self, turn: Turn) -> None:
        self.observed.append(turn)
        if self.extract is not None:
            found = self.extract([turn])
            self.relations.extend(found)
            # One extraction call per turn, recorded. The relations here are a
            # recording, so this costs nothing to *run* -- and leaving the write
            # out of the bill because the fixture is free would make a graph
            # store look free, which is the exact mistake this module exists to
            # stop. Part 12 measured what extraction costs and how often it is
            # wrong; this is what it costs per turn of a conversation.
            self._writes.append(
                Write(
                    turn=turn.index,
                    reason="extract",
                    prompt_tokens=tokens_of(turn.render()) + EXTRACTION_PROMPT_TOKENS,
                    output_tokens=sum(tokens_of(r.obj) for r in found) or 1,
                )
            )
        self._graph = None

    def _build(self) -> tuple[Any, Any]:
        if self._graph is None:
            from fsllm.graph import Triple, build_graph

            triples = [
                Triple(
                    subject=r.subject,
                    predicate=r.predicate,
                    obj=r.obj,
                    doc_id=f"turn-{r.turn}",
                    start=0,
                    end=len(r.sentence),
                    sentence=r.sentence,
                )
                for r in self.relations
            ]
            self._graph, self._resolution = build_graph(
                triples, aliases=self.aliases, strip_variant=False
            )
        return self._graph, self._resolution

    @property
    def graph(self) -> Any:
        return self._build()[0]

    def resolution(self) -> Any:
        """The grouping, so a false merge can be scored rather than assumed."""
        return self._build()[1]

    def answer(self, question: str) -> str | None:
        """Walk to the relation the question names, and return its own turn.

        Returns ``None`` when the relation is unknown or no entity is named --
        an edge nobody read is a hole, and a hole returns nothing rather than a
        guess. Part 12's rule, unchanged.
        """
        from fsllm.graph import link

        graph, _ = self._build()
        predicate = relation_of(question)
        if predicate is None:
            return None
        seeds = link(question, graph)
        if not seeds:
            # A conversation has one implicit subject -- the user -- and a
            # question about them names no entity at all ("who are we shipping
            # with now?"). So a relation with no linked seed falls back to every
            # edge carrying it. A document graph has no equivalent affordance
            # and should not be given one: there, an unlinked question is a
            # question about nothing in particular.
            candidates = [e for e in graph.edges if e.predicate == predicate]
            if not candidates:
                return None
            return max(candidates, key=lambda e: _turn_of(e.doc_id)).sentence or None
        walk = graph.walk(seeds, hops=self.hops)
        candidates = [e for e in walk.edges if e.predicate == predicate]
        if not candidates:
            return None
        # Latest turn wins. A graph has no time dimension, so two edges stating
        # the same relation about the same subject at two moments are equally
        # true to it and a walk returns whichever it reaches first. Ordering by
        # the turn the edge came from is the field that has to be **added**; it
        # is not in the structure. And ordering by it means the graph, like a
        # rolling summary, answers "what is true now" and cannot answer "what
        # did I say first" -- the correction is in the store and unreachable.
        latest = max(candidates, key=lambda e: _turn_of(e.doc_id))
        return latest.sentence or None

    def recall(self, question: str) -> Recalled:
        found = self.answer(question)
        system = self.system
        if found:
            system = f"{self.system}\n\nFrom what you remember:\n{found}"
        return Recalled(
            system=system,
            messages=(),
            carried=0,
            injected=found,
            via="retrieved" if found else "absent",
            question=question,
        )

    def maintenance(self) -> tuple[Write, ...]:
        return tuple(self._writes)

    def reset(self) -> None:
        self.relations = []
        self.observed = []
        self._writes = []
        self._graph = None
        self._resolution = None


# --------------------------------------------------------------------------
# Replaying a policy over a conversation
# --------------------------------------------------------------------------


def common_prefix(left: str, right: str) -> int:
    """Characters shared from the start. What a prompt cache can actually read.

    A cache hit is a prefix match over the serialised request, so this is the
    measurement rather than a proxy for it. Comparing two requests by *length*,
    or by whether the policy's name contains the word "buffer", gets the answer
    wrong for exactly the policies worth comparing.
    """
    limit = min(len(left), len(right))
    index = 0
    while index < limit and left[index] == right[index]:
        index += 1
    return index


def replay(
    policy: Policy,
    conversation: Conversation,
    *,
    probe: str | None = None,
    upto: int | None = None,
) -> Trace:
    """Run a policy over a conversation and record every request it assembled.

    One request per **user** turn, which is how many model calls a chat actually
    makes. An assistant turn is observed and answers nothing.

    ``probe`` is asked once at the end, after every turn has been observed, and
    its request is kept as :attr:`Trace.final`. That request is the whole recall
    measurement: a fact either survived into it or it did not, and that is set
    membership rather than an opinion.

    Everything is recorded per call rather than inferred afterwards -- the same
    reason :attr:`fsllm.agentic.RagRun.carried` exists. A cost model that
    reconstructs what a policy *would* have sent is a model of the cost model.
    """
    policy.reset()
    sent: list[Sent] = []
    previous = ""
    turns = conversation.turns if upto is None else conversation.turns[: upto + 1]
    for turn in turns:
        if turn.role == "user":
            # Assemble *before* observing, because that is the order a chat
            # happens in: the user message arrives, the request is built from the
            # history plus that message, the model is called, and only then does
            # the turn become history. Observing first makes the current turn
            # part of the memory the policy is deciding about, which quietly
            # changes what a window of width w contains.
            recalled = policy.recall(turn.text)
            rendered = recalled.render()
            sent.append(
                Sent(
                    turn=turn.index,
                    prompt_tokens=tokens_of(rendered),
                    prefix_sha=recalled.prefix_sha,
                    hit_tokens=tokens_of(rendered[: common_prefix(rendered, previous)])
                    if previous
                    else 0,
                    carried=recalled.carried,
                    injected_tokens=tokens_of(recalled.injected) if recalled.injected else 0,
                )
            )
            previous = rendered
        policy.observe(turn)
    final: Recalled | None = None
    if probe is not None:
        final = policy.recall(probe)
        rendered = final.render()
        sent.append(
            Sent(
                turn=len(conversation),
                prompt_tokens=tokens_of(rendered),
                prefix_sha=final.prefix_sha,
                hit_tokens=tokens_of(rendered[: common_prefix(rendered, previous)])
                if previous
                else 0,
                carried=final.carried,
                injected_tokens=tokens_of(final.injected) if final.injected else 0,
            )
        )
    return Trace(
        policy=policy.name,
        kind=policy.kind,
        sent=tuple(sent),
        writes=policy.maintenance(),
        final=final,
    )


# --------------------------------------------------------------------------
# Retention is a function, and the ceiling is arithmetic
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Retention:
    """Which turns reached the model, as a function of the policy.

    Attributes:
        policy: Its name.
        kept: Turn indices whose text is in the request **verbatim**.
        total: How many turns were observed.
        via: What the request carried besides verbatim turns.
    """

    policy: str
    kept: tuple[int, ...]
    total: int
    via: str

    @property
    def share(self) -> float:
        return len(self.kept) / self.total if self.total else 0.0

    @property
    def dropped(self) -> tuple[int, ...]:
        return tuple(i for i in range(self.total) if i not in set(self.kept))

    def summarise(self) -> str:
        kept = self.kept
        span = f"{kept[0]}-{kept[-1]}" if kept else "none"
        return f"{self.policy}: {len(kept)}/{self.total} turns verbatim ({span}), via {self.via}"


def retention(policy: Policy, conversation: Conversation, *, question: str) -> Retention:
    """Replay, then ask which turns are literally in the final request.

    No model, no embedding, no judgement. A turn's text is in the string or it is
    not, and that is the only honest basis for a recall *ceiling*.
    """
    trace = replay(policy, conversation, probe=question)
    assert trace.final is not None
    rendered = trace.final.context()
    kept = tuple(turn.index for turn in conversation.turns if turn.text in rendered)
    return Retention(
        policy=trace.policy,
        kept=kept,
        total=len(conversation),
        via=trace.final.via,
    )


@dataclass(frozen=True, slots=True)
class Reach:
    """Which planted facts a policy could possibly answer. The ceiling.

    Part 10's rule and Part 19's, unchanged: an upgrade is worth exactly the
    headroom the stage before it left. Compute this before building the loop --
    it needs no model, and most of the headroom is usually not the loop's.

    Attributes:
        policy: Its name.
        reachable: ``fact_id``s whose answer token is in the request.
        unreachable: The rest. These cannot be answered however good the model
            is, so any measured recall above ``ceiling`` is a leak.
        via: How the reachable ones got there.
    """

    policy: str
    reachable: tuple[str, ...]
    unreachable: tuple[str, ...]
    via: str

    @property
    def ceiling(self) -> float:
        total = len(self.reachable) + len(self.unreachable)
        return len(self.reachable) / total if total else 0.0

    def summarise(self) -> str:
        return (
            f"{self.policy}: ceiling {self.ceiling:.3f} "
            f"({len(self.reachable)}/{len(self.reachable) + len(self.unreachable)} facts "
            f"in context, via {self.via})"
        )


def reach(policy: Policy, conversation: Conversation, *, question: str) -> Reach:
    """The recall ceiling of a policy on a conversation, by set membership.

    Works identically for a verbatim window, a summary and a retrieved fact,
    which is the reason the test is *"is the answer token in the request"* rather
    than *"is the turn in the window"*. A summary that kept the figure and a
    window that kept the turn are the same thing to the model, and should be the
    same thing to the instrument.
    """
    trace = replay(policy, conversation, probe=question)
    assert trace.final is not None
    rendered = trace.final.context()
    hit: list[str] = []
    miss: list[str] = []
    for fact in conversation.planted:
        (hit if _mentions(rendered, fact.answer) else miss).append(fact.fact_id)
    return Reach(
        policy=trace.policy,
        reachable=tuple(hit),
        unreachable=tuple(miss),
        via=trace.final.via,
    )


# --------------------------------------------------------------------------
# The shape, before a token is spent
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Shape:
    """What a policy will spend, computed from its constructor and the corpus.

    Parts 14 and 18 made the distinction this repo now holds to: an
    **arithmetic** column is a closed form computed before a token, a
    **measured** column is what a run actually spent, and a **fixture** column
    is a fact about authored data. Cost is arithmetic. Accuracy is not.

    Attributes:
        policy: Its name.
        calls: Model calls to answer, one per user turn. Exact.
        write_calls: Maintenance calls. Exact, and absent from every source.
        order: How the prompt total grows -- ``"T^2"``, ``"T*w"``, ``"T*k"``.
        prompt_tokens: Predicted total. A closed form over the mean turn size,
            so it is an approximation and :meth:`agrees` carries a tolerance.
        caches: Whether the request is append-only, so each one has the previous
            one as a prefix. **This is the column that reorders the table.**
        writes_floor: True when write_calls is a lower bound rather than
            the count. A semantic store runs one extraction per turn
            unconditionally and then a contradiction check **per near match**,
            and how many near matches there are is a property of what was said.
            So a store whose maintenance depends on the conversation cannot be
            priced from its constructor -- which is not a shortcoming of the
            arithmetic, it is the half of the bill nobody budgets for.
    """

    policy: str
    calls: int
    write_calls: int
    order: str
    prompt_tokens: int
    caches: bool
    writes_floor: bool = False

    def agrees(self, trace: Trace, *, tolerance: float = 0.15) -> bool:
        """Whether the measurement matches the prediction.

        Calls and write calls must match exactly -- plus one call when the
        trace asked a probe, which the closed form does not know about. Tokens
        within ``tolerance``, because the form uses a mean turn size and real
        turns vary. A prediction that cannot be checked against a run is an
        assertion.
        """
        expected = self.calls + (1 if trace.final is not None else 0)
        if len(trace.sent) != expected:
            return False
        if trace.write_calls < self.write_calls:
            return False
        if not self.writes_floor and trace.write_calls != self.write_calls:
            return False
        if not self.prompt_tokens:
            return trace.prompt_tokens == 0
        drift = abs(trace.prompt_tokens - self.prompt_tokens) / self.prompt_tokens
        return drift <= tolerance

    def summarise(self) -> str:
        cache = "append-only" if self.caches else "prefix moves"
        return (
            f"{self.policy}: {self.calls} calls + {self.write_calls} writes, "
            f"{self.order}, ~{self.prompt_tokens} prompt tokens, {cache}"
        )


def shape(policy: Policy, conversation: Conversation) -> Shape:
    """The closed form for a policy on a conversation, with no replay.

    Dispatches on the policy type because the formula *is* the policy. Every arm
    pays the same two things -- the system block and the turn being answered --
    and differs only in how much history it puts between them, so that is how the
    arithmetic is written: a common term plus one line of history per arm.

    Works in characters and converts once at the end. Summing a per-message token
    estimate instead loses up to a token per message to truncation, which on a
    quadratic policy is a systematic several per cent -- enough to make a correct
    closed form look like a wrong one.
    """
    turns = len(conversation)
    calls = sum(1 for t in conversation.turns if t.role == "user")
    mean = int(sum(len(t.render()) + 1 for t in conversation.turns) / turns) if turns else 0
    base = len(f"SYSTEM: {DEFAULT_SYSTEM}") + 1
    requests = calls + 1  # the recall probe is asked once at the end
    common = requests * (base + mean)

    def _tokens(chars: float) -> int:
        return int(chars / DEFAULT_CHARS_PER_TOKEN)

    def _grown(width_messages: int | None = None, width_chars: int | None = None) -> float:
        """History carried, summed over every request, capped by the width."""
        total = 0.0
        for index in range(1, calls + 1):
            held = 2 * (index - 1) * mean
            if width_messages is not None:
                held = min(held, width_messages * mean)
            if width_chars is not None:
                held = min(held, width_chars)
            total += held
        final = float(turns * mean)
        if width_messages is not None:
            final = min(final, float(width_messages * mean))
        if width_chars is not None:
            final = min(final, float(width_chars))
        return total + final

    if isinstance(policy, FullBuffer):
        # History grows by two messages a request, so the sum goes as T squared.
        return Shape(policy.name, calls, 0, "T^2", _tokens(common + _grown()), True)

    if isinstance(policy, SlidingWindow):
        if policy.by == "messages":
            history = _grown(width_messages=policy.window)
        else:
            history = _grown(width_chars=int(policy.budget_tokens * DEFAULT_CHARS_PER_TOKEN))
        return Shape(policy.name, calls, 0, "T*w", _tokens(common + history), False)

    if isinstance(policy, KeepEnds):
        history = _grown(width_chars=int(policy.budget_tokens * DEFAULT_CHARS_PER_TOKEN))
        return Shape(policy.name, calls, 0, "T*B", _tokens(common + history), False)

    if isinstance(policy, SummaryBuffer):
        writes = folds(turns=turns, every=policy.every, keep=policy.keep)
        summary = (SUMMARY_CHARS + SUMMARY_HEADER_CHARS) if writes else 0
        history = _grown(width_messages=policy.keep)
        return Shape(
            policy.name,
            calls,
            writes,
            "T*(k+s)",
            _tokens(common + requests * summary + history),
            False,
        )

    if isinstance(policy, SemanticMemory):
        injected = policy.k * FACT_CHARS + FACT_HEADER_CHARS
        return Shape(
            policy.name,
            calls,
            turns,
            "T*k",
            _tokens(common + requests * injected),
            False,
            writes_floor=True,
        )

    if isinstance(policy, EpisodicMemory):
        sessions = max(len(conversation.sessions), 1)
        # The open session is carried verbatim and grows inside it, so the mean
        # carried is half a session. This arm is quadratic *within* a session and
        # linear across them, which is the shape nobody quotes.
        history = requests * (turns / sessions / 2) * mean
        injected = policy.k * (SUMMARY_CHARS + SUMMARY_HEADER_CHARS)
        writes = sessions - 1 + (turns if policy.boundary == "topic" else 0)
        return Shape(
            policy.name,
            calls,
            writes,
            "T*(k*s + T/S)",
            _tokens(common + requests * injected + history),
            False,
        )

    if isinstance(policy, GraphMemory):
        # Constant per request: the system block, the question, and one edge
        # sentence on the minority of turns that name a known relation.
        writes = turns if policy.extract is not None else 0
        return Shape(policy.name, calls, writes, "T", _tokens(common), False)

    raise ConfigError(f"no closed form for {type(policy).__name__}")


SUMMARY_CHARS = 180
"""A folded summary, in characters, measured from the authored fixture -- whose
longest is 198 and whose mean is 172. The sources ask for "2-5 sentences" and
"3-6 sentences"; two sentences of English is about this, and it is the number
that gives a summary policy its **fact capacity**."""

FACT_CHARS = 66
"""One stored statement plus its confidence annotation, in characters."""

SUMMARY_HEADER_CHARS = 32
""""Conversation summary so far:" and its blank lines. Small, paid per
request, and the kind of thing a token budget that counts only messages misses."""

FACT_HEADER_CHARS = 32
""""What you know about the user:", likewise."""


# --------------------------------------------------------------------------
# The bill, both ways
# --------------------------------------------------------------------------

BASES: tuple[str, ...] = ("list", "cached")
"""The two ways to price the same run. A ledger that mixes them is reporting a
number that is about neither."""


def cachable(prefix_tokens: int, *, model: str, path: str = "frontier") -> bool:
    """Whether a prefix that size will actually cache on that model.

    Below :attr:`fsllm.pricing.ModelSpec.cache_min_tokens` a ``cache_control``
    marker is ignored with **no error** and ``cache_creation_input_tokens`` comes
    back zero. The floor is per model and not monotonic -- 512 on Opus 5, 4096 on
    Opus 4.6 and Haiku 4.5 -- so it is read from the spec, never remembered.

    This is not a footnote here. The policies with the smallest prompts are
    exactly the ones whose prefix is too small to cache, so the floor compounds
    the same way the prefix instability does.
    """
    return prefix_tokens >= spec_for(model, path=path).cache_min_tokens


@dataclass(frozen=True, slots=True)
class Bill:
    """What one policy cost over one conversation, on one basis.

    Attributes:
        basis: ``"list"`` (no cache) or ``"cached"``.
        read_tokens: Served from cache at a tenth of the input rate.
        fresh_tokens: Everything else, at the write rate when caching and the
            plain input rate when not.
        floor_blocked: Calls whose matched prefix was below the model's cache
            floor, so the marker was silently ignored.
        maintenance_usd: The write side. Zero for the two buffer policies and
            not zero for anything that remembers across a window.
    """

    policy: str
    kind: str
    model: str
    basis: str
    calls: int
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
    def answer_usd_total(self) -> float:
        return self.answer_usd

    @property
    def total_usd(self) -> float:
        return self.read_usd + self.fresh_usd + self.answer_usd + self.maintenance_usd

    @property
    def prompt_usd(self) -> float:
        """The read side only. What a store is trying to shrink."""
        return self.read_usd + self.fresh_usd

    @property
    def controlled_usd(self) -> float:
        """Prompt plus maintenance: everything a memory policy decides.

        **This is the column to compare on, and it is not the total.** Output is
        the dear half of an answering call -- forty-one calls at a hundred and
        twenty tokens is seventy-three per cent of the bill on Opus 5 -- and no
        memory policy changes a single token of it. Ranking policies by
        ``total_usd`` therefore compresses every difference between them by a
        factor of four and makes the worst arm look within ten per cent of the
        best. Part 19 hit the same distortion from the other side: a cost model
        that counts retrievals counts the cheap half.
        """
        return self.prompt_usd + self.maintenance_usd

    @property
    def hit_rate(self) -> float:
        return self.read_tokens / self.prompt_tokens if self.prompt_tokens else 0.0

    def summarise(self) -> str:
        return (
            f"{self.policy} [{self.basis}]: {self.prompt_tokens} prompt tokens, "
            f"hit {self.hit_rate:.3f}, ${self.total_usd:.4f} "
            f"(maintenance ${self.maintenance_usd:.4f})"
        )


def price(
    trace: Trace,
    *,
    model: str,
    path: str = "frontier",
    basis: str = "cached",
    answer_tokens: int = 120,
    spec: ModelSpec | None = None,
) -> Bill:
    """Price a replayed policy, with the cache or without it.

    Run it both ways. Ordering the policies by ``prompt_tokens`` and ordering
    them by ``total_usd`` are different orderings, and the second one is the
    bill. A full buffer re-sends everything and reads almost all of it back at a
    tenth of the rate; a sliding window sends a fifth as much and pays the full
    rate for every token of it, every turn, forever.

    Args:
        trace: What :func:`replay` recorded.
        model: The model, which decides both the rates and the cache floor.
        path: Which provider table to read.
        basis: ``"cached"`` or ``"list"``. Carried on the :class:`Bill` so a
            ledger can refuse to average across it.
        answer_tokens: Output per answering call. Output is the dear half and a
            policy does not change it, so it is a constant here rather than a
            variable -- but it is in the total, because leaving it out flatters
            every prompt-side saving.
        spec: Injected model spec, for tests.

    Raises:
        ConfigError: ``basis`` is not one of :data:`BASES`.
    """
    if basis not in BASES:
        raise ConfigError(f"basis must be one of {BASES}, not {basis!r}")
    resolved = spec or spec_for(model, path=path)
    read_tokens = 0
    fresh_tokens = 0
    blocked = 0
    for call in trace.sent:
        if basis == "list":
            fresh_tokens += call.prompt_tokens
            continue
        if call.hit_tokens < resolved.cache_min_tokens:
            blocked += 1
            fresh_tokens += call.prompt_tokens
            continue
        read_tokens += call.hit_tokens
        fresh_tokens += max(0, call.prompt_tokens - call.hit_tokens)
    fresh_rate = (
        resolved.input_per_mtok * CACHE_WRITE_MULTIPLIER
        if basis == "cached"
        else resolved.input_per_mtok
    )
    maintenance_in = sum(w.prompt_tokens for w in trace.writes)
    maintenance_out = sum(w.output_tokens for w in trace.writes)
    answers = len(trace.sent) * answer_tokens
    return Bill(
        policy=trace.policy,
        kind=trace.kind,
        model=model,
        basis=basis,
        calls=len(trace.sent),
        prompt_tokens=trace.prompt_tokens,
        read_tokens=read_tokens,
        fresh_tokens=fresh_tokens,
        answer_tokens=answers,
        floor_blocked=blocked,
        read_usd=read_tokens / 1e6 * resolved.input_per_mtok * CACHE_READ_MULTIPLIER,
        fresh_usd=fresh_tokens / 1e6 * fresh_rate,
        answer_usd=answers / 1e6 * resolved.output_per_mtok,
        maintenance_usd=(
            maintenance_in / 1e6 * resolved.input_per_mtok
            + maintenance_out / 1e6 * resolved.output_per_mtok
        ),
    )


@dataclass(frozen=True, slots=True)
class Keep:
    """Whether a store paid for itself, read side against write side.

    Part 06's ``earns_its_keep`` priced a ladder against both degenerate
    policies and Part 18's priced a team against a soloist. This is the same
    question asked of a memory store, and the answer turns on a column nobody
    publishes: the store saves on the prompt and spends on the extraction, and
    the extraction is a model call per turn.

    Attributes:
        store: The policy under test.
        baseline: What it is replacing.
        prompt_saved_usd: What the store took off the read side. Negative when
            the injected memory is larger than the history it replaced, which
            happens on short conversations.
        maintenance_usd: What the store spent keeping itself.
    """

    store: str
    baseline: str
    basis: str
    prompt_saved_usd: float
    maintenance_usd: float

    @property
    def net_usd(self) -> float:
        return self.prompt_saved_usd - self.maintenance_usd

    @property
    def earns(self) -> bool:
        return self.net_usd > 0.0

    @property
    def ratio(self) -> float:
        """Read-side saving per dollar of maintenance. Below 1.0 is a loss."""
        if self.maintenance_usd <= 0.0:
            return math.inf if self.prompt_saved_usd > 0 else 0.0
        return self.prompt_saved_usd / self.maintenance_usd

    def summarise(self) -> str:
        verdict = "earns its keep" if self.earns else "does not pay"
        return (
            f"{self.store} against {self.baseline} [{self.basis}]: saved "
            f"${self.prompt_saved_usd:.4f} on the prompt, spent "
            f"${self.maintenance_usd:.4f} maintaining it -- {verdict} "
            f"(ratio {self.ratio:.2f})"
        )


def earns_its_keep(store: Bill, baseline: Bill) -> Keep:
    """Put a store's read-side saving against its write-side cost.

    Raises:
        ConfigError: The two bills were priced on different bases or models. A
            store compared against a cached baseline and priced at list is a
            comparison with the answer built in.
    """
    if store.basis != baseline.basis:
        raise ConfigError(
            f"cannot compare a {store.basis} bill with a {baseline.basis} one; "
            f"the cache is the whole question"
        )
    if store.model != baseline.model:
        raise ConfigError(f"different models: {store.model} against {baseline.model}")
    return Keep(
        store=store.policy,
        baseline=baseline.policy,
        basis=store.basis,
        prompt_saved_usd=baseline.prompt_usd - store.prompt_usd,
        maintenance_usd=store.maintenance_usd,
    )


# --------------------------------------------------------------------------
# Fixture loaders
# --------------------------------------------------------------------------


def _declared(path: Path | str, payload: Mapping[str, Any], *, want: str = "authored") -> None:
    """Refuse a fixture that does not say where it came from.

    Fifth loader in this repository to do it, after ``load_rewrites``,
    ``load_judgments``, ``load_answers`` and ``load_needs``. The reason has not
    changed: a file that does not declare itself gets read as a measurement when
    half of it is an authoring choice, and the failure is silent.
    """
    if payload.get("source") != want:
        raise ConfigError(
            f'{path} must declare "source": "{want}"; it declares {payload.get("source")!r}'
        )


@dataclass(slots=True)
class RecordedStatements:
    """Authored extraction, keyed by turn index. The write path, held perfect.

    A turn with no entry yields nothing, which is the common case -- most turns
    of a real conversation state no durable fact, and an extractor that produces
    one per turn is the reason a semantic store fills up with noise.
    """

    entries: Mapping[int, tuple[str, ...]]

    def __call__(self, turns: Sequence[Turn]) -> tuple[str, ...]:
        out: list[str] = []
        for turn in turns:
            out.extend(self.entries.get(turn.index, ()))
        return tuple(out)


def load_statements(path: Path | str) -> RecordedStatements:
    """Read authored statements, refusing an undeclared file."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    _declared(path, payload)
    return RecordedStatements(
        entries={int(key): tuple(value) for key, value in payload["statements"].items()}
    )


@dataclass(slots=True)
class RecordedRelations:
    """Authored relations, keyed by turn index. Graph memory's write path."""

    entries: Mapping[int, tuple[Relation, ...]]

    def __call__(self, turns: Sequence[Turn]) -> tuple[Relation, ...]:
        out: list[Relation] = []
        for turn in turns:
            out.extend(self.entries.get(turn.index, ()))
        return tuple(out)


def load_relations(path: Path | str) -> RecordedRelations:
    """Read authored relations, refusing an undeclared file.

    Validates every predicate against :data:`MEMORY_PREDICATES` at load time
    rather than at walk time. Part 12's rule: an open vocabulary is how a graph
    ends up with three relations meaning the same thing and no walk that crosses
    all three.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    _declared(path, payload)
    grouped: dict[int, list[Relation]] = {}
    for row in payload["relations"]:
        relation = Relation(
            subject=str(row["subject"]),
            predicate=str(row["predicate"]),
            obj=str(row["object"]),
            turn=int(row["turn"]),
            sentence=str(row["sentence"]),
        )
        grouped.setdefault(relation.turn, []).append(relation)
    return RecordedRelations(entries={turn: tuple(rows) for turn, rows in sorted(grouped.items())})


def load_conflicts(path: Path | str) -> tuple[tuple[str, str], ...]:
    """Read labelled conflicting statement pairs, refusing an undeclared file.

    The labels are authored because whether two sentences contradict is a
    judgement. That is the point: :func:`band_blind` asks what a *cosine* decides
    about pairs a person has already decided about.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    _declared(path, payload)
    pairs = tuple((str(row[0]), str(row[1])) for row in payload["conflicts"])
    if not pairs:
        raise ConfigError(f"{path} holds no conflicting pairs")
    return pairs
