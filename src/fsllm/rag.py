"""The smallest pipeline that answers from your documents, and the eight ways it lies.

Retrieval-augmented generation, stripped to what it actually is: retrieve some
chunks, paste them into a prompt, ask. Five arrows --
``chunk -> embed -> top-k -> assemble -> generate`` -- and every one of them
throws information away. This module is the pipeline and the instruments that
find out which arrow dropped the answer.

## Why the reader is deliberately stupid

:class:`ExtractiveReader` picks the sentence in the assembled context that
shares the most words with the question. It is not a language model, it is
offline, and it is worse than any model you would ship.

That is the point. A failure catalogue built on a frontier model measures the
model and the pipeline at once, and cannot say which one failed; the numbers
also move under you every time the vendor ships a checkpoint. Holding the reader
fixed and maximally simple makes every failure the pipeline's, which is the only
way "chunking cost us four points" is a statement about chunking.

:class:`ModelReader` is the same seam with :func:`fsllm.llm_call` behind it, so
the identical pipeline runs on Ollama or on a frontier model. The catalogue is
run both ways in Part 09's worked example, and the rung the ladder lands on
*changes* -- which is itself the argument for having a ladder.

## What the ladder is for

A wrong answer arrives as one symptom and has eight causes, at five different
stages, with different fixes in different parts of this curriculum. Guessing
which one it is, from the answer text, is how retrieval systems get tuned by
vibes. :func:`triage` reads evidence the pipeline already produced and assigns
the failure to a stage:

    >>> from fsllm.rag import Evidence, triage
    >>> triage(Evidence(in_corpus=True, chunk_holds_answer=False)).id
    'boundary-damage'

The rungs are ordered by stage, earliest first, and each one **excludes**
everything below it. That ordering is the content: a span no chunk holds cannot
be rescued by a better retriever, so ``boundary-damage`` must be reported even
though ``retrieval-miss`` is also true. Report the later rung and you spend a
sprint on reranking to fix a chunk size.

None of the fixes are here. Query rewriting, rank fusion, reranking and
citations are Part 10; a judged groundedness score is Part 11. Part 09 names the
failures and measures them, which is what makes it possible to tell afterwards
whether the fix worked.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from fsllm.chunk import Chunk
from fsllm.embed import Hit, Retriever, tokenize
from fsllm.errors import ConfigError
from fsllm.evalset import EvalCase, covers

DEFAULT_TOP_K = 5
"""Chunks the naive pipeline retrieves. A constant, which is failure five."""

DEFAULT_BUDGET_CHARS = 6_000
"""How much retrieved text reaches the prompt before the assembler starts cutting."""

SUPPORT_FLOOR = 1.0
"""Share of an answer's checkable claims that must appear in the context.

One, not something softer. A single fabricated number is the whole failure, and
a threshold of 0.8 on an answer with two numbers means one of them may be
invented. See :func:`supported` for what "checkable" covers, and for the domain
of validity that makes the strictness affordable.
"""

_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?(?:-?[A-Za-z]+)?")
"""A figure **and any unit stuck to it**: ``17.49``, ``5m``, ``2-year``, ``4K``.

Matching the digits alone was a real bug. ``5m`` yielded the claim ``5``, and
:func:`fact_in` matches on token boundaries, so it then looked for a standalone
``5`` in a passage that says ``5m`` and reported the answer's own source
sentence as unsupported. A claim has to be extracted in the shape it will be
looked for."""
_PROPER = re.compile(r"\b(?:[A-Z][a-z]{2,}|[A-Z]{2,}(?:-\d+)?)\b")
_PUNCT = re.compile(r"[^\w\s.]+")
_SPACE = re.compile(r"\s+")

_CURRENCY = {"£": "", "$": "", "€": "", ",": ""}
_UNITS = ("pounds", "pound", "gbp", "per cent", "percent")


def _vocabulary(words: str) -> frozenset[str]:
    """A closed word list, written as prose rather than as a list of literals."""
    return frozenset(words.split())


# Words that carry no topic and so cannot tell a question from a greeting.
_FUNCTION = _vocabulary(
    "a an and are as at be but by can could did do does for from had has have how i if in is it "
    "its me my of on or our so than that the their them there these they this to was we were what "
    "when where which who why will with would you your"
)

# Turns that are not questions about the corpus, recognised without a model.
_CHATTER = _vocabulary(
    "hi hey hello thanks thank ok okay cool great sure yes no yep nope bye goodbye cheers "
    "morning afternoon evening please sorry"
)


# --- the prompt ---------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Passage:
    """One retrieved chunk as it appears in the prompt, and where it sits there.

    Attributes:
        label: How the passage is introduced in the context, e.g. ``[2]
            delivery-missing``. Cheap provenance: without it, a model's answer
            cannot be traced back to a chunk even by a human reading both.
        text: The chunk text, unchanged.
        chunk: The chunk itself, so a span check can run against it.
        score: What the retriever scored it.
        rank: Its place in the retrieved ranking, from 0.
        start: Offset of ``text`` inside the assembled context.
        end: Offset, exclusive. ``start``/``end`` are what
            :func:`signal_share` measures against.
    """

    label: str
    text: str
    chunk: Chunk
    score: float
    rank: int
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class Context:
    """The retrieved text, assembled, with what it cost and what was dropped.

    Attributes:
        text: What goes into the prompt.
        passages: The chunks that survived the budget, in prompt order.
        dropped: Hits the budget cut. **Not zero is not a bug** -- it is the
            number that turns a mysterious wrong answer into ``assembly-loss``.
        budget_chars: The budget that did the cutting, kept so a report can say
            what the constraint was.
    """

    text: str
    passages: tuple[Passage, ...]
    dropped: int
    budget_chars: int

    @property
    def chars(self) -> int:
        return len(self.text)


def assemble(
    hits: Sequence[Hit],
    *,
    budget_chars: int = DEFAULT_BUDGET_CHARS,
    separator: str = "\n\n",
) -> Context:
    """Turn a ranking into one prompt-ready block, cutting at chunk boundaries.

    Passages go in ranked order, each introduced by its label, until the next
    one would not fit. **Whole chunks only.** Truncating the last one mid-word
    saves a few hundred characters and produces a passage that reads as complete
    and is not -- the same class of damage a chunker does at a boundary, applied
    a second time, to text that already survived it once.

    Args:
        hits: The retrieved ranking.
        budget_chars: Characters of assembled context to allow. Characters
            rather than tokens so the arithmetic is exact and offline;
            :func:`fsllm.count_tokens` is what a real budget uses.
        separator: What joins passages.

    Returns:
        The assembled context, with the passages that fitted and a count of
        those that did not.
    """
    if budget_chars <= 0:
        raise ConfigError(f"budget_chars must be positive, got {budget_chars}")
    parts: list[str] = []
    passages: list[Passage] = []
    used = 0
    dropped = 0
    for hit in hits:
        label = f"[{hit.rank + 1}] {hit.chunk.doc_id}"
        body = f"{label}\n{hit.chunk.text}"
        cost = len(body) + (len(separator) if parts else 0)
        if used + cost > budget_chars:
            dropped += 1
            continue
        start = used + (len(separator) if parts else 0) + len(label) + 1
        parts.append(body)
        used += cost
        passages.append(
            Passage(
                label=label,
                text=hit.chunk.text,
                chunk=hit.chunk,
                score=hit.score,
                rank=hit.rank,
                start=start,
                end=start + len(hit.chunk.text),
            )
        )
    return Context(
        text=separator.join(parts),
        passages=tuple(passages),
        dropped=dropped,
        budget_chars=budget_chars,
    )


# --- readers ------------------------------------------------------------------


@runtime_checkable
class Reader(Protocol):
    """Answer a question from a block of context, and nothing else."""

    name: str

    def read(self, question: str, context: str) -> str: ...


def split_sentences(text: str) -> list[str]:
    """Sentences, roughly. Good enough for a reader that is meant to be weak.

    Newlines end a sentence as firmly as a full stop does. An assembled context
    is labelled blocks -- ``[2] returns-business`` -- and headings carry no
    terminal punctuation, so a splitter that only knows about ``.!?`` runs one
    "sentence" from the middle of passage two into the middle of passage three.
    The reader then returns a slab of prompt rather than an answer, which is a
    bug in the instrument that looks exactly like a bad retrieval.
    """
    out: list[str] = []
    for line in text.splitlines():
        out.extend(part.strip() for part in _SENTENCE.split(line) if part.strip())
    return out


def content_words(text: str) -> set[str]:
    """Tokens that carry topic. Function words are dropped, not weighted."""
    return {token for token in tokenize(text) if token not in _FUNCTION}


@dataclass(slots=True)
class ExtractiveReader:
    """Return the context sentence sharing the most content words with the question.

    Pre-neural extractive QA, and it is here because it is *predictable*. It
    cannot paraphrase, cannot fabricate, and cannot be improved by a better
    prompt, so any failure it shows is the pipeline handing it the wrong text.

    The length penalty is a square root: raw overlap makes the longest sentence
    win every time, and full length normalisation makes a four-word fragment
    that happens to share one rare term win instead. The square root is a
    convention rather than a result, and it is written down here because a
    ranking function nobody can see is a ranking function nobody can blame.

    A candidate must also **end in terminal punctuation**. Without that rule the
    reader answers with headings: an assembled context is full of them --
    ``Restocking``, ``Northgate Webcam 4K (SKU-5512)`` -- and a one-word heading
    sharing one query term scores 1.0 under any length penalty mild enough to be
    useful. The first run of this part's worked example answered six of six
    control questions with a heading, and every one was diagnosed ``dilution``,
    which was true and was a fact about the reader rather than the pipeline.
    """

    name: str = "extractive"

    def read(self, question: str, context: str) -> str:
        wanted = content_words(question)
        best = ""
        best_score = 0.0
        for sentence in split_sentences(context):
            if not sentence.endswith((".", "!", "?")):
                continue
            words = content_words(sentence)
            if not words:
                continue
            shared = len(wanted & words)
            if not shared:
                continue
            score = shared / (len(words) ** 0.5)
            if score > best_score:
                best, best_score = sentence, score
        return best or "I don't know."


GROUNDED_SYSTEM = (
    "Answer only from the context below. Quote the figures exactly as they appear. "
    "If the context does not contain the answer, reply exactly: I don't know."
)
"""The instruction naive RAG relies on, and failure eight is that it is only an instruction."""


@dataclass(slots=True)
class ModelReader:
    """The same seam with a real model behind it, on whichever path is configured.

    Kept to one call with no tools and no retries beyond the harness's own, so
    the comparison with :class:`ExtractiveReader` is a comparison of readers
    rather than of scaffolding.
    """

    name: str = "model"
    system: str = GROUNDED_SYSTEM
    max_tokens: int = 300

    def read(self, question: str, context: str) -> str:
        from fsllm.harness import llm_call

        prompt = f"Context:\n{context}\n\nQuestion: {question}"
        return llm_call(prompt, system=self.system, max_tokens=self.max_tokens).text.strip()


# --- the gate -----------------------------------------------------------------


def query_bearing(turn: str) -> bool:
    """Whether a turn is asking the corpus anything, decided without a model.

    Single-character tokens are dropped before the test. ``"thanks, that's
    great"`` tokenises to ``thanks that s great``, and the stray ``s`` is a
    content word by every rule here -- so an apostrophe, of all things, is
    enough to make a greeting retrieve.

    Naive RAG has no such test: it retrieves for every turn, so "thanks, that
    helped" costs an embedding, a search and a few thousand tokens of context,
    and can steer the next answer with five chunks about nothing. This is the
    cheapest possible gate -- a turn needs a content word the greeting
    vocabulary does not cover.

    It is *deliberately* a lexical rule and not a classifier, because the
    capstone has to measure it in both directions and a cheap rule with a
    measured error rate beats an expensive one with none. Both directions are
    real. A turn built only from the greeting vocabulary is refused even when it
    is a question -- "is that a yes?" -- which is the mirror failure
    ``gate-miss``. And a pronoun follow-up ("what about those?") passes,
    retrieving for a query whose referent is in the previous turn rather than in
    the words; resolving that is Part 10's query rewriting, not a gate's job.
    """
    words = [token for token in tokenize(turn) if len(token) > 1 and token not in _FUNCTION]
    return any(word not in _CHATTER for word in words)


# --- the pipeline -------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Answer:
    """One turn through the pipeline, with everything the ladder needs to read.

    Attributes:
        question: What was asked.
        text: What came back. Empty when the pipeline refused.
        context: What reached the prompt.
        retrieved: Whether retrieval ran at all.
        reader: Which reader produced ``text``.
    """

    question: str
    text: str
    context: Context
    retrieved: bool
    reader: str


@dataclass(slots=True)
class NaiveRag:
    """Retrieve, paste, ask. Every part of it is a decision nobody made.

    ``top_k`` is a constant while the number of chunks that hold an answer is
    not; the context is assembled by rank rather than by need; the gate is
    ``None``, so retrieval fires on every turn; and nothing checks the answer
    against the context afterwards. Those are not omissions in this class --
    they are naive RAG, written down honestly so the catalogue has something to
    catalogue.

    Attributes:
        retriever: Anything satisfying :class:`fsllm.embed.Retriever`.
        reader: Anything satisfying :class:`Reader`.
        top_k: How many chunks to retrieve.
        budget_chars: Passed to :func:`assemble`.
        gate: ``None`` for naive behaviour. Set it to :func:`query_bearing` and
            the pipeline stops retrieving for greetings -- which is the one fix
            Part 09 does apply, in the capstone, with the error rate measured.
    """

    retriever: Retriever
    reader: Reader = field(default_factory=ExtractiveReader)
    top_k: int = DEFAULT_TOP_K
    budget_chars: int = DEFAULT_BUDGET_CHARS
    gate: Callable[[str], bool] | None = None

    def index(self, chunks: Sequence[Chunk]) -> None:
        self.retriever.index(chunks)

    def retrieve(self, question: str) -> list[Hit]:
        return self.retriever.search(question, self.top_k)

    def answer(self, question: str) -> Answer:
        if self.gate is not None and not self.gate(question):
            empty = Context(text="", passages=(), dropped=0, budget_chars=self.budget_chars)
            return Answer(
                question=question,
                text="",
                context=empty,
                retrieved=False,
                reader=self.reader.name,
            )
        context = assemble(self.retrieve(question), budget_chars=self.budget_chars)
        return Answer(
            question=question,
            text=self.reader.read(question, context.text),
            context=context,
            retrieved=True,
            reader=self.reader.name,
        )


# --- the instruments ----------------------------------------------------------


def normalise_fact(text: str) -> str:
    """Casefold, drop currency marks and thousands separators, collapse space.

    So ``"£1,250.00"``, ``"1250.00 pounds"`` and ``"1250.00"`` compare equal.
    Deliberately narrow: it normalises *notation*, never wording. A check that
    also matched "twelve hundred and fifty" would be a small language model
    with no way to say how often it is wrong.
    """
    out = text
    for mark, replacement in _CURRENCY.items():
        out = out.replace(mark, replacement)
    out = _PUNCT.sub(" ", out.casefold())
    for unit in _UNITS:
        out = out.replace(unit, " ")
    return _SPACE.sub(" ", out).strip()


def fact_in(text: str, fact: str) -> bool:
    """Whether a specific fact -- a figure, a name, a term -- survived into ``text``.

    The catalogue pins one fact per probe rather than scoring an answer's
    similarity to a reference, because a similarity score cannot say *which*
    part went missing and a fact can. It is also the only check in this module
    that a grader can run with no model and no network.

    The match is on **token boundaries**, not raw substring. A plain ``in``
    finds the fabricated ``2`` inside ``SKU-0902`` and inside ``150.00``, so a
    groundedness check built on it passes every single-digit invention there is.
    That was not a hypothetical: this part's first run reported a made-up
    two-day delivery estimate as supported.
    """
    if not fact.strip():
        return False
    needle = normalise_fact(fact)
    if not needle:
        return False
    return re.search(rf"(?<!\w){re.escape(needle)}(?!\w)", normalise_fact(text)) is not None


def signal_share(context: Context, case: EvalCase) -> float:
    """Share of the assembled context that is the answering span.

    Dilution, as a number. At ``k=1`` over a 70-word chunk the answering
    sentence might be a third of the prompt; at ``k=10`` it is a thirtieth, and
    the other twenty-nine thirtieths are text the retriever also thought was
    relevant. Recall goes up with ``k`` and this goes down, which is why
    reporting only the first one makes a larger ``k`` look free.

    Returns:
        ``0.0`` when no passage covers the span at all.
    """
    if not context.chars:
        return 0.0
    covered = 0
    for passage in context.passages:
        chunk = passage.chunk
        if chunk.doc_id != case.doc_id:
            continue
        overlap = chunk.overlaps(case.start, case.end)
        if overlap:
            covered += min(overlap, len(passage.text))
    return round(covered / context.chars, 4)


def context_covers(hits: Sequence[Hit], case: EvalCase, min_overlap: float) -> bool:
    """Whether the retrieved ranking carries enough of the answering span."""
    return any(covers(hit.chunk, case, min_overlap) for hit in hits)


def holds_answer(chunk: Chunk, case: EvalCase, fact: str, min_overlap: float) -> bool:
    """Whether one chunk can actually answer: it covers the span **and** carries the fact.

    Both halves are load-bearing, and the conjunction is the whole finding of
    Part 09.

    Span coverage alone is not enough, because at ``min_overlap = 0.5`` a single
    boundary can never fail :func:`fsllm.evalset.covers` -- cutting a span in
    two leaves one side with at least half of it, so the larger half still
    counts as a hit while the figure sits in the other one. Every recall number
    in Parts 07 and 08 is blind to that cut.

    The fact alone is not enough either, and for the mirror reason: the chunk
    holding the tail of a cut table contains ``14.00`` and does not contain the
    header row that says ``14.00`` is a surcharge. A number without the sentence
    around it is not an answer, it is a number.
    """
    return covers(chunk, case, min_overlap) and fact_in(chunk.text, fact)


def any_holds_answer(
    chunks: Sequence[Chunk], case: EvalCase, fact: str, min_overlap: float
) -> bool:
    """Whether *any* chunk can answer, retrieved or not.

    Run over the index rather than over a search, which is what separates a
    chunking failure from a retrieval one. When this is false no retriever,
    reranker or rewrite can fix the answer, and the ceiling is below 1.0 before
    a single query has been issued.
    """
    return any(holds_answer(chunk, case, fact, min_overlap) for chunk in chunks)


@dataclass(frozen=True, slots=True)
class Support:
    """Whether an answer's checkable claims appear in the context it was given.

    Attributes:
        share: Checkable claims found in the context, over claims checked.
        unsupported: The ones that were not, so the failure can be read.
        checked: How many claims were checkable at all.
        abstained: ``True`` when nothing was checkable. **Not the same as
            supported**, and reporting it as 1.0 would be the exact mistake
            Part 06's quality gate exists to avoid.
    """

    share: float
    unsupported: tuple[str, ...]
    checked: int
    abstained: bool


def names_in(text: str) -> list[str]:
    """Capitalised terms that are names rather than orthography.

    A word is capitalised at the start of a sentence whether or not it is a
    name, and no amount of regular expression tells "The" from "Klarna" in that
    position. So the first word of every sentence is skipped, and the cost is
    stated rather than hidden: a fabricated name that opens a sentence is
    invisible to :func:`supported`. All-caps codes -- ``SKU-0908``, ``VAT`` --
    are picked up anywhere, because those are never orthography.
    """
    out: list[str] = []
    for sentence in split_sentences(text):
        head = sentence.split(" ", 1)
        opener = head[0]
        for match in _PROPER.finditer(sentence):
            if match.start() == 0 and match.group(0) == opener.strip(".,;:"):
                continue
            out.append(match.group(0))
    return out


def supported(answer: str, context: str) -> Support:
    """A groundedness check that can only see figures and names, and says so.

    Every number and every proper noun in the answer must appear in the
    context. That covers the confabulation that costs money -- a refund window,
    a fee, a warranty term, a product name -- and covers nothing else. An
    answer that is fluent, wrong and entirely qualitative scores 1.0 here.

    The domain of validity is stated rather than hidden: with no numbers and no
    names there is nothing to check, so the result **abstains** instead of
    passing. A metric that returns a number for every input has confused having
    a number with knowing something.

    The real versions are Part 10's citations, which make the check structural
    rather than lexical, and Part 11's judged groundedness, which can read.
    """
    claims: list[str] = []
    seen: set[str] = set()
    found = [m.group(0) for m in _NUMBER.finditer(answer)] + names_in(answer)
    for claim in found:
        key = normalise_fact(claim)
        if key and key not in seen:
            seen.add(key)
            claims.append(claim)
    if not claims:
        return Support(share=0.0, unsupported=(), checked=0, abstained=True)
    missing = tuple(claim for claim in claims if not fact_in(context, claim))
    return Support(
        share=round((len(claims) - len(missing)) / len(claims), 4),
        unsupported=missing,
        checked=len(claims),
        abstained=False,
    )


# --- the catalogue ------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Failure:
    """One entry in the catalogue.

    Attributes:
        id: Stable slug, used by :data:`BY_ID` and by every report.
        stage: Which arrow of the pipeline dropped the information.
        summary: What went wrong, in one line.
        tell: The evidence that identifies it, so a report can justify itself.
        fix: Where the fix lives. Several of them are not in Part 09, and
            saying so is the difference between a catalogue and a to-do list.
    """

    id: str
    stage: str
    summary: str
    tell: str
    fix: str


CATALOGUE: tuple[Failure, ...] = (
    Failure(
        id="needless-retrieval",
        stage="before retrieval",
        summary="Retrieval fired on a turn that was not asking the corpus anything.",
        tell="retrieval ran and the turn carries no content word",
        fix="Part 09 — a gate, measured in both directions",
    ),
    Failure(
        id="gate-miss",
        stage="before retrieval",
        summary="The gate suppressed retrieval on a turn that needed it.",
        tell="the turn was a question and retrieval did not run",
        fix="Part 09 — the mirror of the above, and why the gate ships with numbers",
    ),
    Failure(
        id="unanswerable",
        stage="corpus",
        summary="Nothing in the corpus answers the question, and top-k answered anyway.",
        tell="the fact appears nowhere in the corpus",
        fix="Part 09 — refuse on evidence; Part 11 — measure how often",
    ),
    Failure(
        id="boundary-damage",
        stage="chunking",
        summary="No chunk holds the answer: the chunker cut the fact from its context.",
        tell="the fact is in the corpus and no chunk both covers the span and carries it",
        fix="Part 07's chunkers — priced here against this eval set",
    ),
    Failure(
        id="retrieval-miss",
        stage="retrieval",
        summary="A chunk holds the answer and top-k did not return it.",
        tell="some chunk holds the answer and no retrieved chunk does",
        fix="Part 10 — rewrite, fuse, rerank",
    ),
    Failure(
        id="assembly-loss",
        stage="assembly",
        summary="The answer was retrieved and then cut by the context budget.",
        tell="a retrieved chunk holds the answer and the fact is not in the prompt",
        fix="Part 05's fit() — order and budget the prompt deliberately",
    ),
    Failure(
        id="dilution",
        stage="generation",
        summary="The answer was in the prompt and the reader used something else.",
        tell="the fact is in the prompt and not in the answer",
        fix="Part 10 — rerank so the answer is not the k-th passage",
    ),
    Failure(
        id="ungrounded",
        stage="generation",
        summary="The answer carries figures or names the context does not support.",
        tell="the fact is in the answer and a checkable claim is not in the prompt",
        fix="Part 10 — citations; Part 11 — a judged groundedness score",
    ),
)
"""The eight, in pipeline order. :func:`triage` walks them in exactly this order."""

BY_ID: dict[str, Failure] = {failure.id: failure for failure in CATALOGUE}

STAGES: tuple[str, ...] = (
    "before retrieval",
    "corpus",
    "chunking",
    "retrieval",
    "assembly",
    "generation",
)
"""Where a failure can happen, in pipeline order. Six, because the first one is
the turn that should never have reached the pipeline at all."""


@dataclass(frozen=True, slots=True)
class Evidence:
    """What the pipeline already knows about one turn, as flags a ladder can walk.

    Every field is a fact the pipeline produced or a check that runs offline
    against the corpus. Nothing here needs a model, a network or a judgement
    call, which is what makes the diagnosis reproducible and the grader
    injectable.

    Attributes:
        retrieved: Retrieval ran.
        query_bearing: The turn was asking the corpus something.
        in_corpus: The fact appears somewhere in the corpus text.
        chunk_holds_answer: Some chunk in the index covers the answering span
            **and** carries the fact. See :func:`holds_answer` for why both.
        retrieved_holds_answer: Some *retrieved* chunk does.
        fact_in_context: The fact survived into the assembled prompt.
        fact_in_answer: The fact survived into the answer.
        support: :attr:`Support.share`, or ``1.0`` when the check abstained.
    """

    retrieved: bool = True
    query_bearing: bool = True
    in_corpus: bool = True
    chunk_holds_answer: bool = True
    retrieved_holds_answer: bool = True
    fact_in_context: bool = True
    fact_in_answer: bool = True
    support: float = 1.0


def triage(evidence: Evidence) -> Failure | None:
    """The earliest stage that failed, or ``None`` when nothing did.

    Walks :data:`CATALOGUE` in pipeline order and stops at the first rung whose
    tell is true. **Earliest wins, and that is the whole design.** A boundary
    that cut the span also guarantees no retrieved chunk covers it, so both
    ``boundary-damage`` and ``retrieval-miss`` are true of the same turn --
    reporting the second one sends you to rerank a chunk that does not exist.

    The rungs are also dependent rather than independent: ``fact_in_context``
    means nothing until something was retrieved, and ``support`` means nothing
    until there is an answer. The order encodes those dependencies, which is
    why this is a ladder and not a set of flags.

    The first rung **short-circuits**, and it has to. A greeting a gate
    correctly refused has no fact, so it is not in the corpus, so a ladder that
    merely skipped ``needless-retrieval`` would report ``unanswerable`` -- and
    every "hello" in the log would show up as a coverage gap. Behaving correctly
    is not a failure with a different name.
    """
    if not evidence.query_bearing:
        # Either it retrieved and should not have, or it correctly did not.
        # Nothing below this line applies to a turn that was not a question.
        return BY_ID["needless-retrieval"] if evidence.retrieved else None
    if not evidence.retrieved:
        return BY_ID["gate-miss"]
    if not evidence.in_corpus:
        return BY_ID["unanswerable"]
    if not evidence.chunk_holds_answer:
        return BY_ID["boundary-damage"]
    if not evidence.retrieved_holds_answer:
        return BY_ID["retrieval-miss"]
    if not evidence.fact_in_context:
        return BY_ID["assembly-loss"]
    if not evidence.fact_in_answer:
        return BY_ID["dilution"]
    if evidence.support < SUPPORT_FLOOR:
        return BY_ID["ungrounded"]
    return None


def evidence_for(
    answer: Answer,
    case: EvalCase,
    *,
    fact: str,
    chunks: Sequence[Chunk],
    corpus_text: str,
    min_overlap: float = 0.5,
    hits: Sequence[Hit] | None = None,
    query_bearing_fn: Callable[[str], bool] = query_bearing,
) -> Evidence:
    """Assemble the flags for one turn. Every fact arrives as an argument.

    Args:
        answer: The turn to diagnose.
        case: The question's gold span.
        fact: The single figure, name or term the answer must carry.
        chunks: Everything in the index -- needed to tell a chunking failure
            from a retrieval one.
        corpus_text: The corpus as one string, so ``in_corpus`` is a fact about
            the documents rather than about the chunker.
        min_overlap: Share of the gold span a chunk must cover to count.
        hits: The retrieved ranking, when it is wanted separately from the
            passages that survived assembly. Defaults to the passages, which
            makes ``assembly-loss`` unreachable -- pass the ranking to see it.
        query_bearing_fn: The gate under test.
    """
    retrieved_chunks = (
        [hit.chunk for hit in hits]
        if hits is not None
        else [passage.chunk for passage in answer.context.passages]
    )
    check = supported(answer.text, answer.context.text)
    return Evidence(
        retrieved=answer.retrieved,
        query_bearing=query_bearing_fn(answer.question),
        in_corpus=fact_in(corpus_text, fact),
        chunk_holds_answer=any_holds_answer(chunks, case, fact, min_overlap),
        retrieved_holds_answer=any_holds_answer(retrieved_chunks, case, fact, min_overlap),
        fact_in_context=fact_in(answer.context.text, fact),
        fact_in_answer=fact_in(answer.text, fact),
        support=1.0 if check.abstained else check.share,
    )


@dataclass(frozen=True, slots=True)
class Tally:
    """How a run of probes distributed across the catalogue.

    Attributes:
        counts: Failure id to count, including ``"none"`` for the turns that
            worked.
        total: Probes run.
    """

    counts: dict[str, int]
    total: int

    @property
    def correct(self) -> int:
        return self.counts.get("none", 0)

    @property
    def accuracy(self) -> float:
        return round(self.correct / self.total, 4) if self.total else 0.0

    def table(self) -> str:
        """The catalogue with this run's counts beside it, in pipeline order."""
        rows = [f"{'stage':<17} {'failure':<19} {'n':>3}"]
        for failure in CATALOGUE:
            count = self.counts.get(failure.id, 0)
            rows.append(f"{failure.stage:<17} {failure.id:<19} {count:>3}")
        rows.append(f"{'—':<17} {'answered':<19} {self.correct:>3}")
        return "\n".join(rows)


def tally(diagnoses: Sequence[Failure | None]) -> Tally:
    """Count a run's diagnoses, keeping the zeros so the table stays the catalogue."""
    counts: dict[str, int] = {failure.id: 0 for failure in CATALOGUE}
    counts["none"] = 0
    for diagnosis in diagnoses:
        counts["none" if diagnosis is None else diagnosis.id] += 1
    return Tally(counts=counts, total=len(diagnoses))


__all__ = [
    "BY_ID",
    "CATALOGUE",
    "DEFAULT_BUDGET_CHARS",
    "DEFAULT_TOP_K",
    "GROUNDED_SYSTEM",
    "STAGES",
    "SUPPORT_FLOOR",
    "Answer",
    "Context",
    "Evidence",
    "ExtractiveReader",
    "Failure",
    "ModelReader",
    "NaiveRag",
    "Passage",
    "Reader",
    "Support",
    "Tally",
    "any_holds_answer",
    "assemble",
    "content_words",
    "context_covers",
    "evidence_for",
    "fact_in",
    "holds_answer",
    "names_in",
    "normalise_fact",
    "query_bearing",
    "signal_share",
    "split_sentences",
    "supported",
    "tally",
    "triage",
]
