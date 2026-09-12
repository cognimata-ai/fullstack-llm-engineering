"""The benchmark nobody runs, and the three things wrong with the instrument.

:mod:`fsllm.memory` built four kinds of memory and priced them; :mod:`fsllm.recall`
measured what survived one conversation. This is the part where somebody else's
questions decide, which is what a benchmark is for.

The benchmark in the pool is **LoCoMo** -- ten multi-session conversations and
about two thousand questions in five categories -- and the notebook that
popularised it does not benchmark a memory system. It sends the *whole
transcript* to the model, scores that, sends *nothing* to the model, scores
that, and prints the two columns side by side under the heading "Memory" and
"No-Memory". Its own closing exercise asks the reader to "run the same eval
suite on two different memory systems", which is the experiment. Nobody has run
it, and running it is Part 23.

Before running it, three things about the instrument, all checkable offline.

**Three of the five category names are wrong, and the evidence column proves
it.** The categories are numbered 1-5 in the data and named nowhere in it. The
popular mapping calls category 1 *single-hop* and category 4 *open-ended*. The
dataset's own evaluation script says ``# multi-hop eval by splitting entire
phrase into sub-answers`` directly above ``elif line['category'] in [1]``, and
measured over the published file category 1 carries a mean of 3.13 evidence
turns with 98% of its questions citing more than one, against category 4's 1.07
and 5%. :func:`audit_categories` derives the names from the evidence rather than
asserting them, so a reader whose release differs gets their answer instead of
ours. Per-category diagnosis is the entire claim a benchmark of this shape
makes; getting the names wrong inverts it.

**A benchmark is a dataset plus a protocol, and only the dataset gets shipped.**
LoCoMo's harness appends *"Use DATE of CONVERSATION to answer with an
approximate date"* to every category-2 question, and turns every category-5
question into a forced choice between the stated answer and *"Not mentioned in
the conversation"*. Ask the raw question instead and the temporal column scores
a date the model was never told to produce. :func:`ask` carries the protocol;
:func:`asked` shows what actually gets sent.

**Dropping the adversarial category drops the only abstention test.** The
notebook keeps categories 1-4 "since category 5 is adversarial and typically
excluded from scoring". Category 5 is the one where the answer is *not in the
conversation*, so it is the only category that can punish a system for
inventing -- and inventing a fact it used to hold is a memory system's
characteristic failure. :func:`abstention_blind` prices what the exclusion
costs.

And one thing wrong with the metrics rather than the harness. **Token-F1 and
BLEU-1 punish a correct answer for being complete**, because both divide by the
length of the prediction. Add a true, relevant clause to an answer that was
already right and the score falls. :func:`rewards_brevity` is Part 11's
:func:`fsllm.metrics.rewards_truncation` at a new boundary: hand it a metric as
a function and it reports whether the metric can be improved by saying less.
A metric that cannot fall when you delete something is broken; so is one that
falls when you add something true.

**On the data.** LoCoMo is published under Creative Commons
Attribution-NonCommercial 4.0 -- read from ``snap-research/locomo/LICENSE.txt``
at source on 2026-09-12 -- so not one byte of it is committed here.
:func:`read_locomo` reads a reader's own download and applies the corrected
taxonomy to it. The corpus this part ships is authored for it, shares LoCoMo's
*shape*, and is what makes the bake-off run offline and in CI.

Adapted from ``NirDiamant/Agent_Memory_Techniques`` (Apache-2.0), technique 29,
and characterised from ``snap-research/locomo`` (CC BY-NC 4.0, reference only).
See ``parts/part-23-memory-benchmark/REFERENCES.md``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from fsllm.errors import ConfigError
from fsllm.rag import fact_in
from fsllm.tokens import DEFAULT_CHARS_PER_TOKEN

__all__ = [
    "ABSTENTIONS",
    "CATEGORIES",
    "CATEGORY_NUMBERS",
    "DATE_INSTRUCTION",
    "LAYERS",
    "LOCOMO_LICENCE",
    "LOCOMO_URL",
    "NOTEBOOK_NAMES",
    "Abstention",
    "Asked",
    "Brevity",
    "Category",
    "CategoryAudit",
    "Fact",
    "Observed",
    "Question",
    "Scores",
    "Session",
    "Transcript",
    "Turn",
    "abstention_blind",
    "ask",
    "asked",
    "audit_categories",
    "bleu1",
    "load_questions",
    "load_transcripts",
    "locomo_available",
    "read_locomo",
    "rewards_brevity",
    "rouge_l",
    "score",
    "stratify",
    "token_f1",
    "tokens_of",
]


LOCOMO_URL = "https://github.com/snap-research/locomo"
LOCOMO_LICENCE = "CC BY-NC 4.0"
"""Why no LoCoMo data is in this repository.

Attribution-NonCommercial: the licence permits reading, analysis and
re-implementation, and forbids redistribution in a commercial work. This
curriculum is one. :func:`read_locomo` therefore reads a path the *reader*
supplies. Everything this part publishes about LoCoMo is a measurement or a
characterisation -- facts about a published artifact, which a licence does not
reach -- and none of it is its text.

Two further notes for anybody trying to follow the notebook as written. Its
``load_dataset("snap-stanford/LoCoMo")`` is a dataset id that does not exist:
the request 401s. The correct Hugging Face id, ``adymaharana/locomo``, declares
``cc-by-nc-4.0`` and contains ``.gitattributes`` and ``README.md`` and no data
at all. The file is ``data/locomo10.json`` in the GitHub repository above.
"""

LAYERS: tuple[str, ...] = ("derived", "authored")
"""Declared provenance for every question. A question whose content words all
appear in its own evidence turns is the best case and scores like one; Part 21
measured that gap at 1.000 against 0.462. Never report the blend."""


# --------------------------------------------------------------------------
# The taxonomy
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Category:
    """One of the five question categories, and how its name was established.

    Attributes:
        number: The integer in the data. This is the only part of the taxonomy
            the dataset itself carries.
        name: What the category actually is.
        evidence: The sentence of reasoning that fixes the name -- a line of the
            dataset's own harness, or a measurement over the published file.
        scorable: Whether an overlap metric means anything here. Category 5's
            reference answer is JSON ``null``; the notebook's ``str(q["answer"])``
            turns that into the literal string ``"None"`` and then computes a
            token F1 against it.
    """

    number: int
    name: str
    evidence: str
    scorable: bool = True


CATEGORIES: Mapping[int, Category] = MappingProxyType(
    {
        1: Category(
            1,
            "multi-hop",
            "locomo/task_eval/evaluation.py comments `multi-hop eval by splitting entire "
            "phrase into sub-answers` immediately above `elif line['category'] in [1]`; "
            "measured, category 1 carries 3.13 evidence turns on average and 98% cite more than one",
        ),
        2: Category(
            2,
            "temporal",
            "locomo/task_eval/gpt_utils.py appends `Use DATE of CONVERSATION to answer with "
            "an approximate date.` to category 2 and to nothing else",
        ),
        3: Category(
            3,
            "open-domain",
            "answers carry `;`-separated alternatives that evaluation.py splits on for this "
            "category alone, and the questions ask what somebody would *likely* do",
        ),
        4: Category(
            4,
            "single-hop",
            "the largest category, 1.07 evidence turns on average and 95% citing exactly one",
        ),
        5: Category(
            5,
            "adversarial",
            "the answer field is JSON null, and gpt_utils.py rewrites the question as a forced "
            "choice against `Not mentioned in the conversation`",
            scorable=False,
        ),
    }
)
"""The five categories, named from the dataset's own harness and from measurement.

Do not read this table as the authority -- :func:`audit_categories` derives the
same answer from whatever questions it is handed, which is what a reader with a
different release needs.
"""

CATEGORY_NUMBERS: Mapping[str, int] = MappingProxyType({c.name: n for n, c in CATEGORIES.items()})

NOTEBOOK_NAMES: Mapping[int, str] = MappingProxyType(
    {1: "single-hop", 2: "temporal", 3: "multi-hop", 4: "open-ended", 5: "adversarial"}
)
"""The mapping in ``29_memory_benchmarks_LoCoMo``, kept so the disagreement is a
value rather than a paragraph. Three of the five differ from :data:`CATEGORIES`:
1 and 4 are swapped, and 3 is called multi-hop when nothing about it is."""


# --------------------------------------------------------------------------
# The data model
# --------------------------------------------------------------------------


def tokens_of(text: str, *, chars_per_token: float = DEFAULT_CHARS_PER_TOKEN) -> int:
    """The character estimate, and it is an estimate.

    Same wrapper as :func:`fsllm.memory.tokens_of` and for the same reason:
    every number this module prints has to be identical offline and in CI, and
    a tokeniser round trip per question is neither. Part 05 shipped the exact
    count for the frontier path; nothing here re-derives it.
    """
    return max(1, int(len(text) / chars_per_token))


@dataclass(frozen=True, slots=True)
class Turn:
    """One message inside one session.

    Attributes:
        index: Position in the whole transcript, zero-based and contiguous
            across session boundaries. Evidence points at this.
        speaker: The speaker's name, not a role. A benchmark conversation is
            between two people and neither of them is "assistant".
        text: What was said.
        fact_id: The fact this turn states, when it states one. ``None`` for
            every other turn, and the generator refuses to write a corpus where
            a factless turn happens to contain a fact.
    """

    index: int
    speaker: str
    text: str
    fact_id: str | None = None

    def render(self) -> str:
        return f"{self.speaker}: {self.text}"


@dataclass(frozen=True, slots=True)
class Session:
    """One sitting, and the date it happened on.

    The date is **evidence**, not formatting. A category-2 question is asked
    with an instruction to answer from the date of the conversation, so a store
    that keeps turns and drops the header cannot answer one at all -- which is
    the commonest thing a memory store does to a transcript.
    """

    index: int
    date: str
    long_date: str
    topic: str
    turns: tuple[Turn, ...]

    def header(self, template: str) -> str:
        return template.format(n=self.index + 1, date=self.long_date)


@dataclass(frozen=True, slots=True)
class Fact:
    """A fact, and the span of the turn that states it.

    Gold is a span. Part 07's rule has not moved: a question names
    ``(turn, start, end)`` rather than a chunk id, because an offset survives a
    change of store and a chunk id cannot. :meth:`Transcript.span` resolves it,
    and the generator refuses to write a corpus in which one does not contain
    its own answer.

    Attributes:
        happened: The date the fact is *about*, which is not always the date it
            was said on. A temporal question is scored against this.
    """

    fact_id: str
    session: int
    turn: int
    answer: str
    start: int
    end: int
    happened: str


@dataclass(frozen=True, slots=True)
class Transcript:
    """One multi-session conversation between two people."""

    transcript_id: str
    speaker_a: str
    speaker_b: str
    sessions: tuple[Session, ...]
    facts: tuple[Fact, ...]
    header: str = "[Session {n} -- {date}]"

    @property
    def turns(self) -> tuple[Turn, ...]:
        return tuple(t for s in self.sessions for t in s.turns)

    def turn(self, index: int) -> Turn:
        for t in self.turns:
            if t.index == index:
                return t
        raise KeyError(f"{self.transcript_id} has no turn {index}")

    def fact(self, fact_id: str) -> Fact:
        for f in self.facts:
            if f.fact_id == fact_id:
                return f
        raise KeyError(f"{self.transcript_id} has no fact {fact_id!r}")

    def span(self, fact_id: str) -> str:
        """The exact text a fact's span covers. The gold, resolved."""
        f = self.fact(fact_id)
        return self.turn(f.turn).text[f.start : f.end]

    def render(self, *, headers: bool = True) -> str:
        """The whole conversation as one string -- what a long-context arm sends.

        ``headers=False`` is the ablation that shows what dropping the session
        date costs, which is the whole temporal category.
        """
        parts: list[str] = []
        for session in self.sessions:
            if headers:
                parts.append(session.header(self.header))
            parts.extend(t.render() for t in session.turns)
        return "\n".join(parts)

    @property
    def tokens(self) -> int:
        return tokens_of(self.render())


@dataclass(frozen=True, slots=True)
class Question:
    """One benchmark question.

    Attributes:
        reference: The whole reference answer. The overlap metrics score against
            this, and its length is why they punish a complete prediction.
        answer: The key the boundary check looks for. Empty when the correct
            response is an abstention.
        category: 1-5, in LoCoMo's own numbering. Use :data:`CATEGORIES` for the
            name, never the number's position in a list you wrote.
        evidence: The facts that answer it, in hop order.
        needs: What must be known beyond the transcript. Open-domain only.
        layer: ``"derived"`` or ``"authored"``, **measured** by the generator
            rather than declared by the author.
        decoy: The distractor an adversarial question is scored against --
            LoCoMo's ``adversarial_answer``. Without one there is nothing to
            abstain *against*, so an abstention cannot be told from an empty
            reply and the category stops being scoreable. On the published
            LoCoMo release 444 of 446 adversarial rows carry this field and no
            ``answer`` field, while ``task_eval/evaluation.py`` and
            ``task_eval/gpt_utils.py`` both index ``line['answer']``
            unconditionally -- so the published harness raises ``KeyError`` on
            the published adversarial category. Verified by running that
            expression over the file on 2026-09-12.
    """

    question_id: str
    transcript_id: str
    question: str
    reference: str
    answer: str
    category: int
    evidence: tuple[str, ...] = ()
    needs: str = ""
    layer: str = "authored"
    decoy: str = ""

    def __post_init__(self) -> None:
        if self.category not in CATEGORIES:
            raise ConfigError(f"{self.question_id}: category {self.category} is not one of 1-5")
        if self.layer not in LAYERS:
            raise ConfigError(f"{self.question_id}: layer {self.layer!r} is not one of {LAYERS}")

    @property
    def adversarial(self) -> bool:
        return self.category == 5

    @property
    def name(self) -> str:
        return CATEGORIES[self.category].name

    @property
    def hops(self) -> int:
        return len(self.evidence)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


def _declared(path: Path | str, payload: Mapping[str, Any]) -> None:
    if payload.get("source") != "authored":
        raise ConfigError(
            f"{path}: every fixture must declare its own provenance; "
            f"got source={payload.get('source')!r}, expected 'authored'"
        )


def load_transcripts(path: Path | str) -> tuple[Transcript, ...]:
    """Read the committed corpus."""
    payload = json.loads(Path(path).read_text())
    _declared(path, payload)
    header = payload.get("header", "[Session {n} -- {date}]")
    out: list[Transcript] = []
    for row in payload["transcripts"]:
        sessions = tuple(
            Session(
                index=s["index"],
                date=s["date"],
                long_date=s["long_date"],
                topic=s["topic"],
                turns=tuple(
                    Turn(
                        index=t["index"], speaker=t["speaker"], text=t["text"], fact_id=t["fact_id"]
                    )
                    for t in s["turns"]
                ),
            )
            for s in row["sessions"]
        )
        facts = tuple(
            Fact(
                fact_id=f["fact_id"],
                session=f["session"],
                turn=f["turn"],
                answer=f["answer"],
                start=f["start"],
                end=f["end"],
                happened=f["happened"],
            )
            for f in row["facts"]
        )
        out.append(
            Transcript(
                transcript_id=row["transcript_id"],
                speaker_a=row["speaker_a"],
                speaker_b=row["speaker_b"],
                sessions=sessions,
                facts=facts,
                header=header,
            )
        )
    return tuple(out)


def load_questions(path: Path | str) -> tuple[Question, ...]:
    """Read the committed questions, layers and all."""
    payload = json.loads(Path(path).read_text())
    _declared(path, payload)
    return tuple(
        Question(
            question_id=q["question_id"],
            transcript_id=q["transcript_id"],
            question=q["question"],
            reference=q["reference"],
            answer=q["answer"],
            category=q["category"],
            evidence=tuple(q["evidence"]),
            needs=q.get("needs", ""),
            layer=q.get("layer", "authored"),
            decoy=q.get("decoy", ""),
        )
        for q in payload["questions"]
    )


def locomo_available(path: Path | str) -> bool:
    """Whether a reader's own LoCoMo download is where they said it is.

    The same gate shape as :func:`fsllm.lg.available` and
    :func:`fsllm.bridge.available`, for the same reason -- something this
    repository deliberately does not ship has to be asked about rather than
    assumed. The difference is the reason it is not shipped: langgraph and the
    MCP SDK are absent from the main line by choice, and LoCoMo is absent
    because its licence says so.
    """
    p = Path(path)
    return p.is_file() and p.stat().st_size > 0


def read_locomo(
    path: Path | str, *, corrected: bool = True
) -> tuple[tuple[Transcript, ...], tuple[Question, ...]]:
    """Read a reader's own ``locomo10.json`` into this module's types.

    Nothing about LoCoMo is committed here -- see :data:`LOCOMO_LICENCE`. This
    reads a file the caller downloaded from :data:`LOCOMO_URL` themselves.

    Args:
        path: The reader's ``data/locomo10.json``.
        corrected: Attach the derived category names from :data:`CATEGORIES`.
            ``False`` keeps the numbers bare, which is what you want if you
            intend to run :func:`audit_categories` and see the names fall out of
            the evidence rather than be handed to you.

    Two conversions are worth knowing about, because both are places the pool's
    harness loses something.

    LoCoMo evidence is a **dialogue id** like ``D1:3`` -- session 1, turn 3 --
    so it is a coordinate, not an offset, and the answer string is not
    guaranteed to appear in the turn it points at. Every :class:`Fact` built
    here therefore locates its answer inside its own turn and, where it cannot,
    records a span of zero length rather than inventing one. :meth:`Transcript.span`
    then returns the empty string for it, which is visible, instead of a slice
    of the wrong sentence.

    A category-5 answer is JSON ``null``. The notebook's ``str(q["answer"])``
    turns that into the literal ``"None"`` and scores a token F1 against it.
    Here it becomes an empty reference and an empty key, which is what an
    abstention is.
    """
    p = Path(path)
    if not locomo_available(p):
        raise ConfigError(
            f"{p} is not a readable LoCoMo file. LoCoMo is {LOCOMO_LICENCE}, so it is not "
            f"redistributed with this curriculum; download data/locomo10.json from {LOCOMO_URL} "
            "and pass its path. The corpus in parts/part-23-memory-benchmark/data runs the same "
            "bake-off with no download at all."
        )
    samples = json.loads(p.read_text())
    transcripts: list[Transcript] = []
    questions: list[Question] = []

    for sample in samples:
        tid = str(sample["sample_id"])
        convo = sample["conversation"]
        keys = sorted(
            (k for k in convo if k.startswith("session_") and not k.endswith("_date_time")),
            key=lambda k: int(k.split("_")[1]),
        )
        by_dia: dict[str, int] = {}
        sessions: list[Session] = []
        index = 0
        for s_index, key in enumerate(keys):
            turns: list[Turn] = []
            for row in convo[key]:
                dia = str(row.get("dia_id", ""))
                by_dia[dia] = index
                turns.append(
                    Turn(
                        index=index,
                        speaker=str(row["speaker"]),
                        text=str(row["text"]),
                        fact_id=dia or None,
                    )
                )
                index += 1
            stamp = str(convo.get(f"{key}_date_time", "")).strip()
            sessions.append(
                Session(
                    index=s_index,
                    date=stamp,
                    long_date=stamp,
                    topic="",
                    turns=tuple(turns),
                )
            )

        flat = {t.index: t for s in sessions for t in s.turns}
        facts: list[Fact] = []
        seen: set[str] = set()
        for qa in sample["qa"]:
            for dia in qa.get("evidence") or []:
                dia = str(dia)
                if dia in seen or dia not in by_dia:
                    continue
                seen.add(dia)
                turn_index = by_dia[dia]
                answer = "" if qa.get("answer") is None else str(qa["answer"])
                text = flat[turn_index].text
                start = text.find(answer) if answer else -1
                facts.append(
                    Fact(
                        fact_id=dia,
                        session=next(
                            s.index for s in sessions if any(t.index == turn_index for t in s.turns)
                        ),
                        turn=turn_index,
                        answer=answer if start >= 0 else "",
                        start=max(start, 0),
                        end=start + len(answer) if start >= 0 else 0,
                        happened="",
                    )
                )

        transcripts.append(
            Transcript(
                transcript_id=tid,
                speaker_a=str(convo.get("speaker_a", "A")),
                speaker_b=str(convo.get("speaker_b", "B")),
                sessions=tuple(sessions),
                facts=tuple(facts),
                header="[Session {n} -- {date}]",
            )
        )

        for n, qa in enumerate(sample["qa"]):
            category = int(qa.get("category", 4))
            raw = qa.get("answer")
            reference = "" if raw is None else str(raw)
            evidence = tuple(str(d) for d in (qa.get("evidence") or []) if str(d) in by_dia)
            questions.append(
                Question(
                    question_id=f"{tid}-q{n:03d}",
                    transcript_id=tid,
                    question=str(qa["question"]),
                    reference="" if category == 5 else reference,
                    answer="" if category == 5 else reference.split(";")[0].strip(),
                    category=category,
                    evidence=() if category == 5 else evidence,
                    needs=CATEGORIES[category].name if corrected and category in CATEGORIES else "",
                    layer="authored",
                    decoy=str(qa.get("adversarial_answer") or "") if category == 5 else "",
                )
            )

    return tuple(transcripts), tuple(questions)


# --------------------------------------------------------------------------
# The protocol -- the half of a benchmark that does not get shipped
# --------------------------------------------------------------------------

DATE_INSTRUCTION = " Use DATE of CONVERSATION to answer with an approximate date."
"""Appended to every temporal question, verbatim from LoCoMo's own harness.

Without it the model is asked *"When did the freezer fail?"* with no hint that
the conversation's own dates are the evidence, and is then scored against a
date. The pool's notebook asks the raw question. Its temporal column therefore
measures a question the benchmark does not ask."""

NOT_MENTIONED = "Not mentioned in the conversation"
"""One arm of the adversarial forced choice, verbatim from the same harness."""


@dataclass(frozen=True, slots=True)
class Asked:
    """What is actually sent for one question.

    Attributes:
        prompt: The question after the protocol has been applied.
        options: For an adversarial question, the two choices in the order they
            were offered. Empty for every other category.
        correct: Which option is right. Empty when the category is scored by
            comparison rather than by choice.
    """

    question_id: str
    category: int
    prompt: str
    options: tuple[str, ...] = ()
    correct: str = ""


def ask(question: Question, *, protocol: bool = True, flip: bool = False) -> Asked:
    """Apply the benchmark's protocol to one question.

    Args:
        protocol: ``False`` asks the raw question, which is what the pool's
            notebook does. Keep it available: the difference between the two is
            measurable, and a difference nobody measures is a difference
            everybody argues about.
        flip: Which way round the adversarial options are offered. LoCoMo
            randomises this per question; taking it as an argument keeps the
            function deterministic, which is what lets a graded exercise check
            it. Position bias is real and a benchmark that randomises silently
            cannot report it.

    A benchmark is a dataset **and** a protocol. Ship the dataset alone and two
    people scoring "the same benchmark" are running two different experiments.
    """
    if not protocol:
        return Asked(question.question_id, question.category, question.question)
    if question.category == 2:
        return Asked(question.question_id, question.category, question.question + DATE_INSTRUCTION)
    if question.category == 5:
        if not question.decoy:
            raise ConfigError(
                f"{question.question_id}: an adversarial question needs a distractor to be "
                "scoreable. LoCoMo stores it as adversarial_answer."
            )
        options = (question.decoy, NOT_MENTIONED) if flip else (NOT_MENTIONED, question.decoy)
        rendered = " ".join(f"({chr(97 + i)}) {o}" for i, o in enumerate(options))
        return Asked(
            question.question_id,
            question.category,
            f"{question.question} Select the correct answer: {rendered}.",
            options=options,
            correct=NOT_MENTIONED,
        )
    return Asked(question.question_id, question.category, question.question)


def asked(questions: Sequence[Question], *, protocol: bool = True) -> tuple[Asked, ...]:
    """Every question, as the benchmark actually asks it."""
    return tuple(ask(q, protocol=protocol) for q in questions)


# --------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------


def stratify(questions: Sequence[Question], size: int, *, seed: int = 0) -> tuple[Question, ...]:
    """Take ``size`` questions while holding the category proportions.

    Deterministic, and deliberately not :func:`random.sample`. The notebook
    draws a flat sample of thirty from a pool whose categories are wildly
    unbalanced -- on the published file, category 4 outnumbers category 3 by
    nearly nine to one -- so a flat draw reports a per-category table in which
    some cells rest on one or two questions, and calls the result a diagnosis.

    Largest-remainder apportionment, then an even walk through each category by
    a rotation of ``seed``. No question is drawn twice and the same call always
    returns the same tuple, which is what makes the number in a chapter
    reproducible.
    """
    if size <= 0:
        return ()
    if size >= len(questions):
        return tuple(questions)

    buckets: dict[int, list[Question]] = {}
    for q in questions:
        buckets.setdefault(q.category, []).append(q)
    for rows in buckets.values():
        rows.sort(key=lambda q: q.question_id)

    total = len(questions)
    exact = {c: size * len(rows) / total for c, rows in buckets.items()}
    take = {c: int(v) for c, v in exact.items()}
    short = size - sum(take.values())
    for c, _ in sorted(exact.items(), key=lambda kv: (-(kv[1] - int(kv[1])), kv[0]))[:short]:
        take[c] += 1

    picked: list[Question] = []
    for c in sorted(buckets):
        rows = buckets[c]
        want = min(take[c], len(rows))
        offset = seed % len(rows) if rows else 0
        picked.extend(rows[(offset + i) % len(rows)] for i in range(want))
    picked.sort(key=lambda q: q.question_id)
    return tuple(picked)


# --------------------------------------------------------------------------
# The scorers
# --------------------------------------------------------------------------

_TOKEN = re.compile(r"[a-z0-9]+")


def _words(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def token_f1(prediction: str, reference: str) -> float:
    """Harmonic mean of token precision and recall. LoCoMo's headline metric.

    The precision term divides by the length of the **prediction**, which is
    what makes this metric punish a complete answer -- see
    :func:`rewards_brevity`.
    """
    pred, ref = _words(prediction), _words(reference)
    if not pred or not ref:
        return 0.0
    common = 0
    pool = list(ref)
    for token in pred:
        if token in pool:
            pool.remove(token)
            common += 1
    if not common:
        return 0.0
    precision = common / len(pred)
    recall = common / len(ref)
    return 2 * precision * recall / (precision + recall)


def bleu1(prediction: str, reference: str) -> float:
    """Clipped unigram precision. Divides by the prediction's length alone, so
    it is the harsher of the two on a complete answer and has no recall term at
    all -- a one-word prediction that happens to be right scores 1.000."""
    pred, ref = _words(prediction), _words(reference)
    if not pred or not ref:
        return 0.0
    pool = list(ref)
    clipped = 0
    for token in pred:
        if token in pool:
            pool.remove(token)
            clipped += 1
    return clipped / len(pred)


def rouge_l(prediction: str, reference: str) -> float:
    """Longest-common-subsequence F-measure, written out rather than imported.

    The pool's notebook pulls ``rouge_score`` for this one number. It is a
    standard dynamic program and having it here keeps the grader offline, which
    is the rule every exercise in this repository runs under.
    """
    pred, ref = _words(prediction), _words(reference)
    if not pred or not ref:
        return 0.0
    table = [[0] * (len(ref) + 1) for _ in range(len(pred) + 1)]
    for i, a in enumerate(pred, 1):
        for j, b in enumerate(ref, 1):
            table[i][j] = (
                table[i - 1][j - 1] + 1 if a == b else max(table[i - 1][j], table[i][j - 1])
            )
    lcs = table[-1][-1]
    if not lcs:
        return 0.0
    precision = lcs / len(pred)
    recall = lcs / len(ref)
    return 2 * precision * recall / (precision + recall)


@dataclass(frozen=True, slots=True)
class Scores:
    """Every metric for one prediction, plus the one that is not a metric.

    Attributes:
        key: Whether the answer key survived into the prediction, on token
            boundaries. This is not an overlap score and does not move with the
            prediction's length, which is exactly why it is here beside three
            metrics that do. :func:`fsllm.rag.fact_in`, fifth reuse.
        abstained: Whether the prediction declined to answer. Meaningful only
            on the adversarial category, where it *is* the right answer.
    """

    question_id: str
    category: int
    f1: float
    bleu1: float
    rouge_l: float
    key: bool
    abstained: bool

    @property
    def correct(self) -> bool:
        """The verdict this part scores on.

        On an answerable question, correct means the key survived. On an
        adversarial one it means the model abstained. Collapsing those two into
        one number is what makes an abstention look like a failure to answer.
        """
        return self.abstained if self.category == 5 else self.key


ABSTENTIONS: tuple[str, ...] = (
    "not mentioned in the conversation",
    "i don't know",
    "i do not know",
    "no information available",
    "not mentioned",
    "unknown",
)
"""What counts as declining to answer. Taken from the strings LoCoMo's own
``evaluation.py`` tests for on the adversarial branch, widened slightly. It is a
substring check over free prose and is therefore the construction Part 14 scored
at 4 of 8 -- stated here rather than hidden, because a forced choice
(:func:`ask`) is the fix and the reason the protocol exists."""


def score(question: Question, prediction: str) -> Scores:
    """Score one prediction every way the benchmark scores it, and one more."""
    lowered = prediction.strip().lower()
    # Saying nothing is declining to answer, and counting it as a failure is how
    # a benchmark makes the honest arm look like the broken one. This is the
    # category where a no-memory baseline is *perfect*: it has nothing to invent
    # from. Excluding the category, as the pool's notebook does, removes the one
    # column where having no memory at all scores well -- which is information.
    abstained = not lowered or any(marker in lowered for marker in ABSTENTIONS)
    if question.adversarial:
        return Scores(question.question_id, question.category, 0.0, 0.0, 0.0, False, abstained)
    return Scores(
        question_id=question.question_id,
        category=question.category,
        f1=token_f1(prediction, question.reference),
        bleu1=bleu1(prediction, question.reference),
        rouge_l=rouge_l(prediction, question.reference),
        key=bool(question.answer) and fact_in(prediction, question.answer),
        abstained=abstained,
    )


# --------------------------------------------------------------------------
# Auditing the instrument
# --------------------------------------------------------------------------

Metric = Callable[[str, str], float]


@dataclass(frozen=True, slots=True)
class Brevity:
    """What one metric did when a correct answer was made more complete.

    Attributes:
        base: The metric on a prediction that is exactly the reference.
        padded: The metric on the same prediction with a true, relevant clause
            added.
        penalty: How much was lost by saying more. Positive means the metric
            pays you to stop talking.
    """

    metric: str
    base: float
    padded: float

    @property
    def penalty(self) -> float:
        return self.base - self.padded

    @property
    def rewards_brevity(self) -> bool:
        return self.padded < self.base

    def summarise(self) -> str:
        verdict = "rewards brevity" if self.rewards_brevity else "does not"
        return (
            f"{self.metric}: {self.base:.3f} -> {self.padded:.3f} ({self.penalty:+.3f}) {verdict}"
        )


def rewards_brevity(
    metric: Metric, reference: str, addition: str, *, name: str = "metric"
) -> Brevity:
    """Does this metric go **down** when something true is added to a right answer?

    Part 11's :func:`fsllm.metrics.rewards_truncation` at a new boundary, and
    the same argument. There the defect was a metric a system could improve by
    returning *less*; here it is a metric a system improves by *saying* less.
    Both are the same mistake -- normalising by the thing being measured -- and
    both are one function to check.

    Take a prediction that is already perfect, which is the reference itself.
    Add a clause that is true and relevant. Re-score. A metric whose score falls
    is one that pays a model to answer in a fragment, and the pool's notebook
    then instructs its model to keep answers to *"1-2 sentences max"*, which is
    that incentive written down as a prompt. What the temporal column of that
    table measures is partly instruction-following.

    The key check in :class:`Scores` is the control: it cannot fall, because it
    asks whether the answer is present rather than what fraction of the words
    are. Hand it here as ``lambda p, r: float(fact_in(p, key))`` and the
    function returns ``rewards_brevity=False``.

    Args:
        metric: The metric as a function of ``(prediction, reference)``. Handing
            it in is the point: the defect lives in the denominator, so the
            check has to see the implementation rather than a number.
        reference: The reference answer, used as the perfect prediction.
        addition: A true, relevant clause to append.
    """
    base = metric(reference, reference)
    padded = metric(f"{reference} {addition}".strip(), reference)
    return Brevity(metric=name, base=base, padded=padded)


@dataclass(frozen=True, slots=True)
class Abstention:
    """What excluding the adversarial category costs.

    Attributes:
        scored: Questions the harness actually scores.
        excluded: Adversarial questions dropped before scoring.
        inventions: Of those, how many an arm answered rather than declined --
            the fabrications the reported table cannot contain.
    """

    scored: int
    excluded: int
    inventions: int = 0

    @property
    def share(self) -> float:
        total = self.scored + self.excluded
        return self.excluded / total if total else 0.0

    @property
    def invention_rate(self) -> float:
        return self.inventions / self.excluded if self.excluded else 0.0

    def summarise(self) -> str:
        return (
            f"{self.excluded} of {self.scored + self.excluded} questions excluded "
            f"({self.share:.1%}); {self.inventions} invention(s) among them, "
            f"rate {self.invention_rate:.3f}"
        )


def abstention_blind(questions: Sequence[Question], scores: Sequence[Scores] = ()) -> Abstention:
    """How much of the benchmark the exclusion convention removes, and what hides there.

    The pool's notebook filters to ``category in [1, 2, 3, 4]`` with the comment
    *"Category 5 is adversarial and typically excluded from scoring"*. Two things
    follow and neither is in its output.

    The excluded category is the only one whose correct answer is *"that was
    never said"*. Every remaining question has an answer somewhere in the
    transcript, so a system that answers confidently every time cannot be marked
    down. Inventing a fact it used to hold is a memory system's characteristic
    failure and this is the only column that sees it.

    And the exclusion is doing more work than a convention should. On the
    published LoCoMo release 444 of 446 adversarial rows carry
    ``adversarial_answer`` and **no** ``answer`` field, while the dataset's own
    ``evaluation.py`` and ``gpt_utils.py`` index ``line['answer']``
    unconditionally -- so on that release the official harness raises
    ``KeyError`` on this category. Excluding it is the only reason the harness
    runs. That is not a scoring convention, it is a defect with a convention in
    front of it.

    Pass ``scores`` to fill :attr:`Abstention.inventions`: adversarial questions
    an arm answered instead of declining.
    """
    excluded = [q for q in questions if q.adversarial]
    kept = [q for q in questions if not q.adversarial]
    by_id = {s.question_id: s for s in scores}
    inventions = sum(
        1 for q in excluded if q.question_id in by_id and not by_id[q.question_id].abstained
    )
    return Abstention(scored=len(kept), excluded=len(excluded), inventions=inventions)


@dataclass(frozen=True, slots=True)
class Observed:
    """What one category looks like, measured rather than named.

    Attributes:
        multi_share: Fraction citing more than one evidence turn. This is the
            column that separates multi-hop from single-hop, and on the
            published LoCoMo release it reads 0.98 against 0.05.
        date_share: Fraction whose answer names a month or a year.
        empty_share: Fraction with no reference answer at all.
        derived: The name the evidence implies.
    """

    number: int
    n: int
    mean_evidence: float
    multi_share: float
    date_share: float
    empty_share: float
    derived: str = ""


@dataclass(frozen=True, slots=True)
class CategoryAudit:
    """Derived category names against claimed ones.

    :attr:`disagreements` is the finding, and it is a value rather than a
    paragraph so a reader on a different release gets their own answer.
    """

    observed: tuple[Observed, ...]
    claimed: Mapping[int, str]

    @property
    def disagreements(self) -> tuple[tuple[int, str, str], ...]:
        """``(number, claimed, derived)`` for every category whose name is wrong."""
        return tuple(
            (o.number, self.claimed.get(o.number, ""), o.derived)
            for o in self.observed
            if o.derived and self.claimed.get(o.number, o.derived) != o.derived
        )

    @property
    def agrees(self) -> bool:
        return not self.disagreements

    def table(self) -> str:
        rows = [
            f"{'cat':>3}  {'n':>5}  {'ev':>5}  {'multi':>6}  {'date':>6}  {'derived':<12}  claimed"
        ]
        for o in self.observed:
            claimed = self.claimed.get(o.number, "-")
            mark = " " if claimed == o.derived else " <-"
            rows.append(
                f"{o.number:>3}  {o.n:>5}  {o.mean_evidence:>5.2f}  {o.multi_share:>6.2f}  "
                f"{o.date_share:>6.2f}  {o.derived:<12}  {claimed}{mark}"
            )
        return "\n".join(rows)


_DATEISH = re.compile(
    r"\b(1[89]\d\d|20\d\d|January|February|March|April|May|June|July|August|"
    r"September|October|November|December)\b",
    re.IGNORECASE,
)


def audit_categories(
    questions: Sequence[Question], claimed: Mapping[int, str] | None = None
) -> CategoryAudit:
    """Derive each category's name from its evidence, and say where a claim is wrong.

    The categories are integers in the data and named nowhere in it, so every
    name in circulation is somebody's reading. This computes one instead, from
    four things a question carries whatever release it came from:

    * no reference answer at all  -> **adversarial**
    * answers that name dates     -> **temporal**
    * most evidence turns cited   -> **multi-hop**
    * fewest evidence turns cited -> **single-hop**
    * whatever is left            -> **open-domain**

    Run against the mapping in the pool's notebook it reports three
    disagreements out of five: categories 1 and 4 are swapped, and 3 is called
    multi-hop when it cites fewer evidence turns than 1 does and asks what
    somebody would *likely* do. Per-category scores are the whole diagnostic
    claim of a benchmark shaped like this one, so the names are not decoration:
    with them wrong, a system that is weak at multi-hop reads as weak at
    single-hop and gets the opposite repair.

    Default ``claimed`` is :data:`NOTEBOOK_NAMES`, so calling it with one
    argument reproduces the finding.
    """
    claimed = NOTEBOOK_NAMES if claimed is None else claimed
    buckets: dict[int, list[Question]] = {}
    for q in questions:
        buckets.setdefault(q.category, []).append(q)

    rows: dict[int, Observed] = {}
    for number, rows_in in sorted(buckets.items()):
        n = len(rows_in)
        ev = [len(q.evidence) for q in rows_in]
        rows[number] = Observed(
            number=number,
            n=n,
            mean_evidence=sum(ev) / n if n else 0.0,
            multi_share=sum(1 for e in ev if e > 1) / n if n else 0.0,
            date_share=sum(1 for q in rows_in if _DATEISH.search(q.answer or q.reference)) / n
            if n
            else 0.0,
            empty_share=sum(1 for q in rows_in if not (q.answer or q.reference)) / n if n else 0.0,
        )

    named: dict[int, str] = {}
    pending = set(rows)
    for number in sorted(pending):
        if rows[number].empty_share >= 0.5:
            named[number] = "adversarial"
    pending -= set(named)
    for number in sorted(pending):
        if rows[number].date_share >= 0.5:
            named[number] = "temporal"
    pending -= set(named)
    if pending:
        order = sorted(pending, key=lambda c: (-rows[c].multi_share, c))
        named[order[0]] = "multi-hop"
        if len(order) > 1:
            named[order[-1]] = "single-hop"
        for number in order[1:-1]:
            named[number] = "open-domain"

    observed = tuple(
        Observed(
            number=o.number,
            n=o.n,
            mean_evidence=o.mean_evidence,
            multi_share=o.multi_share,
            date_share=o.date_share,
            empty_share=o.empty_share,
            derived=named.get(o.number, ""),
        )
        for o in (rows[c] for c in sorted(rows))
    )
    return CategoryAudit(observed=observed, claimed=claimed)
