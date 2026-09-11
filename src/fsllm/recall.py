"""What a memory policy actually remembered, and who decided that it did.

:mod:`fsllm.memory` builds the four kinds and prices them. This measures them,
and the measuring has three parts that are usually collapsed into one number.

**The ceiling comes first, and it is arithmetic.**
:func:`fsllm.memory.reach` asks whether a planted fact's answer is in the
request at all. It needs no model. Any measured recall above that ceiling is a
leak -- the reader answered from the question, from the system prompt, or from
knowing the world -- and a recall rate published without its ceiling cannot tell
you which. Part 10's rule, third restatement: an upgrade is worth exactly the
headroom the stage before it left.

**A probe's class is a property of the policy and the budget, so it is measured
rather than inherited.** Part 19's generator refused to write on its first run
because six of Part 12's twelve two-hop questions turned out to be answerable by
one retrieval at ``k=5``. The same trap is wider here: whether a question is
"a memory question" depends entirely on where the fact was planted and how big
the window is. A fact stated at turn 38 is in every policy's window and tests
nothing. :func:`classify` reports the class; :func:`separates` refuses a fixture
on which every arm behaves identically.

**A grader is a classifier -- the eighth.** After a retrieval gate (09), a judge
(11), a router (12), a stop rule (14), a stuck detector (15), a relevance grader
(19) and a catalogue selector (21). Report both error rates on their own
populations, a kappa rather than an accuracy, and constant controls that bracket
it. Both directions cost something and neither is cheap: a **false forget** says
the memory lost a fact it has, which sends you to rebuild a working store; a
**false recall** says it kept one it lost, which is how a memory system ships
with a number nobody can reproduce.

The ceiling to compare a grader against is the one you measured, not 1.000.
:class:`Oracle` here is handed the gold answer and still misses, because
:func:`fsllm.rag.fact_in` is lexical and a lexical check does not read subjects.
Part 11 measured an inter-annotator ceiling of kappa +0.907 and compared to
that; Part 19 measured its oracle at 0.981; this does the same.

The reader is held **fixed and stupid** throughout, which is Part 09's rule.
:class:`fsllm.rag.ExtractiveReader` is offline, deterministic and cannot answer
from a table -- so every difference between two policies measured with it is the
policy's, and none of it moves when a vendor ships a checkpoint.

Nothing here decides which policy to use. Part 23 is the benchmark.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from fsllm.errors import ConfigError
from fsllm.harness import llm_call
from fsllm.memory import (
    BASES,
    LAYERS,
    Bill,
    Conversation,
    Policy,
    replay,
)
from fsllm.rag import ExtractiveReader, fact_in
from fsllm.stats import Agreement, cohen_kappa

__all__ = [
    "ANSWER_LAYERS",
    "AlwaysForgotten",
    "AlwaysRecalled",
    "Answered",
    "AuthoredGrader",
    "Class",
    "GradeCase",
    "Grader",
    "GraderScore",
    "LexicalGrader",
    "MemoryLedger",
    "MemoryRow",
    "ModelGrader",
    "Oracle",
    "Probe",
    "Separation",
    "answer_probe",
    "classify",
    "compare_policies",
    "load_grades",
    "load_probes",
    "score_grader",
    "separates",
]


# --------------------------------------------------------------------------
# The probe
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Probe:
    """One recall question, pinned to one planted fact.

    Attributes:
        probe_id: Stable identifier.
        question: What to ask at the end of the conversation.
        fact_id: The planted fact it is asking about.
        answer: The token the answer must contain, on token boundaries.
        layer: ``"derived"`` -- the question reuses the planting turn's own
            vocabulary, which is the best case -- or ``"authored"``, phrased the
            way a person would ask it. **Never report the blend.** Part 13 wrote
            that rule down and Part 21 measured the gap at 1.000 against 0.462.
    """

    probe_id: str
    question: str
    fact_id: str
    answer: str
    layer: str

    def __post_init__(self) -> None:
        if self.layer not in LAYERS:
            raise ConfigError(f"probe {self.probe_id} declares layer {self.layer!r}")


def load_probes(path: Path | str) -> tuple[Probe, ...]:
    """Read a probe set, refusing one whose rows do not declare a layer.

    Same refusal as :func:`fsllm.rewrite.load_rewrites` and
    :func:`fsllm.memory.load_conversation`: a file that does not say where its
    rows came from will be read as a measurement when half of it is an
    authoring choice.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = payload["probes"] if isinstance(payload, dict) else payload
    probes = tuple(
        Probe(
            probe_id=str(row["probe_id"]),
            question=str(row["question"]),
            fact_id=str(row["fact_id"]),
            answer=str(row["answer"]),
            layer=str(row["layer"]),
        )
        for row in rows
    )
    if not probes:
        raise ConfigError(f"{path} holds no probes")
    present = {p.layer for p in probes}
    if not present <= set(LAYERS):
        raise ConfigError(f"{path} declares unknown layers {present - set(LAYERS)}")
    return probes


# --------------------------------------------------------------------------
# A probe's class is measured, not asserted
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Class:
    """Whether a probe's answer reached the model, under one policy.

    Attributes:
        probe_id: Which probe.
        policy: Which policy.
        in_context: The answer token is in the assembled request.
        via: How the request would have carried it -- ``"verbatim"``,
            ``"summary"``, ``"retrieved"`` or ``"absent"``.
    """

    probe_id: str
    policy: str
    in_context: bool
    via: str


def classify(
    probes: Sequence[Probe],
    policy: Policy,
    conversation: Conversation,
) -> tuple[Class, ...]:
    """Which probes this policy could answer at all. One replay per probe.

    A replay per probe rather than one replay reused, because a retrieving
    policy assembles a **different request for every question** -- that is what
    makes its prefix unstable, and reusing one request would hide exactly the
    property being measured.
    """
    out: list[Class] = []
    for probe in probes:
        trace = replay(policy, conversation, probe=probe.question)
        assert trace.final is not None
        rendered = trace.final.context()
        out.append(
            Class(
                probe_id=probe.probe_id,
                policy=trace.policy,
                in_context=fact_in(rendered, probe.answer),
                via=trace.final.via,
            )
        )
    return tuple(out)


@dataclass(frozen=True, slots=True)
class Separation:
    """Whether a fixture can tell two policies apart at all.

    Attributes:
        policies: The arms compared.
        reachable: Per policy, the probes whose answer reached the request.
        identical: Policies whose reachable sets are the same as another's.
    """

    policies: tuple[str, ...]
    reachable: Mapping[str, tuple[str, ...]]
    identical: tuple[tuple[str, str], ...]

    @property
    def separates(self) -> bool:
        return len(self.identical) == 0

    def summarise(self) -> str:
        if self.separates:
            return f"{len(self.policies)} policies, all distinguishable on this fixture"
        pairs = ", ".join(f"{a}={b}" for a, b in self.identical)
        return f"fixture does not separate: {pairs}"


def separates(
    policies: Sequence[Policy],
    conversation: Conversation,
    probes: Sequence[Probe],
) -> Separation:
    """Refuse a fixture on which every arm behaves the same.

    Part 09's rule: a failure demonstrated on a toy corpus is a property of the
    corpus size. If a conversation's facts are all stated in its last six turns,
    every policy in this module reaches every one of them and the whole
    comparison reads 1.000 across the board -- a clean-looking result produced
    entirely by where the facts were put.
    """
    table: dict[str, tuple[str, ...]] = {}
    names: list[str] = []
    for policy in policies:
        rows = classify(probes, policy, conversation)
        name = rows[0].policy if rows else policy.name
        names.append(name)
        table[name] = tuple(sorted(r.probe_id for r in rows if r.in_context))
    same: list[tuple[str, str]] = []
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            if table[left] == table[right]:
                same.append((left, right))
    return Separation(policies=tuple(names), reachable=table, identical=tuple(same))


# --------------------------------------------------------------------------
# Answering a probe, with the reader held fixed
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Answered:
    """One probe, answered under one policy.

    Attributes:
        probe_id: Which probe.
        policy: Which policy.
        answer: What the reader returned.
        in_context: Whether the answer token was available to it at all. The
            ceiling for this single probe, and the column that separates a
            memory failure from a reader failure.
        prompt_tokens: What the request cost.
    """

    probe_id: str
    policy: str
    answer: str
    in_context: bool
    prompt_tokens: int


def answer_probe(
    policy: Policy,
    conversation: Conversation,
    probe: Probe,
    *,
    reader: ExtractiveReader | None = None,
) -> Answered:
    """Replay, ask, and read -- with a reader that cannot think.

    :class:`fsllm.rag.ExtractiveReader` returns the context sentence sharing the
    most content words with the question. It is offline, deterministic, and it
    has two limits stated in its own docstring: it cannot answer from a table,
    and it is verbatim so it can never be ungrounded. Both are acceptable here
    because the same reader faces every arm, so no difference between arms is
    the reader's.
    """
    engine = reader or ExtractiveReader()
    trace = replay(policy, conversation, probe=probe.question)
    assert trace.final is not None
    context = trace.final.context()
    return Answered(
        probe_id=probe.probe_id,
        policy=trace.policy,
        answer=engine.read(probe.question, context),
        in_context=fact_in(context, probe.answer),
        prompt_tokens=trace.sent[-1].prompt_tokens if trace.sent else 0,
    )


# --------------------------------------------------------------------------
# The grader, and it is a classifier -- the eighth
# --------------------------------------------------------------------------


_STOP = frozenset(
    [
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "be",
        "of",
        "to",
        "in",
        "on",
        "at",
        "for",
        "and",
        "or",
        "but",
        "it",
        "its",
        "that",
        "this",
        "you",
        "your",
        "i",
        "we",
        "they",
        "there",
        "has",
        "have",
        "had",
        "not",
        "no",
        "do",
        "does",
        "did",
        "from",
        "with",
        "as",
        "by",
    ]
)


def _content(text: str) -> frozenset[str]:
    """Content words, lowercased and stripped of punctuation."""
    return frozenset(
        word
        for raw in text.lower().split()
        if (word := raw.strip(".,:;!?\"'()-")) and word not in _STOP and len(word) > 1
    )


@runtime_checkable
class Grader(Protocol):
    """Decides whether an answer shows the memory kept the fact.

    ``name`` is a property, not an attribute, because a ``Protocol`` member
    written ``name: str`` requires a settable one and every frozen grader below
    would fail the check at its call site while this module type-checked clean.
    """

    @property
    def name(self) -> str: ...

    def remembered(self, probe: Probe, answer: str) -> bool: ...


@dataclass(frozen=True, slots=True)
class LexicalGrader:
    """The answer contains the fact's token, on token boundaries.

    Free, deterministic, runs in CI, and it is what the audited memory notebooks
    reach for when they check a demo. Its two failures are opposite and both
    real: it says *remembered* when the answer contains the right number about
    the wrong thing, and it says *forgotten* when the answer paraphrases.
    """

    @property
    def name(self) -> str:
        return "lexical"

    def remembered(self, probe: Probe, answer: str) -> bool:
        return fact_in(answer, probe.answer)


@dataclass(frozen=True, slots=True)
class AlwaysRecalled:
    """Says every answer remembered. One of the two constants.

    A memory system reported at 0.9 on a set where nine probes in ten are
    reachable has done exactly this and nobody has checked. Its kappa is zero by
    construction, which is why kappa is the column and accuracy is not.
    """

    @property
    def name(self) -> str:
        return "always-recalled"

    def remembered(self, probe: Probe, answer: str) -> bool:
        return True


@dataclass(frozen=True, slots=True)
class AlwaysForgotten:
    """The other constant. Brackets the table from below."""

    @property
    def name(self) -> str:
        return "always-forgotten"

    def remembered(self, probe: Probe, answer: str) -> bool:
        return False


@dataclass(frozen=True, slots=True)
class Oracle:
    """The best a lexical check can do, and it is not 1.000.

    Handed each fact's planted statement, so it knows what the right answer
    talks about as well as what it says. It then requires the answer to carry
    both the fact's token **and** a content word from the statement's subject,
    which is the check that separates *"BS-4419"* answered about the right
    supplier from the same string answered about a different one.

    It is still lexical, so it still misses a paraphrase. Publishing it is the
    point: Part 11 compared a judge against two readings of one rubric agreeing
    at kappa +0.907 rather than against perfection, and Part 19's oracle grader
    scored 0.981 for the same reason. **A grader reported at 0.98 against a
    ceiling nobody measured was tuned on the labels.**
    """

    statements: Mapping[str, str]
    overlap: float = 0.5

    @property
    def name(self) -> str:
        return "oracle"

    def remembered(self, probe: Probe, answer: str) -> bool:
        if not fact_in(answer, probe.answer):
            return False
        words = _content(self.statements.get(probe.fact_id, ""))
        if not words:
            return True
        present = _content(answer)
        return len(words & present) / len(words) >= self.overlap


@dataclass(slots=True)
class AuthoredGrader:
    """A recorded second reading of the same probes. Replayed, not re-derived.

    A person reading each answer once is the second annotator, and the gap
    between two such readings is the ceiling every automatic grader is really
    competing against. Raises on a case it has never seen, rather than falling
    back to a guess.
    """

    verdicts: Mapping[tuple[str, str], bool]

    @property
    def name(self) -> str:
        return "authored"

    def remembered(self, probe: Probe, answer: str) -> bool:
        key = (probe.probe_id, answer.strip())
        if key not in self.verdicts:
            raise KeyError(
                f"no authored verdict for probe {probe.probe_id} on this answer; "
                f"regenerate the fixture rather than guessing"
            )
        return self.verdicts[key]


@dataclass(slots=True)
class ModelGrader:
    """Asks a model. Deliberately in no reported table in this part.

    It is here because a production memory system will be graded this way and
    the reader should see what it costs: one call per probe per arm, on the read
    path, every time the set is rescored. Its verdict is a classifier like every
    other one here and gets scored the same way before anybody quotes it.
    """

    system: str = "Answer YES if the reply states the fact, NO otherwise. One word."
    path: str | None = None
    calls: int = 0

    @property
    def name(self) -> str:
        return "model"

    def remembered(self, probe: Probe, answer: str) -> bool:
        self.calls += 1
        prompt = f"Fact asked for: {probe.question}\nExpected: {probe.answer}\nReply: {answer}"
        reply = llm_call(prompt, system=self.system, path=self.path).text.strip().upper()
        return reply.startswith("YES")


ANSWER_LAYERS: tuple[str, ...] = ("verbatim", "paraphrase")
"""How a graded answer was produced, which is a different axis from how its
probe was phrased.

``verbatim`` answers came out of :class:`fsllm.rag.ExtractiveReader`, which
returns a sentence from the context unchanged. ``paraphrase`` answers are
authored to look like a model's reply. A grader's error rates are completely
different on the two, and the first layer is the one every memory tutorial's
demo is made of -- so a grader validated there is not validated."""


@dataclass(frozen=True, slots=True)
class GradeCase:
    """One labelled (probe, answer) pair.

    Attributes:
        probe_id: Which probe.
        answer: What some arm returned, or an authored reply.
        remembered: The label. What a person says about this answer: does it
            state the fact the probe asked for?
        layer: One of :data:`ANSWER_LAYERS`. Kept so the two are never averaged
            into one rate.
    """

    probe_id: str
    answer: str
    remembered: bool
    layer: str

    def __post_init__(self) -> None:
        if self.layer not in ANSWER_LAYERS:
            raise ConfigError(
                f"grade case {self.probe_id} declares layer {self.layer!r}; one of {ANSWER_LAYERS}"
            )


def load_grades(path: Path | str) -> tuple[GradeCase, ...]:
    """Read labelled answers, refusing a file whose rows declare no layer."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = payload["cases"] if isinstance(payload, dict) else payload
    cases = tuple(
        GradeCase(
            probe_id=str(row["probe_id"]),
            answer=str(row["answer"]),
            remembered=bool(row["remembered"]),
            layer=str(row["layer"]),
        )
        for row in rows
    )
    if not cases:
        raise ConfigError(f"{path} holds no grade cases")
    return cases


@dataclass(frozen=True, slots=True)
class GraderScore:
    """A grader's confusion matrix, both error rates, and a kappa.

    Attributes:
        true_recall: Said remembered, and it was.
        false_recall: Said remembered, and it was not. **The expensive
            direction**: it is how a memory system ships with a number that
            nobody downstream can reproduce.
        true_forget: Said forgotten, correctly.
        false_forget: Said forgotten when the fact was there. Costs an
            engineering week rebuilding a store that worked.
        agreement: Chance-corrected agreement with the labels.
    """

    grader: str
    cases: int
    layer: str
    true_recall: int
    false_recall: int
    true_forget: int
    false_forget: int
    agreement: Agreement

    @property
    def accuracy(self) -> float:
        return (self.true_recall + self.true_forget) / self.cases if self.cases else 0.0

    @property
    def false_recall_rate(self) -> float:
        """Over the cases that were genuinely forgotten. Its own population."""
        population = self.false_recall + self.true_forget
        return self.false_recall / population if population else 0.0

    @property
    def false_forget_rate(self) -> float:
        """Over the cases that were genuinely remembered."""
        population = self.false_forget + self.true_recall
        return self.false_forget / population if population else 0.0

    @property
    def kappa(self) -> float:
        return self.agreement.kappa

    def summarise(self) -> str:
        return (
            f"{self.grader} [{self.layer}]: accuracy {self.accuracy:.3f}, "
            f"kappa {self.kappa:+.3f}, false-recall {self.false_recall_rate:.3f}, "
            f"false-forget {self.false_forget_rate:.3f} over {self.cases} cases"
        )


def score_grader(
    grader: Grader,
    cases: Sequence[GradeCase],
    probes: Sequence[Probe],
    *,
    layer: str = "all",
) -> GraderScore:
    """Score a grader against labelled answers, on one layer at a time.

    Args:
        grader: Under test.
        cases: Labelled (probe, answer) pairs.
        probes: The probe set, so a case can find its question.
        layer: One of :data:`ANSWER_LAYERS`, or ``"all"``. Scoring ``"all"`` is
            allowed and is the number not to publish on its own.

    Raises:
        ConfigError: A case names a probe that is not in the set, or ``layer``
            is unknown, or nothing is left after filtering.
    """
    if layer != "all" and layer not in ANSWER_LAYERS:
        raise ConfigError(f"layer must be 'all' or one of {ANSWER_LAYERS}, not {layer!r}")
    index = {p.probe_id: p for p in probes}
    selected = [c for c in cases if layer == "all" or c.layer == layer]
    if not selected:
        raise ConfigError(f"no grade cases on layer {layer!r}")
    said: list[int] = []
    truth: list[int] = []
    counts = {"tr": 0, "fr": 0, "tf": 0, "ff": 0}
    for case in selected:
        if case.probe_id not in index:
            raise ConfigError(f"grade case names unknown probe {case.probe_id}")
        verdict = grader.remembered(index[case.probe_id], case.answer)
        said.append(int(verdict))
        truth.append(int(case.remembered))
        if verdict and case.remembered:
            counts["tr"] += 1
        elif verdict:
            counts["fr"] += 1
        elif case.remembered:
            counts["ff"] += 1
        else:
            counts["tf"] += 1
    return GraderScore(
        grader=grader.name,
        cases=len(selected),
        layer=layer,
        true_recall=counts["tr"],
        false_recall=counts["fr"],
        true_forget=counts["tf"],
        false_forget=counts["ff"],
        agreement=cohen_kappa(said, truth),
    )


# --------------------------------------------------------------------------
# The ledger
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MemoryRow:
    """One policy's row, with every column labelled by what kind of fact it is.

    Parts 18 and 19 settled the discipline and it matters more here than
    anywhere: name the column classes, because a negative result resting on the
    wrong one has a shelf life.

    * **Arithmetic** -- ``prompt_tokens``, ``prompt_usd``, ``maintenance_usd``,
      ``write_calls``, ``hit_rate``, ``floor_blocked``. Closed forms and
      measured token counts. No model touched any of them.
    * **Ceiling** -- ``ceiling``. Set membership on the assembled request.
    * **Fixture** -- ``recalled``. A fact about where the facts were planted and
      about the reader, not about the policy in the abstract.

    Attributes:
        basis: ``"list"`` or ``"cached"``. The ledger refuses to compare across
            it, because pricing a memory policy without the cache is pricing the
            wrong question -- Part 14 refuses across ``tools``, Part 18 across
            ``bound``, Part 19 across ``budget``.
        layer: Which probe layer the recall column is over.
    """

    policy: str
    kind: str
    basis: str
    layer: str
    probes: int
    ceiling: float
    recalled: float
    prompt_tokens: int
    prompt_usd: float
    maintenance_usd: float
    total_usd: float
    write_calls: int
    hit_rate: float
    floor_blocked: int

    @property
    def controlled_usd(self) -> float:
        """Prompt plus maintenance. The column a memory policy decides."""
        return self.prompt_usd + self.maintenance_usd

    @property
    def headroom(self) -> float:
        """What the reader left on the table. ``ceiling`` minus ``recalled``."""
        return self.ceiling - self.recalled


@dataclass(frozen=True, slots=True)
class MemoryLedger:
    """Rows, and a refusal when they are not comparable.

    Attributes:
        rows: One per policy.
    """

    rows: tuple[MemoryRow, ...]

    def comparable(self) -> str | None:
        """A refusal string when the rows disagree on something load-bearing.

        Returned as a *string* rather than raised, because the right answer is
        usually "compare them anyway and put this in the caption" -- Part 18's
        rule, and the same shape as :meth:`fsllm.team.TeamLedger.comparable`.
        """
        bases = {r.basis for r in self.rows}
        if len(bases) > 1:
            return (
                f"rows mix bases {sorted(bases)}; a policy priced without the "
                f"cache and one priced with it differ by more than the policies do"
            )
        layers = {r.layer for r in self.rows}
        if len(layers) > 1:
            return f"rows mix probe layers {sorted(layers)}; derived and authored differ"
        return None

    def cheapest(self) -> MemoryRow | None:
        """Cheapest on what the policy controls, not on the total."""
        return min(self.rows, key=lambda r: r.controlled_usd) if self.rows else None

    def dominated(self) -> tuple[tuple[str, str], ...]:
        """Pairs ``(loser, winner)`` where the winner is cheaper *and* no less
        complete.

        The honest form of "which policy should I use". A policy that is cheaper
        and reaches fewer facts has not won anything; it has made a trade, and
        the trade is the reader's to make. What would settle the question is a
        policy that dominates -- and on Part 22's fixture nothing dominates
        keeping the whole buffer.
        """
        out: list[tuple[str, str]] = []
        for loser in self.rows:
            for winner in self.rows:
                if winner.policy == loser.policy:
                    continue
                if winner.controlled_usd < loser.controlled_usd and winner.ceiling >= loser.ceiling:
                    out.append((loser.policy, winner.policy))
        return tuple(out)

    def table(self) -> str:
        header = (
            f"{'policy':<18} {'kind':<9} {'ceil':>5} {'recall':>6} "
            f"{'tokens':>7} {'hit':>5} {'blk':>4} {'prompt$':>8} {'maint$':>7} {'ctrl$':>8}"
        )
        lines = [header, "-" * len(header)]
        for row in self.rows:
            lines.append(
                f"{row.policy:<18} {row.kind:<9} {row.ceiling:>5.2f} {row.recalled:>6.2f} "
                f"{row.prompt_tokens:>7d} {row.hit_rate:>5.2f} {row.floor_blocked:>4d} "
                f"{row.prompt_usd:>8.4f} {row.maintenance_usd:>7.4f} {row.controlled_usd:>8.4f}"
            )
        refusal = self.comparable()
        if refusal:
            lines.append(f"NOT COMPARABLE: {refusal}")
        return "\n".join(lines)


def compare_policies(
    policies: Sequence[Policy],
    conversation: Conversation,
    probes: Sequence[Probe],
    *,
    model: str,
    path: str = "frontier",
    basis: str = "cached",
    layer: str = "derived",
    grader: Grader | None = None,
    reader: ExtractiveReader | None = None,
    answer_tokens: int = 120,
) -> MemoryLedger:
    """Run every policy over the conversation and put the columns side by side.

    The recall column uses ``grader`` -- :class:`LexicalGrader` by default --
    over answers from a fixed :class:`fsllm.rag.ExtractiveReader`. Score the
    grader before believing that column; it is the eighth classifier in this
    curriculum and two of the graders here are constants.

    Raises:
        ConfigError: ``basis`` is unknown, or no probe is on ``layer``.
    """
    from fsllm.memory import price

    if basis not in BASES:
        raise ConfigError(f"basis must be one of {BASES}, not {basis!r}")
    selected = [p for p in probes if layer == "all" or p.layer == layer]
    if not selected:
        raise ConfigError(f"no probes on layer {layer!r}")
    judge: Grader = grader or LexicalGrader()
    engine = reader or ExtractiveReader()
    rows: list[MemoryRow] = []
    for policy in policies:
        # One replay per (policy, probe), with both columns read off it. Calling
        # reach() and answer_probe() separately replays the whole conversation
        # twice per probe, which on nine arms and ten probes is fourteen hundred
        # needless policy steps and most of the suite's runtime.
        bill: Bill | None = None
        hits = 0
        in_context = 0
        for probe in selected:
            trace = replay(policy, conversation, probe=probe.question)
            assert trace.final is not None
            if bill is None:
                bill = price(
                    trace, model=model, path=path, basis=basis, answer_tokens=answer_tokens
                )
            context = trace.final.context()
            in_context += int(fact_in(context, probe.answer))
            hits += int(judge.remembered(probe, engine.read(probe.question, context)))
        assert bill is not None
        rows.append(
            MemoryRow(
                policy=bill.policy,
                kind=bill.kind,
                basis=basis,
                layer=layer,
                probes=len(selected),
                ceiling=in_context / len(selected),
                recalled=hits / len(selected),
                prompt_tokens=bill.prompt_tokens,
                prompt_usd=bill.prompt_usd,
                maintenance_usd=bill.maintenance_usd,
                total_usd=bill.total_usd,
                write_calls=len(policy.maintenance()),
                hit_rate=bill.hit_rate,
                floor_blocked=bill.floor_blocked,
            )
        )
    return MemoryLedger(rows=tuple(rows))
