"""Retrieval as a decision, and the four places a RAG loop makes one.

Part 09 built a pipeline that always retrieves. Part 10 made the retrieval
better, Part 11 measured it, Part 12 gave it a second arm and a router. In all
four the retrieval is *unconditional*: a question arrives, five passages are
fetched, an answer comes back. Agentic RAG is the same pipeline with the
retrieval turned into a **decision** -- and a decision is a classifier, which
means it has two error rates, a cost per error, and a break-even.

Four decisions, and naming them is half the work because no source in the pool
names more than two:

* ``scope`` -- should this turn be answered at all? Part 09's ``query_bearing``
  gate, already scored as a classifier.
* ``retrieve`` -- is retrieval needed for *this* question? A greeting, a sum
  and a question about the conversation all need none.
* ``enough`` -- does what came back answer it? Self-RAG's relevance reflection
  token; ``jamwithai``'s ``grade_documents`` node.
* ``again`` -- retrieve once more, answer with what there is, or stop?

``jamwithai/production-agentic-rag-course`` (MIT) implements the last three as a
LangGraph cycle, and it is the best-shaped implementation in the pool -- its
attempt cap is checked in the ``retrieve`` node **before** the request is built,
which Part 15 found exactly one third-party runtime doing. What it does not do
is act on the grade. ``GradingResult`` carries a ``reasoning`` field, the grader
fills it in on every attempt, and the only consumer is the tracer::

    # rewrite_query_node.py
    original_question = state.get("original_query") or state["messages"][0].content
    ...
    prompt = REWRITE_PROMPT.format(question=original_question)

The rewrite is a function of the original question alone. Not the query that
failed, not what came back, not why the grader rejected it, not which attempt
this is. :data:`EVIDENCE` is the six things a rewrite *could* be told and
:func:`blind` is how many of them a prompt template has no slot for -- Part 18's
:func:`fsllm.handoff.structural` at a third boundary. Its answer for that
template is **five of six**, which is why a deterministic rewriter re-issues the
same query and the attempt cap, rather than convergence, is what ends the loop.

What this module is for:

* **Graders, including the two nobody ships on purpose.**
  :class:`AlwaysRelevant` is not a joke -- it is single-shot RAG, written as the
  degenerate agentic loop, so the baseline and the candidate are the same
  program with one object swapped. :class:`LengthGrader` is the ``except``
  branch of the audited grader, reproduced from its own code, and it is
  ``AlwaysRelevant`` for any retrieval longer than a sentence.
* **A grader scored with both error rates and both prices.** A false accept
  buys a wrong answer; a false reject buys a retry, and a retry has a number of
  tokens attached to it. :meth:`GraderReport.priced` is that arithmetic.
* **The headroom, before the loop is built.** Part 10's rule -- a reranker is
  worth exactly the headroom the retriever left it -- applies unchanged, and
  :func:`headroom` computes it from the corpus with no model at all.
* **The break-even.** :func:`break_even` is the one number this part exists to
  produce: the retry rate at which deciding stops being cheaper than simply
  retrieving more in the first place.

Nothing here opens a socket. Authored here; ``jamwithai`` (MIT) supplied the
graph shape, the grader's fallback and the rewrite template, each cited where it
is reproduced. Self-RAG's reflection tokens are read from the paper's
description and from ``NirDiamant/RAG_Techniques``, which is **reference only**
under a non-commercial licence -- nothing here is copied from it. See
``parts/part-19-agentic-rag/REFERENCES.md``.
"""

from __future__ import annotations

import json
import math
import pathlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from fsllm.errors import ConfigError
from fsllm.rag import content_words, fact_in
from fsllm.stats import Agreement, cohen_kappa

__all__ = [
    "EVIDENCE",
    "POINTS",
    "TEMPLATES",
    "AlwaysRelevant",
    "AuthoredGrader",
    "BreakEven",
    "Decision",
    "FactGrader",
    "Grade",
    "GradeCase",
    "GradeCost",
    "Grader",
    "GraderReport",
    "Headroom",
    "LengthGrader",
    "ModelGrader",
    "NeverRelevant",
    "OverlapGrader",
    "Point",
    "Reach",
    "RewritePrompt",
    "blind",
    "break_even",
    "expected_attempts",
    "headroom",
    "informed",
    "load_grades",
    "repeats",
    "score_grader",
    "slots_of",
]

Point = Literal["scope", "retrieve", "enough", "again"]

POINTS: tuple[Point, ...] = ("scope", "retrieve", "enough", "again")
"""The four decisions, in the order a loop reaches them.

Worth the enumeration because the word "agentic" is usually attached to one of
them -- ``enough`` -- and the other three are made silently. A pipeline that
always retrieves has answered ``retrieve`` with "yes, always" and nobody has
written the classifier down, so nobody has measured how often it is wrong.
"""


@dataclass(frozen=True, slots=True)
class Decision:
    """One decision a loop made, and the evidence it had when it made it.

    Attributes:
        point: Which of :data:`POINTS`.
        taken: The branch taken. ``True`` is the *expensive* branch at every
            point -- retrieve, retrieve again, treat as in scope -- so that a
            confusion matrix over several points reads the same way round.
        step: Which step of the loop. This is the column Part 15 found nobody
            carries: a decision to retrieve again, made at step four, has
            already paid for steps one to three, and no precision or recall
            says so.
        why: What the decider said. Kept because the audited loop fills the
            equivalent field on every attempt and then reads it nowhere.
    """

    point: Point
    taken: bool
    step: int
    why: str = ""


@dataclass(frozen=True, slots=True)
class Grade:
    """A relevance verdict on a retrieved context. Self-RAG's ``ISREL``, typed.

    Attributes:
        relevant: Whether the context is judged good enough to answer from.
        why: The grader's reason. A grader that cannot produce one is usually a
            grader that did not look, which is a useful thing to be able to see.
    """

    relevant: bool
    why: str = ""


@runtime_checkable
class Grader(Protocol):
    """Decides ``enough``: whether a retrieved context answers the question.

    The protocol takes the **context**, not the ranking, because that is what
    the audited implementations grade and because it is what the answerer will
    see. A grader that scores each passage separately is a different and better
    design, and :class:`GraderReport` will show you why -- but it is not what is
    shipped, and measuring the thing that is shipped comes first.
    """

    @property
    def name(self) -> str: ...

    def grade(self, question: str, context: str) -> Grade: ...


@dataclass(frozen=True, slots=True)
class AlwaysRelevant:
    """The grader single-shot RAG is using without saying so.

    Every non-agentic pipeline in Parts 09 to 12 contains this object
    implicitly: retrieve, then answer, whatever came back. Making it explicit is
    what lets the baseline and the loop be the *same program* with one
    constructor argument different, which is the only way the comparison is
    about the decision rather than about two codebases.
    """

    name: str = "always-relevant"

    def grade(self, question: str, context: str) -> Grade:
        return Grade(True, "single-shot: the first retrieval is the only retrieval")


@dataclass(frozen=True, slots=True)
class NeverRelevant:
    """The positive control: rejects everything, so the loop always runs to its cap.

    Part 11's rule -- a control that cannot fire is an assertion. This one
    prices the ceiling of what the loop can cost, which is the number to put
    beside a measured average before believing the average is the bill.
    """

    name: str = "never-relevant"

    def grade(self, question: str, context: str) -> Grade:
        return Grade(False, "positive control: always retry")


@dataclass(frozen=True, slots=True)
class LengthGrader:
    """``jamwithai``'s fallback grader, reproduced from its own ``except`` branch::

        except Exception as e:
            logger.error(f"LLM grading failed: {e}, falling back to heuristic")
            is_relevant = len(context.strip()) > 50

    Two things make this worth shipping as a named object rather than a footnote.

    It is :class:`AlwaysRelevant` for any retrieval that returned anything at
    all -- fifty characters is nine words -- so a broken grader silently
    degrades the loop to single-shot RAG and every number downstream still
    looks like an agentic number. And the branch is reached by ``except
    Exception``, which does not classify the fault: a rate limit, a malformed
    schema and a missing credential all land here and all answer "relevant".
    Part 15's rule, one layer up.

    Attributes:
        floor: Characters of context below which the grade is ``False``.
    """

    floor: int = 50
    name: str = "length"

    def grade(self, question: str, context: str) -> Grade:
        long_enough = len(context.strip()) > self.floor
        return Grade(
            long_enough, f"{len(context.strip())} characters against a floor of {self.floor}"
        )


@dataclass(frozen=True, slots=True)
class OverlapGrader:
    """Relevance as share of the question's content words present in the context.

    The lexical grader a team writes when the model grader turns out to cost a
    call per attempt. It is cheap, deterministic and offline, which makes it the
    honest thing to score a model grader *against* -- a model grader that cannot
    beat this has bought nothing but latency.

    Attributes:
        threshold: Share of the question's content words that must appear.
    """

    threshold: float = 0.5
    name: str = "overlap"

    def grade(self, question: str, context: str) -> Grade:
        wanted = content_words(question)
        if not wanted:
            return Grade(True, "no content words in the question to look for")
        found = wanted & content_words(context)
        share = len(found) / len(wanted)
        return Grade(share >= self.threshold, f"{share:.2f} of the question's content words")


@dataclass(frozen=True, slots=True)
class FactGrader:
    """The ceiling: grades on whether the context actually holds the answer.

    Not a grader anyone can deploy -- it is handed the gold fact -- and that is
    the point. Part 11's rule about the inter-annotator ceiling applies here in
    a stronger form, because the ceiling is not another opinion but the ground
    truth: this is the best any ``enough`` classifier could possibly do, and a
    loop driven by it is the most a grade-and-rewrite arm can ever be worth.

    Uses :func:`fsllm.rag.fact_in`, so the match is on token boundaries. A
    plain substring check finds a fabricated ``2`` inside ``SKU-0902``.

    Attributes:
        facts: Question to the fact its answer must carry. An **empty** fact
            means nothing in the corpus answers that turn, which is a claim and
            is graded ``False``; a **missing** key means the oracle was not told,
            which raises. Collapsing the two would let a gap read as a verdict.
    """

    facts: Mapping[str, str]
    name: str = "oracle"

    def grade(self, question: str, context: str) -> Grade:
        fact = self.facts.get(question)
        if fact is None:
            raise ConfigError(
                f"no gold fact for {question!r}; the oracle grader cannot grade a question "
                "it has no answer for, and guessing would make it an ordinary grader"
            )
        if not fact:
            # An *empty* gold fact is a claim, not a gap: nothing in this corpus
            # answers this turn, so no context can be relevant. Distinct from the
            # missing key above, which is "I was not told", and the two must not
            # collapse into one branch.
            return Grade(False, "no fact exists for this turn, so no context can answer it")
        holds = fact_in(context, fact)
        return Grade(holds, f"the context {'holds' if holds else 'does not hold'} {fact!r}")


@dataclass(frozen=True, slots=True)
class AuthoredGrader:
    """Grades read from a committed file that declares how they were made.

    A model grader is a generative call, so it is *authored* rather than
    recorded -- the same distinction Part 10 drew for a rewriter. What an
    authored grader measures is a near-best case, which is more useful than a
    number that moves when a vendor ships a checkpoint, provided the file says
    so and :func:`load_grades` refuses one that does not.

    Attributes:
        verdicts: ``(question, context digest)`` to grade.
    """

    verdicts: Mapping[tuple[str, str], Grade]
    name: str = "authored"

    def grade(self, question: str, context: str) -> Grade:
        key = (question, _digest(context))
        found = self.verdicts.get(key)
        if found is None:
            raise ConfigError(
                f"no authored grade for {question!r} against this context. Authored grades "
                "cover the contexts the fixture was written for; a new arm or a new k needs "
                "a new authoring pass, not a guess."
            )
        return found


@dataclass(slots=True)
class ModelGrader:
    """The grade as the audited loop makes it: one binary score over one context.

    Note what is *not* here, because it is what the audited implementation also
    does not have. There is no per-passage grade, although its ``GradingResult``
    models a ``document_id`` and always fills it with the literal string
    ``"retrieved_docs"``. So the verdict is all-or-nothing: four good passages
    and one bad one are discarded together and re-retrieved from scratch.

    Attributes:
        model: Passed to :func:`fsllm.llm_call`, or ``None`` for the configured
            path.
        prompt: The template. Defaults to a rewrite of ``jamwithai``'s, which
            asks for a binary score and a reason.
    """

    model: str | None = None
    prompt: str = (
        "You are grading whether retrieved documents answer a question.\n\n"
        "Documents:\n{context}\n\nQuestion: {question}\n\n"
        "Reply with a JSON object with keys 'relevant' (true or false) and "
        "'why' (one short sentence)."
    )
    name: str = "model"

    def grade(self, question: str, context: str) -> Grade:
        from fsllm import llm_call

        reply = llm_call(self.prompt.format(context=context, question=question), model=self.model)
        try:
            payload = json.loads(_json_blob(reply.text))
        except (json.JSONDecodeError, ValueError):
            # Deliberately *not* the audited loop's `is_relevant = len(context) > 50`.
            # An unparseable grade is a grade that did not happen; treating it as
            # "relevant" turns a broken classifier into a silent single-shot arm.
            return Grade(False, "the grader's reply did not parse")
        return Grade(bool(payload.get("relevant")), str(payload.get("why", "")))


_BLOB = re.compile(r"\{.*\}", re.DOTALL)


def _json_blob(text: str) -> str:
    found = _BLOB.search(text)
    if found is None:
        raise ValueError("no JSON object in the reply")
    return found.group(0)


def _digest(text: str) -> str:
    """A short stable key for a context, so an authored file stays readable."""
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# --- the grader as a classifier ------------------------------------------------


@dataclass(frozen=True, slots=True)
class GradeCase:
    """One labelled (question, context) pair for scoring a grader.

    Attributes:
        qid: Stable identifier.
        question: What was asked.
        context: What retrieval returned, as the grader would see it.
        gold: Whether this context can actually answer -- not whether it looks
            related. That distinction is the whole measurement: a grader that
            says "relevant" for a passage about the right *topic* which does not
            contain the figure has made a false accept, and the loop will answer
            from it.
        layer: ``derived`` or ``authored``. Report the layers, never the blend.
        note: Why this case is in the set, for the ones that are awkward on
            purpose.
    """

    qid: str
    question: str
    context: str
    gold: bool
    layer: str = "derived"
    note: str = ""


def load_grades(path: str | pathlib.Path) -> tuple[GradeCase, ...]:
    """Read a labelled grading set, refusing one that does not declare its source.

    Raises:
        ConfigError: The file has no ``source`` key, or a case names a layer the
            file did not declare.
    """
    payload = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    source = payload.get("source")
    if not source:
        raise ConfigError(
            f"{path} does not declare a `source`. A labelled set whose provenance is "
            "unstated cannot support a claim about a grader; say derived, authored or both."
        )
    declared = set(str(source).split("+"))
    out: list[GradeCase] = []
    for row in payload["cases"]:
        layer = str(row.get("layer", "derived"))
        if layer not in declared:
            raise ConfigError(
                f"case {row.get('qid')!r} is in layer {layer!r}, which {path} does not declare"
            )
        out.append(
            GradeCase(
                qid=str(row["qid"]),
                question=str(row["question"]),
                context=str(row["context"]),
                gold=bool(row["gold"]),
                layer=layer,
                note=str(row.get("note", "")),
            )
        )
    return tuple(out)


@dataclass(frozen=True, slots=True)
class GradeCost:
    """What each of a grader's two errors costs, in tokens.

    A confusion matrix has no units. These give it some, and they are not
    symmetric, which is the whole reason to write them down.

    Attributes:
        retry: Tokens a rejected context costs: one rewrite call, one more
            retrieval, and one more pass through the answerer.
        wrong: Tokens a *wrong answer* costs. Zero by default and deliberately
            so -- a wrong answer costs whatever it costs your users, this
            module cannot know it, and a default that silently made one error
            direction free would be the flattering reading again. Set it.
    """

    retry: int
    wrong: int = 0


@dataclass(frozen=True, slots=True)
class GraderReport:
    """A grader scored as the classifier it is, with both error rates priced.

    Attributes:
        grader: Whose numbers these are.
        confusion: ``(gold, predicted)`` to count, with ``True`` meaning "this
            context can answer" / "the grader said it can".
        agreement: Cohen's kappa against the labels. Report it beside accuracy
            and ahead of it: on a set where four contexts in five can answer,
            :class:`AlwaysRelevant` scores 0.80 accuracy and a kappa of exactly
            zero, and only one of those numbers has noticed it is a constant.
        layers: Per-layer accuracy, so the derived and authored halves are never
            blended into one rate.
    """

    grader: str
    confusion: Mapping[tuple[bool, bool], int]
    agreement: Agreement
    layers: Mapping[str, tuple[int, int]] = field(default_factory=dict)

    @property
    def cases(self) -> int:
        return sum(self.confusion.values())

    @property
    def accuracy(self) -> float:
        right = sum(n for (gold, got), n in self.confusion.items() if gold == got)
        return right / self.cases if self.cases else 0.0

    @property
    def majority(self) -> float:
        yes = sum(n for (gold, _), n in self.confusion.items() if gold)
        no = self.cases - yes
        return max(yes, no) / self.cases if self.cases else 0.0

    @property
    def lift(self) -> float:
        return self.accuracy - self.majority

    @property
    def false_accepts(self) -> int:
        """Contexts that cannot answer, graded relevant. Buys a wrong answer.

        The expensive direction, and the one an accuracy number hides on a set
        where most retrievals are fine.
        """
        return self.confusion.get((False, True), 0)

    @property
    def false_rejects(self) -> int:
        """Contexts that can answer, graded irrelevant. Buys a retry.

        The cheap direction -- but it is not free, and it is not only tokens: a
        rewrite can retrieve *worse*, so a false reject can also turn an
        answerable question into an unanswered one.
        """
        return self.confusion.get((True, False), 0)

    @property
    def false_accept_rate(self) -> float:
        total = sum(n for (gold, _), n in self.confusion.items() if not gold)
        return self.false_accepts / total if total else 0.0

    @property
    def false_reject_rate(self) -> float:
        total = sum(n for (gold, _), n in self.confusion.items() if gold)
        return self.false_rejects / total if total else 0.0

    @property
    def retry_rate(self) -> float:
        """Share of contexts this grader sends back for another attempt.

        The number :func:`break_even` needs, and it is a property of the grader
        and the corpus together, not of the loop. A loop's cost is decided here,
        several files away from anything called a budget.
        """
        rejected = sum(n for (_, got), n in self.confusion.items() if not got)
        return rejected / self.cases if self.cases else 0.0

    def priced(self, cost: GradeCost) -> int:
        """Tokens this grader's mistakes cost over the scored set."""
        return self.false_rejects * cost.retry + self.false_accepts * cost.wrong

    def table(self) -> str:
        head = f"{'gold':<14}{'said yes':>10}{'said no':>10}"
        rows = [head]
        for gold in (True, False):
            label = "can answer" if gold else "cannot"
            yes = self.confusion.get((gold, True), 0)
            no = self.confusion.get((gold, False), 0)
            rows.append(f"{label:<14}{yes:>10}{no:>10}")
        return "\n".join(rows)

    def summarise(self) -> str:
        layers = ", ".join(
            f"{name} {right}/{total}" for name, (right, total) in sorted(self.layers.items())
        )
        return (
            f"{self.grader}: accuracy {self.accuracy:.3f} (majority {self.majority:.3f}, "
            f"lift {self.lift:+.3f}), kappa {self.agreement.kappa:+.3f}, "
            f"false accepts {self.false_accepts} ({self.false_accept_rate:.3f}), "
            f"false rejects {self.false_rejects} ({self.false_reject_rate:.3f}), "
            f"retry rate {self.retry_rate:.3f}" + (f" [{layers}]" if layers else "")
        )


def score_grader(grader: Grader, cases: Sequence[GradeCase]) -> GraderReport:
    """Run a grader over labelled contexts and report it as a classifier.

    Args:
        grader: What to score.
        cases: Labelled pairs. Include the ones it gets wrong -- a set of only
            the contexts a grader was tuned on measures the choice of cases,
            which is the fourth time this curriculum has had to say so.

    Raises:
        ValueError: ``cases`` is empty.
    """
    if not cases:
        raise ValueError("a grader cannot be scored on no cases")
    confusion: dict[tuple[bool, bool], int] = {}
    gold_ints: list[int] = []
    got_ints: list[int] = []
    layers: dict[str, list[int]] = {}
    for case in cases:
        got = grader.grade(case.question, case.context).relevant
        key = (case.gold, got)
        confusion[key] = confusion.get(key, 0) + 1
        gold_ints.append(int(case.gold))
        got_ints.append(int(got))
        layers.setdefault(case.layer, [0, 0])
        layers[case.layer][1] += 1
        if got == case.gold:
            layers[case.layer][0] += 1
    return GraderReport(
        grader=grader.name,
        confusion=confusion,
        agreement=cohen_kappa(gold_ints, got_ints),
        layers={name: (right, total) for name, (right, total) in layers.items()},
    )


# --- what the loop is competing for -------------------------------------------


@dataclass(frozen=True, slots=True)
class Reach:
    """Whether one question's answer is reachable, and by what.

    Attributes:
        qid: Stable identifier.
        already: The first, narrow retrieval's context holds the answer. A loop
            can only *lose* on these -- the best it can do is stop immediately,
            and every extra decision it makes is a chance to reject a context
            that was fine.
        reachable: Some second query's context holds it. This is the only class
            where the loop has anything to win.
        wider: One wider retrieval, no second call, holds it. The column that
            decides whether the loop is the cheapest way to reach the answer or
            merely *a* way.
    """

    qid: str
    already: bool
    reachable: bool
    wider: bool

    @property
    def verdict(self) -> str:
        if self.already:
            return "already"
        if self.reachable or self.wider:
            return "reachable"
        return "unreachable"


@dataclass(frozen=True, slots=True)
class Headroom:
    """How much room a retrieval loop has to improve anything, before it is built.

    Part 10's rule, restated for a loop: a reranker is worth exactly the
    headroom the retriever left it, and so is a second retrieval. The headroom
    is a property of the corpus, the retriever and the question mix -- not of
    the loop -- so it can be computed first, and if it is zero there is nothing
    to measure and the part of the budget earmarked for an agentic loop is free.
    """

    rows: tuple[Reach, ...]

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def already(self) -> int:
        return sum(1 for row in self.rows if row.verdict == "already")

    @property
    def reachable(self) -> int:
        return sum(1 for row in self.rows if row.verdict == "reachable")

    @property
    def unreachable(self) -> int:
        return sum(1 for row in self.rows if row.verdict == "unreachable")

    @property
    def ceiling(self) -> float:
        """The most a loop could add, as a share of the whole question set."""
        return self.reachable / len(self.rows) if self.rows else 0.0

    @property
    def wider_covers(self) -> int:
        """Of the reachable questions, how many one wider retrieval also reaches.

        The number that turns "the loop helps" into "the loop helps, and so does
        a bigger ``k``, for one call instead of three".
        """
        return sum(1 for row in self.rows if row.verdict == "reachable" and row.wider)

    def table(self) -> str:
        total = len(self.rows) or 1
        rows = [f"{'class':<14}{'n':>5}{'share':>9}"]
        for name, n in (
            ("already", self.already),
            ("reachable", self.reachable),
            ("unreachable", self.unreachable),
        ):
            rows.append(f"{name:<14}{n:>5}{n / total:>9.3f}")
        return "\n".join(rows)

    def summarise(self) -> str:
        return (
            f"{len(self.rows)} questions: {self.already} already answered, "
            f"{self.reachable} reachable by a second retrieval (ceiling {self.ceiling:.3f}), "
            f"{self.unreachable} unreachable. "
            f"One wider retrieval reaches {self.wider_covers} of the {self.reachable}."
        )


def headroom(rows: Sequence[Reach]) -> Headroom:
    """Collect per-question reachability into the number that bounds a loop."""
    return Headroom(tuple(rows))


# --- the break-even ------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BreakEven:
    """When deciding stops being cheaper than simply retrieving more.

    Two arms that end up with the same answer in front of the reader, differing
    only in **when they commit**:

    * **One wide call** fetches ``wide`` passages and answers. It pays the wide
      context on every question, including the ones a narrow retrieval would
      have settled.
    * **A loop** fetches ``narrow`` passages, spends a whole call asking whether
      that was enough, and on a share ``p`` of questions spends two more -- one
      to rewrite the query and one to grade what the new query returned --
      before answering.

    So the loop is buying the right *not* to pay for the wide context on
    ``1 - p`` of the questions, and paying a per-call overhead on all of them to
    exercise that right. There is a crossing point in ``p``, and the surprising
    part is which side is which: **the loop wins when it is rarely needed.** A
    team that reaches for an agentic loop because half of their questions need a
    second hop has reached for the arm that is losing at that rate.

    The call ledger, written out because every published cost comparison of
    agentic RAG leaves it implicit:

    ====================  ==================================================
    call                  passages in its prompt
    ====================  ==================================================
    grade attempt 1       ``narrow``
    rewrite               **none** -- the shipped template is blind to them
    grade attempt *j*     ``narrow`` (replace) or ``j * narrow`` (accumulate)
    answer                what the final attempt holds
    ====================  ==================================================

    That the rewrite call carries no passages is not an economy, it is
    :func:`blind`: the template has no slot for them.

    Attributes:
        prefix: Tokens re-sent on every call -- system prompt plus tool
            definitions. Part 17 measured 887 to 1,281 characters for the
            identical three functions across eight runtimes, a 1.44x spread, so
            read this from your own encoding rather than from a table.
        question: Tokens of the question itself, re-sent every call.
        passage: Tokens in one retrieved passage.
        narrow: Passages one retrieval returns inside the loop.
        wide: Passages the single wide call fetches. Set it to what the loop
            *ends up holding*, or the comparison is a context-budget comparison
            wearing an agency costume.
        cap: Most retrievals the loop may make. Not a cost: see
            :func:`expected_attempts`.
        accumulate: Whether a retry keeps the previous attempt's passages. Both
            are shipped designs and the difference is a whole term.
    """

    prefix: int
    question: int
    passage: int
    narrow: int
    wide: int
    cap: int = 2
    accumulate: bool = True

    @property
    def overhead(self) -> int:
        """What one call costs before a single passage is attached to it."""
        return self.prefix + self.question

    def wide_cost(self) -> float:
        """One call, the wide context, paid on every question."""
        return float(self.overhead + self.wide * self.passage)

    def _weights(self, retry_rate: float) -> list[float]:
        """Probability of making exactly ``i + 1`` retrievals, for ``i`` under the cap.

        A truncated geometric: the loop retrieves again with probability
        ``retry_rate`` after each attempt, and the cap absorbs the tail.
        """
        if not 0.0 <= retry_rate <= 1.0:
            raise ValueError(f"a retry rate is a share, got {retry_rate}")
        out = [retry_rate**i * (1.0 - retry_rate) for i in range(self.cap - 1)]
        out.append(retry_rate ** (self.cap - 1))
        return out

    def calls(self, retry_rate: float) -> float:
        """Expected model calls: one grade per attempt, one rewrite per retry, one answer."""
        return sum(weight * ((i + 1) + i + 1) for i, weight in enumerate(self._weights(retry_rate)))

    def passage_tokens(self, retry_rate: float) -> float:
        """Expected passage tokens, summed over every call that carries any.

        Computed by summing over the retrieval-count distribution rather than in
        closed form, because the accumulating branch is quadratic in the number
        of attempts and an average of a quadratic is not the quadratic of an
        average. Part 12 paid for that mistake once already, subtracting two
        modularities scored at two resolutions.
        """
        total = 0.0
        for i, weight in enumerate(self._weights(retry_rate)):
            attempts = i + 1
            if self.accumulate:
                graded = sum(j * self.narrow for j in range(1, attempts + 1))
                answered = attempts * self.narrow
            else:
                graded = attempts * self.narrow
                answered = self.narrow
            total += weight * (graded + answered) * self.passage
        return total

    def loop_cost(self, retry_rate: float) -> float:
        """Expected prompt tokens for one question under the loop."""
        return self.calls(retry_rate) * self.overhead + self.passage_tokens(retry_rate)

    @property
    def rate(self) -> float | None:
        """The retry rate at which the two arms cost the same, or ``None``.

        Below it the loop is cheaper; above it one wide call is. ``None`` means
        one arm is cheaper at every rate, which happens and is worth seeing
        rather than reported as 0.0 -- a corpus whose passages dwarf the prefix
        makes the loop cheaper everywhere, and one whose prefix dwarfs its
        passages makes it dearer everywhere.

        Solved by bisection: ``loop_cost`` is increasing in the retry rate but
        is quadratic in the attempt count when the loop accumulates, so there is
        no line to invert.
        """
        low = self.loop_cost(0.0) - self.wide_cost()
        high = self.loop_cost(1.0) - self.wide_cost()
        if (low > 0.0) == (high > 0.0) or low == high:
            return None
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2.0
            if (self.loop_cost(mid) - self.wide_cost() > 0.0) == (high > 0.0):
                hi = mid
            else:
                lo = mid
        return (lo + hi) / 2.0

    def cheaper_at(self, retry_rate: float) -> str:
        """Which arm is cheaper at this retry rate, and by how much."""
        loop = self.loop_cost(retry_rate)
        wide = self.wide_cost()
        winner = "loop" if loop < wide else "one wide call"
        return (
            f"retry rate {retry_rate:.3f}: loop {loop:,.0f} tokens over "
            f"{self.calls(retry_rate):.2f} calls, one wide call {wide:,.0f} over 1 -- "
            f"{winner} is cheaper by {abs(loop - wide):,.0f} "
            f"({abs(loop - wide) / min(loop, wide):.1%})"
        )

    def summarise(self) -> str:
        if self.rate is None:
            cheaper = "the loop" if self.loop_cost(0.5) < self.wide_cost() else "one wide call"
            crossing = f"they never cross: {cheaper} is cheaper at every rate"
        else:
            crossing = f"they cross at a retry rate of {self.rate:.3f}"
        return (
            f"{self.overhead} tokens per call, {self.passage} per passage, "
            f"{self.narrow} narrow against {self.wide} wide, cap {self.cap}, "
            f"{'accumulating' if self.accumulate else 'replacing'}; {crossing}"
        )


def break_even(
    *,
    prefix: int,
    question: int,
    passage: int,
    narrow: int,
    wide: int,
    cap: int = 2,
    accumulate: bool = True,
) -> BreakEven:
    """Build the cost model. Every argument is measured; none is assumed.

    Raises:
        ValueError: A count is negative, the cap is below one, or ``wide`` is
            below ``narrow`` -- a wide retrieval returning fewer passages than
            the narrow one is not the comparison this function is for.
    """
    if min(prefix, question, passage, narrow) < 0:
        raise ValueError("token counts are not negative")
    if cap < 1:
        raise ValueError(f"a loop makes at least one retrieval, got a cap of {cap}")
    if wide < narrow:
        raise ValueError(
            f"the wide retrieval returns {wide} passages, fewer than the narrow {narrow}"
        )
    return BreakEven(
        prefix=prefix,
        question=question,
        passage=passage,
        narrow=narrow,
        wide=wide,
        cap=cap,
        accumulate=accumulate,
    )


# --- what a rewrite is allowed to know ----------------------------------------


EVIDENCE: tuple[str, ...] = (
    "question",
    "failed_query",
    "grade_why",
    "passages",
    "attempt",
    "tried",
)
"""The six things a rewrite could be told, in the order a loop learns them.

``question`` is what the user asked. ``failed_query`` is what was actually
searched for, which differs from the question the moment one rewrite has
happened. ``grade_why`` is the grader's own reason for rejecting the context --
computed on every attempt by every implementation here and in the pool.
``passages`` is what came back. ``attempt`` is which try this is. ``tried`` is
the queries already issued, which is the one that makes a repeat impossible
rather than merely unlikely.
"""


@dataclass(frozen=True, slots=True)
class RewritePrompt:
    """A rewrite template, and the measurement of what it cannot be told.

    Attributes:
        name: Whose template this is.
        template: The text, with ``{field}`` placeholders.
    """

    name: str
    template: str


TEMPLATES: tuple[RewritePrompt, ...] = (
    RewritePrompt(
        "jamwithai",
        # Reproduced from src/services/agents/prompts.py (MIT), abridged to the
        # two sentences that carry the slots. The node calls it with
        # `question=original_question` and nothing else.
        "You are a question re-writer that converts an input question to a better "
        "version that is optimized for retrieving relevant documents.\n\n"
        "Here is the initial question:\n{question}\n\n"
        "Formulate an improved question that will retrieve more relevant documents.",
    ),
    RewritePrompt(
        "informed",
        "The search below did not find an answer. Write one different search.\n\n"
        "Question: {question}\nQuery that failed: {failed_query}\n"
        "Why the result was rejected: {grade_why}\n"
        "What came back: {passages}\n"
        "Attempt {attempt}. Already tried: {tried}\n",
    ),
)
"""Two templates: the one that is shipped, and the one the same loop could use.

The second is not an improvement anyone has to invent -- every field in it is
already computed by the first's own loop and discarded.
"""

_SLOT = re.compile(r"\{(\w+)\}")


def slots_of(prompt: RewritePrompt) -> tuple[str, ...]:
    """Which of :data:`EVIDENCE` this template has a slot for, in canonical order.

    A structural measurement in the sense Part 18 settled: a field a template
    has no slot for cannot be supplied by writing more carefully. It is the same
    question as :func:`fsllm.handoff.structural` and :func:`fsllm.contract.losses`
    at a third boundary -- here between a loop's own evidence and its next query.
    """
    found = {name for name in _SLOT.findall(prompt.template)}
    return tuple(name for name in EVIDENCE if name in found)


def blind(prompt: RewritePrompt) -> tuple[str, ...]:
    """The evidence this template structurally cannot carry.

    For the shipped template the answer is five of six, and the consequence is
    mechanical rather than a matter of quality: a rewrite that is a function of
    the original question alone is the *same* rewrite on attempt two and attempt
    three. A deterministic rewriter therefore re-issues one query until the cap
    stops it, and the loop terminates by exhaustion rather than by converging.
    """
    have = set(slots_of(prompt))
    return tuple(name for name in EVIDENCE if name not in have)


def repeats(prompt: RewritePrompt) -> bool:
    """Whether a deterministic rewriter on this template must repeat itself.

    True when the template carries nothing that changes between attempts. Both
    ``attempt`` and ``tried`` change; so does ``failed_query`` once a rewrite has
    happened, and so do ``grade_why`` and ``passages``. Only ``question`` is
    fixed for the whole run, so a template whose slots are a subset of
    ``{"question"}`` is provably a constant function of the attempt.
    """
    return set(slots_of(prompt)) <= {"question"}


def informed(prompt: RewritePrompt, evidence: Mapping[str, Any]) -> str:
    """Render a template, refusing evidence it has no slot for.

    The refusal is the point. Handing a value to a template that cannot carry it
    is how a loop comes to *look* as though it is acting on a grade: the field
    is computed, passed along, and silently dropped at the last step.

    Raises:
        ConfigError: A key was supplied that the template has no slot for, or a
            slot has no value.
    """
    have = set(slots_of(prompt))
    extra = sorted(set(evidence) - have)
    if extra:
        raise ConfigError(
            f"{prompt.name} has no slot for {', '.join(extra)}; it can carry "
            f"{', '.join(sorted(have)) or 'nothing'}. Computing a field a prompt cannot "
            "carry is how a loop comes to look as though it acts on a grade it discards."
        )
    missing = sorted(have - set(evidence))
    if missing:
        raise ConfigError(f"{prompt.name} needs {', '.join(missing)}")
    return prompt.template.format(**evidence)


def expected_attempts(retry_rate: float, cap: int) -> float:
    """How many retrievals a loop makes on average, given a per-attempt retry rate.

    A truncated geometric series, and it is the sanity check on a measured
    average: a loop with a cap of three and a retry rate of 0.5 averages 1.75
    retrievals, not 3. Quoting the cap as the cost is Part 15's ``horizon``
    mistake -- the edge of a simulation read as a bound that fired.

    Raises:
        ValueError: ``cap`` is below one, or ``retry_rate`` is not a share.
    """
    if cap < 1:
        raise ValueError(f"a loop makes at least one retrieval, got a cap of {cap}")
    if not 0.0 <= retry_rate <= 1.0:
        raise ValueError(f"a retry rate is a share, got {retry_rate}")
    if math.isclose(retry_rate, 1.0):
        return float(cap)
    return float(sum(retry_rate**i for i in range(cap)))
