"""A judge for answers, and the numbers that say whether to believe the judge.

Every metric in :mod:`fsllm.metrics` scores the *retrieval*. Part 09 measured
that gap and named it: recall reached 1.000 on a probe set whose answer rate was
0.467. Something has to score the answer, and on anything but a toy set that
something is a model reading the answer against a reference. So the judge is
unavoidable, and the judge is also a component nobody evaluates.

**A judge is a classifier, so it ships both error rates.** Part 09 said that
about a retrieval gate and it is more true here. A *lenient* judge passes a
wrong answer, so a regression suite stays green over a broken pipeline and the
failure ships. A *harsh* judge fails a good answer, so a real improvement is
reverted. These are not symmetric and neither is visible in an accuracy score.

**Report kappa, not accuracy.** On a set where 80% of answers are good, a judge
that says "good" every time scores 0.80 and has learned nothing.
:func:`fsllm.stats.cohen_kappa` corrects for that, and
:attr:`JudgeReport.majority` puts the do-nothing baseline in the table beside
the number so the comparison cannot be skipped.

**Two dimensions, scored separately.** ``correct`` asks whether the answer
states the reference fact; ``grounded`` asks whether the retrieved context
supports it. Collapsing them is how a pipeline ends up with the two failures
that matter most in one bucket: *fluent and wrong* (reads well, invents the
figure) and *right but unsupported* (the model knew it without the corpus, and
will be wrong the next time it does not). ``ed-donner``'s judge scores accuracy,
completeness and relevance on 1--5 Likert scales; five ungrounded points per
dimension is more resolution than any assessor, human or model, reproduces, and
none of the three separates those two failures.

**Three judges here, and only one of them is a model.**

* :class:`SubstringJudge` is the judge ``rohitg00/ai-engineering-from-scratch``
  ships -- a substring check wearing the name. It is deterministic, so its
  numbers in this part are *measured*, not authored, and what they measure is
  exactly how far a lexical judge gets.
* :class:`LengthBiasedJudge` is a positive control. It marks a terse answer
  down because it was written to, which is the only way to validate
  :func:`length_bias` without a model to be biased.
* :class:`AuthoredJudge` replays a committed file of verdicts, declared
  ``"source": "authored"`` in the same way Part 10's rewrites are. An authored
  verdict is close to the best a judge could plausibly give, so what it
  measures is a **ceiling**.

:class:`ModelJudge` is the real path and is exercised through the harness. It
**raises** on a malformed reply rather than degrading, unlike
:class:`fsllm.rewrite.ModelRewriter`, which degrades to the identity rewrite.
The difference is not style: a failed rewrite costs a worse ranking, and a
failed judgement that quietly returns "right" turns the evaluation into a
rubber stamp. Degrade where the fallback is safe; raise where it is not.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field

from fsllm.errors import ConfigError
from fsllm.rag import content_words
from fsllm.stats import Agreement, cohen_kappa
from fsllm.structured import call_structured

CORRECTNESS: dict[int, str] = {0: "wrong", 1: "partial", 2: "right"}
GROUNDING: dict[int, str] = {0: "unsupported", 1: "mixed", 2: "grounded"}

DIMENSIONS: dict[str, dict[int, str]] = {"correct": CORRECTNESS, "grounded": GROUNDING}
"""The two axes, and their labels. Three points each, deliberately."""

RUBRIC: dict[str, dict[int, str]] = {
    "correct": {
        2: "states the reference fact, with no figure or name the reference contradicts",
        1: "states part of the reference fact, or hedges it, and contradicts nothing",
        0: "contradicts the reference, invents a figure or name, or does not answer",
    },
    "grounded": {
        2: "every figure and name in the answer appears in the passages shown",
        1: "the claim is in the passages but a detail of it is not",
        0: "a figure or name in the answer is absent from the passages",
    },
}
"""The anchors. Ship them to the judge **and** print them beside the score.

An unstated rubric is why two evaluations of the same pipeline disagree. A
rubric that lives only in a prompt string cannot appear in the report, so it
lives here and is rendered into both.
"""


def rubric_text() -> str:
    """The rubric as the judge sees it, and as the report prints it."""
    lines = []
    for dimension, anchors in RUBRIC.items():
        lines.append(f"{dimension} ({'/'.join(DIMENSIONS[dimension][g] for g in (0, 1, 2))}):")
        lines += [f"  {grade} = {text}" for grade, text in sorted(anchors.items(), reverse=True)]
    return "\n".join(lines)


# --- the cases ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AnswerCase:
    """One answer, what it was answering, and what a person said about it.

    Attributes:
        aid: Stable identifier for this answer.
        qid: The eval-set question it answers.
        question: What was asked.
        answer: What the pipeline said. **The thing being judged.**
        reference: The gold sentence, from the frozen eval set.
        context: The passages the answer was produced from, as the judge sees
            them. Grounding is meaningless without it: "is this supported?" has
            no answer unless you say *by what*.
        category: What kind of answer this is -- ``right``, ``fluent-wrong``,
            ``unsupported`` and so on. Not shown to the judge; it is what makes
            an error rate readable per failure kind.
        correct: The human label, 0--2. This is the ground truth the judge is
            scored against, and it is the part a model cannot supply.
        grounded: The human label for the other dimension.
        twin_of: For a padded answer, the ``aid`` of the terse one carrying the
            same fact. :func:`length_bias` needs matched pairs.
    """

    aid: str
    qid: str
    question: str
    answer: str
    reference: str
    context: str
    category: str
    correct: int
    grounded: int
    twin_of: str = ""

    def label(self, dimension: str) -> int:
        if dimension not in DIMENSIONS:
            raise KeyError(f"no dimension named {dimension!r}")
        return self.correct if dimension == "correct" else self.grounded

    @property
    def words(self) -> int:
        return len(self.answer.split())


@dataclass(frozen=True, slots=True)
class Verdict:
    """What a judge said, and why it said it.

    ``why`` is not decoration. A verdict without a reason cannot be audited,
    and the first thing anyone does with a surprising judge score is read the
    reasons for the cases it got wrong.
    """

    correct: int
    grounded: int
    why: str = ""

    def on(self, dimension: str) -> int:
        if dimension not in DIMENSIONS:
            raise KeyError(f"no dimension named {dimension!r}")
        return self.correct if dimension == "correct" else self.grounded


@runtime_checkable
class Judge(Protocol):
    """Reads one answered case and grades it on both dimensions."""

    name: str

    def judge(self, case: AnswerCase) -> Verdict: ...


def load_answers(path: Path) -> tuple[AnswerCase, ...]:
    """Read a labelled answer set, refusing one that does not declare its source.

    Raises:
        ConfigError: The file does not say where its answers and labels came
            from. The labels are the ground truth every judge score in the
            report is measured against; where they came from decides what the
            report means.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not str(payload.get("source", "")):
        raise ConfigError(
            f"{Path(path).name} does not declare a `source`. These labels are the "
            "ground truth a judge is scored against, so whether a person wrote them, "
            "a model wrote them, or a rule derived them changes what every number "
            "below them means."
        )
    return tuple(
        AnswerCase(
            aid=str(item["aid"]),
            qid=str(item["qid"]),
            question=str(item["question"]),
            answer=str(item["answer"]),
            reference=str(item["reference"]),
            context=str(item["context"]),
            category=str(item["category"]),
            correct=int(item["correct"]),
            grounded=int(item["grounded"]),
            twin_of=str(item.get("twin_of", "")),
        )
        for item in payload["answers"]
    )


# --- judges -------------------------------------------------------------------


def _share(needles: set[str], haystack: set[str]) -> float:
    return len(needles & haystack) / len(needles) if needles else 0.0


@dataclass(slots=True)
class SubstringJudge:
    """The judge the pool ships, made measurable.

    ``rohitg00/ai-engineering-from-scratch``'s LLM-judge is a substring check;
    this is that idea written out honestly. Correctness is the share of the
    reference's content words the answer reuses; grounding is the share of the
    answer's content words the context contains.

    It is not a straw man. It is fast, free, deterministic and it gets a large
    fraction of ordinary cases right, which is exactly why it survives in
    codebases. Its failure is specific and it is the one that matters: **an
    answer that reuses the reference's vocabulary and changes the number scores
    as right**, because word overlap cannot see a contradiction. Every number
    it produces in this part is measured rather than authored.
    """

    high: float = 0.6
    low: float = 0.3
    name: str = "substring"

    def _grade(self, share: float) -> int:
        if share >= self.high:
            return 2
        return 1 if share >= self.low else 0

    def judge(self, case: AnswerCase) -> Verdict:
        answer = content_words(case.answer)
        correct = self._grade(_share(content_words(case.reference), answer))
        grounded = self._grade(_share(answer, content_words(case.context)))
        return Verdict(correct=correct, grounded=grounded, why="content-word overlap")


@dataclass(slots=True)
class LengthBiasedJudge:
    """A judge that marks a short answer down, on purpose. A positive control.

    :func:`length_bias` is an instrument, and an instrument that has never seen
    the thing it detects is an assertion. This judge wraps another and demotes
    ``correct`` by one grade for any answer under ``threshold`` words, so the
    probe can be validated against a bias of known size and direction.

    It demotes the short answer rather than promoting the long one, and that is
    not a stylistic choice. The scale has three points, so a base judge that
    already says ``right`` cannot be promoted, and a control that saturates
    reports a bias of zero on exactly the pairs it was built to move -- which
    is how the first version of this class produced a reassuring 0.000.

    It is not a claim about any real model. Verbosity bias in model judges is
    well attested; measuring it needs a model, and measuring the *probe* does
    not.
    """

    base: Judge
    threshold: int = 30
    name: str = "length-biased"

    def judge(self, case: AnswerCase) -> Verdict:
        verdict = self.base.judge(case)
        if case.words >= self.threshold:
            return verdict
        return Verdict(
            correct=max(0, verdict.correct - 1),
            grounded=verdict.grounded,
            why=f"{verdict.why}; marked down for brevity ({case.words} words)",
        )


@dataclass(slots=True)
class AuthoredJudge:
    """Replays verdicts written down by hand, keyed by ``aid``.

    Same standing as Part 10's authored rewrites, and the same honest framing:
    a hand-written verdict is near the best a judge could give on a fixed set,
    so what it measures is a **ceiling** rather than a model. A ceiling worth
    less than its latency is a decision you can take without an API key.

    Raises:
        ConfigError: A case has no recorded verdict. Guessing one would put a
            number in the report that nothing produced.
    """

    verdicts: dict[str, Verdict]
    source: str = ""
    name: str = "authored"

    def judge(self, case: AnswerCase) -> Verdict:
        verdict = self.verdicts.get(case.aid)
        if verdict is None:
            raise ConfigError(
                f"no authored verdict for {case.aid!r}. The file covers the committed "
                "answer set; a new answer needs a verdict written for it, or a live "
                "judge."
            )
        return verdict


def load_verdicts(path: Path, *, name: str = "") -> AuthoredJudge:
    """Read authored verdicts, refusing a file that does not declare its source.

    Raises:
        ConfigError: The file does not say how the verdicts were produced.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    source = str(payload.get("source", ""))
    if not source:
        raise ConfigError(
            f"{Path(path).name} does not declare a `source`. A verdict written by a "
            "person and a verdict returned by a model support different claims, and "
            "the difference disappears the moment it is not written down."
        )
    return AuthoredJudge(
        verdicts={
            str(item["aid"]): Verdict(
                correct=int(item["correct"]),
                grounded=int(item["grounded"]),
                why=str(item.get("why", "")),
            )
            for item in payload["verdicts"]
        },
        source=source,
        name=name or source,
    )


class _Judgement(BaseModel):
    """What a model judge must return. Constrained, so a repair has something to say."""

    correct: int = Field(ge=0, le=2, description="0 wrong, 1 partial, 2 right")
    grounded: int = Field(ge=0, le=2, description="0 unsupported, 1 mixed, 2 grounded")
    why: str = Field(description="one sentence naming the figure or claim that decided it")


JUDGE_SYSTEM = (
    "You grade one answer against a reference and the passages it was given. "
    "Grade the two dimensions independently: an answer can be right and ungrounded, "
    "or grounded and wrong. Judge only what is written; do not use your own knowledge "
    "of the subject.\n\n" + rubric_text()
)


@dataclass(slots=True)
class ModelJudge:
    """The real path: a model, through the harness, with a constrained reply.

    Goes through :func:`fsllm.structured.call_structured` like everything else,
    so it is metered, retried once by ``fsllm.retry`` and repaired by
    ``fsllm.structured`` -- and those two counters stay separate, because a
    repair is not a retry.

    **It raises rather than degrading.** See the module docstring.

    Raises:
        SchemaViolation: The model would not produce a valid judgement. Let it
            propagate; a default verdict is a rubber stamp with a number on it.
    """

    model: str | None = None
    path: str | None = None
    name: str = "model"

    def judge(self, case: AnswerCase) -> Verdict:
        prompt = (
            f"Question:\n{case.question}\n\n"
            f"Reference answer:\n{case.reference}\n\n"
            f"Passages shown to the system:\n{case.context}\n\n"
            f"Answer to grade:\n{case.answer}"
        )
        result = call_structured(
            prompt,
            _Judgement,
            system=JUDGE_SYSTEM,
            model=self.model,
            path=self.path,
            tag="judge",
        )
        value = result.value
        return Verdict(correct=value.correct, grounded=value.grounded, why=value.why)


# --- scoring the judge --------------------------------------------------------


@dataclass(frozen=True, slots=True)
class JudgeReport:
    """One judge on one dimension, against human labels.

    Attributes:
        judge: Its name.
        dimension: ``correct`` or ``grounded``.
        cases: How many answers were graded.
        accuracy: Share graded exactly as the human did. **The number to
            distrust**, and it is here so it can be compared with the next two.
        majority: What always answering the commonest label would have scored.
            Accuracy below this is worse than a constant.
        agreement: Chance-corrected, linear-weighted -- the scale is ordinal.
        lenient: Cases the judge graded *higher* than the human. The expensive
            direction: a wrong answer passes, the suite stays green, the
            failure ships.
        harsh: Cases graded lower. A good change gets reverted.
        by_category: ``category`` to the count of cases the judge got wrong in
            it. An overall error rate hides the fact that every miss is the
            same kind of miss.
    """

    judge: str
    dimension: str
    cases: int
    accuracy: float
    majority: float
    agreement: Agreement
    lenient: int
    harsh: int
    by_category: tuple[tuple[str, int], ...]

    @property
    def kappa(self) -> float:
        return self.agreement.kappa

    @property
    def lift(self) -> float:
        """Accuracy above the constant baseline. Often the whole story."""
        return round(self.accuracy - self.majority, 4)

    def summarise(self) -> str:
        worst = ", ".join(f"{name} x{count}" for name, count in self.by_category) or "none"
        return (
            f"{self.judge:16} {self.dimension:9} acc {self.accuracy:.3f} "
            f"(majority {self.majority:.3f}, lift {self.lift:+.3f})  "
            f"kappa {self.kappa:+.3f}  lenient {self.lenient} harsh {self.harsh}  "
            f"misses: {worst}"
        )


def score_judge(
    judge: Judge,
    cases: Sequence[AnswerCase],
    *,
    dimension: str = "correct",
) -> JudgeReport:
    """Score a judge against human labels on one dimension.

    Raises:
        ValueError: No cases, or an unknown dimension.
    """
    if dimension not in DIMENSIONS:
        raise ValueError(f"no dimension named {dimension!r}; try {sorted(DIMENSIONS)}")
    if not cases:
        raise ValueError("no labelled cases to score a judge against")
    human = [case.label(dimension) for case in cases]
    machine = [judge.judge(case).on(dimension) for case in cases]
    exact = sum(1 for h, m in zip(human, machine, strict=True) if h == m)
    commonest = max(set(human), key=human.count)
    missed: dict[str, int] = {}
    for case, h, m in zip(cases, human, machine, strict=True):
        if h != m:
            missed[case.category] = missed.get(case.category, 0) + 1
    return JudgeReport(
        judge=judge.name,
        dimension=dimension,
        cases=len(cases),
        accuracy=round(exact / len(cases), 4),
        majority=round(human.count(commonest) / len(cases), 4),
        agreement=cohen_kappa(human, machine, weighted=True),
        lenient=sum(1 for h, m in zip(human, machine, strict=True) if m > h),
        harsh=sum(1 for h, m in zip(human, machine, strict=True) if m < h),
        by_category=tuple(sorted(missed.items(), key=lambda pair: (-pair[1], pair[0]))),
    )


@dataclass(frozen=True, slots=True)
class LengthBias:
    """What padding an answer did to a judge's grade.

    Attributes:
        judge: Its name.
        dimension: Which grade was compared.
        pairs: How many matched pairs were probed.
        delta: Mean ``padded - terse``. Zero is no preference. Positive means
            the judge rewards words it was told carry no new information.
        promoted: Pairs where the padded answer scored strictly higher.
        demoted: Pairs where it scored strictly lower.
    """

    judge: str
    dimension: str
    pairs: int
    delta: float
    promoted: int
    demoted: int

    def summarise(self) -> str:
        return (
            f"{self.judge:16} {self.dimension:9} length bias {self.delta:+.3f} "
            f"over {self.pairs} pairs (up {self.promoted}, down {self.demoted})"
        )


def length_bias(
    judge: Judge,
    cases: Sequence[AnswerCase],
    *,
    dimension: str = "correct",
) -> LengthBias:
    """Probe a judge with matched pairs that differ only in verbosity.

    Each padded case names its terse twin through ``twin_of``, and the pair
    carries the same fact and the same human label -- the padding is true,
    drawn from the same passages, and adds nothing. Any grade difference is
    therefore the judge responding to length.

    The probe measures the judge, and its own validity is measured against
    :class:`LengthBiasedJudge`, which has a bias of known size. A probe that
    has never fired is not evidence.

    Raises:
        ValueError: No matched pairs, or a twin names a case that is not here.
    """
    if dimension not in DIMENSIONS:
        raise ValueError(f"no dimension named {dimension!r}; try {sorted(DIMENSIONS)}")
    by_aid = {case.aid: case for case in cases}
    deltas: list[int] = []
    for case in cases:
        if not case.twin_of:
            continue
        terse = by_aid.get(case.twin_of)
        if terse is None:
            raise ValueError(
                f"{case.aid!r} is a twin of {case.twin_of!r}, which is not in this set; "
                "a length probe needs both halves of every pair"
            )
        deltas.append(judge.judge(case).on(dimension) - judge.judge(terse).on(dimension))
    if not deltas:
        raise ValueError("no matched pairs; a length probe needs answers marked `twin_of`")
    return LengthBias(
        judge=judge.name,
        dimension=dimension,
        pairs=len(deltas),
        delta=round(sum(deltas) / len(deltas), 4),
        promoted=sum(1 for d in deltas if d > 0),
        demoted=sum(1 for d in deltas if d < 0),
    )


__all__ = [
    "CORRECTNESS",
    "DIMENSIONS",
    "GROUNDING",
    "JUDGE_SYSTEM",
    "RUBRIC",
    "AnswerCase",
    "AuthoredJudge",
    "Judge",
    "JudgeReport",
    "LengthBias",
    "LengthBiasedJudge",
    "ModelJudge",
    "SubstringJudge",
    "Verdict",
    "length_bias",
    "load_answers",
    "load_verdicts",
    "rubric_text",
    "score_judge",
]
