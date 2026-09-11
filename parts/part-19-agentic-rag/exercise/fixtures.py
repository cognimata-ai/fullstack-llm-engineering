"""Records, data and helpers shared by the starter, the solution and the grader.

Written down once so the three cannot drift. Nothing here needs a model, a key,
a network or a framework, and that is not a limitation of the exercise: what a
retrieval loop can possibly win is settled by the corpus before the loop is
built, what it costs is settled by its constructor before the first token, and
both are arithmetic.

The records are deliberately *this exercise's own* rather than imports from
:mod:`fsllm.decide` and :mod:`fsllm.agentic`. You are writing the arithmetic,
and handing you the library's version of it would leave nothing to write.
"""

from __future__ import annotations

import json
import pathlib
import re
from dataclasses import dataclass, field
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE.parent / "data"
"""This part's own fixtures.

Named from this file rather than counted up with ``parents[N]``. Part 13's
catalogue lives under ``part-13-agent-loop/data``, Part 16's graph specs under
``part-16-langgraph/data`` and Part 17's tool contracts under
``part-17-framework-landscape/data``; a relative hop lands on whichever part the
file was last copied into, and the failure is a plausible-looking wrong number
rather than a crash. It has happened eight times in this curriculum.
"""

POINTS: tuple[str, ...] = ("scope", "retrieve", "enough", "again")
"""The four decisions in a retrieval loop, in the order it reaches them.

Naming them is most of the work, because every RAG pipeline ever shipped makes
all four and usually writes down one. ``retrieve`` is answered *"yes, always"*
by a pipeline that always retrieves, and nobody has measured how often that is
wrong.
"""

KINDS: tuple[str, ...] = ("single", "join", "absent", "none")
"""What a question is, **measured** rather than assumed.

``single`` -- one retrieval at ``k`` holds the answer. A loop can only lose.
``join`` -- one does not and a second, differently-worded one does. The only
class where a loop has anything to win. ``absent`` -- nothing holds it at any
depth; every retry is pure cost. ``none`` -- the turn needs no retrieval at all.
"""

POLICIES: tuple[str, ...] = ("replace", "accumulate")
"""What a retry does with the passages the previous attempt already paid for.

``replace`` answers from the newest retrieval only: cheaper, and it is what the
audited production loop does. ``accumulate`` keeps everything: it cannot break a
chain and it is quadratic in attempts. Neither is wrong; not knowing which one
you shipped is.
"""

EVIDENCE: tuple[str, ...] = (
    "question",
    "failed_query",
    "grade_why",
    "passages",
    "attempt",
    "tried",
)
"""The six things a rewrite could be told, in the order a loop learns them.

Every one of them is computed by the audited loop on every attempt. Its rewrite
prompt has a slot for the first.
"""

TEMPLATES: dict[str, str] = {
    "jamwithai": (
        "You are a question re-writer that converts an input question to a better "
        "version that is optimized for retrieving relevant documents.\n\n"
        "Here is the initial question:\n{question}\n\n"
        "Formulate an improved question that will retrieve more relevant documents."
    ),
    "attempt-aware": (
        "Write a different search for this question.\n\nQuestion: {question}\nAttempt {attempt}.\n"
    ),
    "informed": (
        "The search below did not find an answer. Write one different search.\n\n"
        "Question: {question}\nQuery that failed: {failed_query}\n"
        "Why the result was rejected: {grade_why}\nWhat came back: {passages}\n"
        "Attempt {attempt}. Already tried: {tried}\n"
    ),
    "fixed": "Try again with different words.",
}
"""Four rewrite prompts. The first is reproduced from the audited source (MIT);
the others are what the same loop could be sending with no new information."""


@dataclass(frozen=True, slots=True)
class Reach:
    """What can reach one question's answer, measured on the corpus.

    Attributes:
        qid: Stable identifier.
        narrow: The first retrieval at ``k`` holds the fact.
        second: A differently-worded second query at ``k`` holds it.
        wider: One retrieval at a larger ``k`` holds it, with no second call.
    """

    qid: str
    narrow: bool
    second: bool
    wider: bool


@dataclass(frozen=True, slots=True)
class Case:
    """One labelled (question, context) pair for scoring a grader.

    Attributes:
        qid: Stable identifier.
        question: What was asked.
        context: What retrieval returned, as the grader would see it.
        gold: Whether this context can actually **answer**, not whether it looks
            related. That distinction is the measurement: a passage about the
            right topic that does not contain the figure is a false accept, and
            the loop will answer from it.
        layer: ``derived`` or ``authored``. Report the layers, never the blend.
    """

    qid: str
    question: str
    context: str
    gold: bool
    layer: str = "derived"


@dataclass(frozen=True, slots=True)
class Confusion:
    """A grader's four counts, keyed ``(gold, said)``.

    Attributes:
        counts: ``(can answer, said it can)`` to how many times.
    """

    counts: dict[tuple[bool, bool], int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def get(self, gold: bool, said: bool) -> int:
        return self.counts.get((gold, said), 0)


@dataclass(frozen=True, slots=True)
class Arm:
    """One configuration's row, with the three columns a ledger may not average.

    Attributes:
        name: Whose row this is.
        k: Passages per retrieval.
        retrievals: Retrievals allowed. ``k * retrievals`` is the **budget**.
        bound: How it was bounded, value and unit, e.g. ``"2 retrievals"``.
        tools: Whether the arm may call a tool.
        held: Per question, whether the final context held the answer.
    """

    name: str
    k: int
    retrievals: int
    bound: str
    tools: bool
    held: tuple[bool, ...] = ()

    @property
    def budget(self) -> int:
        return self.k * self.retrievals


@dataclass(frozen=True, slots=True)
class Cost:
    """The measured inputs to a cost model. Every one of them is read, not assumed.

    Attributes:
        prefix: Tokens re-sent on every call -- system prompt plus tool
            definitions. Part 17 measured a 1.44x spread across runtimes for the
            identical three functions, so read it from your own encoding.
        question: Tokens of the question, re-sent every call.
        passage: Tokens in one retrieved passage.
        k: Passages one retrieval returns inside the loop.
        wide: Passages the single wide call fetches.
        cap: Most retrievals the loop may make.
        accumulate: Whether a retry keeps the previous attempt's passages.
    """

    prefix: int
    question: int
    passage: int
    k: int
    wide: int
    cap: int = 2
    accumulate: bool = True

    @property
    def overhead(self) -> int:
        """What one call costs before a single passage is attached to it."""
        return self.prefix + self.question


_WORD = r"(?<!\w){}(?!\w)"


def holds(text: str, fact: str) -> bool:
    """Whether ``text`` carries ``fact``, matched on **token boundaries**.

    Given to you, and it is not a detail. A plain ``in`` finds a fabricated
    ``2`` inside ``SKU-0902`` and inside ``150.00``, so a groundedness check
    built on it passes every single-digit invention. :mod:`fsllm.rag` has the
    same function and a regression test for exactly that.
    """
    if not fact:
        return False
    return re.search(_WORD.format(re.escape(fact)), text) is not None


_SLOT = re.compile(r"\{(\w+)\}")


def placeholders(template: str) -> set[str]:
    """The ``{field}`` names a template has slots for. Given to you."""
    return set(_SLOT.findall(template))


def load_reaches(path: pathlib.Path | None = None) -> tuple[Reach, ...]:
    """The committed question set, read as reachability rows.

    Derived from ``questions.json``: ``narrow`` is the question's measured class
    being ``single``, ``second`` is it being ``single`` or ``join``, and
    ``wider`` is recorded per question by the generator.
    """
    payload = _read(path or DATA / "questions.json")
    out: list[Reach] = []
    for row in payload["questions"]:
        if row["kind"] == "none":
            continue
        out.append(
            Reach(
                qid=str(row["qid"]),
                narrow=row["kind"] == "single",
                second=row["kind"] in ("single", "join"),
                wider=bool(row.get("wider", row["kind"] == "single")),
            )
        )
    return tuple(out)


def load_cases(path: pathlib.Path | None = None) -> tuple[Case, ...]:
    """The committed grading set, two declared layers.

    Raises:
        ValueError: The file does not declare a ``source``. A labelled set whose
            provenance is unstated cannot support a claim about a grader.
    """
    payload = _read(path or DATA / "grades.json")
    if not payload.get("source"):
        raise ValueError(f"{path} does not declare a `source`")
    return tuple(
        Case(
            qid=str(row["qid"]),
            question=str(row["question"]),
            context=str(row["context"]),
            gold=bool(row["gold"]),
            layer=str(row.get("layer", "derived")),
        )
        for row in payload["cases"]
    )


def load_questions(path: pathlib.Path | None = None) -> tuple[dict[str, Any], ...]:
    """The committed question set, raw, for the checks that need the links."""
    payload = _read(path or DATA / "questions.json")
    return tuple(dict(row) for row in payload["questions"])


def _read(path: pathlib.Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def always_relevant(question: str, context: str) -> bool:
    """The grader single-shot RAG is using without saying so. Given to you."""
    return True


def length_grader(question: str, context: str) -> bool:
    """The audited loop's ``except`` branch, reproduced from its own code::

        except Exception as e:
            logger.error(f"LLM grading failed: {e}, falling back to heuristic")
            is_relevant = len(context.strip()) > 50

    Fifty characters is nine words, so this is ``always_relevant`` for any
    retrieval that returned anything at all.
    """
    return len(context.strip()) > 50
