"""Three RAG arms that differ only in who decides, and the ledger that compares them.

The ToC's brief for this part names three configurations -- single-shot RAG, RAG
with a rewrite when the grade comes back bad, and a full agentic loop -- and the
gap it names is that nobody in the audited pool measures them against each
other. This module is that comparison, built so that as much of it as possible
is settled before a token is spent.

**The three arms are one program.** :class:`SingleShot` is
:class:`GradeAndRewrite` with :class:`fsllm.decide.AlwaysRelevant` in it; that is
not a trick, it is what single-shot RAG *is* once the decision is written down.
:class:`AgenticLoop` wraps Part 13's :class:`fsllm.agent.ToolLoop` with retrieval
registered as a tool, which is the capstone's own wiring since v0.13. Holding
the retriever, the reader, the corpus and the bound fixed across the three is
what makes a difference between them a property of the decision.

**Three column classes, and the table says which is which.** Part 18 settled
this and Part 19 needs it more, because "the agent retrieved better" is an
accuracy claim and accuracy moves when a vendor ships a checkpoint:

* *arithmetic* -- :func:`shape` and :class:`fsllm.decide.BreakEven`. Closed
  forms, computed from a constructor, before anything runs.
* *measured* -- calls, passages, prompt tokens, and whether the final context
  holds the answer. The retriever is real and no model is involved.
* *fixture* -- whether the reader produced the answer. A fact about
  ``behaviours.json``, and :func:`load_behaviours` refuses a file that does not
  say so.

**The axis nobody names.** When a loop retrieves a second time, does it keep the
first attempt's passages or throw them away? :data:`POLICIES` is that choice and
both are shipped. ``jamwithai``'s loop replaces -- ``get_latest_context`` walks
the message list backwards and returns the *most recent* tool message, so the
answerer never sees attempt one -- while the state itself accumulates every
attempt through ``add_messages`` and checkpoints them. So it pays to keep
passages that nothing reads, and answers from a context missing the half of the
chain it already had. :func:`chain` is the measurement, and on this corpus's
twelve two-hop questions it is the difference between a cited answer and a
fluent one.

**The third refusal column.** Part 14's ledger refuses to average across
``tools``; Part 18's refuses to average across ``bound``. This one adds
``budget`` -- the passages an arm was allowed to see. *"The same k"* is ambiguous
for a loop in exactly the way *"the same bound"* was ambiguous for a team, and
the ambiguous reading is the flattering one again: an arm that retrieves three
times at ``k=5`` has read fifteen passages, and its honest baseline is
single-shot at fifteen, not at five. Without the column the headline is a
context-budget comparison wearing an agency costume.

Nothing here needs a network. The retrieval side is Parts 07 to 12's, the loop
is Part 13's, the graders are :mod:`fsllm.decide`'s. Authored here; the arm
shapes are adapted from ``jamwithai/production-agentic-rag-course`` (MIT). See
``parts/part-19-agentic-rag/REFERENCES.md``.
"""

from __future__ import annotations

import json
import pathlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol, runtime_checkable

from fsllm.agent import AgentRun, BaseLoop, replay
from fsllm.decide import (
    Decision,
    Grade,
    Grader,
    Point,
)
from fsllm.embed import Hit, Retriever
from fsllm.errors import ConfigError
from fsllm.rag import Context, Reader, assemble, fact_in
from fsllm.react import Action
from fsllm.rewrite import Rewriter
from fsllm.stats import Comparison, compare
from fsllm.types import Usage

__all__ = [
    "POLICIES",
    "AgenticLoop",
    "Arm",
    "BehaviourReader",
    "Budget",
    "Chain",
    "GradeAndRewrite",
    "Policy",
    "Question",
    "RagLedger",
    "RagRow",
    "RagRun",
    "Retrieval",
    "Shape",
    "SingleShot",
    "budget_of",
    "chain",
    "compare_arms",
    "earns_its_keep",
    "load_behaviours",
    "load_questions",
    "script_for",
    "shape",
    "wasted_after",
]

Policy = Literal["replace", "accumulate"]

POLICIES: tuple[Policy, ...] = ("replace", "accumulate")
"""What a retry does with the passages the previous attempt already paid for.

``replace`` answers from the newest retrieval only. It is what the audited
production loop does, it is cheaper, and it is the one that silently breaks a
chain: on a two-hop question the first attempt found the bridge and the second
found the fact, and answering from the second alone produces a right answer with
no evidence that it applies to what was asked.

``accumulate`` keeps everything. It cannot break a chain and it is quadratic in
attempts -- attempt three re-sends attempts one and two, including passages this
loop's own grader has already rejected.

Neither is wrong. What is wrong is not knowing which one you shipped.
"""


@dataclass(frozen=True, slots=True)
class Retrieval:
    """One retrieval a run made, and what it was worth.

    Attributes:
        query: What was actually searched for. Differs from the question the
            moment one rewrite has happened, which is why it is recorded
            separately.
        hits: The ranking, carrying its chunks. Part 10's rule -- combine ranks,
            not scores, and carry the chunk with the score -- so a misalignment
            is unrepresentable rather than tested for.
        step: Which step of the run issued it.
        kept: Whether the grade that followed accepted it.
    """

    query: str
    hits: tuple[Hit, ...]
    step: int
    kept: bool = True

    @property
    def passages(self) -> int:
        return len(self.hits)

    @property
    def text(self) -> str:
        return "\n\n".join(hit.chunk.text for hit in self.hits)

    @property
    def chars(self) -> int:
        return len(self.text)


@dataclass(frozen=True, slots=True)
class RagRun:
    """One question, answered by one arm, with every decision it made on the way.

    Attributes:
        arm: Whose run this is.
        question: What was asked.
        answer: What came back.
        context: The context the answer was actually produced from. Under
            ``replace`` this is the last retrieval; under ``accumulate`` it is
            all of them.
        retrievals: Every retrieval, in order, including the rejected ones --
            they were paid for.
        decisions: Every decision, in order, with the step it was made at.
        calls: Model calls. Counted rather than derived, because a rewrite call
            and a grade call are both calls and only one of them carries
            passages.
        carried: Passages in each call's prompt, in order. **This is what the
            bill is for**, and it is recorded rather than inferred because the
            two policies differ in exactly this and nothing else. A cost model
            that counts retrievals is counting the cheap half: a retrieval
            happens once and the passages it returned are re-sent on every call
            after it.
        usage: Token totals, when a model was involved.
        cost_usd: Spend, when a model was involved.
        stop: ``answered``, ``capped``, ``refused`` or ``no-retrieval``.
        detail: One line saying what ``stop`` meant here.
    """

    arm: str
    question: str
    answer: str
    context: Context
    retrievals: tuple[Retrieval, ...] = ()
    decisions: tuple[Decision, ...] = ()
    calls: int = 0
    carried: tuple[int, ...] = ()
    usage: Usage = field(default_factory=Usage)
    cost_usd: float = 0.0
    stop: str = "answered"
    detail: str = ""

    @property
    def attempts(self) -> int:
        """Retrievals issued. **Not the cap** -- see :func:`fsllm.decide.expected_attempts`."""
        return len(self.retrievals)

    @property
    def fetched(self) -> int:
        """Passages fetched over the whole run, rejected ones included."""
        return sum(r.passages for r in self.retrievals)

    @property
    def held(self) -> int:
        """Passages in the final context. Under ``replace`` this is below :attr:`fetched`."""
        return len(self.context.passages)

    @property
    def sent(self) -> int:
        """Passage-sends: passages summed over every prompt that carried any."""
        return sum(self.carried)

    @property
    def distinct(self) -> int:
        """Distinct passages fetched. Two attempts can return the same chunk."""
        return len({hit.chunk.text for found in self.retrievals for hit in found.hits})

    @property
    def duplicates(self) -> int:
        """Passages fetched more than once.

        Not the same as :attr:`discarded` and worth separating: a duplicate was
        paid for by the retriever and costs nothing extra in the prompt, while a
        discard was paid for and then thrown away. Blending them would let an
        accumulating arm look wasteful for the one thing it does not do.
        """
        return self.fetched - self.distinct

    @property
    def discarded(self) -> int:
        """Distinct passages fetched and absent from the final context.

        The replacing policy's bill, and zero under ``accumulate`` by
        construction.
        """
        return self.distinct - self.held

    def decided(self, point: Point) -> tuple[Decision, ...]:
        return tuple(d for d in self.decisions if d.point == point)

    def holds(self, fact: str) -> bool:
        """Whether the final context carries the fact, on token boundaries.

        The *retrieval* column. A reader that fails on a context holding the
        answer is a reader failure; Part 09 settled that the two must be
        separable or a pipeline cannot be blamed.
        """
        return fact_in(self.context.text, fact)

    def summary(self) -> str:
        return (
            f"{self.arm}: {self.attempts} retrieval(s), {self.calls} call(s), "
            f"{self.fetched} passage(s) fetched and {self.held} held, stop={self.stop}"
        )


@runtime_checkable
class Arm(Protocol):
    """One way of getting from a question to an answer.

    The three properties beside :meth:`run` are the ledger's refusal columns.
    They exist on the protocol rather than in a caption because Part 14 found
    three of four patterns scoring zero on lookup tasks for want of a tool loop,
    and the row that would have said so was a comment.
    """

    @property
    def name(self) -> str: ...

    @property
    def bound(self) -> str: ...

    @property
    def budget(self) -> int: ...

    def run(self, question: str) -> RagRun: ...


# --- the arms ------------------------------------------------------------------


@dataclass(slots=True)
class SingleShot:
    """Retrieve once, answer. The baseline, and the thing to beat.

    Written as an arm rather than as a special case so that its ``budget`` is a
    column rather than an assumption. A single-shot arm at ``k=20`` and an
    agentic arm that retrieves four times at ``k=5`` have read the same twenty
    passages, and comparing the agentic arm to single-shot at ``k=5`` instead is
    the mistake this whole module is arranged to make impossible.

    Attributes:
        retriever: Any Part 07 retriever.
        reader: Any Part 09 reader.
        k: Passages to fetch.
        budget_chars: Passed to :func:`fsllm.rag.assemble`.
    """

    retriever: Retriever
    reader: Reader
    k: int = 5
    budget_chars: int = 6_000
    name: str = "single-shot"

    @property
    def bound(self) -> str:
        return "1 retrieval"

    @property
    def budget(self) -> int:
        return self.k

    def run(self, question: str) -> RagRun:
        hits = tuple(self.retriever.search(question, self.k))
        found = Retrieval(query=question, hits=hits, step=0, kept=True)
        context = assemble(hits, budget_chars=self.budget_chars)
        answer = self.reader.read(question, context.text)
        return RagRun(
            arm=self.name,
            question=question,
            answer=answer,
            context=context,
            retrievals=(found,),
            decisions=(
                Decision("retrieve", True, 0, "single-shot: retrieval is unconditional"),
                Decision("enough", True, 0, "single-shot: the first retrieval is the only one"),
            ),
            calls=1,
            carried=(len(context.passages),),
            detail="one retrieval, one call",
        )


@dataclass(slots=True)
class GradeAndRewrite:
    """Retrieve, grade, and on a bad grade rewrite the query and retrieve again.

    The middle configuration: the self-RAG shape, and the one the audited
    production loop implements as a LangGraph cycle. Adapted from
    ``jamwithai/production-agentic-rag-course`` (MIT) -- same nodes, same order,
    same cap-before-the-request. Three things are different and each is a
    finding rather than a preference:

    * The **policy** is explicit. The audited loop replaces, by walking its
      message list backwards for the newest tool message; here that is
      ``policy="replace"`` and the alternative is a constructor argument.
    * The rewrite is handed the evidence, when the template has slots for it.
      :func:`fsllm.decide.blind` says the shipped template has slots for one of
      six, which is why a deterministic rewriter under it re-issues one query
      until the cap stops it.
    * A rejected retrieval is **recorded**, not dropped. ``RagRun.discarded`` is
      what the replacing policy paid for and threw away, and no audited loop
      reports it.

    Attributes:
        retriever: Any Part 07 retriever.
        reader: Any Part 09 reader.
        grader: Decides ``enough``. :class:`fsllm.decide.AlwaysRelevant` turns
            this arm into :class:`SingleShot` exactly.
        rewriter: Produces the next query. Part 10's protocol.
        k: Passages per retrieval.
        cap: Most retrievals. Checked **before** the retrieval is issued.
        policy: What a retry does with the previous passages.
    """

    retriever: Retriever
    reader: Reader
    grader: Grader
    rewriter: Rewriter
    k: int = 5
    cap: int = 2
    policy: Policy = "replace"
    budget_chars: int = 6_000
    name: str = "grade-and-rewrite"

    def __post_init__(self) -> None:
        if self.cap < 1:
            raise ConfigError(f"a loop makes at least one retrieval, got a cap of {self.cap}")
        if self.policy not in POLICIES:
            raise ConfigError(f"policy must be one of {POLICIES}, got {self.policy!r}")

    @property
    def bound(self) -> str:
        return f"{self.cap} retrievals"

    @property
    def budget(self) -> int:
        """Passages this arm may read. The cap times ``k``, not ``k``.

        The number that makes the comparison honest, and the reason it is a
        property rather than a comment.
        """
        return self.k * self.cap

    def run(self, question: str) -> RagRun:
        retrievals: list[Retrieval] = []
        decisions: list[Decision] = []
        carried: list[int] = []
        query = question
        calls = 0
        grade = Grade(False, "")
        for attempt in range(self.cap):
            # The cap is read here, before the retrieval is built. Part 15 found
            # exactly one third-party runtime checking a bound before spending;
            # the audited loop is the second, and it is worth the credit.
            hits = tuple(self.retriever.search(query, self.k))
            found = Retrieval(query=query, hits=hits, step=attempt, kept=True)
            retrievals.append(found)
            decisions.append(Decision("retrieve", True, attempt, f"query {query!r}"))
            context = self._context(retrievals)
            grade = self.grader.grade(question, context.text)
            calls += 1
            carried.append(len(context.passages))
            decisions.append(Decision("enough", grade.relevant, attempt, grade.why))
            if grade.relevant:
                break
            retrievals[-1] = replace(found, kept=False)
            last = attempt == self.cap - 1
            decisions.append(
                Decision(
                    "again",
                    not last,
                    attempt,
                    "cap reached" if last else "rewriting and retrieving again",
                )
            )
            if last:
                break
            query = self.rewriter.rewrite(question).resolved
            calls += 1
            # The rewrite call carries no passages: the shipped template has no
            # slot for them. See fsllm.decide.blind.
            carried.append(0)
        context = self._context(retrievals)
        answer = self.reader.read(question, context.text)
        calls += 1
        carried.append(len(context.passages))
        stop = "answered" if grade.relevant else "capped"
        return RagRun(
            arm=self.name,
            question=question,
            answer=answer,
            context=context,
            retrievals=tuple(retrievals),
            decisions=tuple(decisions),
            calls=calls,
            carried=tuple(carried),
            stop=stop,
            detail=(
                f"{len(retrievals)} retrieval(s) under a cap of {self.cap}, {self.policy} policy"
            ),
        )

    def _context(self, retrievals: Sequence[Retrieval]) -> Context:
        """Assemble under the policy. One line, and it decides the whole cost shape."""
        if self.policy == "replace":
            hits: list[Hit] = list(retrievals[-1].hits)
        else:
            seen: set[str] = set()
            hits = []
            for found in retrievals:
                for hit in found.hits:
                    if hit.chunk.text in seen:
                        continue
                    seen.add(hit.chunk.text)
                    hits.append(hit)
        ranked = [replace(hit, rank=position) for position, hit in enumerate(hits)]
        return assemble(ranked, budget_chars=self.budget_chars)


@dataclass(slots=True)
class AgenticLoop:
    """Part 13's tool loop with retrieval registered as a tool the model may choose.

    This is the configuration the capstone has had since v0.13, and reading it
    as an arm rather than as a product feature is the whole of Part 19: the
    model decides ``retrieve`` and ``again`` for itself, with no grader and no
    rewrite node, and the two costs that buys are a wasted call and a question
    answered from nothing.

    It is an adapter, not a new loop. ``run`` drives the supplied loop with a
    scripted model and reads the resulting :class:`fsllm.agent.AgentRun` back as
    a :class:`RagRun`, so every Part 13 and Part 15 instrument still applies and
    nothing about the loop is re-implemented here.

    Attributes:
        loop: The loop, with its registry already holding a retrieval tool.
        script: Question to the turns the scripted model takes.
        searches: Question to the queries the loop's tool actually ran, filled
            in by the caller's tool so the retrievals can be recorded.
        k: Passages per search, for the budget column only.
        tool: Name of the retrieval tool in the registry.
    """

    loop: BaseLoop
    script: Mapping[str, Sequence[Action | str]]
    retrievals_for: Mapping[str, Sequence[Retrieval]] = field(default_factory=dict)
    k: int = 5
    tool: str = "search"
    budget_chars: int = 6_000
    name: str = "agentic-loop"

    @property
    def bound(self) -> str:
        return f"{self.loop.limits.max_steps} steps"

    @property
    def budget(self) -> int:
        return self.k * self.loop.limits.max_steps

    def run(self, question: str) -> RagRun:
        turns = self.script.get(question)
        if turns is None:
            raise ConfigError(
                f"no script for {question!r}. A scripted arm measures the loop, not the "
                "model; a question with no script would measure the fake provider's "
                "canned reply instead."
            )
        run: AgentRun = replay(self.loop, question, list(turns))
        return self.from_run(run, self.retrievals_for.get(question, ()))

    def from_run(self, run: AgentRun, retrievals: Sequence[Retrieval]) -> RagRun:
        """Read a Part 13 run as a RAG run. Nothing is recomputed, only renamed."""
        seen: set[str] = set()
        hits: list[Hit] = []
        carried: list[int] = []
        for found in retrievals:
            for hit in found.hits:
                if hit.chunk.text in seen:
                    continue
                seen.add(hit.chunk.text)
                hits.append(hit)
        ranked = [replace(hit, rank=position) for position, hit in enumerate(hits)]
        # A loop re-sends its whole conversation every step, so a passage
        # retrieved at step i is in the prompt of every step after it. Part 13
        # measured that as quadratic; the passages are the multiplier.
        running = 0
        for index in range(len(run.steps)):
            carried.append(running)
            if index < len(retrievals):
                running = len({h.chunk.text for f in retrievals[: index + 1] for h in f.hits})
        decisions: list[Decision] = []
        for index, step in enumerate(run.steps):
            searched = any(call.name == self.tool for call in step.calls)
            decisions.append(
                Decision(
                    "retrieve" if index == 0 else "again",
                    searched,
                    index,
                    f"{len(step.calls)} tool call(s)",
                )
            )
        return RagRun(
            arm=self.name,
            question=run.question,
            answer=run.answer,
            context=assemble(ranked, budget_chars=self.budget_chars) if ranked else _empty(),
            retrievals=tuple(retrievals),
            decisions=tuple(decisions),
            calls=len(run.steps),
            carried=tuple(carried),
            usage=run.usage,
            cost_usd=run.cost_usd,
            stop="answered" if run.answered else str(run.stop),
            detail=run.detail,
        )


def _empty() -> Context:
    return Context(text="", passages=(), dropped=0, budget_chars=0)


# --- what the shape costs, before it runs -------------------------------------


@dataclass(frozen=True, slots=True)
class Shape:
    """An arm's cost, in closed form, from its constructor.

    Part 14 priced four agentic patterns this way and Part 18 four topologies.
    The retrieval loop adds one term neither of them had: **passages are
    prompt**, and under an accumulating policy the number of passage-tokens is
    quadratic in attempts while the call count is linear. A cap on steps is not
    a cap on spend, for the third time in this curriculum.

    Attributes:
        arm: Whose shape this is.
        calls: Model calls at the worst case.
        retrievals: Retrievals at the worst case.
        fetched: Passages fetched at the worst case.
        held: Passages in the final context at the worst case.
        passage_sends: Times a passage appears in some prompt, summed. This is
            the number that is quadratic, and it is what you are billed for.
        prompt_order: ``linear`` or ``quadratic`` in the attempt count.
        formula: The closed form, written out, so a measurement can check it.
    """

    arm: str
    calls: int
    retrievals: int
    fetched: int
    held: int
    passage_sends: int
    prompt_order: str
    formula: str

    def summarise(self) -> str:
        return (
            f"{self.arm}: {self.calls} call(s), {self.retrievals} retrieval(s), "
            f"{self.fetched} passage(s) fetched, {self.held} held, "
            f"{self.passage_sends} passage-send(s), {self.prompt_order} -- {self.formula}"
        )


def shape(arm: Arm) -> Shape:
    """The worst-case cost of an arm, computed from its constructor.

    Raises:
        ConfigError: ``arm`` is not one of the three shipped arms. A shape is a
            closed form, and a closed form for an arbitrary object is a guess.
    """
    if isinstance(arm, SingleShot):
        return Shape(
            arm=arm.name,
            calls=1,
            retrievals=1,
            fetched=arm.k,
            held=arm.k,
            passage_sends=arm.k,
            prompt_order="linear",
            formula="1 call, k passages, sent once",
        )
    if isinstance(arm, GradeAndRewrite):
        attempts = arm.cap
        # one grade per attempt, one rewrite per retry, one answer
        calls = attempts + (attempts - 1) + 1
        if arm.policy == "accumulate":
            graded = sum(j * arm.k for j in range(1, attempts + 1))
            held = attempts * arm.k
            order = "quadratic"
            formula = (
                f"({attempts} grades + {attempts - 1} rewrites + 1 answer) calls; "
                f"passages sent k*r(r+1)/2 + k*r with k={arm.k}, r={attempts}"
            )
        else:
            graded = attempts * arm.k
            held = arm.k
            order = "linear"
            formula = (
                f"({attempts} grades + {attempts - 1} rewrites + 1 answer) calls; "
                f"passages sent k*(r+1) with k={arm.k}, r={attempts}"
            )
        return Shape(
            arm=arm.name,
            calls=calls,
            retrievals=attempts,
            fetched=attempts * arm.k,
            held=held,
            passage_sends=graded + held,
            prompt_order=order,
            formula=formula,
        )
    if isinstance(arm, AgenticLoop):
        steps = arm.loop.limits.max_steps
        # A loop re-sends its whole conversation every step, so every passage
        # retrieved at step i is in the prompt of every step after it. Part 13
        # measured that as quadratic in steps; the passages are the multiplier.
        sends = sum(arm.k * (steps - i) for i in range(steps))
        return Shape(
            arm=arm.name,
            calls=steps,
            retrievals=steps,
            fetched=steps * arm.k,
            held=steps * arm.k,
            passage_sends=sends,
            prompt_order="quadratic",
            formula=f"s steps, k passages each, sent k*s(s+1)/2 with k={arm.k}, s={steps}",
        )
    raise ConfigError(
        f"no closed form for {type(arm).__name__}. A shape is arithmetic about a known "
        "construction; inferring one from a run would make it a measurement wearing a "
        "closed form's name."
    )


@dataclass(frozen=True, slots=True)
class Budget:
    """The passages an arm is allowed to read. The third refusal column.

    Attributes:
        arm: Whose budget this is.
        k: Passages per retrieval.
        retrievals: Retrievals allowed.
        passages: The product, and the number two arms must match on before
            their accuracies are put in the same table.
    """

    arm: str
    k: int
    retrievals: int

    @property
    def passages(self) -> int:
        return self.k * self.retrievals


def budget_of(arm: Arm) -> Budget:
    """An arm's passage budget, for the ledger's refusal."""
    if isinstance(arm, SingleShot):
        return Budget(arm.name, arm.k, 1)
    if isinstance(arm, GradeAndRewrite):
        return Budget(arm.name, arm.k, arm.cap)
    if isinstance(arm, AgenticLoop):
        return Budget(arm.name, arm.k, arm.loop.limits.max_steps)
    raise ConfigError(f"no budget for {type(arm).__name__}")


# --- what the run wasted, and what it broke -----------------------------------


def wasted_after(run: RagRun, fact: str) -> int:
    """Calls made after the answer was already in hand.

    Part 15's ``lead`` column, inverted. There, a detector that fires on the last
    call is a true positive that prevented nothing. Here, a loop that keeps
    retrieving after the first attempt already held the answer has spent real
    money on a decision it got wrong in the cheap direction -- and no precision
    or recall says so, because the run ended correct.

    Returns zero when the answer was never held, which is not the same thing and
    must not be read as "nothing was wasted": nothing was *gained*. Read it
    beside :meth:`RagRun.holds`.
    """
    held_at: int | None = None
    seen: list[Hit] = []
    for found in run.retrievals:
        seen.extend(found.hits)
        if fact_in("\n\n".join(hit.chunk.text for hit in seen), fact):
            held_at = found.step
            break
    if held_at is None:
        return 0
    after = sum(1 for d in run.decisions if d.step > held_at and d.point in ("retrieve", "enough"))
    return after


@dataclass(frozen=True, slots=True)
class Chain:
    """Which links of a multi-hop answer survived into the final context.

    A two-hop question names one thing and asks about another: *what is the lead
    time on SKU-0907* names a stock code and wants a supplier's terms. The
    answer is in the supplier's document and the connection is in another, so a
    context holding only the second produces the right figure with nothing tying
    it to the question. Part 10's :func:`fsllm.cite.verify` drew the same line
    between a misattributed claim and an invented one; this draws it before the
    reader gets a chance.

    Attributes:
        present: Links the final context carries.
        missing: Links it does not.
    """

    present: tuple[str, ...]
    missing: tuple[str, ...]

    @property
    def whole(self) -> bool:
        return not self.missing

    def summarise(self) -> str:
        if self.whole:
            return f"whole: {', '.join(self.present) or 'nothing to check'}"
        return f"broken: missing {', '.join(self.missing)}"


def chain(run: RagRun, links: Sequence[str]) -> Chain:
    """Which of a question's links the final context holds, on token boundaries."""
    text = run.context.text
    present = tuple(link for link in links if fact_in(text, link))
    missing = tuple(link for link in links if not fact_in(text, link))
    return Chain(present=present, missing=missing)


# --- the fixture side ----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Question:
    """One labelled question, and what an answer to it must contain.

    Attributes:
        qid: Stable identifier.
        question: What is asked.
        kind: ``single`` (one retrieval answers), ``join`` (needs two),
            ``count`` (needs the whole corpus) or ``none`` (needs no retrieval).
            **Report the split.** A set of only the first kind measures how well
            a corpus was written.
        fact: What the answer must carry, matched on token boundaries.
        links: The chain an answer has to be grounded in, near end first.
        second: The query a rewriter would need to produce for the second hop,
            authored so the arm's ceiling is measurable rather than a model's.
        wider: One retrieval at a larger ``k`` holds the fact, with no second
            call. The column that stops the headroom being read as the loop's:
            most of it is usually reachable by a bigger ``k`` for one call.
        layer: ``derived`` or ``authored``.
        note: Why this question is in the set.
    """

    qid: str
    question: str
    kind: str
    fact: str
    links: tuple[str, ...] = ()
    second: str = ""
    wider: bool = False
    layer: str = "derived"
    note: str = ""

    @property
    def needs_retrieval(self) -> bool:
        return self.kind != "none"


def load_questions(path: str | pathlib.Path) -> tuple[Question, ...]:
    """Read the labelled question set, refusing a file that does not declare its source.

    Raises:
        ConfigError: No ``source`` key, or a question in an undeclared layer.
    """
    payload = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    source = payload.get("source")
    if not source:
        raise ConfigError(
            f"{path} does not declare a `source`. Part 19's accuracy column is a fact "
            "about this file before it is a fact about any arm."
        )
    declared = set(str(source).split("+"))
    out: list[Question] = []
    for row in payload["questions"]:
        layer = str(row.get("layer", "derived"))
        if layer not in declared:
            raise ConfigError(
                f"question {row.get('qid')!r} is in layer {layer!r}, undeclared by {path}"
            )
        out.append(
            Question(
                qid=str(row["qid"]),
                question=str(row["question"]),
                kind=str(row["kind"]),
                fact=str(row["fact"]),
                links=tuple(str(x) for x in row.get("links", ())),
                second=str(row.get("second", "")),
                wider=bool(row.get("wider", False)),
                layer=layer,
                note=str(row.get("note", "")),
            )
        )
    return tuple(out)


def load_behaviours(path: str | pathlib.Path) -> dict[str, dict[str, Any]]:
    """Read the authored reader behaviours, refusing a file that does not declare itself.

    Raises:
        ConfigError: No ``source`` key, or a behaviour that does not declare
            what it needs. A behaviour with no ``needs`` answers whatever the
            context says, which asserts that retrieval does not matter -- the
            exact thing this part is measuring.
    """
    payload = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if not payload.get("source"):
        raise ConfigError(
            f"{path} does not declare a `source`. One authored behaviour per question is "
            "what makes the accuracy column a fact about this file, and a file that does "
            "not say so is a lie."
        )
    out: dict[str, dict[str, Any]] = {}
    for qid, row in payload["behaviours"].items():
        if "needs" not in row:
            raise ConfigError(
                f"behaviour {qid!r} declares no `needs`. A reader that answers without "
                "checking the context asserts the retrieval was irrelevant."
            )
        out[str(qid)] = dict(row)
    return out


@dataclass(frozen=True, slots=True)
class BehaviourReader:
    """A scripted reader that answers only when the context carries what it needs.

    Part 18's rule, one boundary over: *a fixture that cannot see the packet
    asserts the boundary is lossless*. A reader scripted to return the gold
    answer whatever the context contains would hide the entire finding behind an
    authored string, and every arm would score 1.000. This one declares per
    question which facts it needs, so changing only the retrieval changes the
    answer -- which is what makes the accuracy column a measurement of the arm
    and a fact about the file at the same time, and the chapter says both.

    Attributes:
        behaviours: Question text to its authored behaviour.
        name: For the record.
    """

    behaviours: Mapping[str, Mapping[str, Any]]
    name: str = "behaviour"

    def read(self, question: str, context: str) -> str:
        found = self.behaviours.get(question)
        if found is None:
            raise ConfigError(
                f"no authored behaviour for {question!r}; a scripted reader cannot "
                "improvise, and one that could would be measuring a model."
            )
        needs = [str(x) for x in found.get("needs", ())]
        if all(fact_in(context, need) for need in needs):
            return str(found["answer"])
        return str(found.get("missing", "I could not find that in the documents."))


def script_for(behaviour: Mapping[str, Any], context: str) -> str:
    """Render one behaviour against the context an arm actually assembled.

    Exposed separately from :class:`BehaviourReader` because a fixture generator
    has to be able to check the dependence before writing the file: a behaviour
    whose answer does not change when the context loses a fact is a behaviour
    that would make every arm score the same.
    """
    needs = [str(x) for x in behaviour.get("needs", ())]
    if all(fact_in(context, need) for need in needs):
        return str(behaviour["answer"])
    return str(behaviour.get("missing", "I could not find that in the documents."))


# --- the ledger ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RagRow:
    """One arm on one question, with the three columns that stop rows being averaged.

    Attributes:
        arm: Whose row this is.
        qid: Which question.
        kind: The question's class, so a join and a greeting are never averaged.
        held: The final context carries the answer. *Measured*, no model.
        whole: The chain survived into the context. *Measured*, no model.
        answered: The reader produced the answer. *Fixture* -- a fact about
            ``behaviours.json``, which declares it.
        calls: Model calls.
        fetched: Passages fetched.
        sent: Passage-sends, which is what the bill is for.
        budget: Passages the arm was allowed. **A refusal column.**
        bound: How the arm was bounded, value and unit. **A refusal column**,
            and it refuses on the *unit* only: one retrieval against two is the
            treatment, two retrievals against three steps is an ambiguity.
        tools: Whether the arm could call a tool. **A refusal column**, Part
            14's, kept because an agentic arm has one and the other two do not.
    """

    arm: str
    qid: str
    kind: str
    held: bool
    whole: bool
    answered: bool
    calls: int
    fetched: int
    sent: int
    budget: int
    bound: str
    tools: bool


@dataclass(frozen=True, slots=True)
class RagLedger:
    """Rows from several arms, and the three refusals that keep them honest."""

    rows: tuple[RagRow, ...]

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def arms(self) -> tuple[str, ...]:
        seen: list[str] = []
        for row in self.rows:
            if row.arm not in seen:
                seen.append(row.arm)
        return tuple(seen)

    def select(self, arm: str, *, kind: str | None = None) -> tuple[RagRow, ...]:
        return tuple(
            row for row in self.rows if row.arm == arm and (kind is None or row.kind == kind)
        )

    def outcomes(
        self, arm: str, *, column: str = "held", kind: str | None = None
    ) -> tuple[float, ...]:
        """Per-question scores for one arm, for :func:`fsllm.stats.compare`.

        Raises:
            ConfigError: ``column`` is not one of the three outcome columns.
                Naming them is deliberate: ``held`` and ``whole`` are measured
                and ``answered`` is a fixture fact, and a caller that has to type
                which one it wants has been told the difference.
        """
        if column not in ("held", "whole", "answered"):
            raise ConfigError(f"outcome column must be held, whole or answered, got {column!r}")
        return tuple(float(getattr(row, column)) for row in self.select(arm, kind=kind))

    def totals(self, arm: str, *, kind: str | None = None) -> dict[str, float]:
        rows = self.select(arm, kind=kind)
        if not rows:
            return {}
        n = len(rows)
        return {
            "questions": float(n),
            "held": sum(r.held for r in rows) / n,
            "whole": sum(r.whole for r in rows) / n,
            "answered": sum(r.answered for r in rows) / n,
            "calls": sum(r.calls for r in rows) / n,
            "fetched": sum(r.fetched for r in rows) / n,
            "sent": sum(r.sent for r in rows) / n,
        }

    def comparable(self, baseline: str, candidate: str) -> str:
        """Whether two arms' rows may be averaged into one table, and why not.

        Returns a *string* rather than a bool, because the right answer is
        usually "compare them anyway and put this in the caption". Part 18
        settled the shape; this adds the third refusal.
        """
        left = self.select(baseline)
        right = self.select(candidate)
        if not left or not right:
            return f"no rows for {baseline if not left else candidate}"
        reasons: list[str] = []
        if left[0].budget != right[0].budget:
            reasons.append(
                f"different passage budgets ({left[0].budget} against {right[0].budget}): "
                "the arm that may read more will answer more, and that is a context "
                "budget rather than a decision"
            )
        if _unit(left[0].bound) != _unit(right[0].bound):
            reasons.append(
                f"bounds in different units ({left[0].bound} against {right[0].bound}): "
                "'the same bound' does not mean anything across them, and the reading "
                "that flatters the candidate is the one everybody picks"
            )
        if left[0].tools != right[0].tools:
            reasons.append(
                "one arm can call a tool and the other cannot, which is a wiring fact "
                "and not a result about retrieval"
            )
        if not reasons:
            return "comparable"
        return "; ".join(reasons)

    def table(self, *, kind: str | None = None) -> str:
        head = (
            f"{'arm':<18}{'n':>4}{'held':>7}{'whole':>7}{'answer':>8}"
            f"{'calls':>7}{'fetched':>9}{'sent':>7}{'budget':>8}"
        )
        rows = [head]
        for arm in self.arms:
            totals = self.totals(arm, kind=kind)
            if not totals:
                continue
            budget = self.select(arm, kind=kind)[0].budget
            rows.append(
                f"{arm:<18}{int(totals['questions']):>4}{totals['held']:>7.3f}"
                f"{totals['whole']:>7.3f}{totals['answered']:>8.3f}"
                f"{totals['calls']:>7.2f}{totals['fetched']:>9.2f}"
                f"{totals['sent']:>7.2f}{budget:>8}"
            )
        return "\n".join(rows)


def _unit(bound: str) -> str:
    """The unit a bound is expressed in, which is what may not be compared.

    Part 18 refused to average across ``per-team`` and ``per-member`` because
    *"the same bound"* means two things there. The same applies to *"two
    retrievals"* against *"three steps"* and does **not** apply to one retrieval
    against two: that is the treatment, not an ambiguity, and refusing on it
    would make the refusal fire on the one comparison this module exists for.
    """
    word = bound.rsplit(" ", 1)[-1] if " " in bound else bound
    return word[:-1] if word.endswith("s") else word


def compare_arms(
    ledger: RagLedger,
    baseline: str,
    candidate: str,
    *,
    column: str = "held",
    kind: str | None = None,
    seed: int = 0,
) -> Comparison:
    """Two arms, paired, with an interval. Binary, so McNemar applies.

    Raises:
        ConfigError: The two arms were scored on different numbers of questions,
            which makes a paired comparison meaningless rather than merely
            noisy.
    """
    left = ledger.outcomes(baseline, column=column, kind=kind)
    right = ledger.outcomes(candidate, column=column, kind=kind)
    if len(left) != len(right):
        raise ConfigError(
            f"{baseline} has {len(left)} rows and {candidate} has {len(right)}; a paired "
            "comparison needs the same questions in the same order"
        )
    return compare(baseline, left, candidate, right, binary=True, seed=seed)


def earns_its_keep(
    ledger: RagLedger, baseline: str, candidate: str, *, column: str = "held"
) -> str:
    """Whether the candidate bought anything, and what it charged for it.

    Reports the refusal first when there is one, because a gain bought by a
    larger passage budget is not a gain from deciding.
    """
    verdict = ledger.comparable(baseline, candidate)
    result = compare_arms(ledger, baseline, candidate, column=column)
    base = ledger.totals(baseline)
    cand = ledger.totals(candidate)
    if not base or not cand:
        return verdict
    calls = cand["calls"] / base["calls"] if base["calls"] else float("inf")
    sent = cand["sent"] / base["sent"] if base["sent"] else float("inf")
    line = (
        f"{candidate} against {baseline} on `{column}`: {result.summarise()}; "
        f"{calls:.2f}x the calls and {sent:.2f}x the passage-sends"
    )
    if verdict != "comparable":
        return f"NOT COMPARABLE -- {verdict}.\n{line}"
    return line
