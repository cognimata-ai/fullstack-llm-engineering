"""Four agentic patterns, implemented by hand, on one ledger.

Reflection, Plan-and-Solve, ReAct and debate are usually taught as four ideas.
They are four *spending shapes*: a fixed number of model calls, arranged so that
each call's prompt is assembled from earlier calls' outputs. Written that way
they become comparable, and three things fall out that the audited pool does not
say.

**Three of the four cannot call a tool.** ``hello-agents``' ``PlanAndSolveAgent``
executes each planned step with a bare model call; its ``ReflectionAgent`` never
runs the code it is reflecting on. So on a task that needs a lookup, those two
patterns are not competing with ReAct -- they are guessing, and any benchmark
that scores them side by side without a *tools* column is comparing an agent
with a chatbot. :class:`fsllm.bench.Row` carries the column.

**Only one of them lets the model decide the bill.** :func:`cost_shape` writes
the closed form out: Direct is 1 call, Reflect is at most ``1 + 2k``, Debate is
``p*r`` plus the judge, ReAct is bounded by ``max_steps`` -- and Plan-and-Solve
is ``1 + len(plan)``, where the plan is the *output of the first call*. There is
no cap in the source and adding one truncates the plan, which yields a confident
partial answer rather than a failure. Part 12 met the same shape: a partial
graph reports wrong counts, not partial ones.

**Only one of them can be told it was wrong.** Reflection's critic is the same
model that just answered, so what it can catch is bounded by what it can see --
and Part 11 measured this pool's LLM-judge at Cohen's kappa +0.115 against a
hand-labelled set, which is the majority baseline. Give reflection a *verifier*
-- :class:`fsllm.bench.TestVerifier` runs the code -- and it becomes a different
algorithm wearing the same name. :class:`Reflect` will not even be constructed
with ``keep="best"`` over :class:`fsllm.bench.NoVerifier`, because keeping the
best of candidates you never scored is picking at random with extra steps.

    >>> from fsllm.patterns import Reflect, cost_shape
    >>> cost_shape(Reflect(system="...", rounds=3)).calls
    7

Two instruments here have no counterpart anywhere in the pool:

:func:`followed` compares the plan the agent wrote with the tools it then ran.
``bryanyzhu`` names *plan-versus-execution divergence* as a metric worth logging
from day one and nobody implements it; both halves are records the loop already
keeps, so it is arithmetic. It separates two failures that look identical from
outside: a plan that was **wrong** (followed exactly, wrong answer) and a plan
that was **ignored** (right answer, so the planning call was pure cost).

:func:`changed_minds` asks whether a debate was a debate. With ``share=False``
each participant answers the question alone and a judge picks, which is what
every implementation in the pool actually is -- and no participant can change
position, because none of them is shown anything that would change it. That is
provable rather than measured: :func:`changed_minds` on an unshared debate is
empty by construction. Collaboration is the case where the board is read.

Authored here.
"""

from __future__ import annotations

import ast
import json
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol, runtime_checkable

from fsllm.agent import AgentRun, BaseLoop, scripted
from fsllm.bench import NoVerifier, Row, Task, Verdict, Verifier
from fsllm.caching import CachePolicy
from fsllm.config import Path, Settings
from fsllm.errors import ConfigError
from fsllm.harness import llm_call
from fsllm.meter import CostMeter
from fsllm.providers import Provider
from fsllm.providers.fake import FakeProvider
from fsllm.react import Action
from fsllm.types import Completion, Usage, user

PatternStop = Literal[
    "answer",
    "converged",
    "exhausted",
    "plan_truncated",
    "no_plan",
    "agent",
]
"""Why a pattern run ended.

``converged`` and ``exhausted`` are separate for the reason
:class:`fsllm.agent.StopReason` has seven values rather than two: a reflection
loop that stopped because the critic said "good" and one that ran out of rounds
are different events, and the pool's loop returns the same thing for both.
"""


# --- the plan, and whether it was followed -------------------------------------


_FENCED_LIST = re.compile(r"```(?:python)?\s*(\[.*?\])\s*```", re.DOTALL)


@dataclass(frozen=True, slots=True)
class Plan:
    """What the agent said it was going to do.

    Attributes:
        steps: The steps, in order.
        source: ``"model"`` when parsed from a reply, ``"authored"`` when a
            person wrote it. A divergence rate computed against an authored plan
            measures the executor; against a model's plan it measures the pair.
        raw: The reply the plan was parsed out of, kept because a plan that
            failed to parse is the most common way Plan-and-Solve ends with no
            steps at all.
    """

    steps: tuple[str, ...] = ()
    source: str = "model"
    raw: str = ""

    def __len__(self) -> int:
        return len(self.steps)

    def tools_named(self, known: Sequence[str]) -> tuple[str, ...]:
        """Every known tool name a step mentions, in step order.

        Matched on token boundaries, not substrings, for the reason
        :func:`fsllm.rag.fact_in` gives: a tool called ``price`` is inside the
        word ``prices`` and inside ``pricing``, and a divergence rate built on
        ``in`` finds tools in steps that named none.
        """
        out: list[str] = []
        for step in self.steps:
            for name in known:
                if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", step):
                    out.append(name)
        return tuple(out)


def parse_plan(text: str) -> Plan:
    """Read a plan out of a reply, forgivingly.

    ``hello-agents`` does ``response.split("```python")[1].split("```")[0]`` and
    then ``ast.literal_eval``, which is the right *evaluator* -- a literal is not
    an expression -- and the wrong *extractor*: a reply with prose containing a
    stray fence, or a plan in a bare ``python`` fence with no leading newline,
    returns ``[]`` and the agent terminates with "no valid plan" while the plan
    is sitting in the string.

    This tries the fenced literal, then any bracketed literal, then a numbered
    or bulleted list -- the same argument :func:`fsllm.react.parse_action` makes
    for being generous with a format the model was merely *asked* to produce.
    """
    match = _FENCED_LIST.search(text) or re.search(r"(\[[^\[\]]*\])", text, re.DOTALL)
    if match:
        try:
            value = ast.literal_eval(match.group(1))
        except (ValueError, SyntaxError):
            value = None
        if isinstance(value, list | tuple) and all(isinstance(v, str) for v in value):
            return Plan(tuple(str(v).strip() for v in value if str(v).strip()), raw=text)
    steps: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        bullet = re.match(r"^(?:\d+[.)]|[-*•])\s+(.*)$", stripped)
        if bullet and bullet.group(1).strip():
            steps.append(bullet.group(1).strip())
    return Plan(tuple(steps), raw=text)


@dataclass(frozen=True, slots=True)
class Divergence:
    """How far what happened was from what was announced.

    Attributes:
        planned: The tool sequence the plan named.
        actual: The tool sequence that ran.
        skipped: Named and never run.
        unplanned: Run and never named.
        rate: Normalised edit distance in ``[0, 1]``. ``0.0`` is "did exactly
            what it said"; ``1.0`` is "shares nothing with the plan".
    """

    planned: tuple[str, ...] = ()
    actual: tuple[str, ...] = ()
    skipped: tuple[str, ...] = ()
    unplanned: tuple[str, ...] = ()
    rate: float = 0.0

    @property
    def applicable(self) -> bool:
        """Whether this number means anything.

        A plan that names no tool, run by a pattern that called none, scores a
        perfect ``0.000`` and has said nothing. Every metric has a domain of
        validity -- Part 06's function-word check abstains below sixty words for
        the same reason -- and a ledger that prints 0.000 there has confused
        having a number with knowing something.
        """
        return bool(self.planned or self.actual)

    def summarise(self) -> str:
        return (
            f"divergence {self.rate:.3f}  planned {list(self.planned)} "
            f"ran {list(self.actual)}"
            + (f"  skipped {list(self.skipped)}" if self.skipped else "")
            + (f"  unplanned {list(self.unplanned)}" if self.unplanned else "")
        )


def followed(plan: Plan, trace: Sequence[str], *, known: Sequence[str]) -> Divergence:
    """Plan-versus-execution divergence, from records the loop already keeps.

    ``bryanyzhu``'s Ch.09 lists this among three planning measurements worth
    logging from day one -- *"at session end, compare the originally proposed
    plan with what actually happened"* -- and then implements none of them. Both
    halves are already on the record: the plan is a string the model produced and
    the trace is :meth:`fsllm.agent.AgentRun.tools_used`. Nothing here needs a
    model.

    Args:
        plan: What the agent said it would do.
        trace: The tools that actually ran, in order.
        known: Every tool name that exists, so a step can be scanned for one.

    Returns:
        A :class:`Divergence`. Read it with :func:`reading`, which needs the
        outcome too -- the number alone cannot tell a plan that was wrong from a
        plan that was ignored.
    """
    planned = plan.tools_named(known)
    actual = tuple(trace)
    distance = _edit_distance(planned, actual)
    span = max(len(planned), len(actual))
    remaining = list(actual)
    skipped: list[str] = []
    for name in planned:
        if name in remaining:
            remaining.remove(name)
        else:
            skipped.append(name)
    leftover = list(planned)
    unplanned: list[str] = []
    for name in actual:
        if name in leftover:
            leftover.remove(name)
        else:
            unplanned.append(name)
    return Divergence(
        planned=planned,
        actual=actual,
        skipped=tuple(skipped),
        unplanned=tuple(unplanned),
        rate=(distance / span) if span else 0.0,
    )


def _edit_distance(left: Sequence[str], right: Sequence[str]) -> int:
    """Levenshtein over two token sequences. Order counts, which is the point.

    A plan that names ``search`` then ``price`` and a run that prices then
    searches did not follow the plan, and a set comparison says it did.
    """
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, start=1):
        current = [i]
        for j, b in enumerate(right, start=1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (0 if a == b else 1))
            )
        previous = current
    return previous[-1]


def reading(divergence: Divergence, *, passed: bool, threshold: float = 0.0) -> str:
    """What a divergence and an outcome mean *together*.

    Four cells, and the two off-diagonal ones are the reason to compute this at
    all. A plan followed exactly to a wrong answer is a **planner** failure and
    no amount of executor work fixes it. A plan ignored on the way to a right
    answer means the planning call bought nothing, which is the cheapest saving
    in an agent and is invisible in every metric that reads only the answer.
    """
    off_plan = divergence.rate > threshold
    if not off_plan and passed:
        return "followed the plan, and the plan was right"
    if not off_plan and not passed:
        return "followed the plan, and the plan was wrong"
    if off_plan and passed:
        return "ignored the plan and was right anyway -- the planning call bought nothing"
    return "ignored the plan and was wrong"


# --- the record ---------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Attempt:
    """One candidate answer a pattern produced, with whatever scored it.

    Attributes:
        index: Zero-based; for :class:`Reflect` this is the revision number.
        answer: The candidate.
        verdict: What the verifier said, or an ungraded verdict.
        critique: What the critic said about it, on a reflection run.
        role: Who produced it, on a debate.
    """

    index: int
    answer: str
    verdict: Verdict = field(default_factory=lambda: Verdict(False))
    critique: str = ""
    role: str = ""


@dataclass(frozen=True, slots=True)
class Position:
    """One participant's claim at one round of a debate.

    Attributes:
        round: Zero-based round.
        participant: Who said it.
        claim: What they said.
        changed: Whether this differs from the same participant's previous round.
            Always ``False`` at round zero, and always ``False`` at every round
            of an unshared debate -- see :func:`changed_minds`.
    """

    round: int
    participant: str
    claim: str
    changed: bool = False


@dataclass(frozen=True, slots=True)
class PatternRun:
    """The transcript of one pattern on one task, in the shape the ledger reads.

    What :class:`fsllm.agent.AgentRun` is to a loop, one layer up. A ReAct run
    carries its ``AgentRun`` whole rather than flattening it, because the two
    records answer different questions and squashing them loses the tool trace
    the divergence instrument needs.

    Attributes:
        pattern: Which pattern.
        task_id: Which task.
        question: What was asked.
        answer: What it concluded.
        stop: Why it stopped.
        detail: One line saying what ``stop`` meant here.
        attempts: Every candidate, in order.
        plan: The plan, where the pattern makes one.
        divergence: Plan versus execution, where both exist.
        positions: Debate positions, in order.
        agent_run: The wrapped loop's record, for :class:`ReActPattern`.
        calls: Model calls made.
        usage: Token totals.
        cost_usd: Spend.
        elapsed_s: Wall clock.
        verdict: The final answer's verdict.
        tools: Whether this pattern was *able* to call a tool.
    """

    pattern: str
    task_id: str = ""
    question: str = ""
    answer: str = ""
    stop: PatternStop = "answer"
    detail: str = ""
    attempts: tuple[Attempt, ...] = ()
    plan: Plan | None = None
    divergence: Divergence | None = None
    positions: tuple[Position, ...] = ()
    agent_run: AgentRun | None = None
    calls: int = 0
    usage: Usage = field(default_factory=Usage)
    cost_usd: float = 0.0
    elapsed_s: float = 0.0
    verdict: Verdict = field(default_factory=lambda: Verdict(False))
    tools: bool = False

    def tools_used(self) -> tuple[str, ...]:
        return self.agent_run.tools_used() if self.agent_run else ()

    def summary(self) -> str:
        return (
            f"[{self.pattern}] {self.stop} | {self.calls} call(s) "
            f"{self.usage.total_tokens} tokens ${self.cost_usd:.5f} | "
            f"{'pass' if self.verdict.passed else 'fail'} {self.verdict.score:.2f}"
        )

    def row(self, task: Task) -> Row:
        """This run as one cell of the benchmark table."""
        return Row(
            pattern=self.pattern,
            task_id=task.id,
            layer=task.layer,
            kind=task.kind,
            passed=self.verdict.passed,
            score=self.verdict.score,
            calls=self.calls,
            tokens=self.usage.total_tokens,
            cost_usd=self.cost_usd,
            tools=self.tools,
            divergence=(
                None
                if self.divergence is None or not self.divergence.applicable
                else self.divergence.rate
            ),
            stop=self.stop,
        )

    def transcript(self) -> str:
        """The run as a person reads it."""
        lines = [f"Q: {self.question}"]
        if self.plan is not None:
            for index, step in enumerate(self.plan.steps, start=1):
                lines.append(f"  plan {index}. {step}")
            if not self.plan.steps:
                lines.append("  plan: (none parsed)")
        for attempt in self.attempts:
            head = f"--- attempt {attempt.index}" + (f" [{attempt.role}]" if attempt.role else "")
            lines.append(head)
            lines.append(f"  answer: {attempt.answer[:160]}")
            if attempt.verdict.graded:
                mark = "pass" if attempt.verdict.passed else "fail"
                lines.append(
                    f"  scored: {mark} {attempt.verdict.score:.2f} {attempt.verdict.detail}"
                )
            if attempt.critique:
                lines.append(f"  critique: {attempt.critique[:160]}")
        for position in self.positions:
            moved = " (changed)" if position.changed else ""
            lines.append(f"  r{position.round} {position.participant}: {position.claim}{moved}")
        if self.divergence is not None:
            lines.append(f"  {self.divergence.summarise()}")
        if self.agent_run is not None:
            lines.append(self.agent_run.transcript())
        lines.append(f"A: {self.answer or '(none)'}   [{self.stop}: {self.detail}]")
        return "\n".join(lines)


# --- what a pattern costs, before the task is seen -----------------------------


@dataclass(frozen=True, slots=True)
class CostShape:
    """The call arithmetic of a pattern, written down.

    Attributes:
        pattern: Which pattern.
        calls: Worst-case model calls.
        floor: Best-case model calls.
        formula: The closed form, as a string a chapter can print.
        prompt_order: How the *total* prompt grows -- ``"O(1)"``, ``"O(k)"``,
            ``"O(n^2)"``, ``"O(r*p^2)"``. The column that matters and the one a
            step cap does not bound: an agent loop re-sends its conversation
            every step, so the prompt total is quadratic while the cap is linear.
        chosen_by: Who fixes the number. ``"you"`` for every pattern except
            Plan-and-Solve, where it is ``"the model"`` -- the plan is the output
            of the first call and its length is the budget.
    """

    pattern: str
    calls: int
    floor: int
    formula: str
    prompt_order: str
    chosen_by: str

    def summarise(self) -> str:
        return (
            f"{self.pattern:<14} {self.formula:<22} {self.floor:>3}..{self.calls:<4} "
            f"prompt {self.prompt_order:<9} budget set by {self.chosen_by}"
        )


def cost_shape(pattern: Pattern, *, plan_steps: int = 0) -> CostShape:
    """The closed-form call count for ``pattern``, before any task is run.

    Args:
        pattern: The configured pattern.
        plan_steps: How long the plan turned out to be. Only
            :class:`PlanAndSolve` needs it, and needing it *is the finding*:
            every other shape here can be priced from its constructor.

    Returns:
        A :class:`CostShape`. ``tests/test_patterns.py`` asserts that the
        measured call count of every run falls inside ``floor..calls`` -- a
        formula that disagrees with the measurement means one of the two is
        wrong, and neither is allowed to be quoted alone.
    """
    if isinstance(pattern, Direct):
        return CostShape(pattern.name, 1, 1, "1", "O(1)", "you")
    if isinstance(pattern, Reflect):
        k = pattern.rounds
        return CostShape(pattern.name, 1 + 2 * k, 2 if k else 1, f"1 + 2k, k={k}", "O(k)", "you")
    if isinstance(pattern, PlanAndSolve):
        n = min(plan_steps, pattern.max_steps) if plan_steps else pattern.max_steps
        return CostShape(
            pattern.name,
            1 + n,
            1,
            f"1 + len(plan), cap {pattern.max_steps}",
            "O(n^2)",
            "the model",
        )
    if isinstance(pattern, ReActPattern):
        return CostShape(
            pattern.name,
            pattern.loop.limits.max_steps,
            1,
            f"<= max_steps, {pattern.loop.limits.max_steps}",
            "O(n^2)",
            "you",
        )
    if isinstance(pattern, Debate):
        p, r = len(pattern.participants), pattern.rounds
        judge = 0 if pattern.majority else 1
        return CostShape(
            pattern.name,
            p * r + judge,
            p * r + judge,
            f"r*p + {judge}, r={r} p={p}",
            "O(r*p^2)" if pattern.share else "O(r*p)",
            "you",
        )
    raise ConfigError(f"no cost shape is written down for {type(pattern).__name__}")


# --- when reflection stops ------------------------------------------------------


@runtime_checkable
class StopRule(Protocol):
    """Whether a reflection loop should stop after this critique."""

    @property
    def name(self) -> str: ...

    def stops(self, critique: str, verdict: Verdict) -> bool: ...


@dataclass(frozen=True, slots=True)
class SentinelStop:
    """The pool's rule: look for a phrase in the critic's free prose.

    ``hello-agents`` writes ``if "无需改进" in feedback`` -- *"no need for
    improvement" in feedback* -- against a critique the same prompt invited the
    critic to write in prose. Two things follow and both are measurable with no
    model at all, against a labelled critique set:

    **A substring is not a claim.** A critic writing *"this is not a case of no
    need for improvement"* terminates the loop, because the negation contains the
    sentinel. Same class as the bug :func:`fsllm.rag.fact_in` exists to prevent,
    and ``word_boundary=True`` does not fix it -- the phrase really is there.
    What fixes it is not asking prose a yes/no question.

    **A sentinel in one language never fires in another.** The prompt is
    Chinese and the check is a Chinese phrase; point the same agent at an English
    critic and the loop runs ``max_iterations`` every time, so the converged
    branch is unreachable and nothing reports that it never ran.

    Attributes:
        phrase: What to look for.
        word_boundary: Match on token boundaries. Kept as an option so the
            exercise can measure whether it helps. It does not, much: it removes
            the accidental-substring case and leaves the negation case standing.
    """

    phrase: str
    word_boundary: bool = False
    name: str = "sentinel"

    def stops(self, critique: str, verdict: Verdict) -> bool:
        if not self.word_boundary:
            return self.phrase.lower() in critique.lower()
        pattern = rf"(?<!\w){re.escape(self.phrase.lower())}(?!\w)"
        return re.search(pattern, critique.lower()) is not None


@dataclass(frozen=True, slots=True)
class VerifierStop:
    """Stop when the verifier passes. Available only where there is a verifier.

    The contrast with :class:`SentinelStop` is the part's argument in one line:
    this rule reads a fact, that one reads a sentence.
    """

    name: str = "verifier"

    def stops(self, critique: str, verdict: Verdict) -> bool:
        return verdict.graded and verdict.passed


@dataclass(frozen=True, slots=True)
class NeverStop:
    """Always run every round. The honest baseline for what reflection costs."""

    name: str = "never"

    def stops(self, critique: str, verdict: Verdict) -> bool:
        return False


# --- the patterns ---------------------------------------------------------------


@runtime_checkable
class Pattern(Protocol):
    """A way of spending model calls on a task."""

    @property
    def name(self) -> str: ...

    @property
    def tools(self) -> bool: ...

    def run(self, task: Task, *, verifier: Verifier | None = None) -> PatternRun: ...


@dataclass
class _Caller:
    """The plumbing every non-ReAct pattern shares: one call, accounted for.

    Attributes:
        system: The system prompt. Byte-stable, for the reason
            :func:`fsllm.agent.prefix_sha` exists.
        model, path, provider, meter, settings, tag, max_tokens, cache: Passed
            through to :func:`fsllm.llm_call`. There is one way to reach a model
            in this codebase and this is not a second one.
    """

    system: str = ""
    model: str | None = None
    path: Path | str | None = None
    provider: Provider | None = None
    meter: CostMeter | None = None
    settings: Settings | None = None
    tag: str | None = None
    max_tokens: int | None = None
    cache: CachePolicy | None = None

    def _ask(self, prompt: str) -> Completion:
        return llm_call(
            [user(prompt)],
            system=self.system,
            model=self.model,
            path=self.path,
            max_tokens=self.max_tokens,
            cache=self.cache,
            meter=self.meter,
            provider=self.provider,
            settings=self.settings,
            tag=self.tag,
        )


@dataclass
class Direct(_Caller):
    """One call, no pattern. The ablation every other row is a delta from.

    Nothing in the pool runs it. That is the omission that makes every claim
    about a pattern unfalsifiable: "reflection improved the answer" needs a row
    where reflection did not happen, on the same task, with the same model, and
    none of the four sources has one.
    """

    name: str = "direct"
    tools: bool = False

    def run(self, task: Task, *, verifier: Verifier | None = None) -> PatternRun:
        started = time.perf_counter()
        check = verifier or NoVerifier()
        completion = self._ask(task.question)
        verdict = check.check(task, completion.text)
        return PatternRun(
            pattern=self.name,
            task_id=task.id,
            question=task.question,
            answer=completion.text,
            stop="answer",
            detail="answered in one call",
            attempts=(Attempt(0, completion.text, verdict),),
            calls=1,
            usage=completion.usage,
            cost_usd=completion.cost_usd,
            elapsed_s=time.perf_counter() - started,
            verdict=verdict,
            tools=self.tools,
        )


REFLECT_CRITIQUE = (
    "You are reviewing an answer to the task below. Say what is wrong with it, "
    "concretely. If nothing is wrong, say so.\n\n# Task\n{task}\n\n# Answer\n{answer}\n"
)
REFLECT_REVISE = (
    "Revise your answer using the review.\n\n# Task\n{task}\n\n# Your answer\n{answer}\n\n"
    "# Review\n{critique}\n\nOutput the revised answer only.\n"
)


@dataclass
class Reflect(_Caller):
    """Generate, criticise, revise. The question is what happens to the critique.

    Two settings decide whether this is a loop with a ground truth in it or a
    model marking its own homework, and the pool ships the second while calling
    it the first.

    Attributes:
        rounds: How many critique-and-revise cycles at most.
        keep: ``"best"`` returns the highest-scoring candidate; ``"last"``
            returns the final revision, which is what ``hello-agents`` does
            (``self.memory.get_last_execution()``). With a verifier present,
            ``"last"`` can hand back an answer the loop has **already measured as
            worse** than one it produced earlier -- a two-line difference that
            costs a whole round. ``"best"`` over :class:`~fsllm.bench.NoVerifier`
            is refused at construction rather than approximated.
        stop: When to stop early. :class:`SentinelStop` is the pool's rule and
            is measurable without a model; :class:`VerifierStop` reads a fact.
        carry_history: Show the critic every earlier attempt rather than only the
            last one. ``hello-agents`` builds ``get_trajectory()`` for exactly
            this and then never calls it, so its loop cannot see that it already
            tried and rejected an approach and can oscillate A -> B -> A forever.
    """

    rounds: int = 2
    keep: Literal["best", "last"] = "best"
    stop: StopRule = field(default_factory=lambda: VerifierStop())
    carry_history: bool = False
    verifier: Verifier | None = None
    name: str = "reflect"
    tools: bool = False

    def __post_init__(self) -> None:
        if self.rounds < 0:
            raise ConfigError("rounds cannot be negative")
        if self.keep == "best" and isinstance(self.verifier, NoVerifier):
            raise ConfigError(
                "Reflect(keep='best') over NoVerifier cannot work: keeping the best "
                "of candidates nothing scored is picking at random with extra steps. "
                "Give it a verifier, or accept keep='last' and say in the write-up "
                "that the last revision is what you shipped."
            )

    def run(self, task: Task, *, verifier: Verifier | None = None) -> PatternRun:
        started = time.perf_counter()
        check = verifier or self.verifier or NoVerifier()
        if self.keep == "best" and isinstance(check, NoVerifier):
            raise ConfigError(
                "Reflect(keep='best') was handed NoVerifier at run time; see the "
                "constructor's message. Nothing scored these candidates."
            )
        usage = Usage()
        cost = 0.0
        calls = 0

        first = self._ask(task.question)
        calls += 1
        usage = usage + first.usage
        cost += first.cost_usd
        attempts = [Attempt(0, first.text, check.check(task, first.text))]

        stop: PatternStop = "exhausted"
        detail = f"ran all {self.rounds} round(s)"
        for index in range(self.rounds):
            latest = attempts[-1]
            critique_call = self._ask(
                REFLECT_CRITIQUE.format(task=task.question, answer=self._history(attempts))
            )
            calls += 1
            usage = usage + critique_call.usage
            cost += critique_call.cost_usd
            attempts[-1] = replace(latest, critique=critique_call.text)

            if self.stop.stops(critique_call.text, latest.verdict):
                stop, detail = "converged", f"{self.stop.name} stopped after round {index}"
                break

            revised = self._ask(
                REFLECT_REVISE.format(
                    task=task.question,
                    answer=self._history(attempts),
                    critique=critique_call.text,
                )
            )
            calls += 1
            usage = usage + revised.usage
            cost += revised.cost_usd
            attempts.append(Attempt(index + 1, revised.text, check.check(task, revised.text)))

        chosen = self._choose(attempts)
        if stop == "exhausted" and self.rounds == 0:
            stop, detail = "answer", "no reflection round was configured"
        return PatternRun(
            pattern=self.name,
            task_id=task.id,
            question=task.question,
            answer=chosen.answer,
            stop=stop,
            detail=detail + f"; kept the {self.keep} of {len(attempts)}",
            attempts=tuple(attempts),
            calls=calls,
            usage=usage,
            cost_usd=cost,
            elapsed_s=time.perf_counter() - started,
            verdict=chosen.verdict,
            tools=self.tools,
        )

    def _history(self, attempts: Sequence[Attempt]) -> str:
        """What the critic is shown. One attempt, or the trajectory."""
        if not self.carry_history:
            return attempts[-1].answer
        blocks = []
        for attempt in attempts:
            blocks.append(f"--- attempt {attempt.index}\n{attempt.answer}")
            if attempt.critique:
                blocks.append(f"--- review of attempt {attempt.index}\n{attempt.critique}")
        return "\n\n".join(blocks)

    def _choose(self, attempts: Sequence[Attempt]) -> Attempt:
        if self.keep == "last":
            return attempts[-1]
        return max(attempts, key=lambda a: (a.verdict.score, -a.index))


PLAN_PROMPT = (
    "Break the problem into a short ordered list of steps. Output a Python list "
    "of strings in a ```python fence and nothing else.\n\nProblem: {question}\n"
)
STEP_PROMPT = (
    "# Problem\n{question}\n\n# Plan\n{plan}\n\n# Done so far\n{history}\n\n"
    "# Current step\n{step}\n\nAnswer the current step only.\n"
)


@dataclass
class PlanAndSolve(_Caller):
    """Plan once, then execute each step. The only pattern the model budgets.

    ``1 + len(plan)`` model calls, where the plan is the output of call one. The
    source has no cap, so a planner that emits forty steps costs forty-one calls;
    add a cap and the run ends with ``stop="plan_truncated"`` and a *confident
    partial answer*, because the executor happily answers step three of eleven
    and the final answer is whatever the last executed step said.

    That last point is a defect in the source rather than a consequence of the
    pattern: ``Executor.execute`` does ``final_answer = response_text`` inside
    the loop, so if the plan's last step is *"verify the result"*, the returned
    answer is the verification text and not the number.

    Attributes:
        max_steps: The cap the source does not have.
        executor: A Part 13 loop to run each step with, or ``None`` for the
            source's shape -- a bare model call, no tools, which is why this
            pattern's ``tools`` column is ``False`` unless you give it one.
        known_tools: Tool names, so :func:`followed` can scan the plan.
    """

    max_steps: int = 8
    executor: BaseLoop | None = None
    known_tools: tuple[str, ...] = ()
    name: str = "plan-and-solve"

    @property
    def tools(self) -> bool:
        return self.executor is not None

    def run(self, task: Task, *, verifier: Verifier | None = None) -> PatternRun:
        started = time.perf_counter()
        check = verifier or NoVerifier()
        planning = self._ask(PLAN_PROMPT.format(question=task.question))
        plan = parse_plan(planning.text)
        usage = planning.usage
        cost = planning.cost_usd
        calls = 1

        if not plan.steps:
            verdict = check.check(task, "")
            return PatternRun(
                pattern=self.name,
                task_id=task.id,
                question=task.question,
                answer="",
                stop="no_plan",
                detail="the planner's reply held no parseable plan",
                plan=plan,
                calls=calls,
                usage=usage,
                cost_usd=cost,
                elapsed_s=time.perf_counter() - started,
                verdict=verdict,
                tools=self.tools,
            )

        steps = plan.steps[: self.max_steps]
        truncated = len(steps) < len(plan.steps)
        history: list[str] = []
        attempts: list[Attempt] = []
        trace: list[str] = []
        answer = ""
        for index, step in enumerate(steps):
            prompt = STEP_PROMPT.format(
                question=task.question,
                plan="\n".join(f"{n}. {s}" for n, s in enumerate(plan.steps, start=1)),
                history="\n\n".join(history) or "nothing yet",
                step=step,
            )
            if self.executor is None:
                completion = self._ask(prompt)
                calls += 1
                usage = usage + completion.usage
                cost += completion.cost_usd
                answer = completion.text
            else:
                run = self.executor.run(prompt)
                calls += len(run.steps)
                usage = usage + run.usage
                cost += run.cost_usd
                trace.extend(run.tools_used())
                answer = run.answer
            history.append(f"step {index + 1}: {step}\nresult: {answer}")
            attempts.append(Attempt(index, answer, check.check(task, answer)))

        divergence = followed(plan, trace, known=self.known_tools) if self.known_tools else None
        verdict = check.check(task, answer)
        return PatternRun(
            pattern=self.name,
            task_id=task.id,
            question=task.question,
            answer=answer,
            stop="plan_truncated" if truncated else "answer",
            detail=(
                f"executed {len(steps)} of {len(plan.steps)} planned step(s); the answer "
                "is whatever the last one said"
                if truncated
                else f"executed all {len(steps)} planned step(s)"
            ),
            attempts=tuple(attempts),
            plan=plan,
            divergence=divergence,
            calls=calls,
            usage=usage,
            cost_usd=cost,
            elapsed_s=time.perf_counter() - started,
            verdict=verdict,
            tools=self.tools,
        )


@dataclass
class ReActPattern:
    """Part 13's loop, wearing the :class:`Pattern` interface.

    The only one of the four that can call a tool, which is why it is the only
    one that can answer the lookup half of the benchmark at all. Everything it
    records is already on :class:`fsllm.agent.AgentRun`; this wraps rather than
    re-implements, and keeps the ``AgentRun`` whole on
    :attr:`PatternRun.agent_run` so the tool trace survives.

    Attributes:
        loop: The configured loop.
        plan: An authored plan to score the run against, where you want a
            divergence number for a pattern that never wrote one. The plan's
            ``source`` says ``"authored"``, and the divergence then measures the
            executor rather than the planner-executor pair.
    """

    loop: BaseLoop
    plan: Plan | None = None
    name: str = "react"
    tools: bool = True

    def run(self, task: Task, *, verifier: Verifier | None = None) -> PatternRun:
        started = time.perf_counter()
        check = verifier or NoVerifier()
        run = self.loop.run(task.question)
        verdict = check.check(task, run.answer)
        divergence = None
        if self.plan is not None:
            divergence = followed(self.plan, run.tools_used(), known=self.loop.registry.names)
        return PatternRun(
            pattern=self.name,
            task_id=task.id,
            question=task.question,
            answer=run.answer,
            stop="answer" if run.answered else "agent",
            detail=f"{run.stop}: {run.detail}",
            attempts=(Attempt(0, run.answer, verdict),),
            plan=self.plan,
            divergence=divergence,
            agent_run=run,
            calls=len(run.steps),
            usage=run.usage,
            cost_usd=run.cost_usd,
            elapsed_s=time.perf_counter() - started,
            verdict=verdict,
            tools=self.tools,
        )


DEBATE_OPEN = "You are {role}. Answer the question in one short claim.\n\nQuestion: {question}\n"
DEBATE_ROUND = (
    "You are {role}. Here is the question and what everyone said last round.\n\n"
    "Question: {question}\n\n# The board\n{board}\n\n"
    "Give your claim for this round. Change it if the board convinced you.\n"
)
DEBATE_JUDGE = (
    "Read the debate and state the answer.\n\nQuestion: {question}\n\n# The board\n{board}\n"
)


@dataclass
class Debate(_Caller):
    """Several participants, several rounds, one verdict. Collaboration, or not.

    The ToC's authored line for this part is that **every** multi-agent
    implementation in the pool is a fixed pipeline, parent-child delegation, or
    framework-managed -- none of them is collaboration. The distinction is one
    flag here and it is structural rather than stylistic:

    * ``share=False`` -- each participant is asked the question alone and a judge
      picks between the answers. This is the pool's debate. **No participant can
      change position**, because none of them is shown anything that could change
      it, so :func:`changed_minds` on such a run is empty *by construction* and
      the extra rounds buy literally nothing. Costs ``r*p`` calls to reproduce
      ``p`` calls' worth of information.
    * ``share=True`` -- each participant reads the board before speaking. Now a
      round can move somebody, and whether it did is a fact on the record.

    Attributes:
        participants: The roles, in speaking order.
        rounds: How many rounds.
        share: Whether participants read each other. See above.
        majority: Decide by counting the final round rather than by a judge call.
            Deterministic, offline, and honest about being a simplification --
            what it buys is that :func:`contributions` can *compute* the ablation
            instead of asking a model to redo it.
    """

    participants: tuple[str, ...] = ("analyst", "sceptic")
    rounds: int = 2
    share: bool = True
    majority: bool = False
    name: str = "debate"
    tools: bool = False

    def __post_init__(self) -> None:
        if not self.participants:
            raise ConfigError("a debate needs at least one participant")
        if self.rounds < 1:
            raise ConfigError("a debate needs at least one round")
        if len(set(self.participants)) != len(self.participants):
            raise ConfigError(f"two participants share a name: {self.participants}")

    def run(self, task: Task, *, verifier: Verifier | None = None) -> PatternRun:
        started = time.perf_counter()
        check = verifier or NoVerifier()
        usage = Usage()
        cost = 0.0
        calls = 0
        positions: list[Position] = []
        latest: dict[str, str] = {}

        for round_index in range(self.rounds):
            board = _board(positions, round_index - 1)
            spoken: dict[str, str] = {}
            for role in self.participants:
                if round_index == 0 or not self.share:
                    prompt = DEBATE_OPEN.format(role=role, question=task.question)
                else:
                    prompt = DEBATE_ROUND.format(role=role, question=task.question, board=board)
                completion = self._ask(prompt)
                calls += 1
                usage = usage + completion.usage
                cost += completion.cost_usd
                claim = completion.text.strip()
                spoken[role] = claim
                positions.append(
                    Position(
                        round=round_index,
                        participant=role,
                        claim=claim,
                        changed=role in latest and latest[role] != claim,
                    )
                )
            latest.update(spoken)

        if self.majority:
            answer = _majority(positions, self.rounds - 1, self.participants)
            detail = "decided by counting the final round"
        else:
            verdict_call = self._ask(
                DEBATE_JUDGE.format(
                    question=task.question, board=_board(positions, self.rounds - 1)
                )
            )
            calls += 1
            usage = usage + verdict_call.usage
            cost += verdict_call.cost_usd
            answer = verdict_call.text
            detail = "decided by a judge call"

        graded = check.check(task, answer)
        return PatternRun(
            pattern=self.name,
            task_id=task.id,
            question=task.question,
            answer=answer,
            stop="answer",
            detail=(
                f"{len(self.participants)} participant(s) x {self.rounds} round(s), "
                + ("board shared; " if self.share else "no board shared; ")
                + detail
            ),
            attempts=tuple(
                Attempt(index, position.claim, role=position.participant)
                for index, position in enumerate(positions)
            ),
            positions=tuple(positions),
            calls=calls,
            usage=usage,
            cost_usd=cost,
            elapsed_s=time.perf_counter() - started,
            verdict=graded,
            tools=self.tools,
        )


def _board(positions: Sequence[Position], round_index: int) -> str:
    if round_index < 0:
        return "(nothing yet)"
    lines = [f"- {p.participant}: {p.claim}" for p in positions if p.round == round_index]
    return "\n".join(lines) or "(nothing yet)"


def _majority(positions: Sequence[Position], round_index: int, order: Sequence[str]) -> str:
    """The claim most participants hold at ``round_index``; ties go to who spoke first."""
    final = [p for p in positions if p.round == round_index]
    counts: dict[str, int] = {}
    for position in final:
        counts[position.claim] = counts.get(position.claim, 0) + 1
    best = max(counts.values(), default=0)
    for role in order:
        for position in final:
            if position.participant == role and counts.get(position.claim) == best:
                return position.claim
    return final[0].claim if final else ""


# --- did the collaboration collaborate? -----------------------------------------


def changed_minds(run: PatternRun) -> tuple[str, ...]:
    """Which participants moved between rounds. Empty is the common case.

    A debate where nobody changes position is ``r*p`` calls producing the ``p``
    claims one round would have produced, plus a judge. Nothing in the pool
    reports it, and it is one pass over a record the run already keeps.

    On a run with ``share=False`` this is empty for a structural reason rather
    than an empirical one: each participant answers the same question with the
    same prompt every round, so a deterministic model repeats itself and a
    sampling one differs for reasons that have nothing to do with persuasion.
    """
    seen: dict[str, str] = {}
    moved: list[str] = []
    for position in sorted(run.positions, key=lambda p: (p.round, p.participant)):
        moved_now = position.participant in seen and seen[position.participant] != position.claim
        if moved_now and position.participant not in moved:
            moved.append(position.participant)
        seen[position.participant] = position.claim
    return tuple(moved)


def contributions(
    debate: Debate,
    task: Task,
    *,
    script: Mapping[str, Sequence[str]],
    verifier: Verifier | None = None,
) -> dict[str, bool]:
    """For each participant: mute them, re-run, did the answer move?

    The ablation nobody runs. A participant whose removal changes nothing
    contributed nothing measurable to *this* task, and paying for them is a
    decision rather than an accident.

    It needs a ``majority`` debate, because the ablation has to be **computed**.
    With a model judge, muting a participant changes the judge's prompt, and on a
    scripted model the judge's reply is authored -- so the answer could not move
    however decisive the participant was, and the instrument would report zero
    contributions for a reason that is entirely an artefact of the fixture. Part
    11's rule, applied here: a control that cannot fire is an assertion.

    Args:
        debate: The configured debate. Must have ``majority=True``.
        task: The task.
        script: What each participant says, round by round.
        verifier: Optional; the answers are compared, not the verdicts.

    Returns:
        ``{participant: whether the final answer changed without them}``.

    Note:
        This measures **aggregation, not persuasion**, and so reports a lower
        bound. Muting a participant removes their vote; it cannot remove the
        effect they had on what the others said, because a scripted model's
        replies are fixed. A participant this reports as contributing nothing may
        still have moved somebody -- :func:`changed_minds` is the column that
        would say so, and the two belong in the same table.
    """
    if not debate.majority:
        raise ConfigError(
            "contributions() needs majority=True. With a judge call the ablation "
            "would compare two authored judge replies and report nothing, however "
            "decisive the muted participant was."
        )
    full = replace(debate, provider=script_provider(debate, script)).run(task, verifier=verifier)
    out: dict[str, bool] = {}
    for role in debate.participants:
        if len(debate.participants) == 1:
            out[role] = True
            continue
        smaller = replace(
            debate,
            participants=tuple(p for p in debate.participants if p != role),
        )
        muted = replace(
            smaller,
            provider=script_provider(smaller, {k: v for k, v in script.items() if k != role}),
        ).run(task, verifier=verifier)
        out[role] = muted.answer != full.answer
    return out


# --- driving a pattern with a fixed model ---------------------------------------


def script_provider(debate: Debate, script: Mapping[str, Sequence[str]]) -> FakeProvider:
    """A provider that makes each debate participant say what ``script`` says.

    Ordered the way :meth:`Debate.run` asks: round by round, participants in
    order. Built here rather than in the fixture so that muting a participant
    re-derives the order instead of the fixture having to store every subset.
    """
    replies: list[str] = []
    for round_index in range(debate.rounds):
        for role in debate.participants:
            turns = list(script.get(role, ()))
            replies.append(turns[min(round_index, len(turns) - 1)] if turns else "")
    return FakeProvider(script=replies)


def script_for(behaviour: Mapping[str, Any], pattern: Pattern, *, rounds: int = 0) -> list[str]:
    """Render one authored model behaviour into the replies ``pattern`` will ask for.

    One behaviour per task, four renderings. Holding the model fixed across the
    patterns is what makes a difference between two patterns *the pattern's* --
    Part 09 held the reader fixed and stupid for the same reason, and Part 13
    scripted the loop for it one layer down.

    Raises:
        ConfigError: The behaviour has nothing for this pattern to say.
    """
    if isinstance(pattern, Direct):
        return [str(behaviour.get("direct", behaviour.get("final", "")))]
    if isinstance(pattern, Reflect):
        candidates = list(behaviour.get("candidates", ()))
        if not candidates:
            raise ConfigError("the behaviour carries no candidates for a reflection run")
        replies: list[str] = [str(candidates[0]["answer"])]
        for index in range(pattern.rounds):
            current = candidates[min(index, len(candidates) - 1)]
            replies.append(str(current.get("critique", "")))
            following = candidates[min(index + 1, len(candidates) - 1)]
            replies.append(str(following["answer"]))
        return replies
    if isinstance(pattern, PlanAndSolve):
        plan = list(behaviour.get("plan", ()))
        steps = list(behaviour.get("steps", ()))
        fenced = "```python\n" + json.dumps(plan) + "\n```"
        return [fenced, *[str(s) for s in steps]]
    if isinstance(pattern, Debate):
        positions = behaviour.get("positions", {})
        replies = []
        for round_index in range(pattern.rounds):
            for role in pattern.participants:
                turns = list(positions.get(role, ()))
                if not turns:
                    replies.append("")
                    continue
                # An unshared participant is handed the *identical* prompt every
                # round, so a deterministic model repeats itself. Rendering a
                # different claim there would let the fixture contradict the
                # mechanism the pattern is being measured for.
                index = 0 if not pattern.share else min(round_index, len(turns) - 1)
                replies.append(str(turns[index]))
        if not pattern.majority:
            # The judge's own reply, which is *not* the gold. A fixture whose
            # judge always says the right answer measures nothing: it would let a
            # tool-free debate pass a task whose answer is a number in a
            # catalogue none of the participants can read.
            replies.append(str(behaviour.get("judged", behaviour.get("final", ""))))
        return replies
    raise ConfigError(f"no script rendering is written for {type(pattern).__name__}")


def actions_for(behaviour: Mapping[str, Any]) -> list[Action]:
    """The tool calls a correct ReAct run makes, then its answer."""
    out: list[Action] = []
    for turn in behaviour.get("actions", ()):
        out.append(
            Action.call(turn["tool"], turn.get("arguments", {}), thought=turn.get("thought", ""))
        )
    out.append(Action.answer_with(str(behaviour.get("final", ""))))
    return out


def with_script(pattern: Pattern, behaviour: Mapping[str, Any]) -> Pattern:
    """A copy of ``pattern`` wired to a scripted model. Offline, deterministic.

    Note:
        The fake provider falls back to a canned reply when a script runs out, so
        a pattern that asked for more calls than the behaviour supplies does not
        raise -- it answers with nonsense, and the ledger's accuracy column says
        so. That is the same choice :func:`fsllm.agent.scripted` makes and for
        the same reason: a run that went wrong is a result.
    """
    if isinstance(pattern, ReActPattern):
        provider = scripted(actions_for(behaviour), dialect=None)
        steps = tuple(str(step) for step in behaviour.get("plan", ()))
        return replace(
            pattern,
            loop=replace(pattern.loop, provider=provider),
            plan=Plan(steps, source="authored") if steps else pattern.plan,
        )
    return replace(pattern, provider=FakeProvider(script=script_for(behaviour, pattern)))  # type: ignore[type-var]


def measure(
    patterns: Sequence[Pattern],
    tasks: Sequence[Task],
    behaviours: Mapping[str, Mapping[str, Any]],
    *,
    verifier_for: Callable[[Task], Verifier],
) -> tuple[Row, ...]:
    """Run every pattern against every task on one scripted model.

    Args:
        patterns: The arms.
        tasks: The benchmark.
        behaviours: One authored model behaviour per task id.
        verifier_for: ``task -> Verifier``. A callable rather than one verifier,
            because the two halves of this benchmark are checked by different
            instruments and pretending otherwise is what makes a blended rate.

    Returns:
        One :class:`fsllm.bench.Row` per (pattern, task), ready for a
        :class:`fsllm.bench.Ledger`.
    """
    rows: list[Row] = []
    for task in tasks:
        behaviour = behaviours.get(task.id)
        if behaviour is None:
            continue
        for pattern in patterns:
            wired = with_script(pattern, behaviour)
            rows.append(wired.run(task, verifier=verifier_for(task)).row(task))
    return tuple(rows)


__all__ = [
    "Attempt",
    "CostShape",
    "Debate",
    "Direct",
    "Divergence",
    "NeverStop",
    "Pattern",
    "PatternRun",
    "Plan",
    "PlanAndSolve",
    "Position",
    "ReActPattern",
    "Reflect",
    "SentinelStop",
    "StopRule",
    "VerifierStop",
    "actions_for",
    "changed_minds",
    "contributions",
    "cost_shape",
    "followed",
    "measure",
    "parse_plan",
    "reading",
    "script_for",
    "script_provider",
    "with_script",
]
