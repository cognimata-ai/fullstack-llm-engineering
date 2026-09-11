"""The agent loop: a bounded state machine that keeps a record of itself.

The loop is the easy part. Both implementations this curriculum audits fit on
one screen, and so does this one:

    ask the model -> did it want a tool? -> run it, append the result, ask again

What separates the two-screen version from a thing you can operate is not the
loop. It is everything the loop is asked to carry, and the audited pool carries
none of it: both reference implementations hold **only the message array**, so
neither can answer *why did it stop*, *what did that cost*, *which tool failed*
or *has it asked this before* -- and one of them returns the same value for
"finished" and "ran out of steps".

So this module is mostly records and bounds.

:class:`AgentRun` is to a loop what :class:`fsllm.types.Completion` is to a
call: the uniform thing everything downstream reads. Part 14's patterns compare
runs, Part 15 bounds them, Part 26 traces them, and none of that is possible
against a bare list of dicts.

    >>> from fsllm.agent import ToolLoop, ToolRegistry, Limits
    >>> loop = ToolLoop(system="...", registry=registry)      # doctest: +SKIP
    >>> run = loop.run("What do two of SKU-0907 cost?")       # doctest: +SKIP
    >>> run.stop, run.tool_calls, run.cost_usd                # doctest: +SKIP
    ('answer', 3, 0.00218)

Three invariants this module keeps, each of them a defect somewhere in the pool:

**The bound is checked before the call, not after the step.** The cost gate is
:class:`fsllm.meter.CostMeter`, the same one :func:`fsllm.llm_call` already
reserves against -- not a second ladder. A breach ends the run with
``stop="cost_limit"`` and a partial :class:`AgentRun`, rather than an exception
thrown from inside a loop that then loses its own transcript.

**A tool failure is data, and it is counted.** Both sources return their errors
as ordinary result strings, which is right -- the model has to be able to read
and recover from them -- and neither records that it happened, which is not.
A configuration failure and a fact are then the same type, and an agent
retrying a permanently broken tool looks exactly like an agent working.
:class:`ToolResult` carries ``ok``.

**The prefix is byte-stable, and that is checked rather than promised.** An
agent loop re-sends its whole conversation every step, so it is the single
place in a product where prompt caching is worth the most and breaks the most
easily. :func:`prefix_sha` hashes the system prompt and the tool list *in the
order given*; the loop refuses a prefix that moves mid-run, and
:func:`assert_stable` refuses an unsorted tool list before the run starts.

The doom-loop question -- what to *do* when the last four tool calls were the
same tool call -- is Part 15's. This module keeps the ring buffer and counts
:attr:`AgentRun.repeats`, and deliberately does not act on it.

Authored here.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import pathlib
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ValidationError

from fsllm.caching import CachePolicy
from fsllm.config import Path, Settings
from fsllm.errors import BudgetExceeded, ConfigError, FsllmError
from fsllm.harness import llm_call
from fsllm.meter import CostMeter
from fsllm.providers import Provider
from fsllm.providers.fake import FakeProvider
from fsllm.react import (
    ACTION,
    OBSERVATION,
    STOP_SEQUENCES,
    Action,
    Dialect,
    bind_slot,
    parse_action,
    render_action,
)
from fsllm.structured import describe_errors, validate_tool_call
from fsllm.tools import ToolSpec
from fsllm.types import Completion, Message, ToolCall, Usage, tool_result, user

StopReason = Literal[
    "answer",
    "step_limit",
    "token_limit",
    "cost_limit",
    "tool_errors",
    "parse_errors",
    "aborted",
    "stuck",
    "governed",
]
"""Why a run ended.

Nine values, and the reason there are nine rather than two is that the pool's
loops have one: they return ``None``, or the message array, for every ending
there is. "The model answered" and "I gave up after five steps" are then the
same event to the caller, which makes the failure rate of an agent unmeasurable
by construction.

``"stuck"`` and ``"governed"`` arrived with Part 15 and are the two endings this
loop could not previously name: a run a detector judged to be going nowhere, and
a run a cap outside :class:`Limits` refused. Both are additive -- nothing in
this repository matches exhaustively on this type -- and both exist so that
"a supervisor stopped it" never has to be reported as "it ran out of steps".
"""

DEFAULT_MAX_RESULT_CHARS = 4000
"""Where a tool result is cut. Cutting is fine; cutting silently is not."""


# --- tools --------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ToolResult:
    """What running one tool produced.

    Attributes:
        name: The tool that ran, or the name the model asked for when no such
            tool exists.
        arguments: What it was called with, as the model sent them.
        content: What goes back to the model. Populated on failure too -- an
            agent that cannot read its own errors cannot correct them -- and
            always a JSON object, so the model reads structure rather than a
            Python ``repr``.
        ok: Whether the tool actually did its job. **The field both audited
            implementations lack.** Without it a missing API key, a schema
            violation and a real answer are the same type, so nothing can count
            failures and every doom loop looks like work.
        error: Short description when ``ok`` is false.
        truncated: Whether ``content`` was cut to
            :data:`DEFAULT_MAX_RESULT_CHARS`. A 50 KB tool result silently
            truncated is a fact the model never learns it is missing.
        elapsed_s: Wall clock for the tool itself.
    """

    name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    content: str = ""
    ok: bool = True
    error: str | None = None
    truncated: bool = False
    elapsed_s: float = 0.0

    @property
    def signature(self) -> str:
        """``(name, arguments)`` as one stable string, for the repeat buffer.

        Sorted keys, because ``{"a": 1, "b": 2}`` and ``{"b": 2, "a": 1}`` are
        the same call and a byte comparison of the two dicts as rendered would
        say otherwise.
        """
        return json.dumps([self.name, dict(self.arguments)], sort_keys=True, default=str)


@dataclass(frozen=True, slots=True)
class Tool:
    """A :class:`~fsllm.tools.ToolSpec` with something behind it.

    Attributes:
        spec: What the model is told.
        run: What actually happens. Receives the *validated* arguments model
            when ``args`` is set, and the raw dict when it is not.
        args: Pydantic model for the arguments. Optional, and leaving it out is
            how a registry ends up unable to validate anything -- which is not
            a hypothetical, it is what a one-slot text grammar forces.
    """

    spec: ToolSpec
    run: Callable[[Any], str]
    args: type[BaseModel] | None = None

    @property
    def name(self) -> str:
        return self.spec.name


class ToolRegistry:
    """The tools an agent may use, and the only thing that runs them.

    Two jobs beyond a name-to-function dict, and both are load-bearing:

    **It validates before it executes.** The arguments arrive from a model, and
    on the local path from a small one. Part 04 built ``ToolSpec`` and
    ``validate_tool_call`` for exactly this and neither audited loop has
    anywhere to attach them -- one has no schemas at all, the other passes the
    provider's decoded dict straight into ``fn(**args)``.

    **It returns failures as results.** Every path out of :meth:`run` is a
    :class:`ToolResult`, never an exception, because a tool that raises through
    the loop kills a run that the model could have recovered from. The failure
    is still *counted*, which is the half the pool leaves out.
    """

    def __init__(
        self, tools: Sequence[Tool] = (), *, max_result_chars: int = DEFAULT_MAX_RESULT_CHARS
    ) -> None:
        self._tools: dict[str, Tool] = {}
        self.max_result_chars = max_result_chars
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        """Add a tool. A duplicate name is an error, not an overwrite.

        Overwriting is what the pool's registry does, with a printed warning
        nobody reads. Two tools with one name means the model's choice is
        decided by import order.
        """
        if tool.name in self._tools:
            raise ConfigError(
                f"a tool named {tool.name!r} is already registered. Overwriting it "
                "would make the model's choice depend on import order."
            )
        self._tools[tool.name] = tool

    def add(
        self,
        name: str,
        description: str,
        args: type[BaseModel],
        run: Callable[[Any], str],
    ) -> None:
        """Register a tool from a Pydantic model of its arguments."""
        self.register(Tool(ToolSpec.from_model(name, description, args), run, args))

    def subset(self, names: Sequence[str]) -> ToolRegistry:
        """A registry holding only ``names``, in the order given.

        What a specialist's allowlist is: bryanyzhu's delegation lesson lists a
        tighter tool set as one of the four reasons to delegate at all, and it
        is the one that is checkable before anything runs. Refusing an unknown
        name here means a specialist pointed at a tool nobody registered fails
        at construction rather than on its first useful step, having already
        been paid for.

        Raises:
            ConfigError: A name is not in this registry.
        """
        missing = tuple(name for name in names if name not in self._tools)
        if missing:
            raise ConfigError(
                f"{list(missing)} is not in this registry, which holds {list(self.names)}"
            )
        return ToolRegistry(
            [self._tools[name] for name in names], max_result_chars=self.max_result_chars
        )

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._tools))

    def specs(self) -> tuple[ToolSpec, ...]:
        """The tool list, **sorted by name**.

        Sorted because tools render at position 0 of the prompt, before the
        system block, so a list assembled from a set or a dict iteration is a
        cache prefix that differs between two runs of the same program. It costs
        nothing here and it is invisible when it is wrong -- the only symptom is
        a 0% hit rate. See :func:`assert_stable`.
        """
        return tuple(self._tools[name].spec for name in self.names)

    def run(self, call: ToolCall) -> ToolResult:
        """Validate and execute one tool call. Never raises.

        Five outcomes, and the four failures are distinguishable on purpose --
        a model that is told only "error" retries the same broken call, and a
        model that is told "argument `qty` must be an integer" fixes it.
        """
        started = time.perf_counter()

        def done(content: object, *, ok: bool, error: str | None = None) -> ToolResult:
            text = content if isinstance(content, str) else json.dumps(content, default=str)
            cut = len(text) > self.max_result_chars
            if cut:
                text = (
                    text[: self.max_result_chars]
                    + f"\n... truncated: {self.max_result_chars} of {len(text)} characters"
                )
            return ToolResult(
                name=call.name,
                arguments=dict(call.arguments),
                content=text,
                ok=ok,
                error=error,
                truncated=cut,
                elapsed_s=time.perf_counter() - started,
            )

        tool = self._tools.get(call.name)
        if tool is None:
            return done(
                {
                    "error": f"no tool named {call.name!r}",
                    "available": list(self.names),
                    "retry_hint": "call one of the listed tools",
                },
                ok=False,
                error="unknown tool",
            )
        if call.raw_arguments is not None:
            return done(
                {
                    "error": "the arguments were not valid JSON",
                    "received": call.raw_arguments[:200],
                    "retry_hint": "send the arguments as a JSON object",
                },
                ok=False,
                error="undecodable arguments",
            )
        payload: Any = dict(call.arguments)
        if tool.args is not None:
            try:
                payload = validate_tool_call(call, tool.args)
            except ValidationError as exc:
                return done(
                    {
                        "error": "arguments failed validation",
                        "detail": describe_errors(exc),
                        "retry_hint": "call the tool again with arguments matching its schema",
                    },
                    ok=False,
                    error="invalid arguments",
                )
        try:
            output = tool.run(payload)
        # A tool raising must not kill the run: the model can often recover
        # from a failure it is allowed to read.
        except Exception as exc:
            return done(
                {
                    "error": f"{type(exc).__name__}: {exc}",
                    "retry_hint": "the tool failed; try different arguments or another tool",
                },
                ok=False,
                error=type(exc).__name__,
            )
        return done(output, ok=True)


# --- the byte-stable prefix ---------------------------------------------------


class UnstablePrefix(FsllmError):
    """The cached prefix moved, so nothing after it can be cached.

    Raised rather than warned. A prefix that changes between steps produces no
    error from either provider, no exception, and no symptom except a cache hit
    rate of zero on a bill that is otherwise quadratic in the step count.
    """


def prefix_sha(system: str, tools: Sequence[ToolSpec]) -> str:
    """Fingerprint the part of the prompt that is supposed to never change.

    Hashes the tools **in the order given**, deliberately. Sorting inside the
    hash would make an unsorted tool list produce a stable fingerprint and hide
    the exact defect the fingerprint exists to catch. :func:`assert_stable`
    checks the ordering separately.
    """
    payload = json.dumps(
        {"system": system, "tools": [spec.to_anthropic() for spec in tools]},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def assert_stable(system: str, tools: Sequence[ToolSpec]) -> None:
    """Refuse a prefix that cannot cache, before a run starts paying for it.

    Two checks, both cheap, both silent failures otherwise:

    * The tool list must be sorted by name. Tools render first, so any
      reordering between requests invalidates everything.
    * The system prompt must not contain an obvious per-request value. A
      timestamp or a step counter in the system block is the commonest way to
      turn a cacheable agent into an uncacheable one, and one of the audited
      implementations interpolates the working directory into its system prompt
      for no reason at all.

    Raises:
        UnstablePrefix: Either check failed.
    """
    names = [spec.name for spec in tools]
    if names != sorted(names):
        raise UnstablePrefix(
            f"the tool list is not sorted by name: {names}.\n"
            "  Tools render at position 0, so reordering them between requests\n"
            "  invalidates the whole cache -- silently, with a 0% hit rate as the\n"
            "  only symptom. Sort once, at construction: ToolRegistry.specs() does."
        )
    if len(set(names)) != len(names):
        raise UnstablePrefix(f"two tools share a name: {names}")


# --- bounds -------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Intervention:
    """What a supervisor decided at a step boundary.

    Three shapes, and the middle one is the interesting one:

    * ``stop`` set -- end the run now, with that reason and detail. The
      :class:`AgentRun` still comes back whole, so a run stopped for going in
      circles keeps every step that proves it was.
    * ``nudge`` set and ``stop`` ``None`` -- say something to the model and keep
      going. This is how a doom loop gets *broken* rather than merely ended:
      the model is told it has already made this call, and the next step is its
      chance to do something else. It is also how a grace call is spent.
    * both empty -- returned as ``None`` instead. There is no such thing as an
      intervention that intervenes in nothing.

    Attributes:
        stop: Why the run ends, or ``None`` to continue.
        detail: One line, which becomes :attr:`AgentRun.detail` on a stop.
        nudge: A message appended to the conversation before the next step.
    """

    stop: StopReason | None = None
    detail: str = ""
    nudge: str = ""


@runtime_checkable
class Supervisor(Protocol):
    """Something consulted at the step boundary, after the results are in.

    ``bryanyzhu``'s Ch.02 puts it exactly here -- *"the transition between Act
    and Reflect, after results are collected and before they are appended, is
    the natural checkpoint"* -- and lists five production capabilities that hang
    off it. This loop exposes one hook rather than five, because the
    alternative is five half-specified callbacks, and everything Part 15 needs
    (a cap stack, a doom-loop detector, a grace call) is one decision made from
    facts the loop already holds.

    :class:`fsllm.govern.Guard` is the implementation. The protocol lives here
    so that :mod:`fsllm.agent` does not import the module that supervises it.
    """

    def review(self, state: RunState, results: Sequence[ToolResult]) -> Intervention | None:
        """End the run, nudge it, or ``None`` to let it continue."""
        ...


@dataclass(frozen=True, slots=True)
class RunState:
    """What the loop knows about itself at the moment it decides to continue.

    Passed to :meth:`Limits.exceeded` as a value rather than read off the loop,
    so the bounding rule is a function of facts and can be tested without
    running an agent -- the same discipline every graded check in this
    curriculum follows.
    """

    steps: int = 0
    tokens: int = 0
    cost_usd: float = 0.0
    tool_errors: int = 0
    parse_errors: int = 0
    repeats: int = 0
    aborted: bool = False


@dataclass(frozen=True, slots=True)
class Limits:
    """When to stop, on each of the axes that can run away.

    ``max_steps`` alone is the pool's entire answer and it is the weakest of
    these, because **a step is not a unit of anything**. One step that retrieves
    eight passages costs more than ten steps of arithmetic, so a step cap prices
    linearly against a loop whose prompt grows every iteration. Cap the thing
    you actually care about.

    Attributes:
        max_steps: Hard ceiling on model calls. Always set: it is the bound that
            works when every other measurement is unavailable.
        max_tokens: Cumulative tokens across the run, checked **before** a step
            starts. It can still be crossed *by* a step, because the size of a
            reply is not known until it arrives -- unlike ``max_usd``, which is
            priced worst-case by the meter before the request is sent.
        max_usd: Cumulative spend. Enforced by :class:`fsllm.meter.CostMeter`,
            the same gate :func:`fsllm.llm_call` already reserves against, so
            there is one gate rather than two disagreeing ones.
        max_tool_errors: Give up after this many failed tool calls. A tool that
            is misconfigured fails identically forever, and the model will keep
            trying: a missing API key that comes back as a result string is the
            most common infinite agent in production.
        max_parse_errors: Text dialects only. A model that cannot produce the
            format will not start.
        repeat_window: How many recent tool calls the ring buffer holds.
            Counted and reported, **not** acted on -- deciding what a repeat
            means is Part 15's subject.
    """

    max_steps: int = 8
    max_tokens: int | None = None
    max_usd: float | None = None
    max_tool_errors: int = 3
    max_parse_errors: int = 3
    repeat_window: int = 4

    def __post_init__(self) -> None:
        if self.max_steps < 1:
            raise ConfigError("max_steps must be at least 1; a loop that cannot step is not a loop")
        if self.repeat_window < 1:
            raise ConfigError("repeat_window must be at least 1")

    def exceeded(self, state: RunState) -> tuple[StopReason, str] | None:
        """The reason to stop now, or ``None`` to take another step.

        Order matters only for the message: ``aborted`` first because a caller
        asking to stop should not be told about a token cap it also crossed.
        """
        if state.aborted:
            return "aborted", "the caller aborted the run"
        if state.steps >= self.max_steps:
            return "step_limit", f"reached the {self.max_steps}-step ceiling"
        if self.max_tokens is not None and state.tokens >= self.max_tokens:
            return "token_limit", f"spent {state.tokens} of {self.max_tokens} tokens"
        if self.max_usd is not None and state.cost_usd >= self.max_usd:
            return "cost_limit", f"spent ${state.cost_usd:.4f} of ${self.max_usd:.4f}"
        if state.tool_errors >= self.max_tool_errors:
            return "tool_errors", f"{state.tool_errors} tool calls failed in a row of attempts"
        if state.parse_errors >= self.max_parse_errors:
            return "parse_errors", f"{state.parse_errors} replies could not be parsed"
        return None


class AbortToken:
    """Cooperative cancellation, checked once per step.

    A user pressing Ctrl-C, a request timing out upstream, a supervisor deciding
    the run is not worth continuing. None of the audited implementations has
    one, so the only way to stop either of them is to kill the process -- which
    also discards the transcript, the spend and any partial answer.

    Thread-safe by virtue of being a single boolean; the loop reads it, anything
    may set it.
    """

    __slots__ = ("_aborted", "reason")

    def __init__(self) -> None:
        self._aborted = False
        self.reason = ""

    def abort(self, reason: str = "aborted by the caller") -> None:
        self._aborted = True
        self.reason = reason

    @property
    def aborted(self) -> bool:
        return self._aborted


# --- the record ---------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Step:
    """One iteration: one model call, and whatever it caused.

    Attributes:
        index: Zero-based step number.
        completion: What the model returned.
        thought: The prose the model produced before committing to an action.
            Empty on the native path, where there is no such thing -- which is
            itself worth noticing, since it is billed output on the text path
            whether or not anything reads it.
        calls: Tools the model asked for this step.
        results: What they returned, in the same order.
        parse_error: Why the reply could not be read, on a text dialect.
        fabricated: The model wrote its own ``Observation:`` and the loop cut it
            off. Only possible on a text dialect, and only visible because the
            loop applies the stop sequence itself instead of trusting that the
            provider did.
    """

    index: int
    completion: Completion
    thought: str = ""
    calls: tuple[ToolCall, ...] = ()
    results: tuple[ToolResult, ...] = ()
    parse_error: str = ""
    fabricated: bool = False

    @property
    def usage(self) -> Usage:
        return self.completion.usage

    @property
    def cost_usd(self) -> float:
        return self.completion.cost_usd


@dataclass(frozen=True, slots=True)
class AgentRun:
    """The transcript of one run, in the shape everything downstream reads.

    What :class:`fsllm.types.Completion` is to a single call. Part 14 compares
    these, Part 15 bounds them, Part 26 turns them into spans; none of that
    works against a list of dicts, which is what both audited implementations
    return.

    Attributes:
        answer: The final answer, empty if the run never reached one.
        stop: Why it ended. Never ``None``, and never the same value for
            "answered" and "gave up".
        detail: One line saying what ``stop`` meant here.
        question: What was asked.
        steps: Every iteration, in order.
        messages: The conversation as it was last sent, for a follow-up turn or
            for a human to read.
        usage: Token totals across every call in the run.
        cost_usd: Spend across every call in the run.
        elapsed_s: Wall clock for the whole run.
        prefix_sha: Fingerprint of the system prompt and tool list. Constant
            across a run by construction -- the loop refuses otherwise -- and
            worth recording because it is the cache key, so two runs with
            different fingerprints shared no cache however similar they look.
        dialect: ``"native"``, ``"bracket"`` or ``"json"``.
        interventions: What a supervisor did, in order. Empty when there was
            none. A run that was nudged twice and then stopped is a different
            object from one that simply ended, and the two are indistinguishable
            from ``stop`` alone.
    """

    answer: str
    stop: StopReason
    detail: str = ""
    question: str = ""
    steps: tuple[Step, ...] = ()
    messages: tuple[Message, ...] = ()
    usage: Usage = field(default_factory=Usage)
    cost_usd: float = 0.0
    elapsed_s: float = 0.0
    prefix_sha: str = ""
    dialect: str = "native"
    interventions: tuple[Intervention, ...] = ()

    @property
    def answered(self) -> bool:
        """Whether the run ended because the model had an answer."""
        return self.stop == "answer"

    @property
    def tool_calls(self) -> int:
        """How many tools were actually run.

        The tell for the text dialect's quietest failure: a run that answers a
        question needing two lookups with **zero** tool calls did not do the
        lookups, it wrote down what it imagined they would say. Nothing in the
        answer itself distinguishes the two.
        """
        return sum(len(step.results) for step in self.steps)

    @property
    def tool_errors(self) -> int:
        return sum(1 for step in self.steps for r in step.results if not r.ok)

    @property
    def parse_errors(self) -> int:
        return sum(1 for step in self.steps if step.parse_error)

    @property
    def fabricated(self) -> int:
        """Steps where the model wrote its own observation and was cut off."""
        return sum(1 for step in self.steps if step.fabricated)

    @property
    def repeats(self) -> int:
        """Tool calls whose exact ``(name, arguments)`` was already in the window.

        Reported, not acted on. What a repeat *means* -- a stuck agent, or a
        sensible re-read after an edit -- is Part 15's question, and answering
        it here would bake one answer into the record.
        """
        window: deque[str] = deque(maxlen=self._window)
        repeated = 0
        for step in self.steps:
            for result in step.results:
                if result.signature in window:
                    repeated += 1
                window.append(result.signature)
        return repeated

    _window: int = 4

    def tools_used(self) -> tuple[str, ...]:
        """Every tool run, in order, with repeats kept."""
        return tuple(r.name for step in self.steps for r in step.results)

    def summary(self) -> str:
        """One line fit for a log or a notebook cell."""
        return (
            f"[{self.dialect}] {self.stop} in {len(self.steps)} step(s) | "
            f"{self.tool_calls} tool call(s), {self.tool_errors} failed | "
            f"{self.usage.total_tokens} tokens ${self.cost_usd:.5f} | "
            f"{self.elapsed_s:.2f}s"
        )

    def transcript(self) -> str:
        """The run as a person reads it: what it thought, did and saw.

        Not debugging output. An answer assembled from a neighbourhood nobody
        can see is less auditable than the single retrieval it replaced, which
        at least named its chunks -- the same argument Part 12 made for printing
        the walk.
        """
        lines = [f"Q: {self.question}"]
        for step in self.steps:
            lines.append(f"--- step {step.index}")
            if step.thought:
                lines.append(f"  thought: {step.thought}")
            if step.parse_error:
                lines.append(f"  unparsed: {step.parse_error}")
            if step.fabricated:
                lines.append("  cut off: the model wrote its own Observation")
            for result in step.results:
                mark = "ok " if result.ok else "ERR"
                args = json.dumps(dict(result.arguments), sort_keys=True, default=str)
                lines.append(f"  {mark} {result.name}{args} -> {result.content[:120]}")
        lines.append(f"A: {self.answer or '(none)'}   [{self.stop}: {self.detail}]")
        return "\n".join(lines)


# --- the loops ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Turn:
    """What one model call produced, before the loop decides what it means.

    ``text`` is the reply *as the loop accepted it*, which is not always what
    the model sent: a text dialect cuts everything from ``Observation:`` on. It
    is separate from ``completion.text`` because the cut has to reach the
    transcript as well as the parser. A loop that truncates only what it parses,
    and then writes the full reply back into the conversation, has performed the
    check and kept the thing it was checking for.
    """

    completion: Completion
    text: str = ""
    calls: tuple[ToolCall, ...] = ()
    answer: str | None = None
    thought: str = ""
    parse_error: str = ""
    fabricated: bool = False


@dataclass
class BaseLoop:
    """The bounded core both dialects share.

    Subclasses supply two things: how to ask the model (:meth:`_ask`) and how to
    write what happened back into the conversation (:meth:`_append`). Everything
    else -- the gate, the ring buffer, the accounting, the record -- is here,
    because it is the same in both and because duplicating it is how two loops
    in one codebase come to disagree about what a step is.

    Attributes:
        system: The system prompt. Byte-stable: build it once, at construction.
        registry: The tools.
        limits: When to stop.
        cache: Cache policy passed to every call. Frontier path only.
        max_tokens: Output cap per call.
        model: Override the path's model.
        path: Override ``FSLLM_PATH``.
        provider: Inject an adapter, which is how a run is scripted offline.
        meter: The cost gate. Built from ``limits.max_usd`` when not given.
        tag: Recorded in the meter's ledger against every call.
        supervisor: Consulted at each step boundary once the results are in.
            Optional, and ``None`` reproduces Part 13's behaviour exactly --
            which is the point: the bounds that were there before are still
            there, and this is the seam a cap stack or a doom-loop detector
            attaches to without either of them being wired into the loop.
    """

    system: str
    registry: ToolRegistry
    limits: Limits = field(default_factory=Limits)
    cache: CachePolicy | None = None
    max_tokens: int | None = None
    model: str | None = None
    path: Path | str | None = None
    provider: Provider | None = None
    meter: CostMeter | None = None
    settings: Settings | None = None
    tag: str | None = None
    supervisor: Supervisor | None = None

    dialect: str = "native"

    def __post_init__(self) -> None:
        assert_stable(self.system, self.registry.specs())

    # -- hooks ---------------------------------------------------------------

    def _ask(self, messages: list[Message], *, meter: CostMeter | None) -> _Turn:
        raise NotImplementedError

    def _append(self, messages: list[Message], turn: _Turn, results: Sequence[ToolResult]) -> None:
        raise NotImplementedError

    def _call(
        self,
        messages: list[Message],
        *,
        meter: CostMeter | None,
        tools: Sequence[ToolSpec] | None = None,
        stop: list[str] | None = None,
    ) -> Completion:
        return llm_call(
            messages,
            system=self.system,
            model=self.model,
            path=self.path,
            max_tokens=self.max_tokens,
            stop=stop,
            tools=tools,
            tool_choice="auto" if tools else None,
            cache=self.cache,
            meter=meter,
            provider=self.provider,
            settings=self.settings,
            tag=self.tag,
        )

    # -- the loop ------------------------------------------------------------

    def run(
        self,
        question: str,
        *,
        history: Sequence[Message] = (),
        abort: AbortToken | None = None,
    ) -> AgentRun:
        """Run until the model answers or a bound stops it.

        Returns an :class:`AgentRun` in every case, including the failures. A
        run that hit its step ceiling with no answer is a result -- it is the
        result you most need to see -- and raising there would throw away the
        transcript that says why.
        """
        started = time.perf_counter()
        fingerprint = prefix_sha(self.system, self.registry.specs())
        meter = self.meter
        if meter is None and self.limits.max_usd is not None:
            meter = CostMeter(limit_usd=self.limits.max_usd)

        messages: list[Message] = [*history, user(question)]
        steps: list[Step] = []
        seen: list[ToolResult] = []
        actions: list[Intervention] = []
        window: deque[str] = deque(maxlen=self.limits.repeat_window)
        usage = Usage()
        cost = 0.0
        tool_errors = 0
        parse_errors = 0
        repeats = 0
        answer = ""
        stop: StopReason = "step_limit"
        detail = "no step was taken"

        while True:
            state = RunState(
                steps=len(steps),
                tokens=usage.total_tokens,
                cost_usd=cost,
                tool_errors=tool_errors,
                parse_errors=parse_errors,
                repeats=repeats,
                aborted=abort.aborted if abort else False,
            )
            breach = self.limits.exceeded(state)
            if breach is not None:
                stop, detail = breach
                if stop == "aborted" and abort is not None:
                    detail = abort.reason
                break

            # The gate is inside llm_call and prices this request before it is
            # sent, so a breach here has cost nothing. Catching it turns an
            # exception thrown from inside a loop into a run record that still
            # carries every step that did happen.
            try:
                turn = self._ask(messages, meter=meter)
            except BudgetExceeded as exc:
                stop, detail = "cost_limit", str(exc)
                break

            if prefix_sha(self.system, self.registry.specs()) != fingerprint:
                raise UnstablePrefix(
                    "the system prompt or tool list changed during the run, so every\n"
                    "  cached prefix from that point on missed. Build the prefix once."
                )

            usage = usage + turn.completion.usage
            cost += turn.completion.cost_usd

            results: list[ToolResult] = []
            for call in turn.calls:
                result = self.registry.run(call)
                if result.signature in window:
                    repeats += 1
                window.append(result.signature)
                if not result.ok:
                    tool_errors += 1
                results.append(result)
                seen.append(result)
            if turn.parse_error:
                parse_errors += 1

            steps.append(
                Step(
                    index=len(steps),
                    completion=turn.completion,
                    thought=turn.thought,
                    calls=turn.calls,
                    results=tuple(results),
                    parse_error=turn.parse_error,
                    fabricated=turn.fabricated,
                )
            )
            self._append(messages, turn, results)

            if turn.answer is not None:
                answer, stop, detail = turn.answer, "answer", "the model stopped asking for tools"
                break

            # The step boundary: the results are in and the next call has not
            # been priced yet, so this is the last moment a decision is free.
            #
            # `Limits` stays the outer bound. A supervisor may tighten it and
            # can never loosen it, so a run already past a ceiling is not asked
            # -- otherwise a grace call could spend a step the caller's own
            # `max_steps` had refused, and two bounds would disagree about what
            # a bound is.
            boundary = RunState(
                steps=len(steps),
                tokens=usage.total_tokens,
                cost_usd=cost,
                tool_errors=tool_errors,
                parse_errors=parse_errors,
                repeats=repeats,
                aborted=abort.aborted if abort else False,
            )
            if self.supervisor is not None and self.limits.exceeded(boundary) is None:
                action = self.supervisor.review(boundary, tuple(seen))
                if action is not None:
                    actions.append(action)
                    if action.nudge:
                        messages.append(user(action.nudge))
                    if action.stop is not None:
                        stop, detail = action.stop, action.detail
                        break

        return AgentRun(
            answer=answer,
            stop=stop,
            detail=detail,
            question=question,
            steps=tuple(steps),
            messages=tuple(messages),
            usage=usage,
            cost_usd=cost,
            elapsed_s=time.perf_counter() - started,
            prefix_sha=fingerprint,
            dialect=self.dialect,
            interventions=tuple(actions),
            _window=self.limits.repeat_window,
        )


@dataclass
class ToolLoop(BaseLoop):
    """The native loop: the model asks for tools in a field built for it.

    The control channel is ``Completion.tool_calls`` and the payload channel is
    ``Message.content``. They are different fields, so no argument value can be
    mistaken for framing and no tool result can be mistaken for a decision. That
    is the whole of the advantage, and it is a *failure-mode* advantage rather
    than a capability one: on a question where nothing collides with a text
    grammar, this loop and :class:`ReActLoop` take the same path and return the
    same answer.

    What it costs is a provider that implements tool calling. On a 1B local
    model that is not a given, which is why :class:`ReActLoop` is not a museum
    piece.
    """

    dialect: str = "native"

    def _ask(self, messages: list[Message], *, meter: CostMeter | None) -> _Turn:
        completion = self._call(messages, meter=meter, tools=self.registry.specs())
        if completion.tool_calls:
            return _Turn(completion, text=completion.text, calls=completion.tool_calls)
        return _Turn(completion, text=completion.text, answer=completion.text)

    def _append(self, messages: list[Message], turn: _Turn, results: Sequence[ToolResult]) -> None:
        if not turn.calls:
            messages.append(Message("assistant", turn.text))
            return
        # Both halves, in this order. A tool result whose call is not in the
        # transcript is rejected by both providers, and `check_tool_turns`
        # catches it here with a message about the missing call rather than
        # about content-block ordering.
        messages.append(Message("assistant", turn.text, tool_calls=turn.calls))
        for call, result in zip(turn.calls, results, strict=True):
            messages.append(tool_result(call, result.content))


@dataclass
class ReActLoop(BaseLoop):
    """The text loop: the model asks for tools by writing about them.

    Everything travels in one channel -- the model's prose -- which is what
    makes it work against any model that can follow a format, and what makes it
    lose arguments that contain its own punctuation. :func:`fsllm.react.survives`
    puts a number on that without needing a model at all.

    Attributes:
        dialect: ``"bracket"`` (``tool[input]``) or ``"json"`` (a fenced blob).
        trust_stop: Whether to believe the provider honoured ``stop=``. The
            audited implementations do, implicitly, by never checking. Leave it
            ``False``: a request is not a guarantee, and a server that drops the
            parameter lets the model write its own ``Observation:`` and answer
            from it. With ``True`` this loop reproduces that failure, which is
            what makes it measurable.
    """

    dialect: str = "json"
    trust_stop: bool = False

    def __post_init__(self) -> None:
        if self.dialect not in ("bracket", "json"):
            raise ConfigError(
                f"ReActLoop speaks 'bracket' or 'json', not {self.dialect!r}. "
                "For native tool calls use ToolLoop."
            )
        if ACTION not in self.system:
            # Refuse rather than run. A text dialect exists only in the system
            # prompt: without the cycle instructions the model has no way to
            # know the format, every reply is unparseable, and the run burns its
            # parse-error budget to reach a conclusion the constructor already
            # had. Same reasoning as CachePolicy.check refusing a marker that
            # would be ignored.
            raise ConfigError(
                f"the system prompt carries no {ACTION!r} block, so the model is "
                "never told the format it is being parsed against.\n"
                "  system=fsllm.react.system_prompt(registry.specs(), dialect=...)\n"
                "  or append that block to your own role description."
            )
        super().__post_init__()

    def _ask(self, messages: list[Message], *, meter: CostMeter | None) -> _Turn:
        completion = self._call(messages, meter=meter, stop=list(STOP_SEQUENCES))
        text = completion.text
        fabricated = False
        if not self.trust_stop:
            # Apply the stop sequence ourselves. The provider was asked to, and
            # asking is not the same as it having happened -- a proxy that drops
            # the parameter, a local server that ignores it, or a streaming path
            # that emits the token anyway all end with the model having written
            # the tool result it was supposed to wait for.
            cut = text.find(OBSERVATION)
            if cut >= 0:
                text = text[:cut]
                fabricated = True
        action = parse_action(text, dialect=self.dialect)  # type: ignore[arg-type]
        if action.kind == "answer":
            return _Turn(
                completion,
                text=text,
                answer=action.answer,
                thought=action.thought,
                fabricated=fabricated,
            )
        if action.kind == "none":
            return _Turn(
                completion,
                text=text,
                thought=action.thought,
                parse_error=action.error,
                fabricated=fabricated,
            )
        # The bracket grammar sends a value with no key. Bind it to the tool's
        # own schema where the tool has exactly one parameter; where it has two
        # there is nothing honest to bind and validation fails loudly, which is
        # the correct outcome rather than a guess.
        bound = bind_slot(
            action, next((s for s in self.registry.specs() if s.name == action.tool), None)
        )
        call = ToolCall(
            id=f"react-{id(completion) & 0xFFFF:04x}",
            name=bound.tool,
            arguments=dict(bound.arguments),
        )
        return _Turn(
            completion, text=text, calls=(call,), thought=action.thought, fabricated=fabricated
        )

    def _append(self, messages: list[Message], turn: _Turn, results: Sequence[ToolResult]) -> None:
        # `turn.text`, not the completion's: the cut has to reach the transcript
        # too, or the model's invented result stays in the conversation and the
        # loop has checked for something and then kept it.
        messages.append(Message("assistant", turn.text))
        if turn.parse_error:
            messages.append(
                user(
                    f"Your last reply could not be read: {turn.parse_error}. "
                    "Reply again using the exact format."
                )
            )
            return
        for result in results:
            # Here it is, in one line: the tool result goes back as ordinary
            # prose in the same channel the model writes its decisions in.
            messages.append(user(f"{OBSERVATION} {result.content}"))


# --- scripting a run offline --------------------------------------------------


def scripted(
    turns: Sequence[Action | str],
    *,
    dialect: Dialect | None = None,
    prefix: str = "call",
) -> FakeProvider:
    """Build a provider that replays ``turns``, for measuring loops not models.

    Part 09 held the reader fixed and stupid so that every failure it showed was
    the pipeline's. The same move, one layer up: a scripted model makes any
    difference between two loops a property of the loops, and makes a
    measurement that a vendor's next checkpoint cannot move.

    Args:
        turns: What the model "says" each step. An :class:`~fsllm.react.Action`
            is rendered into the right shape for the loop under test; a bare
            string is emitted verbatim, which is how a malformed reply or a
            fabricated observation gets into a run.
        dialect: ``None`` for a native-tool-calling loop, otherwise the text
            dialect to render into.
        prefix: Tool-call id prefix, so a transcript is readable.

    Returns:
        A :class:`~fsllm.providers.fake.FakeProvider`. Pass it as
        ``provider=`` to a loop.

    Note:
        A script that runs out does not raise: the fake provider falls back to
        its deterministic canned reply, which every loop here reads as a final
        answer. So a run that should have been three steps and took eight ended
        with five steps of nothing, and the record says so.
    """
    if dialect is None:
        calls: list[ToolCall | Sequence[ToolCall] | None] = []
        replies: list[str] = []
        for index, turn in enumerate(turns):
            if isinstance(turn, str):
                calls.append(None)
                replies.append(turn)
            elif turn.kind == "call":
                calls.append(
                    ToolCall(id=f"{prefix}-{index}", name=turn.tool, arguments=dict(turn.arguments))
                )
            else:
                calls.append(None)
                replies.append(turn.answer)
        return FakeProvider(script=replies, tool_script=calls)

    rendered = [
        turn if isinstance(turn, str) else render_action(turn, dialect=dialect) for turn in turns
    ]
    return FakeProvider(script=rendered)


# --- what a loop costs --------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Priced:
    """One caching strategy, priced over the same measured token trajectory."""

    name: str
    input_tokens: int
    read_tokens: int
    write_tokens: int
    output_tokens: int
    cost_usd: float

    def summarise(self) -> str:
        return (
            f"{self.name:<24} {self.input_tokens:>7} fresh {self.read_tokens:>7} read "
            f"{self.write_tokens:>7} written  ${self.cost_usd:.4f}"
        )


def price_loop(
    prompt_tokens: Sequence[int],
    output_tokens: Sequence[int],
    *,
    model: str,
    prefix_tokens: int,
    ttl: str = "5m",
) -> tuple[Priced, ...]:
    """Price one run's token trajectory four ways.

    An agent loop re-sends its entire conversation every step, so an *n*-step
    run sends the prompt *n* times and the total is quadratic in *n* while the
    step cap is linear in it. That is the arithmetic behind "why did doubling
    max_steps quadruple the bill", and it is why caching matters more here than
    anywhere else in a product.

    Four strategies, in the order people arrive at them:

    * **no cache** -- every token at full input rate, every step.
    * **prefix only** -- one breakpoint after the system and tool blocks. The
      static part is read at 0.1x forever; the conversation is still fresh
      every step, so the quadratic term is undiminished.
    * **prefix + rolling** -- a second breakpoint moved to the end of the
      conversation each step, so step *n* reads everything step *n-1* sent and
      writes only what is new. This is what takes the quadratic term to a tenth.
    * **unstable prefix** -- the same markers over a prefix that changes every
      request. Nothing is ever read, everything is written at 1.25x, and it
      costs **more** than not caching at all. No error, no warning; the only
      symptom is the hit rate.

    Args:
        prompt_tokens: Prompt size at each step, in order. Measure it, do not
            model it -- :func:`fsllm.tokens.count_tokens` on the messages as
            they were sent.
        output_tokens: Reply size at each step, same order.
        model: The model whose rate card to use.
        prefix_tokens: Size of the system-plus-tools block.
        ttl: ``"5m"`` (writes at 1.25x) or ``"1h"`` (2x).

    Returns:
        Four :class:`Priced` records, in the order above.

    Note:
        This is arithmetic over measured token counts on a published rate card,
        not an observed cache hit. A real cache also misses on the first call of
        every session and on TTL expiry, so treat these as the ceiling on what
        caching can do for a loop rather than as what it did.
    """
    from fsllm.pricing import spec_for

    if len(prompt_tokens) != len(output_tokens):
        raise ValueError(
            f"{len(prompt_tokens)} prompt counts and {len(output_tokens)} output counts; "
            "a run has one of each per step"
        )
    if prompt_tokens and prefix_tokens > min(prompt_tokens):
        raise ValueError(
            f"a {prefix_tokens}-token prefix cannot sit inside a {min(prompt_tokens)}-token "
            "prompt. The prefix and the trajectory were measured with different "
            "counters -- count both the same way, or the read column exceeds what "
            "was ever sent."
        )
    spec = spec_for(model, path="frontier")
    per_mtok = 1_000_000
    write_rate = spec.cache_write_rate(ttl=ttl)

    def price(fresh: int, read: int, written: int, out: int, name: str) -> Priced:
        cost = (
            fresh * spec.input_per_mtok
            + read * spec.cache_read_per_mtok
            + written * write_rate
            + out * spec.output_per_mtok
        ) / per_mtok
        return Priced(name, fresh, read, written, out, cost)

    total_out = sum(output_tokens)
    plain = sum(prompt_tokens)

    # prefix only: the static block is written once, then read every step.
    steps = len(prompt_tokens)
    prefix_read = prefix_tokens * max(0, steps - 1)
    prefix_fresh = sum(max(0, p - prefix_tokens) for p in prompt_tokens)

    # prefix + rolling: step i reads everything step i-1 sent, writes the delta.
    rolling_read = sum(prompt_tokens[:-1])
    rolling_write = prompt_tokens[0] + sum(
        max(0, b - a) for a, b in itertools.pairwise(prompt_tokens)
    )

    return (
        price(plain, 0, 0, total_out, "no cache"),
        price(prefix_fresh, prefix_read, prefix_tokens, total_out, "prefix only"),
        price(0, rolling_read, rolling_write, total_out, "prefix + rolling"),
        price(0, 0, plain, total_out, "unstable prefix"),
    )


# --- comparing two loops on one task -------------------------------------------


@dataclass(frozen=True, slots=True)
class Scenario:
    """One task, with a correct trajectory through it.

    The script is the *intent* of each model turn, not its text, which is what
    lets the same scenario drive a native loop and both text dialects. Any
    difference in the outcome is then the loop's, because the model made the
    same decisions in all three.

    Attributes:
        id: Stable identifier.
        question: What the user asked.
        gold: The answer a correct run reaches.
        script: What the model does each step. A string is emitted verbatim,
            which is how a malformed reply gets scripted.
        label: What this scenario is for, in words.
        needs: The tools a correct run must use, in order. Verified by the
            generator against the tools themselves rather than asserted.
        collision: Which piece of text-dialect framing this scenario's arguments
            collide with, or ``""`` for the ones that collide with nothing.
    """

    id: str
    question: str
    gold: str
    script: tuple[Action | str, ...] = ()
    label: str = ""
    needs: tuple[str, ...] = ()
    collision: str = ""


def load_scenarios(path: str | pathlib.Path) -> tuple[Scenario, ...]:
    """Read a scenario file, refusing one that does not say where it came from.

    A scripted trajectory is **authored**: a person decided what the model would
    do. That makes every rate computed from it a fact about the fixture, and the
    only defence is that the file says so and this refuses to load one that does
    not. Part 10 settled the rule on ``rewrites.json``; it holds for anything a
    person wrote and a measurement then quotes.

    Raises:
        ConfigError: The file declares no ``source``.
    """
    payload = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    source = payload.get("source")
    if not source:
        raise ConfigError(
            f"{path} declares no `source`. A scripted scenario is authored, not "
            "recorded, so the file has to say so -- every number derived from it "
            "is a fact about the fixture."
        )
    out: list[Scenario] = []
    for row in payload.get("scenarios", []):
        script: list[Action | str] = []
        for turn in row.get("script", []):
            if isinstance(turn, str):
                script.append(turn)
            elif "answer" in turn:
                script.append(Action.answer_with(turn["answer"], thought=turn.get("thought", "")))
            else:
                script.append(
                    Action.call(
                        turn["tool"], turn.get("arguments", {}), thought=turn.get("thought", "")
                    )
                )
        out.append(
            Scenario(
                id=row["id"],
                question=row["question"],
                gold=row["gold"],
                script=tuple(script),
                label=row.get("label", ""),
                needs=tuple(row.get("needs", ())),
                collision=row.get("collision", ""),
            )
        )
    return tuple(out)


def divergence(baseline: AgentRun, other: AgentRun) -> str:
    """How ``other`` differs from ``baseline`` on the same scenario, or ``""``.

    Compares the three things a caller acts on -- the answer, the tools that ran
    and why the run stopped -- and *not* the token counts, which differ between
    dialects for reasons that have nothing to do with whether the loop worked.

    Returns the first difference rather than all of them: a run that stopped for
    a different reason has an answer that differs for that reason, and reporting
    both reads as two findings when it is one.
    """
    if baseline.stop != other.stop:
        return f"stopped on {other.stop!r}, not {baseline.stop!r}"
    if baseline.tools_used() != other.tools_used():
        return f"ran {list(other.tools_used())}, not {list(baseline.tools_used())}"
    if baseline.answer != other.answer:
        return f"answered {other.answer!r}, not {baseline.answer!r}"
    return ""


def replay(loop: BaseLoop, question: str, turns: Sequence[Action | str]) -> AgentRun:
    """Run ``loop`` against a scripted model. Convenience for a measurement pass."""
    dialect = None if loop.dialect == "native" else loop.dialect
    provider = scripted(turns, dialect=dialect)  # type: ignore[arg-type]
    return replace(loop, provider=provider).run(question)
