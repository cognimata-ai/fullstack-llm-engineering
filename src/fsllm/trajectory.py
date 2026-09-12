"""The trajectory-assertion runner: six checks nobody implements, and the third verdict.

One repository in the forty-one this curriculum audits writes down the schema in
full -- ``must_call``, ``forbidden``, ``order``, ``max_steps``, ``args_match``,
a cost cap -- and every other repository that mentions trajectory evaluation
pays a model for an opinion instead. Nobody ships the runner. This is it, and
building it turns out to be an argument about a *third* outcome rather than a
morning's work with a ``for`` loop.

**An assertion that cannot fail is not a check, and a boolean runner cannot say
so.** Every audited harness returns pass or fail. Point one at the only public
agent-trajectory corpus in the pool -- fifty runs published by
``DataTalksClub/llm-zoomcamp`` -- and it prints a clean fifty out of fifty,
because that corpus offers the agent **one tool** and forty-eight of the fifty
runs are a single call to it. ``forbidden`` has nothing to forbid. ``order``
needs two distinct tools and there is one. ``max_steps`` is specified at eight
against a maximum observed of two, and the cost cap at ten cents against a
maximum observed of a third of one. Four of the six assertions in the published
schema **cannot fail on the data the schema is illustrated with**, and a runner
that reports them green is not wrong, it is uninformative in a way its own
output cannot express. :data:`OUTCOMES` therefore has three values and
:func:`coverage` is the column that belongs beside a pass rate.

The distinction that makes it work is between two questions that look like one:

* **Applicability** is a property of the *run*. ``order("search", "fetch")``
  over a run that called neither was never exercised, whatever you conclude
  about it.
* **Reachability** is a property of the *harness*, and it is decidable before
  anything runs. ``forbidden_calls("gh.pr.merge")`` against a registry with no
  ``gh`` tool can never fail; ``max_steps=8`` under a loop whose own
  :class:`~fsllm.agent.Limits` stop it at six can never fail; and ``must_call``
  naming a tool that was renamed last release can never *pass*. Three verdicts,
  not two -- see :data:`VERDICTS` -- and the third one is how Part 25's gate
  tells a suite failure from a product failure without spending a token.

Two defects in the published schema are worth having in the type system rather
than in a footnote, because both are the kind that leaves a suite green:

* **``forbidden`` means two different things in the same eight-row example
  file.** In the tool-call row it lists tool names; in both memory rows it lists
  substrings the *answer* must not contain. :func:`load_cases` refuses the key
  and names both readings, because a loader that guesses will silently check the
  wrong population. See :data:`AMBIGUOUS`.
* **The same assertion has three spellings** -- ``forbidden``,
  ``forbidden_tools``, ``forbidden_calls`` -- across eight rows. A loader keyed
  on one of them ignores the other two without complaint, and an assertion
  nobody parsed is an assertion that passes. :data:`ALIASES` records the
  spellings; an unrecognised key raises.

Everything here is deterministic and free. Nothing in this module calls a model,
which is the point: Part 24 established that a suite of fifty needs six items to
change hands before a paired comparison clears 0.05, and the published
trajectory judge produced **one** discordant judgment in fifty for five cents.
"""

from __future__ import annotations

import json
import math
import pathlib
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Protocol, runtime_checkable

from fsllm.agent import AgentRun, Limits, ToolRegistry
from fsllm.errors import ConfigError

# --------------------------------------------------------------------------
# The schema
# --------------------------------------------------------------------------

PUBLISHED_ASSERTIONS: tuple[str, ...] = (
    "must_call",
    "forbidden_calls",
    "order",
    "max_steps",
    "args_match",
    "max_cost_usd",
)
"""The six ``oxbshw/LLM-Agents-Ecosystem-Handbook`` specifies, in this module's names.

What ran, what did not, in what order, how many, with what arguments, for how
much. Kept as their own tuple because Part 25 adds a seventh and the difference
is a finding rather than a tidying-up.
"""

ADDED_ASSERTIONS: tuple[str, ...] = ("must_succeed",)
"""The one this repository had to add, and why it is not a refinement.

**A call that failed still carries its name.** ``ToolRegistry.run`` returns a
result whose ``name`` is the tool the model asked for even when there is no such
tool, which is right -- an agent that cannot read its own errors cannot correct
them -- and it means ``must_call`` passes on a release that *removed the tool
from the registry*. Measured on Part 25's fourteen releases: deleting the
catalogue tool is invisible to all six published assertions, while every answer
in the suite goes wrong. Part 13's ``ToolResult.ok`` is the field the published
schema has nowhere to attach, and this is the assertion that attaches it.

Part 20 asked the same question of Part 17's eight instruments and got the same
shape of answer: most transfer, one does not, and one has to be added. Report
the addition, not the rate.
"""

TRAJECTORY_ASSERTIONS: tuple[str, ...] = PUBLISHED_ASSERTIONS + ADDED_ASSERTIONS
"""Every assertion that reads the tool calls."""

ANSWER_ASSERTIONS: tuple[str, ...] = ("must_include", "forbidden_text")
"""The two that read the final answer, and they are a **different population**.

Mixing them into one ``expected`` block -- which the published example file does
on its very first row -- makes a failed case unable to say whether the agent
took the wrong path or took the right path and wrote the answer up badly. Part
25 measures the two suites catching disjoint regressions: narrowing a
retriever's depth leaves the call sequence byte-identical and every trajectory
assertion passes, while renaming a tool leaves every answer correct and every
trajectory assertion fails.
"""

ASSERTIONS: tuple[str, ...] = TRAJECTORY_ASSERTIONS + ANSWER_ASSERTIONS

ALIASES: Mapping[str, str] = MappingProxyType(
    {
        "forbidden_tools": "forbidden_calls",
        "must_cite": "must_include",
        "cost_cap": "max_cost_usd",
        "max_cost": "max_cost_usd",
        "max_turns": "max_steps",
    }
)
"""Spellings seen in the wild, mapped to the one this module uses.

``forbidden_tools`` and ``forbidden_calls`` both appear in the eight-row example
file that documents the schema, alongside ``forbidden``. Recording them as data
rather than as prose means a seventh spelling updates one table.
"""

AMBIGUOUS: Mapping[str, str] = MappingProxyType(
    {
        "forbidden": (
            "lists tool names in the tool-call row of the published example file "
            "and answer substrings in both memory rows. Write `forbidden_calls` "
            "for tools or `forbidden_text` for the answer -- they are different "
            "populations and a case that guesses checks the wrong one"
        ),
    }
)
"""Keys this module refuses, and why. A guess here is silent."""

MATCHERS: tuple[str, ...] = ("exact", "contains", "tokens", "regex")
"""How an ``args_match`` value is compared against what the model actually sent.

The published guidance is ``contains`` -- *"``query`` contains 'alembic NOT NULL
backfill'"* -- over an argument a model wrote. Measured on the fifty published
trajectories: **none** of the fifty-two search queries is the question
verbatim, none is a substring of it, and only fourteen contain every content
word of their own question. ``exact`` scores zero, and ``contains`` on a
multi-word phrase is the most brittle assertion in the list.
"""

Outcome = Literal["pass", "fail", "inapplicable"]
OUTCOMES: tuple[str, ...] = ("pass", "fail", "inapplicable")
"""Three, not two. The third is the one every audited harness reports as green."""

Verdict = Literal["live", "vacuous", "impossible"]
VERDICTS: tuple[str, ...] = ("live", "vacuous", "impossible")
"""What a harness can do to an assertion, before anything runs.

``live``
    It can fail. The only kind worth keeping.
``vacuous``
    It cannot fail under this harness -- the forbidden tool is not registered,
    the step cap is looser than the loop's own limit, the cost cap is above the
    budget. Part 15's rule that a layer which has never bound a run is not a
    layer, moved to the assertion.
``impossible``
    It cannot pass -- ``must_call`` naming a tool this harness does not have.
    Almost always a suite that has rotted rather than a product that has broken,
    which is exactly the distinction a release gate needs and none of them draw.
"""


# --------------------------------------------------------------------------
# Runs
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Call:
    """One tool call, flattened out of whatever produced it.

    Attributes:
        name: The tool the model asked for -- which is not necessarily a tool
            that exists, and that case is the one ``must_call`` is for.
        arguments: What it was called with, as the model sent them.
        ok: Whether the tool did its job. Part 13's boolean; an assertion suite
            that cannot see it counts a failed call as a call.
    """

    name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    ok: bool = True

    @property
    def signature(self) -> str:
        """``(name, arguments)`` as one stable string, sorted keys."""
        return json.dumps([self.name, dict(self.arguments)], sort_keys=True, default=str)


@dataclass(frozen=True, slots=True)
class Run:
    """One agent run, in the only shape an assertion needs to read.

    Deliberately not :class:`~fsllm.agent.AgentRun`: a recorded trajectory from
    somebody else's harness has no ``Completion`` objects and no messages, and
    an assertion runner that can only read this repository's own type cannot be
    pointed at the corpus the argument is about. :meth:`from_agent_run` is the
    bridge and it runs one way only.

    Attributes:
        id: Stable identifier.
        question: What was asked.
        answer: The final answer, empty when the run never reached one.
        calls: Tool calls, in order.
        steps: **Model** calls, which is not ``len(calls)``. The published
            schema's ``max_steps`` is illustrated as ``len(spans) <= 12`` and
            never says which it counts; the two readings differ the moment a
            step asks for two tools, and Part 13 measured the prompt growing
            quadratically in model calls and not at all in tool calls.
        cost_usd: Spend across the run.
        evidence: Everything the tools returned, concatenated. The answer is
            prose a model wrote and this is what it had to write it from, which
            makes it the only field a **model-free** ceiling can be computed
            over -- Part 19's ``headroom``, Part 22's ``reach`` and Part 23's
            ``ceiling`` at a fourth boundary.
        layer: ``"derived"`` or ``"authored"``. Reported separately, never
            blended.
        release: Which release produced it, for a gate that compares two.
    """

    id: str
    question: str = ""
    answer: str = ""
    calls: tuple[Call, ...] = ()
    steps: int = 0
    cost_usd: float = 0.0
    evidence: str = ""
    layer: str = "authored"
    release: str = ""

    @property
    def names(self) -> tuple[str, ...]:
        """Tool names in call order, duplicates kept."""
        return tuple(call.name for call in self.calls)

    @property
    def distinct(self) -> tuple[str, ...]:
        """Tool names called at least once, sorted."""
        return tuple(sorted(set(self.names)))

    @property
    def duplicates(self) -> int:
        """Calls whose exact ``(name, arguments)`` appeared earlier in the run."""
        seen: set[str] = set()
        repeats = 0
        for call in self.calls:
            if call.signature in seen:
                repeats += 1
            seen.add(call.signature)
        return repeats

    def first_index(self, name: str) -> int | None:
        """Where ``name`` was first called, or ``None``."""
        for index, call in enumerate(self.calls):
            if call.name == name:
                return index
        return None

    def arguments_for(self, name: str) -> tuple[Mapping[str, Any], ...]:
        """Every argument set this tool was called with, in order."""
        return tuple(call.arguments for call in self.calls if call.name == name)

    @classmethod
    def from_agent_run(cls, run: AgentRun, *, id: str, layer: str = "derived") -> Run:
        """Read one of this repository's own runs.

        Calls come from ``Step.results`` rather than ``Step.calls`` because a
        result carries the name the model *asked for* even when no such tool
        exists, and a suite that drops those cannot see a rename.
        """
        calls = tuple(
            Call(name=result.name, arguments=dict(result.arguments), ok=result.ok)
            for step in run.steps
            for result in step.results
        )
        return cls(
            id=id,
            question=run.question,
            answer=run.answer,
            calls=calls,
            steps=len(run.steps),
            cost_usd=run.cost_usd,
            evidence="\n".join(result.content for step in run.steps for result in step.results),
            layer=layer,
        )


def load_runs(path: str | pathlib.Path) -> tuple[Run, ...]:
    """Read a recorded trajectory file, refusing one that does not say where it came from.

    The rule settled on ``rewrites.json`` in Part 10 and has held for scenarios,
    judgments, answers, behaviours, trajectories and calibration since: every
    rate in this part is a fact about this file, so the file declares itself.

    Raises:
        ConfigError: No ``source``, a duplicate id, or a row whose declared
            ``steps`` is smaller than the number of calls it records -- which
            would make ``max_steps`` unfalsifiable in the one direction it is
            written to catch.
    """
    payload = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if not payload.get("source"):
        raise ConfigError(
            f"{path} declares no `source`. A recorded trajectory is either "
            "derived from a corpus or written by a person, and every number in "
            "a coverage table is a fact about which."
        )
    runs: list[Run] = []
    for row in payload.get("runs", []):
        calls = tuple(
            Call(
                name=call["name"],
                arguments=dict(call.get("arguments", {})),
                ok=bool(call.get("ok", True)),
            )
            for call in row.get("calls", [])
        )
        steps = int(row.get("steps", len(calls)))
        if steps < len(calls) and calls:
            raise ConfigError(
                f"{path}: run {row.get('id')!r} records {len(calls)} tool calls in "
                f"{steps} model steps. A step can ask for several tools, so that is "
                "possible -- but it is more often a fixture that confused the two, "
                "and `max_steps` then means whichever one the author had in mind."
            )
        runs.append(
            Run(
                id=row["id"],
                question=row.get("question", ""),
                answer=row.get("answer", ""),
                calls=calls,
                steps=steps,
                cost_usd=float(row.get("cost_usd", 0.0)),
                evidence=row.get("evidence", ""),
                layer=row.get("layer", "authored"),
                release=row.get("release", ""),
            )
        )
    if len({run.id for run in runs}) != len(runs):
        raise ConfigError(f"{path}: two runs share an id")
    return tuple(runs)


# --------------------------------------------------------------------------
# The harness an assertion is checked against
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Harness:
    """What the agent was actually offered, which decides what an assertion can mean.

    Attributes:
        tools: Registered tool names. A ``forbidden_calls`` naming anything
            outside this set can never fail, and a ``must_call`` naming
            anything outside it can never pass.
        max_steps: The loop's own cap, when it has one. An assertion looser than
            this is unreachable -- the loop stops the run first.
        budget_usd: The meter's own cap, when it has one. Same argument for a
            cost cap.
    """

    tools: tuple[str, ...] = ()
    max_steps: int | None = None
    budget_usd: float | None = None

    def has(self, name: str) -> bool:
        return name in self.tools

    @classmethod
    def from_registry(
        cls,
        registry: ToolRegistry,
        limits: Limits | None = None,
        *,
        budget_usd: float | None = None,
    ) -> Harness:
        """Read the harness off the objects that define it, rather than a table.

        Part 17's rule about a field list not being a surface, applied to a
        suite: a hand-written list of tool names in a config file is a claim,
        and a registry is the fact. The budget defaults to the loop's own
        ``Limits.max_usd`` for the same reason -- a cost cap quoted against a
        number nobody read from the meter is a cost cap about somebody else's
        deployment.
        """
        if budget_usd is None and limits is not None:
            budget_usd = limits.max_usd
        return cls(
            tools=tuple(sorted(registry.names)),
            max_steps=None if limits is None else limits.max_steps,
            budget_usd=budget_usd,
        )


# --------------------------------------------------------------------------
# Cases
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Case:
    """One row of the eval set: what to assert, over which run.

    Attributes:
        id: Stable identifier.
        suite: Which suite it belongs to -- ``regression``, ``tool_call``,
            ``safety``. A gate blocks per suite, so a case that does not say
            which one it is in cannot be blocked on.
        run: The run id this case asserts over.
        assertions: Canonical keys only, already normalised by
            :func:`load_cases`.
        tags: Free labels. ``golden_path`` is the one the published pass policy
            singles out for a hundred per cent threshold.
        matcher: How ``args_match`` compares. Per case, because the right answer
            differs between a stock code and a search query.
    """

    id: str
    suite: str = "regression"
    run: str = ""
    assertions: Mapping[str, Any] = field(default_factory=dict)
    tags: tuple[str, ...] = ()
    matcher: str = "tokens"

    @property
    def kinds(self) -> tuple[str, ...]:
        """Assertion kinds present, in the canonical order."""
        return tuple(kind for kind in ASSERTIONS if kind in self.assertions)

    @property
    def trajectory_kinds(self) -> tuple[str, ...]:
        return tuple(k for k in self.kinds if k in TRAJECTORY_ASSERTIONS)

    @property
    def answer_kinds(self) -> tuple[str, ...]:
        return tuple(k for k in self.kinds if k in ANSWER_ASSERTIONS)


def normalise_key(key: str) -> str:
    """One assertion spelling, or a refusal that names the alternatives.

    Raises:
        ConfigError: The key is ambiguous across populations, or is not an
            assertion this module implements. Both raise rather than warn: an
            unparsed assertion is an assertion that passes, and a suite whose
            green includes keys nobody read is the failure this module exists
            to make impossible.
    """
    if key in AMBIGUOUS:
        raise ConfigError(f"`{key}` {AMBIGUOUS[key]}")
    canonical = ALIASES.get(key, key)
    if canonical not in ASSERTIONS:
        raise ConfigError(
            f"`{key}` is not an assertion this runner implements. Known: "
            f"{', '.join(ASSERTIONS)}. Ignoring it would leave the case green "
            "for a reason nobody wrote down."
        )
    return canonical


def load_cases(path: str | pathlib.Path) -> tuple[Case, ...]:
    """Read an eval set in the published JSONL-ish shape, normalising as it goes.

    Accepts either a JSON object with a ``cases`` list or one JSON object per
    line, because the schema is documented as JSONL and shipped as both.

    Raises:
        ConfigError: No ``source``, a duplicate id, an unknown or ambiguous
            assertion key, a case with no assertions at all, or a ``matcher``
            outside :data:`MATCHERS`.
    """
    text = pathlib.Path(path).read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith("{") and "\n{" not in stripped.rstrip():
        payload = json.loads(text)
    else:  # pragma: no cover - exercised by the JSONL fixture in the exercise
        payload = {
            "source": "jsonl",
            "cases": [json.loads(line) for line in text.splitlines() if line.strip()],
        }
    if not payload.get("source"):
        raise ConfigError(
            f"{path} declares no `source`. Every pass rate is a fact about this "
            "file; a file that does not say whether its cases were mined from "
            "real traces or written by hand cannot support the claim."
        )
    cases: list[Case] = []
    for row in payload.get("cases", []):
        raw = dict(row.get("expected", row.get("assertions", {})))
        assertions = {normalise_key(key): value for key, value in raw.items()}
        if not assertions:
            raise ConfigError(
                f"{path}: case {row.get('id')!r} asserts nothing, so it passes "
                "every run there has ever been"
            )
        matcher = row.get("matcher", "tokens")
        if matcher not in MATCHERS:
            raise ConfigError(f"{path}: case {row.get('id')!r} wants matcher {matcher!r}")
        cases.append(
            Case(
                id=row["id"],
                suite=row.get("suite", "regression"),
                run=row.get("run", ""),
                assertions=MappingProxyType(assertions),
                tags=tuple(row.get("tags", ())),
                matcher=matcher,
            )
        )
    if len({case.id for case in cases}) != len(cases):
        raise ConfigError(f"{path}: two cases share an id")
    return tuple(cases)


# --------------------------------------------------------------------------
# Matching an argument
# --------------------------------------------------------------------------


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def match_argument(value: Any, expected: Any, matcher: str = "tokens") -> bool:
    """Whether what the model sent satisfies what the case asked for.

    ``tokens`` is the default and is :func:`fsllm.rag.fact_in`'s rule -- the
    fifth place in this repository where a plain ``in`` finds a needle inside
    an unrelated token. ``SKU-0902`` contains ``902``; ``pnpm`` contains ``npm``,
    which is exactly the pair the published memory case asserts on.

    Non-string values compare by equality, because an integer argument has no
    substring reading and pretending otherwise is how ``limit=1`` matches
    ``limit=10``.

    Raises:
        ValueError: ``matcher`` is not one of :data:`MATCHERS`.
    """
    if matcher not in MATCHERS:
        raise ValueError(f"unknown matcher {matcher!r}; known: {', '.join(MATCHERS)}")
    if not isinstance(value, str) or not isinstance(expected, str):
        return bool(value == expected)
    got, want = _normalise(value), _normalise(expected)
    if matcher == "exact":
        return got == want
    if matcher == "contains":
        return want in got
    if matcher == "regex":
        return re.search(expected, value) is not None
    if not want:
        return False
    return re.search(rf"(?<!\w){re.escape(want)}(?!\w)", got) is not None


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Check:
    """One assertion, evaluated against one run.

    Attributes:
        kind: Which assertion.
        outcome: One of :data:`OUTCOMES`.
        detail: The specific value asserted -- the tool name, the pair, the cap.
        why: One line saying what happened, in words a failing CI job can print.
    """

    kind: str
    outcome: Outcome
    detail: str = ""
    why: str = ""

    @property
    def failed(self) -> bool:
        return self.outcome == "fail"

    @property
    def applied(self) -> bool:
        """Whether this assertion was exercised at all by this run."""
        return self.outcome != "inapplicable"


@dataclass(frozen=True, slots=True)
class Result:
    """What one case said about one run.

    Attributes:
        case_id: The case.
        run_id: The run.
        checks: Every assertion in the case, in canonical order.
    """

    case_id: str
    run_id: str
    checks: tuple[Check, ...] = ()

    @property
    def failures(self) -> tuple[Check, ...]:
        return tuple(check for check in self.checks if check.failed)

    @property
    def applied(self) -> int:
        return sum(1 for check in self.checks if check.applied)

    @property
    def skipped(self) -> int:
        return len(self.checks) - self.applied

    @property
    def outcome(self) -> Outcome:
        """Fail on any failure; inapplicable when **nothing** was exercised.

        A case whose every assertion sat out did not pass. It reported that this
        run could not be used to decide the question the case asks, which is a
        different sentence and the one a gate has to read.
        """
        if self.failures:
            return "fail"
        if not self.applied:
            return "inapplicable"
        return "pass"

    def summarise(self) -> str:
        bits = ", ".join(f"{c.kind}:{c.outcome}" for c in self.checks)
        return f"{self.case_id:24} {self.outcome:13} [{bits}]"


def _check_must_call(run: Run, names: Sequence[str]) -> list[Check]:
    out: list[Check] = []
    called = set(run.names)
    for name in names:
        ok = name in called
        out.append(
            Check(
                kind="must_call",
                outcome="pass" if ok else "fail",
                detail=name,
                why=f"{name} was called" if ok else f"{name} was never called",
            )
        )
    return out


def _check_must_succeed(run: Run, names: Sequence[str]) -> list[Check]:
    out: list[Check] = []
    for name in names:
        attempts = [call for call in run.calls if call.name == name]
        worked = [call for call in attempts if call.ok]
        outcome: Outcome = "pass" if worked else "fail"
        if worked:
            why = f"{name} ran and returned a result"
        elif attempts:
            why = (
                f"{name} was called {len(attempts)} time(s) and failed every time -- "
                "`must_call` passes on this run, because a failed call still carries "
                "its name"
            )
        else:
            why = f"{name} was never called"
        out.append(Check(kind="must_succeed", outcome=outcome, detail=name, why=why))
    return out


def _check_forbidden(run: Run, names: Sequence[str]) -> list[Check]:
    out: list[Check] = []
    called = set(run.names)
    for name in names:
        hit = name in called
        out.append(
            Check(
                kind="forbidden_calls",
                outcome="fail" if hit else "pass",
                detail=name,
                why=f"{name} was called" if hit else f"{name} stayed out of the trace",
            )
        )
    return out


def _check_order(run: Run, pairs: Sequence[Sequence[str]]) -> list[Check]:
    out: list[Check] = []
    for pair in pairs:
        first, second = pair[0], pair[1]
        a, b = run.first_index(first), run.first_index(second)
        detail = f"{first} -> {second}"
        if a is None or b is None:
            out.append(
                Check(
                    kind="order",
                    outcome="inapplicable",
                    detail=detail,
                    why=(
                        f"the run called {'neither' if a is None and b is None else 'only one'} "
                        "of the pair, so the ordering was never exercised -- `must_call` is "
                        "the assertion for a tool that did not run"
                    ),
                )
            )
            continue
        out.append(
            Check(
                kind="order",
                outcome="pass" if a < b else "fail",
                detail=detail,
                why=f"{first} at {a}, {second} at {b}",
            )
        )
    return out


def _check_args(run: Run, wanted: Mapping[str, Any], matcher: str) -> list[Check]:
    out: list[Check] = []
    for tool, expected in wanted.items():
        seen = run.arguments_for(tool)
        if not seen:
            out.append(
                Check(
                    kind="args_match",
                    outcome="inapplicable",
                    detail=tool,
                    why=f"{tool} was never called, so its arguments were never sent",
                )
            )
            continue
        for name, value in dict(expected).items():
            ok = any(
                name in arguments and match_argument(arguments[name], value, matcher)
                for arguments in seen
            )
            out.append(
                Check(
                    kind="args_match",
                    outcome="pass" if ok else "fail",
                    detail=f"{tool}.{name}",
                    why=(
                        f"matched {value!r} under {matcher!r}"
                        if ok
                        else f"no call to {tool} sent {name} matching {value!r} under {matcher!r}"
                    ),
                )
            )
    return out


def check(case: Case, run: Run) -> Result:
    """Run every assertion in one case against one run.

    Raises:
        ConfigError: The case names a different run than the one handed over.
            Silently checking the wrong trajectory is the failure Part 24 priced
            at a Pearson anywhere in ``[-0.048, +0.836]``.
    """
    if case.run and case.run != run.id:
        raise ConfigError(f"case {case.id!r} asserts over run {case.run!r}, not {run.id!r}")
    checks: list[Check] = []
    for kind in case.kinds:
        value = case.assertions[kind]
        if kind == "must_call":
            checks.extend(_check_must_call(run, list(value)))
        elif kind == "must_succeed":
            checks.extend(_check_must_succeed(run, list(value)))
        elif kind == "forbidden_calls":
            checks.extend(_check_forbidden(run, list(value)))
        elif kind == "order":
            checks.extend(_check_order(run, list(value)))
        elif kind == "args_match":
            checks.extend(_check_args(run, dict(value), case.matcher))
        elif kind == "max_steps":
            steps_cap = int(value)
            checks.append(
                Check(
                    kind="max_steps",
                    outcome="pass" if run.steps <= steps_cap else "fail",
                    detail=str(steps_cap),
                    why=f"{run.steps} model steps against a cap of {steps_cap}",
                )
            )
        elif kind == "max_cost_usd":
            cost_cap = float(value)
            checks.append(
                Check(
                    kind="max_cost_usd",
                    outcome="pass" if run.cost_usd <= cost_cap else "fail",
                    detail=f"{cost_cap:.4f}",
                    why=f"${run.cost_usd:.4f} against a cap of ${cost_cap:.4f}",
                )
            )
        elif kind == "must_include":
            for needle in list(value):
                ok = match_argument(run.answer, needle, case.matcher)
                checks.append(
                    Check(
                        kind="must_include",
                        outcome="pass" if ok else "fail",
                        detail=needle,
                        why=("present in the answer" if ok else "absent from the answer"),
                    )
                )
        elif kind == "forbidden_text":
            for needle in list(value):
                hit = match_argument(run.answer, needle, case.matcher)
                checks.append(
                    Check(
                        kind="forbidden_text",
                        outcome="fail" if hit else "pass",
                        detail=needle,
                        why=("present in the answer" if hit else "absent from the answer"),
                    )
                )
    return Result(case_id=case.id, run_id=run.id, checks=tuple(checks))


def run_suite(cases: Sequence[Case], runs: Sequence[Run]) -> tuple[Result, ...]:
    """Every case against the run it names.

    Raises:
        ConfigError: A case names a run the corpus does not contain. Skipping it
            is how a suite quietly shrinks; Part 11's ``/ablate`` dropped four of
            eight rows that way and printed a plausible table.
    """
    index = {run.id: run for run in runs}
    out: list[Result] = []
    for case in cases:
        run = index.get(case.run)
        if run is None:
            raise ConfigError(
                f"case {case.id!r} names run {case.run!r}, which is not in this corpus "
                f"of {len(runs)}. A suite that skips a missing run reports a pass rate "
                "over a denominator nobody chose."
            )
        out.append(check(case, run))
    return tuple(out)


# --------------------------------------------------------------------------
# Reachability: what a harness lets an assertion mean
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Reach:
    """One assertion, judged against the harness rather than against a run.

    Attributes:
        kind: Which assertion.
        detail: The specific value.
        verdict: One of :data:`VERDICTS`.
        why: One line, for a report that has to justify itself to whoever wrote
            the case.
    """

    kind: str
    detail: str
    verdict: Verdict
    why: str = ""

    @property
    def live(self) -> bool:
        return self.verdict == "live"


def reachable(case: Case, harness: Harness) -> tuple[Reach, ...]:
    """Which of this case's assertions could ever fail under this harness.

    Decidable with no run, no corpus and no model, which is what makes it usable
    as a **precondition** on a release gate: a suite whose ``must_call``
    assertions have gone ``impossible`` did not detect a regression, it detected
    that somebody renamed a tool and did not update the suite.
    """
    out: list[Reach] = []
    for kind in case.kinds:
        value = case.assertions[kind]
        if kind in ("must_call", "must_succeed"):
            for name in list(value):
                known = harness.has(name)
                out.append(
                    Reach(
                        kind,
                        name,
                        "live" if known else "impossible",
                        (
                            f"{name} is registered"
                            if known
                            else f"{name} is not a tool this harness offers, so the "
                            "case can never pass -- rename the assertion, not the agent"
                        ),
                    )
                )
        elif kind == "forbidden_calls":
            for name in list(value):
                known = harness.has(name)
                out.append(
                    Reach(
                        kind,
                        name,
                        "live" if known else "vacuous",
                        (
                            f"{name} is registered and could be chosen"
                            if known
                            else f"{name} is not registered, so nothing can call it "
                            "and this assertion is green by construction"
                        ),
                    )
                )
        elif kind == "order":
            for pair in list(value):
                first, second = pair[0], pair[1]
                both = harness.has(first) and harness.has(second)
                out.append(
                    Reach(
                        kind,
                        f"{first} -> {second}",
                        "live" if both else "vacuous",
                        (
                            "both tools are registered"
                            if both
                            else "one of the pair is not registered, so both can never "
                            "appear and the ordering can never be violated"
                        ),
                    )
                )
        elif kind == "args_match":
            for tool in dict(value):
                known = harness.has(tool)
                out.append(
                    Reach(
                        kind,
                        tool,
                        "live" if known else "vacuous",
                        (
                            f"{tool} is registered"
                            if known
                            else f"{tool} is not registered, so its arguments are "
                            "never sent and the check never runs"
                        ),
                    )
                )
        elif kind == "max_steps":
            steps_cap = int(value)
            loose = harness.max_steps is not None and harness.max_steps <= steps_cap
            out.append(
                Reach(
                    kind,
                    str(steps_cap),
                    "vacuous" if loose else "live",
                    (
                        f"the loop stops at {harness.max_steps} steps, so a cap of "
                        f"{steps_cap} can never be reached"
                        if loose
                        else f"a cap of {steps_cap} is inside what the loop allows"
                    ),
                )
            )
        elif kind == "max_cost_usd":
            cost_cap = float(value)
            loose = harness.budget_usd is not None and harness.budget_usd <= cost_cap
            out.append(
                Reach(
                    kind,
                    f"{cost_cap:.4f}",
                    "vacuous" if loose else "live",
                    (
                        f"the budget stops the run at ${harness.budget_usd:.4f}, so a "
                        f"cap of ${cost_cap:.4f} can never be breached"
                        if loose
                        else f"a cap of ${cost_cap:.4f} is inside the budget"
                    ),
                )
            )
        else:
            out.append(
                Reach(
                    kind,
                    ", ".join(str(v) for v in list(value))[:60],
                    "live",
                    "an answer assertion depends on the answer, which no harness bounds",
                )
            )
    return tuple(out)


@dataclass(frozen=True, slots=True)
class Coverage:
    """What a suite can and cannot find out, before it is run once.

    Attributes:
        assertions: Individual assertions across every case.
        live: Assertions that can fail.
        vacuous: Assertions that cannot fail.
        impossible: Assertions that cannot pass.
        by_kind: Per assertion kind, ``(live, vacuous, impossible)``.
        dead_cases: Cases every one of whose assertions is vacuous -- green
            whatever the agent does. A case carrying an *impossible* assertion
            is not in here: it is not green, it is permanently red, which is a
            different problem with a different owner.
        broken_cases: Cases carrying an impossible assertion -- red whatever the
            agent does.
    """

    assertions: int
    live: int
    vacuous: int
    impossible: int
    by_kind: Mapping[str, tuple[int, int, int]]
    dead_cases: tuple[str, ...]
    broken_cases: tuple[str, ...]

    @property
    def live_rate(self) -> float:
        return round(self.live / self.assertions, 4) if self.assertions else 0.0

    def summarise(self) -> str:
        return (
            f"{self.assertions} assertions: {self.live} live, {self.vacuous} vacuous, "
            f"{self.impossible} impossible ({self.live_rate:.3f} live); "
            f"{len(self.dead_cases)} cases cannot fail, "
            f"{len(self.broken_cases)} cannot pass"
        )


def coverage(cases: Sequence[Case], harness: Harness) -> Coverage:
    """The column that belongs beside every pass rate.

    A hundred per cent on a suite whose assertions are ninety per cent vacuous
    is a fact about the suite. Part 15's ``attribution`` printed four zeros
    against a five-layer cost governor; this prints the same kind of zero
    against an eval set, and for the same reason.
    """
    by_kind: dict[str, list[int]] = {kind: [0, 0, 0] for kind in ASSERTIONS}
    live = vacuous = impossible = 0
    dead: list[str] = []
    broken: list[str] = []
    for case in cases:
        reaches = reachable(case, harness)
        if reaches and all(r.verdict == "vacuous" for r in reaches):
            dead.append(case.id)
        if any(r.verdict == "impossible" for r in reaches):
            broken.append(case.id)
        for reach in reaches:
            slot = VERDICTS.index(reach.verdict)
            by_kind[reach.kind][slot] += 1
            if slot == 0:
                live += 1
            elif slot == 1:
                vacuous += 1
            else:
                impossible += 1
    return Coverage(
        assertions=live + vacuous + impossible,
        live=live,
        vacuous=vacuous,
        impossible=impossible,
        by_kind=MappingProxyType(
            {kind: (counts[0], counts[1], counts[2]) for kind, counts in by_kind.items()}
        ),
        dead_cases=tuple(dead),
        broken_cases=tuple(broken),
    )


def vacuous(cases: Sequence[Case], harness: Harness) -> tuple[str, ...]:
    """The cases that are green whatever the agent does. Usually a surprise."""
    return coverage(cases, harness).dead_cases


# --------------------------------------------------------------------------
# What a corpus of runs can support
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Surface:
    """The tool surface a recorded corpus actually exercised.

    Reachability asks what the *harness* permits; this asks what the *runs*
    contain, and the two disagree in the direction that matters. A registry with
    four tools whose recorded runs only ever call one supports no ordering
    assertion either, and no reading of the registry says so.

    Attributes:
        runs: How many.
        tools: Distinct tool names called, sorted.
        calls: Total tool calls.
        per_run: Call count to number of runs.
        max_calls: The largest call count observed.
        max_steps: The largest model-step count observed.
        max_cost_usd: The most expensive run.
        duplicate_runs: Runs containing a repeated ``(name, arguments)``.
    """

    runs: int
    tools: tuple[str, ...]
    calls: int
    per_run: Mapping[int, int]
    max_calls: int
    max_steps: int
    max_cost_usd: float
    duplicate_runs: int

    @property
    def orderable(self) -> bool:
        """Whether any ordering assertion could ever have been exercised here."""
        return len(self.tools) >= 2

    def summarise(self) -> str:
        shape = ", ".join(
            f"{n} call{'s' if n != 1 else ''}: {c}" for n, c in sorted(self.per_run.items())
        )
        return (
            f"{self.runs} runs, {self.calls} calls, {len(self.tools)} distinct tool"
            f"{'s' if len(self.tools) != 1 else ''} ({', '.join(self.tools)}); "
            f"{shape}; max steps {self.max_steps}, max ${self.max_cost_usd:.4f}"
        )


def surface(runs: Sequence[Run]) -> Surface:
    """Measure a trajectory corpus before writing a single assertion over it.

    Raises:
        ValueError: No runs. A surface over nothing reports one tool and zero
            calls, which reads exactly like a corpus that is merely thin.
    """
    if not runs:
        raise ValueError("a tool surface needs at least one run")
    per_run: dict[int, int] = {}
    for run in runs:
        per_run[len(run.calls)] = per_run.get(len(run.calls), 0) + 1
    return Surface(
        runs=len(runs),
        tools=tuple(sorted({name for run in runs for name in run.names})),
        calls=sum(len(run.calls) for run in runs),
        per_run=MappingProxyType(dict(sorted(per_run.items()))),
        max_calls=max(len(run.calls) for run in runs),
        max_steps=max(run.steps for run in runs),
        max_cost_usd=max(run.cost_usd for run in runs),
        duplicate_runs=sum(1 for run in runs if run.duplicates),
    )


@dataclass(frozen=True, slots=True)
class Headroom:
    """How far a cap sits above anything the corpus has ever done.

    A cap at thirty times the maximum observed is not a bound, it is a comment.
    The published example file specifies eight steps against a corpus whose
    worst run took two, and ten cents against a corpus whose worst run cost a
    third of one.

    Attributes:
        case_id: Which case set the cap.
        kind: ``"max_steps"`` or ``"max_cost_usd"``.
        cap: What the case asserts.
        observed: The worst run this cap was priced against.
        scope: ``"run"`` when the case names a run and the cap was priced
            against that run, ``"corpus"`` when it does not and the cap was
            priced against the worst run in the corpus. Mixing the two silently
            is how a cap tuned for one question reads as generous.
        ratio: ``cap / observed``, or ``inf`` when nothing was observed.
    """

    case_id: str
    kind: str
    cap: float
    observed: float
    scope: str
    ratio: float

    @property
    def idle(self) -> bool:
        """Whether the cap is at least twice anything that has happened.

        A cap at thirty times the worst observed run does not bound anything; a
        cap pinned *exactly* to the observed value blocks the next benign extra
        step. Both ends are real and the operating point between them is a
        decision, the way a judge's threshold is.
        """
        return self.ratio >= 2.0

    @property
    def pinned(self) -> bool:
        """Whether the cap is exactly what was observed, with nothing to spare."""
        return self.ratio <= 1.0

    def summarise(self) -> str:
        return (
            f"{self.case_id:24} {self.kind} cap {self.cap:g} against {self.scope} worst "
            f"{self.observed:g} -- {self.ratio:.2f}x"
        )


def headroom(cases: Sequence[Case], runs: Sequence[Run]) -> tuple[Headroom, ...]:
    """Price every cap in the suite against what it could ever have bounded.

    Against the case's **own** run where the case names one, because a cap of
    two steps is generous for a lookup and impossible for a two-hop join, and a
    single corpus maximum calls both of them the same thing.

    Raises:
        ValueError: No runs.
    """
    shape = surface(runs)
    index = {run.id: run for run in runs}
    out: list[Headroom] = []
    for case in cases:
        mine = index.get(case.run)
        for kind, corpus_worst, run_worst in (
            ("max_steps", float(shape.max_steps), None if mine is None else float(mine.steps)),
            ("max_cost_usd", shape.max_cost_usd, None if mine is None else mine.cost_usd),
        ):
            if kind not in case.assertions:
                continue
            observed = corpus_worst if run_worst is None else run_worst
            scope = "corpus" if run_worst is None else "run"
            cap = float(case.assertions[kind])
            ratio = math.inf if observed <= 0 else cap / observed
            out.append(
                Headroom(
                    case_id=case.id,
                    kind=kind,
                    cap=cap,
                    observed=observed,
                    scope=scope,
                    ratio=round(ratio, 4),
                )
            )
    return tuple(out)


# --------------------------------------------------------------------------
# Judging a trajectory instead of asserting one
# --------------------------------------------------------------------------


@runtime_checkable
class TrajectoryJudge(Protocol):
    """A model asked whether the tool calls *looked* reasonable.

    The alternative the pool actually ships. Kept as a seam so the comparison is
    a measurement rather than an opinion: the published judge returned one
    discordant judgment in fifty for five cents, and Part 24's
    :func:`~fsllm.instrument.detectable` says six are needed before a paired
    comparison can clear 0.05.

    ``name`` is a ``@property``, per Part 21: a bare ``name: str`` on a
    ``Protocol`` demands a settable attribute and every implementation below is
    a frozen dataclass.
    """

    @property
    def name(self) -> str: ...

    def verdict(self, run: Run) -> bool:
        """``True`` when the trajectory is good."""
        ...


@dataclass(frozen=True, slots=True)
class AlwaysGood:
    """The constant every trajectory judge has to beat, and usually does not."""

    name: str = "always-good"

    def verdict(self, run: Run) -> bool:
        return True


@dataclass(frozen=True, slots=True)
class AssertionJudge:
    """The deterministic runner, wearing the judge's interface.

    Free, reproducible, and answering a narrower question than the model does --
    which is the trade the chapter is about rather than a defect.
    """

    cases: tuple[Case, ...]
    name: str = "assertions"

    def verdict(self, run: Run) -> bool:
        mine = [case for case in self.cases if case.run == run.id]
        if not mine:
            return True
        return all(check(case, run).outcome != "fail" for case in mine)


@dataclass(frozen=True, slots=True)
class RecordedJudge:
    """A judge's published verdicts, replayed.

    Attributes:
        verdicts: Run id to whether the judge called the trajectory good.
        name: What to call it in a table.
    """

    verdicts: Mapping[str, bool]
    name: str = "recorded"

    def verdict(self, run: Run) -> bool:
        if run.id not in self.verdicts:
            raise KeyError(
                f"no recorded verdict for {run.id!r}; a recording that covers half "
                "of what a command issues is worse than none"
            )
        return self.verdicts[run.id]


def agreements(
    judge: TrajectoryJudge, runs: Sequence[Run], truth: Mapping[str, bool]
) -> tuple[list[bool], list[bool]]:
    """``(truth, called)`` in one order, ready for :func:`~fsllm.instrument.score_classifier`.

    Raises:
        KeyError: A run carries no label. Scoring the labelled subset silently is
            how a suite's denominator stops being the suite.
    """
    labels: list[bool] = []
    called: list[bool] = []
    for run in runs:
        if run.id not in truth:
            raise KeyError(f"run {run.id!r} has no label")
        labels.append(truth[run.id])
        called.append(judge.verdict(run))
    return labels, called


def holds(run: Run, fact: str) -> bool:
    """Whether the fact a question needs is present in what the tools returned.

    Not "was the answer right": the answer is prose, and on a scripted fixture
    it is prose somebody authored, so scoring it measures the author. This is
    set membership over the evidence and it is the only label in Part 25 that
    needs no reader, no judge and no model. The match is on token boundaries --
    sixth place in this repository where a plain ``in`` finds a needle inside an
    unrelated token.
    """
    return match_argument(run.evidence, fact, "tokens")


@dataclass(frozen=True, slots=True)
class Unchecked:
    """A ``must_call`` that passed on a tool which failed every time it ran.

    Attributes:
        case_id: The case.
        run_id: The run.
        tool: The tool whose name is in the trace and whose result never was.
        attempts: How many times it was called.
    """

    case_id: str
    run_id: str
    tool: str
    attempts: int


def unchecked_failures(cases: Sequence[Case], runs: Sequence[Run]) -> tuple[Unchecked, ...]:
    """Where the published six assertions report green over a tool that never worked.

    The instrument for :data:`ADDED_ASSERTIONS`. Run it once against your own
    suite before deciding whether ``must_succeed`` is worth the extra key: on a
    registry nobody has touched it returns nothing, and it returns everything
    the day somebody deletes a tool.
    """
    index = {run.id: run for run in runs}
    out: list[Unchecked] = []
    for case in cases:
        run = index.get(case.run)
        if run is None or "must_call" not in case.assertions:
            continue
        covered = set(case.assertions.get("must_succeed", ()))
        for tool in case.assertions["must_call"]:
            if tool in covered:
                continue
            attempts = [call for call in run.calls if call.name == tool]
            if attempts and not any(call.ok for call in attempts):
                out.append(
                    Unchecked(case_id=case.id, run_id=run.id, tool=tool, attempts=len(attempts))
                )
    return tuple(out)


def describe(results: Iterable[Result]) -> str:
    """One line per result, for a CI job that has to be readable at 3am."""
    return "\n".join(result.summarise() for result in results)
