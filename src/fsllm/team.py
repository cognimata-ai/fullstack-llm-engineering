"""One task built four ways, and the arithmetic that says what the extra agents cost.

Nobody in the audited pool builds the same task twice -- once as one agent
holding every tool, once as a team -- and prices both. The comparisons that do
exist are between two *multi-agent* designs, which is a comparison of org charts
with the interesting question already assumed. This module is the missing
baseline and the four shapes measured against it.

**What is arithmetic here, and what is not.** Three classes of number, kept
apart because a table that mixes them is a table nobody can check:

* **Arithmetic** -- :func:`team_shape` and :func:`context_tax`. Closed forms
  over the topology, computable before any model runs, and a vendor's next
  checkpoint cannot move them. This is where the finding lives.
* **Measured** -- what a run actually spent. The model is
  :func:`fsllm.agent.scripted`, so this is a fact about the topology too.
* **Fixture** -- accuracy. One authored behaviour per task rendered into every
  topology, exactly Part 14's move, so the accuracy column is a fact about
  ``behaviours.json`` and the file declares it. Part 14 said which of its columns
  were real; so does this one.

**The four shapes.** :class:`Solo` is one agent with every tool: the baseline
and the thing nobody measures. :class:`Pipeline` is a fixed chain with no router
-- ``ed-donner``'s deep-research manager, which plans, fans out and writes.
:class:`Delegated` is a supervisor choosing a specialist per subtask --
``bryanyzhu``'s supervisor/specialist topology. :class:`Blackboard` is workers
reading and writing one shared store, which is ``NirDiamant``'s
``SharedMemoryPool`` mechanism and ``ed-donner``'s ``board.py`` substrate.

**Three results that are not about accuracy.**

1. **The prefix is paid per member.** A solo agent pays one system-plus-tools
   block on every step of one conversation. A team of *m* pays *m* of them, and
   every worker's prefix has to re-state context the supervisor already holds,
   because a worker that shared the supervisor's conversation would be a
   function call. Part 13 priced a stable prefix at 0.76x of no cache and an
   unstable one at **1.24x**; a team has *m* prefixes to keep stable, not one.
2. **The delegation boundary loses information, and that is measurable with no
   model.** :mod:`fsllm.handoff`, and the number that comes out of it is a
   property of the format rather than of anybody's model.
3. **A team cannot say which member got stuck.** Part 13's nine numbers exist
   per member; rolling them up is arithmetic somebody has to write, and Part 17
   measured that ``tool_errors``, ``parse_errors`` and ``repeats`` are **absent
   from all seven** third-party agent runtimes. :func:`visibility` computes the
   roll-up here and :func:`stuck_member` answers the question, because
   :mod:`fsllm.stuck` already scores a detector and a member's run is an
   :class:`~fsllm.agent.AgentRun` like any other.

**What the arms must share, or the comparison measures the wiring.** Part 14
found three of four patterns scoring 0/5 on lookup tasks because they could not
call a tool -- a wiring fact read as a reasoning one. So: :class:`Solo`'s
registry is the **union** of the workers' allowlists, one scripted model drives
every arm, and :class:`TeamLedger` carries ``tools`` and ``bound`` as columns and
refuses to average across either. That second column is the one nobody states:
*"the same bound"* is ambiguous for a team, and the ambiguous reading is the
flattering one -- ``max_steps=8`` given to a supervisor **and** to each of three
workers is four times the budget the solo agent got.

Authored here. Sources and what changed: ``parts/part-18-multi-agent/REFERENCES.md``.
"""

from __future__ import annotations

import json
import pathlib
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol, runtime_checkable

from fsllm.agent import AgentRun, BaseLoop, Limits, ToolRegistry, scripted
from fsllm.bench import Task, Verdict, Verifier
from fsllm.contract import Param
from fsllm.errors import ConfigError
from fsllm.handoff import (
    Dialect,
    Packet,
    Report,
    classify_return,
    needs_interpreting,
)
from fsllm.handoff import (
    losses as packet_losses,
)
from fsllm.react import Action
from fsllm.stats import Comparison, compare
from fsllm.stuck import Detector, Suspicion, results_of
from fsllm.tokens import count_tokens
from fsllm.types import Usage

__all__ = [
    "RECORD_FIELDS",
    "Blackboard",
    "Delegated",
    "Delegation",
    "Member",
    "MemberRun",
    "Pipeline",
    "Solo",
    "Tax",
    "TeamLedger",
    "TeamRow",
    "TeamRun",
    "TeamShape",
    "Topology",
    "compare_topologies",
    "context_tax",
    "earns_its_keep",
    "load_behaviours",
    "script_for",
    "stuck_member",
    "team_shape",
    "team_tools",
    "visibility",
]

BoundScope = Literal["per-team", "per-member"]

Scripts = Callable[[str, "Packet | None"], "Sequence[Action | str]"]
"""How a topology gets its scripted model: a member name and the packet it received.

The second argument is the whole point -- see :func:`script_for`.
"""

RECORD_FIELDS: tuple[str, ...] = (
    "steps",
    "tool_calls",
    "tool_errors",
    "parse_errors",
    "fabricated",
    "repeats",
    "usage",
    "cost_usd",
    "interventions",
)
"""Part 13's nine numbers, as :func:`visibility` asks about them.

The same list :func:`fsllm.contract.absent` asks a third-party runtime for. The
question here is different and worse: a runtime either has a field or does not,
but a *team* has nine numbers per member and the system-level answer only exists
if somebody adds them up. Nobody does, which is why a multi-agent run reports a
total cost and no idea which agent spent it.
"""


# --------------------------------------------------------------------------
# Members and what crosses between them
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Member:
    """One agent in a team: a role, a system prompt and a tool allowlist.

    Attributes:
        name: How the supervisor addresses it.
        role: What it is for, in one line. Goes into the packet.
        tools: The allowlist. Deliberately a list of names rather than a
            registry, so that a member's tool set is *data* the topology can
            check against the shared registry -- a specialist named a tool
            nobody registered is a construction-time error, not a run-time one.
        system: The member's own system prompt. Counted once per member by
            :func:`context_tax`, because that is how often it is paid.
        loop: The loop this member runs. Optional at construction so a member
            can be described before a provider exists; :class:`Solo` and the
            three team shapes attach one.
    """

    name: str
    role: str
    tools: tuple[str, ...] = ()
    system: str = ""
    loop: BaseLoop | None = None

    def registry_for(self, registry: ToolRegistry) -> ToolRegistry:
        """The subset of ``registry`` this member may reach.

        Raises:
            ConfigError: The member names a tool the registry does not hold. A
                specialist pointed at a tool that does not exist fails on its
                first useful step, having already been paid for.
        """
        missing = tuple(name for name in self.tools if name not in registry)
        if missing:
            raise ConfigError(
                f"member {self.name!r} is allowed {list(missing)}, which the shared "
                "registry does not hold. A specialist's allowlist is checked here "
                "rather than discovered on its first step."
            )
        return registry.subset(self.tools)


@dataclass(frozen=True, slots=True)
class Delegation:
    """One crossing: what was sent, what came back, and what it cost to ask.

    Attributes:
        index: Zero-based, in the order the supervisor made them.
        member: Who it went to.
        sent: The packet as the supervisor meant it.
        received: The packet as the worker read it, after the dialect had its
            way. Equal to ``sent`` only when the dialect kept everything.
        report: What came back.
        interpreted: Whether the supervisor had to spend a model call reading
            the report. bryanyzhu names this cost; nothing in the pool counts it.
    """

    index: int
    member: str
    sent: Packet
    received: Packet
    report: Report
    interpreted: bool = False

    @property
    def losses(self) -> tuple[str, ...]:
        """What this crossing lost, as short descriptions. Sorted by field order."""
        return tuple(item.describe() for item in packet_losses(self.sent, self.received))


@dataclass(frozen=True, slots=True)
class MemberRun:
    """One member's whole contribution: its packet, its run and its report."""

    member: str
    run: AgentRun
    report: Report
    packet: Packet | None = None


# --------------------------------------------------------------------------
# The run
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TeamRun:
    """What one topology did to one task, with every member's record kept.

    Not a flattened total. A team's total cost is the one number every framework
    reports and the one number that cannot be acted on: it says the run was
    expensive and not which agent made it so. Every roll-up here is computed
    from :attr:`members`, so a member's nine numbers stay reachable and
    :func:`visibility` can say which of them a *port* of this design would lose.

    Attributes:
        topology: Which shape ran.
        task_id: Which task.
        question: What was asked.
        answer: What the team returned.
        stop: Why it ended, in the topology's own vocabulary.
        members: Every member run, in the order they ran.
        delegations: Every crossing, in order. Empty for :class:`Solo`, which is
            the point of having the column.
        supervisor: The supervisor's own run, where there was one.
        bound: Whether the bound was per-team or per-member.
        tools: The tool names the topology could reach, as a whole.
        elapsed_s: Wall clock.
    """

    topology: str
    task_id: str = ""
    question: str = ""
    answer: str = ""
    stop: str = "answer"
    members: tuple[MemberRun, ...] = ()
    delegations: tuple[Delegation, ...] = ()
    supervisor: MemberRun | None = None
    bound: BoundScope = "per-team"
    tools: tuple[str, ...] = ()
    elapsed_s: float = 0.0

    def runs(self) -> tuple[AgentRun, ...]:
        """Every :class:`~fsllm.agent.AgentRun` in this team run, supervisor first."""
        head = (self.supervisor.run,) if self.supervisor is not None else ()
        return head + tuple(item.run for item in self.members)

    @property
    def agents(self) -> int:
        """How many agents ran. The column a cost has to be divided by to mean anything."""
        return len(self.runs())

    @property
    def calls(self) -> int:
        """Model calls across every member, plus the interpretation calls."""
        return sum(len(run.steps) for run in self.runs()) + self.interpretation_calls

    @property
    def interpretation_calls(self) -> int:
        """Extra calls the supervisor spent reading prose it asked to be structured."""
        return sum(1 for item in self.delegations if item.interpreted)

    @property
    def usage(self) -> Usage:
        total = Usage()
        for run in self.runs():
            total = total + run.usage
        return total

    @property
    def cost_usd(self) -> float:
        return sum(run.cost_usd for run in self.runs())

    @property
    def tool_calls(self) -> int:
        return sum(run.tool_calls for run in self.runs())

    @property
    def tool_errors(self) -> int:
        return sum(run.tool_errors for run in self.runs())

    @property
    def parse_errors(self) -> int:
        return sum(run.parse_errors for run in self.runs())

    @property
    def repeats(self) -> int:
        return sum(run.repeats for run in self.runs())

    @property
    def prefixes(self) -> int:
        """Distinct system-plus-tools blocks this run paid for.

        Distinct by fingerprint, not by member: two specialists with identical
        prompts and identical tools share a cache prefix and should count once.
        :func:`fsllm.agent.prefix_sha` is the same function the loop uses to
        refuse an unstable prefix, so this cannot disagree with it.
        """
        return len({run.prefix_sha for run in self.runs() if run.prefix_sha})

    def summary(self) -> str:
        return (
            f"{self.topology:<12} {self.agents} agent(s) {self.calls} call(s) "
            f"{self.prefixes} prefix(es) | {self.tool_calls} tool call(s), "
            f"{self.tool_errors} failed | {self.usage.total_tokens} tokens "
            f"${self.cost_usd:.5f} | {self.elapsed_s:.2f}s"
        )

    def row(self, task: Task, verdict: Verdict) -> TeamRow:
        """This run as one ledger row, with the two columns that stop a bad comparison."""
        return TeamRow(
            topology=self.topology,
            task_id=task.id,
            layer=task.layer,
            kind=task.kind,
            passed=verdict.passed,
            score=verdict.score,
            agents=self.agents,
            calls=self.calls,
            prefixes=self.prefixes,
            tokens=self.usage.total_tokens,
            cost_usd=self.cost_usd,
            tools=self.tools,
            bound=self.bound,
            delegations=len(self.delegations),
            lost_fields=sum(len(item.losses) for item in self.delegations),
            interpretation_calls=self.interpretation_calls,
            stop=self.stop,
        )


# --------------------------------------------------------------------------
# The arithmetic: what a shape costs before it runs
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TeamShape:
    """The call arithmetic of a topology, written down before any task is seen.

    :class:`fsllm.patterns.CostShape` with the two columns a team adds.

    Attributes:
        topology: Which shape.
        calls: Worst-case model calls.
        floor: Best-case model calls.
        formula: The closed form, as a string a chapter can print.
        prompt_order: How the *total* prompt grows. The column a step cap does
            not bound, because a loop re-sends its conversation every step.
        prefixes: How many system-plus-tools blocks are paid. **The column that
            is new here**: it is 1 for a solo agent whatever it does, and
            1 + workers for a supervisor, and it is paid on every step of every
            member's conversation.
        chosen_by: Who fixes the number -- ``"you"`` or ``"the model"``.
    """

    topology: str
    calls: int
    floor: int
    formula: str
    prompt_order: str
    prefixes: int
    chosen_by: str

    def summarise(self) -> str:
        return (
            f"{self.topology:<11}{self.formula:<34}{self.floor:>3}..{self.calls:<4} "
            f"prompt {self.prompt_order:<22}{self.prefixes} prefix(es), "
            f"budget set by {self.chosen_by}"
        )


def team_shape(topology: Topology, *, delegations: int = 0) -> TeamShape:
    """The closed-form call count for ``topology``, before any task is run.

    Args:
        topology: The configured shape.
        delegations: How many crossings the supervisor turned out to make. Only
            :class:`Delegated` needs it, and needing it **is the finding** --
            the same one Part 14 recorded for Plan-and-Solve, arriving one level
            up. Every other shape here prices from its constructor; a supervisor
            decides at run time how many workers to pay for, so its budget is
            the output of its own first call. Capping it does not bound the
            work, it *truncates the delegation list* and the supervisor answers
            from the specialists it happened to reach first.

    Returns:
        A :class:`TeamShape`. ``tests/test_team.py`` asserts that every measured
        run falls inside ``floor..calls``, because a formula that disagrees with
        the measurement means one of the two is wrong and neither may be quoted
        alone.
    """
    if isinstance(topology, Solo):
        cap = topology.loop.limits.max_steps
        return TeamShape(topology.name, cap, 1, f"<= max_steps, {cap}", "O(n^2)", 1, "you")
    if isinstance(topology, Pipeline):
        members = len(topology.members)
        cap = topology.limits.max_steps
        return TeamShape(
            topology.name,
            members * cap,
            members,
            f"sum of {members} stage caps, {cap} each",
            "O(m*n^2)",
            members,
            "you",
        )
    if isinstance(topology, Delegated):
        workers = len(topology.members)
        cap = topology.limits.max_steps
        d = delegations or topology.max_delegations
        interp = d if topology.dialect == "prose" else 0
        return TeamShape(
            topology.name,
            d + d * cap + interp + 1,
            2,
            f"1 + d*(1 + max_steps) + i, d<={topology.max_delegations}",
            "O(d^2 + d*n^2)",
            1 + workers,
            "the model",
        )
    if isinstance(topology, Blackboard):
        members = len(topology.members)
        rounds = topology.rounds
        cap = topology.limits.max_steps
        return TeamShape(
            topology.name,
            members * rounds * cap,
            members,
            f"r*p runs, r={rounds} p={members}",
            "O(r*p^2)",
            members,
            "you",
        )
    raise ConfigError(f"no cost shape is written down for {type(topology).__name__}")


@dataclass(frozen=True, slots=True)
class Tax:
    """What the extra agents cost, in tokens, split by where it went.

    Every field is a token count a solo agent does not pay. ``total`` is the
    answer to *"what did the org chart cost me"*, and the split is the answer to
    *"and which part of it could I have avoided"* -- which is the useful half,
    because two of the four are fixable and two are structural.

    Attributes:
        topology: Which shape was priced.
        prefix: System-plus-tools blocks, summed over members and steps. Paid on
            **every step of every member's conversation**, and a team has *m* of
            them to keep byte-stable rather than one. Structural: it is what
            having more than one agent means.
        restated: Context the supervisor already held, re-sent inside packets.
            Structural for anything the worker genuinely needs; avoidable for
            everything sent "just in case", which is why bryanyzhu's lesson
            opens its packet section with *don't dump the parent transcript*.
        reports: Worker prose the supervisor has to read back into its own
            conversation. Fixable with a result contract -- that is what a result
            contract is *for*.
        interpretation: Prompt tokens of the extra model calls spent reading
            prose that should have arrived structured. Fixable, and the cheapest
            of the four to fix.
        total: The sum.
    """

    topology: str
    prefix: int = 0
    restated: int = 0
    reports: int = 0
    interpretation: int = 0

    @property
    def total(self) -> int:
        return self.prefix + self.restated + self.reports + self.interpretation

    def summarise(self) -> str:
        return (
            f"{self.topology:<12} prefix {self.prefix:>7}  restated {self.restated:>7}  "
            f"reports {self.reports:>7}  interpret {self.interpretation:>7}  "
            f"= {self.total:>8}"
        )


def context_tax(run: TeamRun) -> Tax:
    """Price the crossings in one team run, in tokens.

    The arithmetic behind the negative result, and it is arithmetic: it reads
    token counts off a run that has already happened and attributes each of them
    to the boundary that caused it. Nothing here depends on which model ran, so
    a vendor shipping a better checkpoint moves none of it.

    For :class:`Solo` every field is zero *by construction rather than by
    measurement* -- there is one prefix, no packet and no report, so there is
    nothing to attribute. That is the comparison: the tax is the definition of
    what the extra agents cost, and the baseline's is empty.

    Note:
        ``prefix`` counts each member's prefix once per step of that member's
        run, because a loop re-sends its whole conversation every step and the
        prefix is at the front of it. The solo agent pays a prefix per step too
        -- so this counts only the members **beyond the first**, which is the
        honest comparison and the reason the number is a *tax* rather than a
        cost.
    """
    prefix = 0
    for agent_run in run.runs()[1:]:
        prefix += _prefix_tokens(agent_run) * max(len(agent_run.steps), 1)

    restated = 0
    reports = 0
    interpretation = 0
    for crossing in run.delegations:
        restated += count_tokens([], system="\n".join(crossing.sent.context)).tokens
        reports += count_tokens([], system=crossing.report.text).tokens
        if crossing.interpreted:
            interpretation += count_tokens([], system=crossing.report.text).tokens
    return Tax(
        topology=run.topology,
        prefix=prefix,
        restated=restated,
        reports=reports,
        interpretation=interpretation,
    )


def _prefix_tokens(run: AgentRun) -> int:
    """Tokens in the first message of a run, as a stand-in for its prefix block.

    A run records its prefix *fingerprint*, not its prefix text, because the
    fingerprint is what the cache key is. The first user message is what the
    worker was actually handed, which is the packet plus its framing, and that
    is the thing this part is pricing.
    """
    if not run.messages:
        return 0
    return count_tokens([], system=str(run.messages[0].content)).tokens


# --------------------------------------------------------------------------
# What the record can and cannot say
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Visibility:
    """Which of Part 13's nine numbers survive being asked about a whole team.

    Attributes:
        topology: Which shape.
        per_member: Every member's nine numbers, keyed by member name.
        rolled_up: The fields this :class:`TeamRun` can total across members.
        opaque: The fields that exist per member and have **no system-level
            answer** unless somebody writes the addition. Empty here, because
            :class:`TeamRun` writes it -- and that is the finding, not a
            disclaimer: Part 17 measured ``tool_errors``, ``parse_errors`` and
            ``repeats`` as absent from all seven third-party runtimes, so a port
            of this design to any of them loses the three numbers that say a
            member is stuck.
    """

    topology: str
    per_member: Mapping[str, Mapping[str, float]]
    rolled_up: tuple[str, ...]
    opaque: tuple[str, ...]

    def table(self) -> str:
        head = f"{'member':<14}{'steps':>7}{'calls':>7}{'errors':>8}{'repeats':>9}{'$':>10}"
        lines = [head, "-" * len(head)]
        for name, numbers in self.per_member.items():
            lines.append(
                f"{name:<14}{int(numbers['steps']):>7}{int(numbers['tool_calls']):>7}"
                f"{int(numbers['tool_errors']):>8}{int(numbers['repeats']):>9}"
                f"{numbers['cost_usd']:>10.5f}"
            )
        return "\n".join(lines)


def visibility(run: TeamRun) -> Visibility:
    """Compute, rather than assert, what this run's record can answer.

    :func:`fsllm.pregel.accounting` and :func:`fsllm.contract.accounting` in a
    third costume, and for the same stated reason: a field moves from opaque to
    rolled-up the moment somebody records it, so this reads the run instead of
    quoting a table.
    """
    per_member: dict[str, dict[str, float]] = {}
    entries = list(run.members)
    if run.supervisor is not None:
        entries.insert(0, run.supervisor)
    for item in entries:
        agent_run = item.run
        per_member[item.member] = {
            "steps": float(len(agent_run.steps)),
            "tool_calls": float(agent_run.tool_calls),
            "tool_errors": float(agent_run.tool_errors),
            "parse_errors": float(agent_run.parse_errors),
            "fabricated": float(agent_run.fabricated),
            "repeats": float(agent_run.repeats),
            "usage": float(agent_run.usage.total_tokens),
            "cost_usd": agent_run.cost_usd,
            "interventions": float(len(agent_run.interventions)),
        }
    rolled = tuple(
        name for name in RECORD_FIELDS if any(name in row for row in per_member.values())
    )
    return Visibility(
        topology=run.topology,
        per_member=per_member,
        rolled_up=rolled,
        opaque=tuple(name for name in RECORD_FIELDS if name not in rolled),
    )


def stuck_member(run: TeamRun, detector: Detector) -> tuple[str, Suspicion] | None:
    """Which member a detector says is going nowhere, or ``None``.

    The question Part 17 proved no third-party runtime can answer, asked here
    because a member's run is an :class:`~fsllm.agent.AgentRun` like any other
    and :mod:`fsllm.stuck` already scores detectors against labelled
    trajectories. Returns the **first** member in run order that fires, not
    every one: a supervisor that keeps re-delegating to a stuck worker will
    light both of them up, and the earlier one is the one to act on -- Part 09's
    *blame the earliest stage* at a new boundary.
    """
    entries = list(run.members)
    if run.supervisor is not None:
        entries.insert(0, run.supervisor)
    for item in entries:
        suspicion = detector.check(results_of(item.run))
        if suspicion is not None:
            return item.member, suspicion
    return None


# --------------------------------------------------------------------------
# The topologies
# --------------------------------------------------------------------------


@runtime_checkable
class Topology(Protocol):
    """One way of arranging agents around a task."""

    @property
    def name(self) -> str: ...

    @property
    def bound(self) -> BoundScope: ...

    def tools(self) -> tuple[str, ...]: ...

    def run(self, task: Task) -> TeamRun: ...


def team_tools(members: Sequence[Member]) -> tuple[str, ...]:
    """The union of every member's allowlist, sorted.

    What :class:`Solo` must be given for the comparison to be about topology.
    Part 14's lesson stated as a constructor: a baseline holding fewer tools
    than the team is not a baseline, it is the wiring fact the whole finding
    would then be measuring.
    """
    return tuple(sorted({name for member in members for name in member.tools}))


@dataclass
class Solo:
    """One agent, every tool. The baseline nobody in the pool measures.

    There is no packet, no report and no supervisor, so :func:`context_tax`
    returns zeros -- not because the measurement was skipped but because the
    boundaries it prices do not exist here. Everything a team pays to move
    between agents, this one already has in its conversation.
    """

    loop: BaseLoop
    name: str = "solo"
    bound: BoundScope = "per-team"

    def tools(self) -> tuple[str, ...]:
        return self.loop.registry.names

    def run(self, task: Task) -> TeamRun:
        started = time.perf_counter()
        agent_run = self.loop.run(task.question)
        member = MemberRun(
            member="solo",
            run=agent_run,
            report=Report(
                role="solo",
                text=agent_run.answer,
                ok=agent_run.answered,
                calls=len(agent_run.steps),
                tokens=agent_run.usage.total_tokens,
                cost_usd=agent_run.cost_usd,
                tools_used=agent_run.tools_used(),
            ),
        )
        return TeamRun(
            topology=self.name,
            task_id=task.id,
            question=task.question,
            answer=agent_run.answer,
            stop=agent_run.stop,
            members=(member,),
            bound=self.bound,
            tools=self.tools(),
            elapsed_s=time.perf_counter() - started,
        )


@dataclass
class _Team:
    """What the three multi-agent shapes share: members, a registry and a bound."""

    members: tuple[Member, ...]
    registry: ToolRegistry
    limits: Limits = field(default_factory=Limits)
    dialect: Dialect = "labelled"
    bound: BoundScope = "per-member"
    name: str = "team"
    scripts: Scripts | None = None

    def __post_init__(self) -> None:
        if not self.members:
            raise ConfigError("a team needs at least one member")
        names = [member.name for member in self.members]
        if len(set(names)) != len(names):
            raise ConfigError(
                f"two members share a name in {names}; a supervisor picks a specialist "
                "by name, so a duplicate makes the routing depend on list order"
            )
        for member in self.members:
            member.registry_for(self.registry)

    def tools(self) -> tuple[str, ...]:
        return team_tools(self.members)

    def _loop_for(self, member: Member, packet: Packet | None = None) -> BaseLoop:
        """This member's loop, scoped to its allowlist and bound by the team's limits.

        When ``scripts`` is set the provider is rebuilt here, from the packet
        the member **actually received**. That is the seam: a scripted model
        whose script cannot see the packet would answer identically whether or
        not the boundary dropped the fact it needed, and the measurement would
        then be of a fixture pretending the boundary is lossless.
        """
        if member.loop is None:
            raise ConfigError(
                f"member {member.name!r} has no loop attached. A topology is a way of "
                "arranging loops; it does not build them, because then the model "
                "would differ between two arms of the comparison."
            )
        loop = replace(
            member.loop,
            system=member.system or member.loop.system,
            registry=member.registry_for(self.registry),
            limits=self.limits,
        )
        if self.scripts is None:
            return loop
        dialect = None if loop.dialect == "native" else loop.dialect
        turns = self.scripts(member.name, packet)
        return replace(loop, provider=scripted(turns, dialect=dialect))  # type: ignore[arg-type]

    def packet_for(self, member: Member, question: str, established: Sequence[str] = ()) -> Packet:
        """The packet this team builds for ``member``. One builder, three shapes.

        ``returns`` is populated on purpose. bryanyzhu's lesson is explicit that
        a bare paragraph coming back is a contract failure waiting to happen and
        that *"unstructured outputs force the parent to call the model again to
        interpret them -- a second hidden cost on every delegation"*. Asking for
        a shape is what makes that cost countable: :func:`fsllm.handoff.
        needs_interpreting` can only fire against a contract, and a topology
        that asks for nothing reports an interpretation cost of zero while
        paying it.
        """
        return Packet(
            role=member.name,
            objective=f"{member.role} {question}",
            context=tuple(established),
            tools=member.tools,
            constraints=("Answer from the tools, not from memory.",),
            max_steps=self.limits.max_steps,
            returns=(Param("answer", "string", description="the fact this request asked for"),),
            depth=0,
        )

    def _deliver(self, member: Member, packet: Packet, index: int) -> tuple[MemberRun, Delegation]:
        """Send one packet, run one member, and record what the boundary did to it."""
        from fsllm.handoff import parse, render

        wire = render(packet, dialect=self.dialect)
        received = parse(wire, dialect=self.dialect, role=packet.role)
        agent_run = self._loop_for(member, received).run(wire)
        report = Report(
            role=member.name,
            text=agent_run.answer,
            fields=_fields_from(agent_run.answer, received),
            ok=agent_run.answered,
            error=None if agent_run.answered else agent_run.stop,
            calls=len(agent_run.steps),
            tokens=agent_run.usage.total_tokens,
            cost_usd=agent_run.cost_usd,
            tools_used=agent_run.tools_used(),
        )
        crossing = Delegation(
            index=index,
            member=member.name,
            sent=packet,
            received=received,
            report=report,
            interpreted=needs_interpreting(report, packet),
        )
        return MemberRun(member=member.name, run=agent_run, report=report, packet=packet), crossing


def _fields_from(answer: str, packet: Packet) -> dict[str, object]:
    """Pull the promised fields out of a worker's answer, where it sent JSON.

    Deliberately only JSON. A regex over prose looking for a field name is the
    substring check Part 11 priced at kappa +0.115, and using one here would
    make :func:`needs_interpreting` report that prose arrived structured --
    which is the exact cost this part exists to count.
    """
    if not packet.returns:
        return {}
    text = answer.strip()
    if not text.startswith("{"):
        return {}
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError:
        return {}
    if not isinstance(decoded, dict):
        return {}
    wanted = {item.name for item in packet.returns}
    return {key: value for key, value in decoded.items() if key in wanted}


@dataclass
class Pipeline(_Team):
    """A fixed chain: every member runs, in order, no router.

    ``ed-donner``'s deep-research manager. It plans, fans out over the plan, and
    writes -- and the sequence is in Python rather than in a model, which is the
    thing it gets right and which no framework comparison mentions. A pipeline
    has no routing error because it has no router; what it has instead is that
    **every member runs on every task**, including the ones with nothing to do.

    The cost is ``m`` prefixes and ``m`` packets whatever the question was.
    """

    name: str = "pipeline"

    def run(self, task: Task) -> TeamRun:
        started = time.perf_counter()
        runs: list[MemberRun] = []
        crossings: list[Delegation] = []
        established: list[str] = []
        for index, member in enumerate(self.members):
            packet = self.packet_for(member, task.question, established)
            member_run, crossing = self._deliver(member, packet, index)
            runs.append(member_run)
            crossings.append(crossing)
            if member_run.report.text:
                established.append(f"{member.name}: {member_run.report.text}")
        answer = runs[-1].report.text if runs else ""
        return TeamRun(
            topology=self.name,
            task_id=task.id,
            question=task.question,
            answer=answer,
            stop="answer" if answer else "no_answer",
            members=tuple(runs),
            delegations=tuple(crossings),
            bound=self.bound,
            tools=self.tools(),
            elapsed_s=time.perf_counter() - started,
        )


@dataclass
class Delegated(_Team):
    """A supervisor picks a specialist per subtask, then synthesises.

    ``bryanyzhu``'s supervisor/specialist topology. The supervisor is itself a
    loop, and its tools are **the members**: delegating is a tool call whose
    result is another agent's whole run, which is what makes the depth cap
    (:attr:`Packet.depth`) load-bearing rather than decorative.

    The number of delegations is the output of the supervisor's first call, so
    :func:`team_shape` cannot price it from the constructor -- Part 14's
    Plan-and-Solve finding one level up. ``max_delegations`` bounds it and, as
    there, capping does not bound the work: it truncates the list and the
    supervisor answers from whichever specialists it reached first.

    Attributes:
        supervisor: The member that routes. Its ``tools`` name other members.
        max_delegations: The cap. A cap, not a budget -- see above.
    """

    supervisor: Member | None = None
    max_delegations: int = 4
    name: str = "delegated"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.supervisor is None:
            raise ConfigError("a delegated team needs a supervisor")
        if self.max_delegations < 1:
            raise ConfigError("max_delegations must be at least 1")

    def run(self, task: Task) -> TeamRun:
        started = time.perf_counter()
        assert self.supervisor is not None
        boss = self._loop_for(replace(self.supervisor, tools=()), None)
        boss_run = boss.run(task.question)
        chosen = self._route(boss_run.answer or task.question)[: self.max_delegations]

        runs: list[MemberRun] = []
        crossings: list[Delegation] = []
        established: list[str] = []
        for index, member in enumerate(chosen):
            packet = self.packet_for(member, task.question, established)
            member_run, crossing = self._deliver(member, packet, index)
            runs.append(member_run)
            crossings.append(crossing)
            if member_run.report.text:
                established.append(f"{member.name}: {member_run.report.text}")

        answer = "; ".join(item.report.text for item in runs if item.report.text)
        boss_record = MemberRun(
            member=self.supervisor.name,
            run=boss_run,
            report=Report(role=self.supervisor.name, text=boss_run.answer),
        )
        return TeamRun(
            topology=self.name,
            task_id=task.id,
            question=task.question,
            answer=answer or boss_run.answer,
            stop="answer" if answer else boss_run.stop,
            members=tuple(runs),
            delegations=tuple(crossings),
            supervisor=boss_record,
            bound=self.bound,
            tools=self.tools(),
            elapsed_s=time.perf_counter() - started,
        )

    def _route(self, plan: str) -> tuple[Member, ...]:
        """Which specialists the supervisor's reply named, in the order it named them.

        Matching on member names rather than asking a second model, because a
        router that needs a model call to read its own router's output is the
        interpretation cost this part is counting, charged twice.

        A reply naming nobody routes to **no one**, which is visible in the
        record as zero delegations. Falling back to "everybody" would turn a
        routing failure into a pipeline and hide it in the cost column -- Part
        12's rule that a partial graph must report nothing rather than a
        confident wrong count.
        """
        lowered = plan.lower()
        # Token boundaries, never a substring. The rule `fsllm.rag.fact_in`
        # settled in Part 09 and every fact check since: a specialist named
        # `one` is inside "done" and "phone", so a plain `in` routes a
        # delegation on the supervisor's choice of adverb.
        at: list[tuple[int, Member]] = []
        for member in self.members:
            found = re.search(rf"(?<!\w){re.escape(member.name.lower())}(?!\w)", lowered)
            if found is not None:
                at.append((found.start(), member))
        at.sort(key=lambda pair: pair[0])
        return tuple(member for _, member in at)


@dataclass
class Blackboard(_Team):
    """Every member reads the shared board each round, and writes back to it.

    ``NirDiamant``'s ``SharedMemoryPool`` mechanism over ``ed-donner``'s
    ``board.py`` substrate. There is no supervisor: coordination is the store,
    which is the design people reach for when routing feels too rigid.

    What it costs is the arithmetic Part 14 already measured for a shared-board
    debate and nobody carries forward: with ``p`` members over ``r`` rounds, each
    member's prompt holds every other member's postings, so the **prompt total
    is quadratic in the participants** while the call count is merely linear.
    ``r*p`` calls, ``O(r*p^2)`` prompt. Doubling the team quadruples the bill and
    the call count says it doubled.

    ``NirDiamant``'s namespaces and per-agent permissions are what bound it: a
    member scoped to two namespaces reads two, not ``p``. That is the reason
    this carries ``reads``, and it is a coordination mechanism rather than a
    memory design -- memory is Stage 4's subject.

    Attributes:
        rounds: How many times each member runs.
        reads: Which members' postings each member may read, keyed by member
            name. Empty means everyone reads everything, which is the quadratic.
    """

    rounds: int = 2
    reads: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    name: str = "blackboard"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.rounds < 1:
            raise ConfigError("rounds must be at least 1")
        known = {member.name for member in self.members}
        for who, whom in self.reads.items():
            unknown = tuple(name for name in whom if name not in known)
            if who not in known or unknown:
                raise ConfigError(
                    f"the read scope for {who!r} names {list(unknown) or who!r}, which is "
                    "not a member of this team"
                )

    def run(self, task: Task) -> TeamRun:
        started = time.perf_counter()
        board: list[tuple[str, str]] = []
        runs: list[MemberRun] = []
        crossings: list[Delegation] = []
        index = 0
        for _ in range(self.rounds):
            for member in self.members:
                visible = self._visible(member, board)
                packet = self.packet_for(
                    member, task.question, [f"{who}: {what}" for who, what in visible]
                )
                member_run, crossing = self._deliver(member, packet, index)
                index += 1
                runs.append(member_run)
                crossings.append(crossing)
                if member_run.report.text:
                    board.append((member.name, member_run.report.text))
        answer = "; ".join(what for _, what in board)
        return TeamRun(
            topology=self.name,
            task_id=task.id,
            question=task.question,
            answer=answer,
            stop="answer" if answer else "no_answer",
            members=tuple(runs),
            delegations=tuple(crossings),
            bound=self.bound,
            tools=self.tools(),
            elapsed_s=time.perf_counter() - started,
        )

    def _visible(
        self, member: Member, board: Sequence[tuple[str, str]]
    ) -> tuple[tuple[str, str], ...]:
        """What ``member`` may read off the board. Its own postings never count."""
        allowed = self.reads.get(member.name)
        return tuple(
            (who, what)
            for who, what in board
            if who != member.name and (allowed is None or who in allowed)
        )


# --------------------------------------------------------------------------
# The ledger
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TeamRow:
    """One (topology, task) cell, with the columns that stop a bad comparison.

    Attributes:
        topology: Which shape ran.
        task_id: Which task.
        layer: The task's layer, so a rate can be split by it.
        kind: What sort of task.
        passed: What the verifier said.
        score: The verifier's score.
        agents: How many agents ran.
        calls: Model calls, interpretation calls included.
        prefixes: Distinct system-plus-tools blocks paid for.
        tokens: Total tokens.
        cost_usd: Total spend.
        tools: The tool names this arm could reach. **Part 14's column.** Two
            rows whose tool sets differ are not two arms of one experiment.
        bound: ``"per-team"`` or ``"per-member"``. **The column this part adds**,
            and the one nobody states: a team whose members each got the solo
            agent's ``max_steps`` got ``agents`` times the budget, and every
            comparison that says "same bound" without this column is quoting the
            flattering reading.
        delegations: Crossings made.
        lost_fields: Packet fields that did not survive the crossings.
        interpretation_calls: Extra calls spent reading unstructured reports.
        stop: Why it ended.
    """

    topology: str
    task_id: str
    layer: str = ""
    kind: str = ""
    passed: bool = False
    score: float = 0.0
    agents: int = 1
    calls: int = 0
    prefixes: int = 1
    tokens: int = 0
    cost_usd: float = 0.0
    tools: tuple[str, ...] = ()
    bound: BoundScope = "per-team"
    delegations: int = 0
    lost_fields: int = 0
    interpretation_calls: int = 0
    stop: str = ""


@dataclass(frozen=True, slots=True)
class TeamLedger:
    """Every topology against every task, with the bill and the caveats.

    Refuses two averages, both for reasons this curriculum has already paid for.
    It will not average across ``tools``, because Part 14 found three patterns
    scoring 0/5 for want of a tool loop and reported that as a wiring fact. And
    it will not average across ``bound``, because a team given the solo agent's
    step cap *per member* was given several times the budget and the resulting
    accuracy column is not comparable with anything.
    """

    rows: tuple[TeamRow, ...] = ()

    def __len__(self) -> int:
        return len(self.rows)

    def topologies(self) -> tuple[str, ...]:
        seen: dict[str, None] = {}
        for row in self.rows:
            seen.setdefault(row.topology, None)
        return tuple(seen)

    def select(
        self,
        *,
        topology: str | None = None,
        kind: str | None = None,
        layer: str | None = None,
    ) -> tuple[TeamRow, ...]:
        return tuple(
            row
            for row in self.rows
            if (topology is None or row.topology == topology)
            and (kind is None or row.kind == kind)
            and (layer is None or row.layer == layer)
        )

    def comparable(self, baseline: str, candidate: str) -> str:
        """Why these two arms may not be compared, or ``""`` if they may.

        Called by :func:`compare_topologies` before it computes anything. A
        refusal that arrives as a string rather than an exception because the
        answer is often *"compare them anyway and say this in the caption"*,
        which is what Part 14 did with its ``tools`` column.
        """
        left, right = self.select(topology=baseline), self.select(topology=candidate)
        if not left or not right:
            return f"one of {baseline!r} and {candidate!r} has no rows"
        tools_left = {row.tools for row in left}
        tools_right = {row.tools for row in right}
        if tools_left != tools_right:
            return (
                f"{baseline} reached {sorted(next(iter(tools_left)))} and {candidate} "
                f"reached {sorted(next(iter(tools_right)))}; on a task needing a tool "
                "these are not two arms of one experiment"
            )
        bounds = {row.bound for row in left} | {row.bound for row in right}
        if len(bounds) > 1:
            agents = max(row.agents for row in right)
            return (
                f"{baseline} is bounded per-team and {candidate} per-member, so "
                f"{candidate} was given up to {agents}x the budget"
            )
        return ""

    def outcomes(self, topology: str, *, kind: str | None = None) -> tuple[float, ...]:
        rows = sorted(self.select(topology=topology, kind=kind), key=lambda r: r.task_id)
        return tuple(1.0 if row.passed else 0.0 for row in rows)

    def totals(self, topology: str, *, kind: str | None = None) -> dict[str, float]:
        rows = self.select(topology=topology, kind=kind)
        if not rows:
            return {"tasks": 0, "passed": 0, "rate": 0.0, "calls": 0, "tokens": 0, "cost_usd": 0.0}
        return {
            "tasks": len(rows),
            "passed": sum(1 for r in rows if r.passed),
            "rate": sum(1 for r in rows if r.passed) / len(rows),
            "agents": max(r.agents for r in rows),
            "calls": sum(r.calls for r in rows),
            "prefixes": max(r.prefixes for r in rows),
            "tokens": sum(r.tokens for r in rows),
            "cost_usd": sum(r.cost_usd for r in rows),
            "lost_fields": sum(r.lost_fields for r in rows),
            "interpretation_calls": sum(r.interpretation_calls for r in rows),
        }

    def table(self, *, kind: str | None = None) -> str:
        """The ledger as a person reads it. ``bound`` is a column, never a filter."""
        head = (
            f"{'topology':<12}{'bound':>11}{'agents':>7}{'passed':>8}"
            f"{'calls':>7}{'prefix':>7}{'tokens':>8}{'lost':>6}"
        )
        lines = [head, "-" * len(head)]
        for topology in self.topologies():
            rows = self.select(topology=topology, kind=kind)
            if not rows:
                continue
            totals = self.totals(topology, kind=kind)
            passed = f"{int(totals['passed'])}/{int(totals['tasks'])}"
            lines.append(
                f"{topology:<12}{rows[0].bound:>11}{int(totals['agents']):>7}{passed:>8}"
                f"{int(totals['calls']):>7}{int(totals['prefixes']):>7}"
                f"{int(totals['tokens']):>8}{int(totals['lost_fields']):>6}"
            )
        return "\n".join(lines)


def compare_topologies(
    ledger: TeamLedger, baseline: str, candidate: str, *, kind: str | None = None
) -> Comparison:
    """Whether ``candidate`` beat ``baseline`` on accuracy, with an interval.

    The interval is the point. Ten tasks cannot separate two topologies on
    accuracy, and Part 07's rule -- *a difference without an interval is not a
    result* -- is why this returns a :class:`fsllm.stats.Comparison` rather than
    two rates. The cost columns need no interval, because they are arithmetic.

    Raises:
        ConfigError: The two arms did not run the same tasks. Use
            :meth:`TeamLedger.comparable` first for the softer refusals.
    """
    before = ledger.outcomes(baseline, kind=kind)
    after = ledger.outcomes(candidate, kind=kind)
    if len(before) != len(after):
        raise ConfigError(
            f"{baseline} ran {len(before)} tasks and {candidate} ran {len(after)}; "
            "a paired comparison needs the same tasks on both arms"
        )
    return compare(baseline, before, candidate, after, binary=True)


def earns_its_keep(ledger: TeamLedger, baseline: str, candidate: str) -> str:
    """Does ``candidate`` buy anything the baseline did not, at what multiple?

    :func:`fsllm.ingest.earns_its_keep` asked this of a fallback ladder against
    both degenerate policies; the same question of an org chart. Returns the
    sentence a chapter can print, with the comparability caveat attached rather
    than dropped -- a multiple quoted without it is the number that makes the
    supervisor look good.
    """
    left = ledger.totals(baseline)
    right = ledger.totals(candidate)
    if not left["tasks"] or not right["tasks"]:
        return f"{candidate}: no rows to compare against {baseline}"
    tokens = right["tokens"] / left["tokens"] if left["tokens"] else float("inf")
    delta = right["rate"] - left["rate"]
    caveat = ledger.comparable(baseline, candidate)
    # The offline path prices every call at zero, so quoting a cost multiple here
    # would be dividing nothing by nothing and printing `inf`. Tokens are the
    # measured quantity; the rate card turns them into money and Part 13's
    # `price_loop` already does that arithmetic.
    money = f"{right['cost_usd'] / left['cost_usd']:.2f}x the cost, " if left["cost_usd"] else ""
    verdict = (
        f"{candidate} vs {baseline}: accuracy {delta:+.3f}, "
        f"{money}{tokens:.2f}x the tokens, "
        f"{int(right['agents'])} agents against {int(left['agents'])}, "
        f"{int(right['lost_fields'])} packet field(s) lost at the boundary"
    )
    return f"{verdict}\n  caveat: {caveat}" if caveat else verdict


def load_behaviours(path: str | pathlib.Path) -> dict[str, dict[str, Any]]:
    """Read the authored model behaviours, refusing a file that does not say so.

    One behaviour per task, rendered into whatever shape each topology needs, so
    that a difference between two topologies is the topology's. That is also
    what makes every accuracy number here a fact about this file, which is why
    it has to declare itself -- the rule Part 10 settled on ``rewrites.json``.

    Raises:
        ConfigError: The file declares no ``source``.
    """
    payload: dict[str, Any] = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if not payload.get("source"):
        raise ConfigError(
            f"{path} declares no `source`. A scripted behaviour is authored, so every "
            "accuracy in the ledger derived from it is a fact about the fixture and "
            "the file has to say so."
        )
    behaviours = payload.get("behaviours", {})
    if not isinstance(behaviours, dict) or not behaviours:
        raise ConfigError(f"{path} holds no behaviours")
    return {str(key): dict(value) for key, value in behaviours.items()}


def script_for(
    behaviour: Mapping[str, Any],
    *,
    member: str = "solo",
    packet: Packet | None = None,
) -> tuple[Action | str, ...]:
    """Render one authored behaviour into the turns ``member`` would take.

    Part 14's ``script_for`` at the team boundary, and for the same reason: one
    model held fixed across every arm is what makes a difference between two
    arms *the arm's*. ``"solo"`` gets every call in the behaviour; a named
    member gets the calls tagged with its name.

    **The packet is an argument, and it has to be.** Part 14 found that a
    fixture may not contradict the mechanism it is measuring -- a debate whose
    participants cannot read each other must be scripted so that nobody changes
    their mind, because rendering a different claim per round would let the
    fixture assert what the mechanism forbids. The same trap is here and it is
    sharper: a specialist asked for a supplier's lead time cannot answer if the
    supplier's *name* did not cross the boundary, and a script that answers
    anyway would hide the entire finding behind an authored string.

    So a behaviour declares, per member, the facts that member needs
    (``"needs"``) and what it says when they are missing (``"blocked"``). When
    ``packet`` is given and its context does not carry a needed fact, this
    renders the refusal instead of the work -- **no tool calls**, because a
    worker that does not know what to look up does not look it up.

    That makes the refusal an authored behaviour too, and the chapter says so:
    we wrote down that a compliant worker says *"I was not told which
    supplier"*. A worker that guessed instead would be a different and worse
    authored behaviour, and the one thing it would not be is a worker that knew.

    Args:
        behaviour: One row of ``behaviours.json``.
        member: ``"solo"``, ``"supervisor"``, or a specialist's name.
        packet: What this member actually received, after the dialect had its
            way. ``None`` skips the check, which is right for ``"solo"`` and for
            pricing a shape before any packet exists.

    Returns:
        Turns for :func:`fsllm.agent.scripted`.
    """
    answers: dict[str, Any] = dict(behaviour.get("answers", {}))
    if member == "supervisor":
        return (Action.answer_with(str(behaviour.get("plan", "")), thought="Who should do this?"),)

    blocked: dict[str, Any] = dict(behaviour.get("blocked", {}))
    needs: dict[str, Any] = dict(behaviour.get("needs", {}))
    if packet is not None and member in needs:
        carried = "\n".join(packet.context)
        unmet = [fact for fact in needs[member] if str(fact) not in carried]
        if unmet:
            excuse = str(blocked.get(member, f"I was not told {unmet[0]}."))
            return (Action.answer_with(excuse, thought="The packet did not carry what I need."),)

    calls: list[dict[str, Any]] = [
        dict(row)
        for row in behaviour.get("calls", ())
        if member == "solo" or str(row.get("by", "")) == member
    ]
    turns: list[Action | str] = [
        Action.call(
            str(row["tool"]),
            dict(row.get("arguments", {})),
            thought=str(row.get("thought", "")),
        )
        for row in calls
    ]
    turns.append(
        Action.answer_with(str(answers.get(member, answers.get("solo", ""))), thought="Done.")
    )
    return tuple(turns)


def score(task: Task, run: TeamRun, verifier: Verifier) -> Verdict:
    """Grade one team run. A thin seam, so every arm is graded the same way."""
    return verifier.check(task, run.answer)


def prefix_report(run: TeamRun) -> str:
    """One line per distinct prefix, with the members sharing it.

    Two specialists with the same prompt and the same tools share a cache
    prefix; two with a byte of difference share nothing. Part 13 priced an
    unstable prefix at 1.24x of no cache at all, and a team multiplies the
    number of places that can go wrong by the number of members.
    """
    entries = list(run.members)
    if run.supervisor is not None:
        entries.insert(0, run.supervisor)
    by_prefix: dict[str, list[str]] = {}
    for item in entries:
        by_prefix.setdefault(item.run.prefix_sha, []).append(item.member)
    lines = [f"{len(by_prefix)} distinct prefix(es) across {len(entries)} agent(s)"]
    for sha, names in sorted(by_prefix.items()):
        lines.append(f"  {sha[:12]}  {', '.join(names)}")
    return "\n".join(lines)


def classify_reports(run: TeamRun) -> dict[str, str]:
    """What kind of return each delegation produced, keyed by member.

    :func:`fsllm.handoff.classify_return` over a whole run. A supervisor that
    retries every failure identically is Part 15's single-counter mistake at a
    new boundary: a worker that could not reach its tool deserves no retry and a
    worker that answered in prose deserves exactly one.
    """
    return {
        crossing.member: classify_return(crossing.report, crossing.sent)
        for crossing in run.delegations
    }


def assert_same_prefix(topology: Topology, other: Topology) -> None:
    """Refuse two arms whose tool sets differ, at construction rather than in a table.

    :func:`fsllm.agent.assert_stable` one level up, and the same argument: the
    defect is invisible in the output and expensive in the bill, so the check
    belongs where the object is built.
    """
    if set(topology.tools()) != set(other.tools()):
        raise ConfigError(
            f"{topology.name} reaches {sorted(topology.tools())} and {other.name} reaches "
            f"{sorted(other.tools())}. Part 14 measured what comparing those two looks "
            "like: a wiring fact reported as a reasoning one."
        )
