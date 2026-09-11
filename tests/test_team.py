"""One task, four topologies, and the arithmetic that says what the extra agents cost."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import pytest
from pydantic import BaseModel, Field

from fsllm.agent import Limits, ToolLoop, ToolRegistry, scripted
from fsllm.bench import GoldVerifier, Task
from fsllm.errors import ConfigError
from fsllm.handoff import Packet
from fsllm.react import Action
from fsllm.stuck import RepeatDetector
from fsllm.team import (
    RECORD_FIELDS,
    Blackboard,
    Delegated,
    Member,
    Pipeline,
    Solo,
    TeamLedger,
    TeamRow,
    classify_reports,
    compare_topologies,
    context_tax,
    earns_its_keep,
    prefix_report,
    script_for,
    stuck_member,
    team_shape,
    team_tools,
    visibility,
)

TASK = Task(id="t1", kind="lookup", question="Who supplies SKU-1?", gold="nine")


class OneArg(BaseModel):
    value: str = Field(description="anything")


def build_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.add("alpha", "The first tool.", OneArg, lambda a: f"alpha saw {a.value}")
    registry.add("beta", "The second tool.", OneArg, lambda a: f"beta saw {a.value}")
    return registry


BEHAVIOUR: dict[str, Any] = {
    "answers": {"solo": "nine", "one": "supplier is Meridian", "two": "nine"},
    "blocked": {"two": "I was not told which supplier."},
    "calls": [
        {"by": "one", "tool": "alpha", "arguments": {"value": "SKU-1"}, "thought": "who?"},
        {"by": "two", "tool": "beta", "arguments": {"value": "Meridian"}, "thought": "how long?"},
    ],
    "needs": {"two": ["Meridian"]},
    "plan": "one then two",
}


def members(registry: ToolRegistry) -> tuple[Member, ...]:
    return tuple(
        Member(
            name=name,
            role=f"Do the {name} half.",
            tools=(tool,),
            system=f"You are {name}.",
            loop=ToolLoop(system=f"You are {name}.", registry=registry.subset((tool,))),
        )
        for name, tool in (("one", "alpha"), ("two", "beta"))
    )


def supervisor(registry: ToolRegistry) -> Member:
    return Member(
        name="boss",
        role="Pick the specialists.",
        tools=(),
        system="You are the boss.",
        loop=ToolLoop(system="You are the boss.", registry=ToolRegistry()),
    )


def scripts(behaviour: dict[str, Any] = BEHAVIOUR) -> Any:
    def make(name: str, packet: Packet | None) -> Sequence[Action | str]:
        who = "supervisor" if name == "boss" else name
        return script_for(behaviour, member=who, packet=packet)

    return make


def team(kind: str, registry: ToolRegistry, **kwargs: Any) -> Any:
    shared: dict[str, Any] = {
        "members": members(registry),
        "registry": registry,
        "limits": Limits(max_steps=4),
        "scripts": scripts(),
        **kwargs,
    }
    if kind == "pipeline":
        return Pipeline(**shared)
    if kind == "blackboard":
        return Blackboard(rounds=1, **shared)
    return Delegated(supervisor=supervisor(registry), **shared)


def solo(registry: ToolRegistry) -> Solo:
    return Solo(
        loop=ToolLoop(
            system="You are one agent.",
            registry=registry,
            limits=Limits(max_steps=4),
            provider=scripted(script_for(BEHAVIOUR, member="solo")),
        )
    )


# --- members and allowlists ---------------------------------------------------


def test_solo_is_given_the_union_of_the_specialists_tools() -> None:
    """Part 14's lesson written as a constructor.

    A baseline holding fewer tools than the team is not a baseline; it is the
    wiring fact the whole finding would then be measuring.
    """
    registry = build_registry()
    assert team_tools(members(registry)) == registry.names == ("alpha", "beta")
    assert solo(registry).tools() == team("pipeline", registry).tools()


def test_a_specialist_pointed_at_a_missing_tool_fails_at_construction() -> None:
    registry = build_registry()
    stray = Member(name="three", role="x", tools=("gamma",))
    with pytest.raises(ConfigError, match="gamma"):
        stray.registry_for(registry)


def test_two_members_may_not_share_a_name() -> None:
    """A supervisor picks by name, so a duplicate makes routing depend on list order."""
    registry = build_registry()
    twice = members(registry)[:1] * 2
    with pytest.raises(ConfigError, match="share a name"):
        Pipeline(members=twice, registry=registry)


def test_a_member_without_a_loop_is_an_error_rather_than_a_default() -> None:
    """A topology arranges loops; building one would let the model differ per arm."""
    registry = build_registry()
    bare = tuple(replace(member, loop=None) for member in members(registry))
    with pytest.raises(ConfigError, match="no loop attached"):
        Pipeline(members=bare, registry=registry).run(TASK)


def test_an_empty_team_is_an_error() -> None:
    with pytest.raises(ConfigError, match="at least one member"):
        Pipeline(members=(), registry=build_registry())


# --- the four shapes run ------------------------------------------------------


@pytest.mark.parametrize("kind", ["pipeline", "delegated", "blackboard"])
def test_every_shape_produces_a_run_with_a_member_record_each(kind: str) -> None:
    registry = build_registry()
    run = team(kind, registry).run(TASK)
    assert run.members
    assert run.delegations
    assert len(run.delegations) == len(run.members)
    assert run.agents == len(run.runs())


def test_solo_has_no_delegations_which_is_the_point_of_the_column() -> None:
    run = solo(build_registry()).run(TASK)
    assert run.delegations == ()
    assert run.agents == 1
    assert run.answer == "nine"


def test_the_supervisors_router_matches_the_members_the_plan_named() -> None:
    registry = build_registry()
    run = team("delegated", registry).run(TASK)
    assert [item.member for item in run.members] == ["one", "two"]


def test_a_plan_naming_nobody_delegates_to_nobody_rather_than_to_everybody() -> None:
    """Part 12's rule: a partial answer must be visible, not a confident wrong one.

    Falling back to "everybody" would turn a routing failure into a pipeline and
    hide it in the cost column.
    """
    registry = build_registry()
    silent = dict(BEHAVIOUR, plan="I will handle this myself")
    arm = Delegated(
        members=members(registry),
        registry=registry,
        supervisor=supervisor(registry),
        limits=Limits(max_steps=4),
        scripts=scripts(silent),
    )
    run = arm.run(TASK)
    assert run.delegations == ()
    assert run.members == ()


def test_max_delegations_truncates_the_list_rather_than_bounding_the_work() -> None:
    registry = build_registry()
    arm = team("delegated", registry, max_delegations=1)
    run = arm.run(TASK)
    assert [item.member for item in run.members] == ["one"]


def test_a_blackboard_member_never_reads_its_own_postings() -> None:
    registry = build_registry()
    arm = Blackboard(
        members=members(registry),
        registry=registry,
        limits=Limits(max_steps=4),
        scripts=scripts(),
        rounds=2,
    )
    run = arm.run(TASK)
    for crossing in run.delegations:
        assert all(not fact.startswith(f"{crossing.member}:") for fact in crossing.sent.context)


def test_a_read_scope_naming_a_stranger_is_an_error() -> None:
    registry = build_registry()
    with pytest.raises(ConfigError, match="not a member"):
        Blackboard(members=members(registry), registry=registry, reads={"one": ("nobody",)})


# --- the fixture must respect the mechanism -----------------------------------


def test_a_specialist_whose_packet_lost_the_fact_it_needs_says_so() -> None:
    """The finding with a mechanism rather than a bill.

    A join's second hop needs the name the first hop found. ``prose`` has no
    slot for ``context``, so the second specialist is asked for a lead time and
    never told whose -- and answers accordingly.
    """
    registry = build_registry()
    kept = team("delegated", registry, dialect="labelled").run(TASK)
    lost = team("delegated", registry, dialect="prose").run(TASK)

    assert GoldVerifier().check(TASK, kept.answer).passed
    assert not GoldVerifier().check(TASK, lost.answer).passed
    assert "was not told" in lost.answer


def test_script_for_without_a_packet_skips_the_check() -> None:
    """Right for solo, and for pricing a shape before any packet exists."""
    turns = script_for(BEHAVIOUR, member="two", packet=None)
    assert len(turns) == 2  # one call, one answer


def test_a_blocked_specialist_makes_no_tool_calls() -> None:
    """A worker that does not know what to look up does not look it up."""
    empty = Packet(role="two", objective="Find the lead time.")
    turns = script_for(BEHAVIOUR, member="two", packet=empty)
    assert len(turns) == 1
    assert isinstance(turns[0], Action)
    assert turns[0].kind == "answer"


def test_the_supervisor_gets_the_plan_and_no_tools() -> None:
    turns = script_for(BEHAVIOUR, member="supervisor")
    assert len(turns) == 1
    assert isinstance(turns[0], Action)
    assert turns[0].answer == "one then two"


# --- the arithmetic -----------------------------------------------------------


@pytest.mark.parametrize("kind", ["pipeline", "delegated", "blackboard"])
def test_the_closed_form_agrees_with_the_measurement(kind: str) -> None:
    """A formula that disagrees with the measurement means one of them is wrong.

    Neither is allowed to be quoted alone, which is why this is a test rather
    than a sentence in the chapter.
    """
    registry = build_registry()
    arm = team(kind, registry)
    run = arm.run(TASK)
    shape = team_shape(arm, delegations=len(run.delegations))
    assert shape.floor <= run.calls <= shape.calls


def test_solos_closed_form_agrees_too() -> None:
    arm = solo(build_registry())
    run = arm.run(TASK)
    shape = team_shape(arm)
    assert shape.floor <= run.calls <= shape.calls
    assert shape.prefixes == 1


def test_only_the_delegated_shape_has_its_budget_set_by_the_model() -> None:
    """Part 14's Plan-and-Solve finding, one level up."""
    registry = build_registry()
    chosen = {
        name: team_shape(team(name, registry)).chosen_by
        for name in ("pipeline", "delegated", "blackboard")
    }
    chosen["solo"] = team_shape(solo(registry)).chosen_by
    assert chosen == {
        "solo": "you",
        "pipeline": "you",
        "blackboard": "you",
        "delegated": "the model",
    }


def test_the_prefix_count_is_one_for_solo_and_more_for_every_team() -> None:
    registry = build_registry()
    assert team_shape(solo(registry)).prefixes == 1
    for name in ("pipeline", "delegated", "blackboard"):
        assert team_shape(team(name, registry)).prefixes > 1


def test_a_blackboards_prompt_order_is_quadratic_in_the_participants() -> None:
    """Part 14 measured this for a shared-board debate; it is the same arithmetic."""
    assert team_shape(team("blackboard", build_registry())).prompt_order == "O(r*p^2)"


def test_an_unknown_topology_has_no_cost_shape_written_down() -> None:
    with pytest.raises(ConfigError, match="no cost shape"):
        team_shape(object())  # type: ignore[arg-type]


def test_solos_context_tax_is_zero_by_construction() -> None:
    """Not because the measurement was skipped: the boundaries do not exist."""
    tax = context_tax(solo(build_registry()).run(TASK))
    assert (tax.prefix, tax.restated, tax.reports, tax.interpretation) == (0, 0, 0, 0)
    assert tax.total == 0


@pytest.mark.parametrize("kind", ["pipeline", "delegated", "blackboard"])
def test_every_team_pays_a_tax_solo_does_not(kind: str) -> None:
    tax = context_tax(team(kind, build_registry()).run(TASK))
    assert tax.prefix > 0
    assert tax.reports > 0
    assert tax.total == tax.prefix + tax.restated + tax.reports + tax.interpretation


def test_prose_back_from_a_worker_is_charged_as_an_interpretation_call() -> None:
    """The cost bryanyzhu names and nobody in the pool counts."""
    run = team("pipeline", build_registry()).run(TASK)
    assert run.interpretation_calls == len(run.delegations)
    assert context_tax(run).interpretation > 0


def test_a_teams_calls_include_the_interpretation_calls() -> None:
    run = team("pipeline", build_registry()).run(TASK)
    steps = sum(len(member.run.steps) for member in run.members)
    assert run.calls == steps + run.interpretation_calls


# --- the record ---------------------------------------------------------------


def test_visibility_computes_the_roll_up_rather_than_asserting_it() -> None:
    run = team("delegated", build_registry()).run(TASK)
    seen = visibility(run)
    assert set(seen.rolled_up) == set(RECORD_FIELDS)
    assert seen.opaque == ()
    assert set(seen.per_member) == {"boss", "one", "two"}


def test_the_roll_up_totals_match_the_members() -> None:
    run = team("pipeline", build_registry()).run(TASK)
    assert run.tool_calls == sum(item.run.tool_calls for item in run.members)
    assert run.tool_errors == sum(item.run.tool_errors for item in run.members)
    assert run.usage.total_tokens == sum(item.run.usage.total_tokens for item in run.members)


def test_stuck_member_names_a_member_rather_than_returning_a_total() -> None:
    """The question Part 17 proved no third-party runtime can answer."""
    registry = build_registry()
    call = {"by": "one", "tool": "alpha", "arguments": {"value": "SKU-1"}, "thought": "again"}
    looping = dict(BEHAVIOUR, calls=[call, dict(call), dict(call)], needs={}, plan="one only")
    arm = Delegated(
        members=members(registry),
        registry=registry,
        supervisor=supervisor(registry),
        limits=Limits(max_steps=6),
        scripts=scripts(looping),
    )
    run = arm.run(TASK)
    hit = stuck_member(run, RepeatDetector(threshold=2, window=6))
    assert hit is not None
    assert hit[0] == "one"
    assert run.repeats >= 2


def test_stuck_member_returns_none_when_nothing_fires() -> None:
    run = team("pipeline", build_registry()).run(TASK)
    assert stuck_member(run, RepeatDetector(threshold=2, window=6)) is None


def test_two_identical_members_share_one_cache_prefix() -> None:
    """Distinct by fingerprint, not by member: the cache key is the fingerprint."""
    registry = build_registry()
    twins = tuple(
        replace(member, name=name, system="identical", loop=member.loop)
        for name, member in zip(("one", "two"), members(registry), strict=True)
    )
    run = Pipeline(
        members=twins, registry=registry, limits=Limits(max_steps=4), scripts=scripts()
    ).run(TASK)
    assert run.prefixes <= len(run.members)
    assert "distinct prefix" in prefix_report(run)


def test_classify_reports_gives_one_verdict_per_delegation() -> None:
    run = team("pipeline", build_registry()).run(TASK)
    verdicts = classify_reports(run)
    assert set(verdicts) == {item.member for item in run.delegations}
    assert set(verdicts.values()) <= {"ok", "recoverable", "permanent", "unknown"}


# --- the ledger ---------------------------------------------------------------


def ledger_of(registry: ToolRegistry) -> TeamLedger:
    verifier = GoldVerifier()
    rows = []
    for name, arm in (
        ("solo", solo(registry)),
        ("pipeline", team("pipeline", registry)),
        ("delegated", team("delegated", registry)),
    ):
        run = arm.run(TASK)
        rows.append(replace(run.row(TASK, verifier.check(TASK, run.answer)), topology=name))
    return TeamLedger(tuple(rows))


def test_the_ledger_carries_tools_and_bound_as_columns() -> None:
    ledger = ledger_of(build_registry())
    for row in ledger.rows:
        assert row.tools == ("alpha", "beta")
    assert {row.bound for row in ledger.rows} == {"per-team", "per-member"}


def test_comparable_refuses_a_comparison_across_different_bounds() -> None:
    """ "The same bound" is ambiguous for a team, and the ambiguous reading flatters it."""
    ledger = ledger_of(build_registry())
    caveat = ledger.comparable("solo", "pipeline")
    assert "per-member" in caveat
    assert "budget" in caveat


def test_comparable_refuses_a_comparison_across_different_tool_sets() -> None:
    rows = (
        TeamRow(topology="solo", task_id="t1", tools=("alpha", "beta"), bound="per-team"),
        TeamRow(topology="thin", task_id="t1", tools=("alpha",), bound="per-team"),
    )
    assert "not two arms of one experiment" in TeamLedger(rows).comparable("solo", "thin")


def test_comparable_is_empty_when_the_arms_really_do_match() -> None:
    rows = (
        TeamRow(topology="a", task_id="t1", tools=("alpha",), bound="per-team"),
        TeamRow(topology="b", task_id="t1", tools=("alpha",), bound="per-team"),
    )
    assert TeamLedger(rows).comparable("a", "b") == ""


def test_compare_topologies_returns_an_interval_not_two_rates() -> None:
    """Part 07's rule: a difference without an interval is not a result."""
    ledger = ledger_of(build_registry())
    result = compare_topologies(ledger, "solo", "pipeline")
    assert result.low <= result.delta <= result.high


def test_compare_topologies_refuses_arms_that_ran_different_tasks() -> None:
    rows = (
        TeamRow(topology="a", task_id="t1"),
        TeamRow(topology="b", task_id="t1"),
        TeamRow(topology="b", task_id="t2"),
    )
    with pytest.raises(ConfigError, match="same tasks"):
        compare_topologies(TeamLedger(rows), "a", "b")


def test_earns_its_keep_attaches_the_caveat_rather_than_dropping_it() -> None:
    """A multiple quoted without it is the number that makes the supervisor look good."""
    verdict = earns_its_keep(ledger_of(build_registry()), "solo", "pipeline")
    assert "x the tokens" in verdict
    assert "caveat:" in verdict


def test_earns_its_keep_omits_a_cost_multiple_when_nothing_was_billed() -> None:
    """The offline path prices every call at zero; `inf` is not a finding."""
    verdict = earns_its_keep(ledger_of(build_registry()), "solo", "pipeline")
    assert "inf" not in verdict


def test_the_ledger_table_names_the_bound_in_every_row() -> None:
    table = ledger_of(build_registry()).table()
    assert "bound" in table
    assert "per-team" in table
    assert "per-member" in table


def test_the_router_matches_a_member_name_on_token_boundaries() -> None:
    """`fsllm.rag.fact_in`'s rule at the routing boundary.

    A specialist named ``one`` is inside "done" and "phone", so a plain ``in``
    would route a delegation on the supervisor's choice of adverb.
    """
    registry = build_registry()
    sneaky = dict(BEHAVIOUR, plan="I have done this on the phone already")
    arm = Delegated(
        members=members(registry),
        registry=registry,
        supervisor=supervisor(registry),
        limits=Limits(max_steps=4),
        scripts=scripts(sneaky),
    )
    assert arm.run(TASK).delegations == ()
