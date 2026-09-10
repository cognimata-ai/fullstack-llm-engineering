"""Part 15's caps: consulted before the spend, and audited for whether they fire."""

from __future__ import annotations

import pytest
from pydantic import BaseModel, Field

from fsllm.agent import Intervention, Limits, RunState, ToolLoop, ToolRegistry, ToolResult, replay
from fsllm.errors import ConfigError
from fsllm.govern import (
    Admission,
    DetectorCap,
    FaultCap,
    Governor,
    GraceCall,
    Guard,
    Profile,
    RequestCap,
    SpendCap,
    StepCap,
    TokenCap,
    Trace,
    VelocityCap,
    attribution,
    classify_fault,
    faults,
    relax,
    simulate,
)
from fsllm.react import Action
from fsllm.stuck import RepeatDetector

PRICES = {"SKU-0907": 9.99}


class LookupArgs(BaseModel):
    sku: str = Field(description="The SKU, e.g. SKU-0907.")


def registry(*, broken: bool = False) -> ToolRegistry:
    reg = ToolRegistry()
    reg.add("lookup", "Price one SKU.", LookupArgs, lambda args: str(PRICES[args.sku]))
    if broken:

        def fails(args: LookupArgs) -> str:
            raise RuntimeError("SUPPLIER_API_KEY is not configured")

        reg.add("quote", "Quote one SKU.", LookupArgs, fails)
    return reg


ROLE = "You are a catalogue assistant."


def fail(error: str, name: str = "quote") -> ToolResult:
    return ToolResult(name=name, content="{}", ok=False, error=error)


# --- classifying a fault --------------------------------------------------------


def test_a_successful_call_is_not_a_fault() -> None:
    assert classify_fault(ToolResult(name="lookup", content="9.99")) == "ok"


def test_a_timeout_is_transient() -> None:
    assert classify_fault(fail("TimeoutError")) == "transient"


def test_a_schema_violation_is_permanent() -> None:
    assert classify_fault(fail("invalid arguments")) == "permanent"


def test_an_unknown_tool_is_permanent() -> None:
    assert classify_fault(fail("unknown tool")) == "permanent"


def test_undecodable_arguments_are_permanent() -> None:
    assert classify_fault(fail("undecodable arguments")) == "permanent"


def test_an_unrecognised_failure_is_not_retried() -> None:
    """The same rule ``fsllm.retry`` keeps: classify, or do not retry."""
    assert classify_fault(fail("SomethingNobodyAnticipated")) == "permanent"


def test_the_registry_fills_the_field_the_classifier_reads() -> None:
    from fsllm.types import ToolCall

    result = registry().run(ToolCall(id="1", name="nope", arguments={}))
    assert classify_fault(result) == "permanent"


def test_faults_breaks_out_what_one_counter_collapses() -> None:
    seen = faults([fail("TimeoutError"), fail("invalid arguments"), ToolResult(name="ok")])
    assert seen["transient"] == 1 and seen["permanent"] == 1 and seen["ok"] == 1


# --- the caps -------------------------------------------------------------------


def test_a_step_cap_refuses_at_the_ceiling() -> None:
    assert StepCap(4).check(Trace(state=RunState(steps=4))) is not None
    assert StepCap(4).check(Trace(state=RunState(steps=3))) is None


def test_a_token_cap_prices_the_pending_step() -> None:
    """The half ``rohitg00`` leaves out: the step that breaches has not run yet."""
    cap = TokenCap(1_000)
    assert cap.check(Trace(state=RunState(tokens=900), next_tokens=50)) is None
    assert cap.check(Trace(state=RunState(tokens=900), next_tokens=200)) is not None


def test_a_spend_cap_prices_the_pending_step() -> None:
    cap = SpendCap(0.50)
    assert cap.check(Trace(state=RunState(cost_usd=0.49), next_usd=0.005)) is None
    assert cap.check(Trace(state=RunState(cost_usd=0.49), next_usd=0.05)) is not None


def test_a_request_cap_is_about_one_step_not_the_run() -> None:
    cap = RequestCap(4_000)
    assert cap.check(Trace(state=RunState(tokens=1_000_000), next_tokens=100)) is None
    assert cap.check(Trace(next_tokens=8_000)) is not None


def test_a_permanent_fault_gets_no_attempts() -> None:
    assert FaultCap().check(Trace(results=(fail("invalid arguments"),))) is not None


def test_three_transient_faults_are_tolerated() -> None:
    cap = FaultCap()
    assert cap.check(Trace(results=(fail("TimeoutError"),) * 3)) is None
    assert cap.check(Trace(results=(fail("TimeoutError"),) * 4)) is not None


def test_the_fault_cap_separates_what_max_tool_errors_merges() -> None:
    """Part 13's counter gives both classes the same three attempts."""
    permanent = Trace(results=(fail("unknown tool"),) * 2)
    transient = Trace(results=(fail("TimeoutError"),) * 2)
    assert FaultCap().check(permanent) is not None
    assert FaultCap().check(transient) is None
    assert Limits().exceeded(RunState(tool_errors=2)) is None  # blind to the difference


def test_a_velocity_cap_measures_a_rate_not_a_distance() -> None:
    trace = Trace(
        state=RunState(cost_usd=1.0),
        spend=((0.0, 0.0), (1.0, 0.5), (2.0, 1.0)),
        at_minute=2.0,
        next_usd=0.0,
    )
    assert VelocityCap(0.4).check(trace) is not None
    assert VelocityCap(0.6).check(trace) is None


def test_velocity_divides_by_elapsed_time_not_the_nominal_window() -> None:
    """Otherwise a run two minutes into a ten-minute window is under-reported."""
    trace = Trace(state=RunState(cost_usd=2.0), spend=((0.0, 0.0), (2.0, 2.0)), at_minute=2.0)
    cap = VelocityCap(0.5, window_min=10.0)
    assert cap.rate(trace) == pytest.approx(1.0)
    assert cap.check(trace) is not None


def test_velocity_with_no_history_is_zero() -> None:
    assert VelocityCap(0.5).rate(Trace()) == 0.0


def test_a_velocity_cap_needs_a_positive_rate() -> None:
    with pytest.raises(ConfigError):
        VelocityCap(0.0)


def test_a_detector_wears_a_caps_interface() -> None:
    cap = DetectorCap(RepeatDetector())
    stuck = Trace(results=(ToolResult(name="s", content="x"),) * 3)
    assert cap.check(stuck) is not None
    assert cap.stop == "stuck"


# --- the stack ------------------------------------------------------------------


def test_a_governor_with_no_caps_is_refused() -> None:
    with pytest.raises(ConfigError, match="admits everything"):
        Governor(())


def test_two_caps_cannot_share_a_name() -> None:
    with pytest.raises(ConfigError, match="share a name"):
        Governor((StepCap(4), StepCap(4)))


def test_admission_names_the_cap_that_refused() -> None:
    gov = Governor((StepCap(2), SpendCap(1.0)))
    verdict = gov.admit(Trace(state=RunState(steps=2)))
    assert not verdict.allowed and verdict.cap == "steps<2" and verdict.stop == "step_limit"


def test_the_first_cap_in_the_stack_wins() -> None:
    gov = Governor((StepCap(2), SpendCap(0.01)))
    trace = Trace(state=RunState(steps=2, cost_usd=1.0))
    assert gov.admit(trace).cap == "steps<2"
    assert Governor((SpendCap(0.01), StepCap(2))).admit(trace).cap == "spend<$0.01"


def test_an_allowed_admission_names_nothing() -> None:
    assert Governor((StepCap(4),)).admit(Trace()) == Admission(True)


def test_verdicts_reports_every_cap_not_just_the_first() -> None:
    gov = Governor((StepCap(2), SpendCap(0.01)))
    rows = gov.verdicts(Trace(state=RunState(steps=2, cost_usd=1.0)))
    assert [name for name, reason in rows if reason is not None] == ["steps<2", "spend<$0.01"]


def test_relax_changes_one_cap_and_leaves_the_rest() -> None:
    gov = Governor((StepCap(2), SpendCap(1.0)))
    wider = relax(gov, "steps<2", max_steps=99)
    assert [cap.name for cap in wider.caps] == ["steps<99", "spend<$1"]


def test_relaxing_a_cap_that_is_not_there_raises() -> None:
    with pytest.raises(ConfigError, match="no cap named"):
        relax(Governor((StepCap(2),)), "spend<$1", max_usd=2.0)


# --- attribution ------------------------------------------------------------------


def test_a_cap_that_never_fires_reports_zero() -> None:
    gov = Governor((StepCap(2), SpendCap(1_000.0)))
    traces = [Trace(state=RunState(steps=index)) for index in range(4)]
    rows = attribution(gov, traces)
    assert rows[0].fired == 2 and rows[1].fired == 0
    assert "never fires" in rows[1].summarise()


def test_marginal_counts_only_what_no_other_cap_caught() -> None:
    gov = Governor((StepCap(2), TokenCap(10)))
    both = Trace(state=RunState(steps=5, tokens=100))
    only_steps = Trace(state=RunState(steps=5, tokens=0))
    rows = attribution(gov, [both, only_steps])
    assert rows[0].fired == 2 and rows[0].marginal == 1
    assert rows[1].fired == 1 and rows[1].marginal == 0


def test_a_cap_with_no_marginal_value_says_so() -> None:
    gov = Governor((StepCap(2), TokenCap(10)))
    rows = attribution(gov, [Trace(state=RunState(steps=5, tokens=100))])
    assert "no marginal value" in rows[1].summarise()


def test_first_follows_the_stack_order_and_fired_does_not() -> None:
    gov = Governor((StepCap(2), TokenCap(10)))
    trace = Trace(state=RunState(steps=5, tokens=100))
    rows = attribution(gov, [trace])
    assert rows[0].first == 1 and rows[1].first == 0
    assert rows[0].fired == 1 and rows[1].fired == 1


# --- the runaway, reproduced --------------------------------------------------------

ROHIT = Governor(
    (
        RequestCap(10_000),
        StepCap(200),
        SpendCap(50.0),
        VelocityCap(5.0, 10.0),
        SpendCap(500.0),
    )
)
"""``rohitg00``'s five-layer stack, one cap at a time, on its own profile."""


def test_the_runaway_is_bounded_by_the_plainest_cap_in_the_stack() -> None:
    run = simulate(Profile(), ROHIT)
    assert run.stopped_by == "steps<200"


def test_four_of_the_five_layers_never_fire_once() -> None:
    """The finding. Three of them are the layers the source's headline is about."""
    run = simulate(Profile(), ROHIT)
    silent = [row.name for row in attribution(ROHIT, run.traces) if row.fired == 0]
    assert silent == ["request<10000", "spend<$50", "velocity<$5/min", "spend<$500"]


def test_the_monthly_cap_alone_never_fires_and_the_run_hits_the_horizon() -> None:
    """The source prints ``stopped_by=ran out of simulated turns`` and calls it a cap."""
    run = simulate(Profile(), Governor((SpendCap(500.0),)))
    assert run.stopped_by == "horizon"
    assert not run.bounded


def test_the_step_cap_alone_produces_the_identical_run() -> None:
    """Rows one and three of the source's table are the same run."""
    layered = simulate(Profile(), ROHIT)
    alone = simulate(Profile(), Governor((StepCap(200),)))
    assert (layered.turns, layered.tokens, layered.usd) == (alone.turns, alone.tokens, alone.usd)


def test_a_request_cap_set_below_the_runaway_turn_catches_it_at_the_turn_it_starts() -> None:
    run = simulate(Profile(), Governor((RequestCap(4_000), StepCap(200))))
    assert run.turns == Profile().loop_at
    assert run.usd < simulate(Profile(), Governor((StepCap(200),))).usd / 10


def test_a_rate_cap_between_the_two_rates_catches_the_loop_and_not_the_traffic() -> None:
    """What a velocity limit is *for*, at a setting that can actually fire."""
    profile = Profile()
    caught = simulate(profile, Governor((StepCap(2_000), VelocityCap(0.03, 10.0))))
    assert caught.stopped_by == "velocity<$0.03/min"
    assert profile.loop_at < caught.turns < 100


def test_the_horizon_is_not_a_cap_and_reports_itself_as_itself() -> None:
    run = simulate(Profile(horizon=5), Governor((StepCap(1_000),)))
    assert run.stopped_by == "horizon" and run.turns == 5


def test_the_simulation_reports_what_was_spent_not_what_a_cap_clipped() -> None:
    """``rohitg00`` clips ``tok`` before adding it, so its ledger under-reports."""
    profile = Profile(horizon=40)
    run = simulate(profile, Governor((StepCap(1_000),)))
    expected = profile.normal_tokens * profile.loop_at + profile.loop_tokens * (
        40 - profile.loop_at
    )
    assert run.tokens == expected


# --- wiring it into a loop ------------------------------------------------------------


def loop(**kwargs: object) -> ToolLoop:
    return ToolLoop(system=ROLE, registry=registry(broken=True), **kwargs)  # type: ignore[arg-type]


STUCK = [Action.call("quote", {"sku": "SKU-0907"}, thought="Try again.") for _ in range(8)]


def test_without_a_supervisor_the_loop_behaves_exactly_as_part_13_left_it() -> None:
    run = replay(loop(limits=Limits(max_steps=6, max_tool_errors=99)), "?", STUCK)
    assert run.stop == "step_limit" and run.interventions == ()


def test_a_fault_cap_ends_the_run_where_part_13_would_have_kept_paying() -> None:
    guard = Guard(Governor((FaultCap(),)))
    run = replay(loop(limits=Limits(max_steps=6, max_tool_errors=99), supervisor=guard), "?", STUCK)
    assert run.stop == "tool_errors"
    assert len(run.steps) < 6


def test_a_detector_cap_ends_a_run_and_names_itself() -> None:
    guard = Guard(Governor((DetectorCap(RepeatDetector()),)))
    run = replay(loop(limits=Limits(max_steps=8, max_tool_errors=99), supervisor=guard), "?", STUCK)
    assert run.stop == "stuck"
    assert "repeat" in run.detail


def test_the_run_keeps_every_step_that_proves_it_was_stuck() -> None:
    guard = Guard(Governor((DetectorCap(RepeatDetector()),)))
    run = replay(loop(limits=Limits(max_steps=8, max_tool_errors=99), supervisor=guard), "?", STUCK)
    assert len(run.steps) == 3
    assert run.tool_calls == 3


def test_the_intervention_is_on_the_record() -> None:
    guard = Guard(Governor((DetectorCap(RepeatDetector()),)))
    run = replay(loop(limits=Limits(max_steps=8, max_tool_errors=99), supervisor=guard), "?", STUCK)
    assert len(run.interventions) == 1 and run.interventions[0].stop == "stuck"


BUSY = [Action.call("lookup", {"sku": "SKU-0907"}, thought="Look.") for _ in range(3)]
"""Three useful steps against a cap of three: the run that has evidence and no
answer, which is the one a grace call is for."""


def test_a_grace_call_turns_a_bounded_run_into_an_answered_one() -> None:
    """One more call, spent asking for an answer. Nobody in the pool implements it."""
    plain = Guard(Governor((StepCap(3),)))
    graced = Guard(Governor((StepCap(3),)), grace=GraceCall())
    without = replay(loop(limits=Limits(max_steps=9), supervisor=plain), "?", BUSY)
    with_grace = replay(loop(limits=Limits(max_steps=9), supervisor=graced), "?", BUSY)
    assert without.stop == "step_limit" and not without.answer
    assert with_grace.stop == "answer" and with_grace.answer


def test_the_grace_call_costs_exactly_one_extra_step() -> None:
    plain = Guard(Governor((StepCap(3),)))
    graced = Guard(Governor((StepCap(3),)), grace=GraceCall())
    without = replay(loop(limits=Limits(max_steps=9), supervisor=plain), "?", BUSY)
    with_grace = replay(loop(limits=Limits(max_steps=9), supervisor=graced), "?", BUSY)
    assert len(with_grace.steps) == len(without.steps) + 1


def test_a_model_that_ignores_the_nudge_is_stopped_anyway() -> None:
    """The grace call is one call, not a reprieve."""
    graced = Guard(Governor((StepCap(3),)), grace=GraceCall())
    ignoring = [Action.call("lookup", {"sku": "SKU-0907"}, thought="Look.") for _ in range(8)]
    run = replay(loop(limits=Limits(max_steps=9), supervisor=graced), "?", ignoring)
    assert run.stop == "step_limit" and len(run.steps) == 4


def test_the_grace_call_fires_once() -> None:
    grace = GraceCall()
    first = grace.nudge_for(Admission(False, "steps<3", "x", "step_limit"))
    second = grace.nudge_for(Admission(False, "steps<3", "x", "step_limit"))
    assert first is not None and second is None


def test_a_broken_tool_gets_no_grace_call() -> None:
    """Nothing to summarise: the run's tools never worked."""
    grace = GraceCall()
    assert grace.nudge_for(Admission(False, "faults", "x", "tool_errors")) is None


def test_the_nudge_reaches_the_conversation() -> None:
    graced = Guard(Governor((StepCap(3),)), grace=GraceCall())
    run = replay(loop(limits=Limits(max_steps=9), supervisor=graced), "?", BUSY)
    assert any("out of budget" in str(message.content) for message in run.messages)


def test_a_supervisor_never_overrides_an_answer() -> None:
    guard = Guard(Governor((DetectorCap(RepeatDetector()),)))
    script = [
        Action.call("lookup", {"sku": "SKU-0907"}, thought="Look."),
        Action.answer_with("9.99", thought="Done."),
    ]
    run = replay(loop(supervisor=guard), "?", script)
    assert run.stop == "answer" and run.interventions == ()


def test_the_guard_keeps_what_fired() -> None:
    guard = Guard(Governor((FaultCap(),)))
    replay(loop(limits=Limits(max_steps=6, max_tool_errors=99), supervisor=guard), "?", STUCK)
    assert guard.fired() and "permanent" in guard.fired()[0]


def test_an_intervention_with_neither_stop_nor_nudge_changes_nothing() -> None:
    class Quiet:
        def review(self, state: RunState, results: object) -> Intervention | None:
            return None

    run = replay(loop(limits=Limits(max_steps=3), supervisor=Quiet()), "?", STUCK)
    assert run.stop == "step_limit" and run.interventions == ()


def test_a_guard_is_per_run_state_and_says_so() -> None:
    """A second run on the same guard silently gets no grace call."""
    guard = Guard(Governor((StepCap(3),)), grace=GraceCall())
    first = replay(loop(limits=Limits(max_steps=9), supervisor=guard), "?", BUSY)
    second = replay(loop(limits=Limits(max_steps=9), supervisor=guard), "?", BUSY)
    assert first.stop == "answer"
    assert second.stop == "step_limit"


def test_reset_makes_a_guard_reusable() -> None:
    guard = Guard(Governor((StepCap(3),)), grace=GraceCall())
    replay(loop(limits=Limits(max_steps=9), supervisor=guard), "?", BUSY)
    guard.reset()
    assert guard.record == []
    again = replay(loop(limits=Limits(max_steps=9), supervisor=guard), "?", BUSY)
    assert again.stop == "answer"
