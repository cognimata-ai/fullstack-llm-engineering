"""The four patterns: what they cost, what they keep, and what they can be told."""

from __future__ import annotations

import itertools
import pathlib

import pytest

from fsllm.agent import Limits, ToolLoop, ToolRegistry
from fsllm.bench import (
    GoldVerifier,
    Ledger,
    NoVerifier,
    Task,
    TestVerifier,
    load_behaviours,
    load_tasks,
)
from fsllm.errors import ConfigError
from fsllm.patterns import (
    Debate,
    Direct,
    Divergence,
    NeverStop,
    Plan,
    PlanAndSolve,
    ReActPattern,
    Reflect,
    SentinelStop,
    VerifierStop,
    changed_minds,
    contributions,
    cost_shape,
    followed,
    measure,
    parse_plan,
    reading,
    script_for,
    with_script,
)
from fsllm.providers.fake import FakeProvider
from fsllm.tools import ToolSpec
from fsllm.types import ToolCall

DOUBLE = Task(
    id="double",
    kind="code",
    question="Write double(n).",
    entry="double",
    tests=(((3,), 6), ((0,), 0), ((-4,), -8), ((7,), 14)),
    layer="authored",
)
GOOD = "def double(n):\n    return n * 2"
HALF = "def double(n):\n    return n + n if n > 0 else 0"
WORSE = "def double(n):\n    return 6"

TRAJECTORY = {
    "direct": HALF,
    "candidates": [
        {"answer": HALF, "critique": "It is wrong below zero."},
        {"answer": GOOD, "critique": "That is right. No need for improvement."},
        {"answer": WORSE, "critique": "You have hard-coded the answer."},
    ],
    "plan": ["work out what doubling is", "write it"],
    "steps": ["multiply by two", GOOD],
    "positions": {"a": ["times two", "times two"], "b": ["plus two", "times two"]},
    "judged": GOOD,
    "final": GOOD,
    "actions": [],
}


def _registry() -> ToolRegistry:
    """Two tools that need no corpus, so a pattern test needs no fixtures."""
    from pydantic import BaseModel, Field

    class LookupArgs(BaseModel):
        sku: str = Field(description="A stock code.")

    class CalcArgs(BaseModel):
        expression: str = Field(description="Arithmetic.")

    registry = ToolRegistry()
    registry.add("lookup", "Read a catalogue row.", LookupArgs, lambda a: "89.99")
    registry.add("calculate", "Evaluate arithmetic.", CalcArgs, lambda a: "179.98")
    return registry


# --- the plan ------------------------------------------------------------------


def test_a_fenced_python_list_is_the_happy_path() -> None:
    plan = parse_plan('```python\n["look it up", "add tax"]\n```')
    assert plan.steps == ("look it up", "add tax")


def test_a_bare_list_is_read_too() -> None:
    assert parse_plan('Here is the plan: ["one", "two"]').steps == ("one", "two")


def test_a_numbered_list_is_read_when_there_is_no_literal() -> None:
    """The pool's extractor returns [] here and the agent terminates."""
    plan = parse_plan("1. look up the price\n2. multiply by two\n")
    assert plan.steps == ("look up the price", "multiply by two")


def test_a_reply_with_no_plan_in_it_parses_to_nothing_rather_than_raising() -> None:
    plan = parse_plan("I am not sure how to break this down.")
    assert plan.steps == ()
    assert plan.raw


def test_a_non_string_literal_is_not_a_plan() -> None:
    assert parse_plan("```python\n[1, 2, 3]\n```").steps == ()


def test_tools_named_matches_on_token_boundaries() -> None:
    plan = Plan(("check the pricing page", "lookup the code"))
    assert plan.tools_named(["lookup", "price"]) == ("lookup",)


# --- divergence ----------------------------------------------------------------


def test_a_run_that_did_what_it_said_scores_zero() -> None:
    plan = Plan(("lookup the sku", "calculate the total"))
    divergence = followed(plan, ["lookup", "calculate"], known=["lookup", "calculate", "search"])
    assert divergence.rate == 0.0
    assert divergence.skipped == () and divergence.unplanned == ()


def test_order_counts_so_a_set_comparison_would_be_wrong() -> None:
    plan = Plan(("lookup the sku", "calculate the total"))
    divergence = followed(plan, ["calculate", "lookup"], known=["lookup", "calculate"])
    assert divergence.rate > 0.0


def test_skipped_and_unplanned_are_separate_columns() -> None:
    plan = Plan(("search the articles", "calculate it"))
    divergence = followed(plan, ["lookup", "calculate"], known=["lookup", "calculate", "search"])
    assert divergence.skipped == ("search",)
    assert divergence.unplanned == ("lookup",)


def test_an_empty_plan_and_an_empty_trace_do_not_produce_a_perfect_score() -> None:
    """A metric has a domain of validity; zero over nothing is not a measurement."""
    divergence = followed(Plan(("think about it",)), [], known=["lookup"])
    assert divergence.rate == 0.0
    assert not divergence.applicable


def test_reading_separates_a_wrong_plan_from_an_ignored_one() -> None:
    exact = Divergence(planned=("lookup",), actual=("lookup",), rate=0.0)
    off = Divergence(planned=("search",), actual=("lookup",), rate=1.0)
    assert "the plan was right" in reading(exact, passed=True)
    assert "the plan was wrong" in reading(exact, passed=False)
    assert "bought nothing" in reading(off, passed=True)
    assert reading(off, passed=False) == "ignored the plan and was wrong"


# --- the cost arithmetic --------------------------------------------------------


def test_every_pattern_has_a_closed_form() -> None:
    registry = _registry()
    shapes = {
        "direct": cost_shape(Direct()),
        "reflect": cost_shape(Reflect(rounds=3)),
        "plan": cost_shape(PlanAndSolve(max_steps=8), plan_steps=4),
        "debate": cost_shape(Debate(participants=("a", "b", "c"), rounds=2)),
        "react": cost_shape(
            ReActPattern(loop=ToolLoop(system="s", registry=registry, limits=Limits(max_steps=6)))
        ),
    }
    assert shapes["direct"].calls == 1
    assert shapes["reflect"].calls == 7  # 1 + 2k
    assert shapes["plan"].calls == 5  # 1 + len(plan)
    assert shapes["debate"].calls == 7  # r*p + one judge
    assert shapes["react"].calls == 6


def test_only_plan_and_solve_hands_the_budget_to_the_model() -> None:
    chosen = {
        cost_shape(Direct()).chosen_by,
        cost_shape(Reflect()).chosen_by,
        cost_shape(Debate()).chosen_by,
    }
    assert chosen == {"you"}
    assert cost_shape(PlanAndSolve()).chosen_by == "the model"


def test_a_shared_debate_is_quadratic_in_participants_and_a_pipeline_is_not() -> None:
    assert cost_shape(Debate(share=True)).prompt_order == "O(r*p^2)"
    assert cost_shape(Debate(share=False)).prompt_order == "O(r*p)"


def test_a_majority_debate_saves_the_judge_call() -> None:
    voters = ("a", "b", "c")
    assert cost_shape(Debate(participants=voters, rounds=2, majority=True)).calls == 6
    assert cost_shape(Debate(participants=voters, rounds=2, majority=False)).calls == 7


@pytest.mark.parametrize(
    "pattern_name",
    ["direct", "reflect", "plan-and-solve", "debate"],
)
def test_the_measured_call_count_falls_inside_the_closed_form(pattern_name: str) -> None:
    """A formula that disagrees with the measurement means one of them is wrong."""
    patterns = {
        "direct": Direct(),
        "reflect": Reflect(rounds=2, stop=NeverStop()),
        "plan-and-solve": PlanAndSolve(max_steps=8),
        "debate": Debate(participants=("a", "b"), rounds=2),
    }
    pattern = patterns[pattern_name]
    run = with_script(pattern, TRAJECTORY).run(DOUBLE, verifier=TestVerifier())
    shape = cost_shape(pattern, plan_steps=len(TRAJECTORY["plan"]))
    assert shape.floor <= run.calls <= shape.calls


def test_an_unpriceable_pattern_raises_rather_than_guessing() -> None:
    class Homegrown:
        name = "homegrown"
        tools = False

        def run(self, task: Task, *, verifier: object = None) -> None:  # pragma: no cover
            raise NotImplementedError

    with pytest.raises(ConfigError):
        cost_shape(Homegrown())  # type: ignore[arg-type]


# --- reflection -----------------------------------------------------------------


def test_keeping_the_last_candidate_can_ship_one_already_scored_worse() -> None:
    """hello-agents returns memory.get_last_execution(). This is that, measured."""
    best = with_script(Reflect(rounds=2, keep="best", stop=NeverStop()), TRAJECTORY).run(
        DOUBLE, verifier=TestVerifier()
    )
    last = with_script(Reflect(rounds=2, keep="last", stop=NeverStop()), TRAJECTORY).run(
        DOUBLE, verifier=TestVerifier()
    )
    assert best.calls == last.calls
    assert best.verdict.score > last.verdict.score
    assert best.verdict.passed and not last.verdict.passed


def test_keeping_the_best_of_things_nothing_scored_is_refused_at_construction() -> None:
    with pytest.raises(ConfigError, match="picking at random"):
        Reflect(rounds=2, keep="best", verifier=NoVerifier())


def test_it_is_refused_at_run_time_too_because_the_verifier_arrives_there() -> None:
    pattern = with_script(Reflect(rounds=1, keep="best"), TRAJECTORY)
    with pytest.raises(ConfigError):
        pattern.run(DOUBLE, verifier=NoVerifier())


def test_keeping_the_last_over_no_verifier_is_allowed_and_honest() -> None:
    run = with_script(Reflect(rounds=1, keep="last", stop=NeverStop()), TRAJECTORY).run(
        DOUBLE, verifier=NoVerifier()
    )
    assert run.answer
    assert not run.verdict.graded


def test_a_verifier_stop_ends_the_loop_when_the_answer_is_right() -> None:
    run = with_script(Reflect(rounds=3, keep="best", stop=VerifierStop()), TRAJECTORY).run(
        DOUBLE, verifier=TestVerifier()
    )
    assert run.stop == "converged"
    assert run.verdict.passed


def test_running_out_of_rounds_and_converging_are_different_stops() -> None:
    exhausted = with_script(Reflect(rounds=1, stop=NeverStop(), keep="last"), TRAJECTORY).run(
        DOUBLE, verifier=TestVerifier()
    )
    assert exhausted.stop == "exhausted"


def test_zero_rounds_is_a_direct_call_wearing_a_reflection_name() -> None:
    run = with_script(Reflect(rounds=0, keep="last"), TRAJECTORY).run(
        DOUBLE, verifier=TestVerifier()
    )
    assert run.calls == 1
    assert run.stop == "answer"


def test_every_candidate_is_kept_on_the_record() -> None:
    run = with_script(Reflect(rounds=2, keep="best", stop=NeverStop()), TRAJECTORY).run(
        DOUBLE, verifier=TestVerifier()
    )
    assert len(run.attempts) == 3
    assert [a.index for a in run.attempts] == [0, 1, 2]
    assert all(a.critique for a in run.attempts[:2])


# --- the stop rules -------------------------------------------------------------


def test_the_sentinel_fires_on_a_negation_that_contains_it() -> None:
    rule = SentinelStop("no need for improvement")
    blank = TestVerifier().check(DOUBLE, "def double(n):\n    return n")
    assert rule.stops("I would not say there is no need for improvement here.", blank)


def test_token_boundaries_do_not_rescue_the_sentinel() -> None:
    """The phrase really is there; what is wrong is asking prose a yes/no question."""
    text = "I would not say there is no need for improvement here."
    blank = TestVerifier().check(DOUBLE, "x")
    assert SentinelStop("no need for improvement", word_boundary=True).stops(text, blank)


def test_a_verifier_stop_ignores_the_prose_entirely() -> None:
    rule = VerifierStop()
    passing = TestVerifier().check(DOUBLE, GOOD)
    failing = TestVerifier().check(DOUBLE, WORSE)
    assert rule.stops("this is terrible", passing)
    assert not rule.stops("no need for improvement", failing)


def test_a_verifier_stop_never_fires_over_no_verifier() -> None:
    assert not VerifierStop().stops("perfect", NoVerifier().check(DOUBLE, GOOD))


# --- plan and solve --------------------------------------------------------------


def test_the_plan_is_on_the_record_and_so_is_each_step() -> None:
    run = with_script(PlanAndSolve(max_steps=8), TRAJECTORY).run(DOUBLE, verifier=TestVerifier())
    assert run.plan is not None
    assert len(run.plan.steps) == 2
    assert len(run.attempts) == 2


def test_a_truncated_plan_produces_a_confident_partial_answer() -> None:
    run = with_script(PlanAndSolve(max_steps=1), TRAJECTORY).run(DOUBLE, verifier=TestVerifier())
    assert run.stop == "plan_truncated"
    assert run.answer  # it answered, and the answer is step one's
    assert not run.verdict.passed


def test_an_unparseable_plan_ends_the_run_with_a_reason() -> None:
    pattern = PlanAndSolve(provider=FakeProvider(script=["I cannot break this down."]))
    run = pattern.run(DOUBLE, verifier=TestVerifier())
    assert run.stop == "no_plan"
    assert run.calls == 1


def test_the_answer_is_the_last_step_whatever_the_last_step_was() -> None:
    """Executor.execute assigns final_answer inside the loop; the last one wins."""
    behaviour = {**TRAJECTORY, "plan": ["write it", "check it"], "steps": [GOOD, "Looks fine."]}
    run = with_script(PlanAndSolve(max_steps=8), behaviour).run(DOUBLE, verifier=TestVerifier())
    assert run.answer == "Looks fine."
    assert not run.verdict.passed


def test_a_planner_with_no_tools_says_so() -> None:
    assert not PlanAndSolve().tools
    assert PlanAndSolve(executor=ToolLoop(system="s", registry=_registry())).tools


# --- debate ---------------------------------------------------------------------


def test_an_unshared_debate_cannot_change_anyone_s_mind() -> None:
    """Structural, not empirical: every round hands the same prompt to the same role."""
    run = with_script(
        Debate(participants=("a", "b"), rounds=3, share=False, majority=True), TRAJECTORY
    ).run(DOUBLE, verifier=TestVerifier())
    assert changed_minds(run) == ()


def test_a_shared_debate_records_who_moved() -> None:
    run = with_script(
        Debate(participants=("a", "b"), rounds=2, share=True, majority=True), TRAJECTORY
    ).run(DOUBLE, verifier=TestVerifier())
    assert changed_minds(run) == ("b",)


def test_positions_carry_the_round_and_the_speaker() -> None:
    run = with_script(
        Debate(participants=("a", "b"), rounds=2, share=True, majority=True), TRAJECTORY
    ).run(DOUBLE, verifier=TestVerifier())
    assert len(run.positions) == 4
    assert {p.round for p in run.positions} == {0, 1}


def test_a_majority_debate_makes_no_judge_call() -> None:
    with_judge = with_script(Debate(participants=("a", "b"), rounds=1), TRAJECTORY).run(
        DOUBLE, verifier=TestVerifier()
    )
    counted = with_script(Debate(participants=("a", "b"), rounds=1, majority=True), TRAJECTORY).run(
        DOUBLE, verifier=TestVerifier()
    )
    assert with_judge.calls == counted.calls + 1


def test_a_debate_needs_distinct_participants_and_at_least_one_round() -> None:
    with pytest.raises(ConfigError, match="share a name"):
        Debate(participants=("a", "a"))
    with pytest.raises(ConfigError):
        Debate(rounds=0)
    with pytest.raises(ConfigError):
        Debate(participants=())


def test_contributions_needs_a_computable_verdict() -> None:
    with pytest.raises(ConfigError, match="majority"):
        contributions(Debate(majority=False), DOUBLE, script={"a": ["x"]})


def test_a_lone_dissenter_can_be_the_decisive_vote() -> None:
    debate = Debate(participants=("a", "b", "c"), rounds=2, share=True, majority=True)
    script = {"a": ["red", "red"], "b": ["blue", "blue"], "c": ["green", "red"]}
    moved = contributions(debate, DOUBLE, script=script)
    assert moved["a"] is True  # without a, b speaks first and b's claim wins
    assert moved["c"] is False


# --- react ----------------------------------------------------------------------


def test_the_react_arm_keeps_its_agent_run_whole() -> None:
    registry = _registry()
    loop = ToolLoop(system="s", registry=registry, limits=Limits(max_steps=6))
    behaviour = {
        **TRAJECTORY,
        "actions": [
            {"tool": "lookup", "arguments": {"sku": "SKU-2201"}},
            {"tool": "calculate", "arguments": {"expression": "89.99 * 2"}},
        ],
        "final": "179.98",
    }
    task = Task(id="t", kind="lookup", question="two?", gold="179.98", layer="derived")
    run = with_script(ReActPattern(loop=loop), behaviour).run(task, verifier=GoldVerifier())
    assert run.agent_run is not None
    assert run.tools_used() == ("lookup", "calculate")
    assert run.verdict.passed


def test_the_react_arm_scores_its_plan_against_the_tools_that_ran() -> None:
    registry = _registry()
    loop = ToolLoop(system="s", registry=registry, limits=Limits(max_steps=6))
    behaviour = {
        **TRAJECTORY,
        "plan": ["lookup the code", "calculate the total"],
        "actions": [{"tool": "lookup", "arguments": {"sku": "X"}}],
        "final": "89.99",
    }
    task = Task(id="t", kind="lookup", question="one?", gold="89.99", layer="derived")
    run = with_script(ReActPattern(loop=loop), behaviour).run(task, verifier=GoldVerifier())
    assert run.divergence is not None
    assert run.divergence.skipped == ("calculate",)


# --- rendering one behaviour into four shapes -------------------------------------


def test_one_behaviour_renders_into_each_pattern_s_call_sequence() -> None:
    assert script_for(TRAJECTORY, Direct()) == [HALF]
    assert script_for(TRAJECTORY, Reflect(rounds=1))[0] == HALF
    assert len(script_for(TRAJECTORY, Reflect(rounds=2, stop=NeverStop()))) == 5
    assert script_for(TRAJECTORY, PlanAndSolve())[0].startswith("```python")
    assert len(script_for(TRAJECTORY, Debate(participants=("a", "b"), rounds=2))) == 5


def test_an_unshared_participant_repeats_itself_because_its_prompt_does() -> None:
    shared = script_for(TRAJECTORY, Debate(participants=("a", "b"), rounds=2, majority=True))
    alone = script_for(
        TRAJECTORY, Debate(participants=("a", "b"), rounds=2, share=False, majority=True)
    )
    assert shared[3] != alone[3]
    assert alone[:2] == alone[2:]


def test_the_judge_does_not_get_handed_the_gold() -> None:
    """A fixture whose judge always says the right answer measures nothing."""
    behaviour = {**TRAJECTORY, "judged": "a guess", "final": "the truth"}
    assert script_for(behaviour, Debate(participants=("a",), rounds=1))[-1] == "a guess"


def test_a_behaviour_with_no_candidates_cannot_drive_a_reflection_run() -> None:
    with pytest.raises(ConfigError):
        script_for({"final": "x"}, Reflect(rounds=1))


# --- the record -----------------------------------------------------------------


def test_a_run_becomes_one_ledger_row() -> None:
    run = with_script(Direct(), TRAJECTORY).run(DOUBLE, verifier=TestVerifier())
    row = run.row(DOUBLE)
    assert row.pattern == "direct"
    assert row.task_id == DOUBLE.id
    assert row.layer == "authored"
    assert row.tools is False


def test_a_transcript_shows_the_plan_the_attempts_and_the_positions() -> None:
    run = with_script(PlanAndSolve(max_steps=8), TRAJECTORY).run(DOUBLE, verifier=TestVerifier())
    text = run.transcript()
    assert "plan 1." in text
    assert "attempt 0" in text


def test_measure_produces_one_row_per_pattern_and_task() -> None:
    tasks = (DOUBLE,)
    rows = measure(
        [Direct(), Reflect(rounds=1, keep="last", stop=NeverStop())],
        tasks,
        {DOUBLE.id: TRAJECTORY},
        verifier_for=lambda t: TestVerifier(),
    )
    assert len(rows) == 2
    assert Ledger(rows).patterns() == ("direct", "reflect")


# --- the committed fixtures --------------------------------------------------------

DATA = pathlib.Path(__file__).resolve().parents[1] / "parts" / "part-14-agentic-patterns" / "data"


def test_every_committed_task_has_a_behaviour() -> None:
    tasks = load_tasks(DATA / "tasks.json")
    behaviours = load_behaviours(DATA / "behaviours.json")
    assert {t.id for t in tasks} == set(behaviours)


def test_at_least_one_committed_trajectory_gets_worse() -> None:
    """Otherwise keep='last' can never lose and the finding is an assertion."""
    verifier = TestVerifier()
    behaviours = load_behaviours(DATA / "behaviours.json")
    regressions = []
    for task in load_tasks(DATA / "tasks.json"):
        if task.kind != "code":
            continue
        scores = [
            verifier.check(task, str(c["answer"])).score
            for c in behaviours[task.id]["candidates"]  # type: ignore[index]
        ]
        if any(b < a for a, b in itertools.pairwise(scores)):
            regressions.append(task.id)
    assert regressions


def test_the_committed_plans_have_both_a_diverging_and_a_matching_case() -> None:
    behaviours = load_behaviours(DATA / "behaviours.json")
    known = ("lookup", "calculate", "search")
    rates = []
    for task in load_tasks(DATA / "tasks.json"):
        if task.kind != "lookup":
            continue
        behaviour = behaviours[task.id]
        plan = Plan(tuple(str(s) for s in behaviour["plan"]), source="authored")  # type: ignore[union-attr]
        trace = [str(a["tool"]) for a in behaviour["actions"]]  # type: ignore[index,union-attr]
        rates.append(followed(plan, trace, known=known).rate)
    assert any(r > 0 for r in rates)
    assert any(r == 0 for r in rates)


def test_the_tool_free_arms_cannot_answer_the_lookup_half() -> None:
    """Not a claim about reasoning. A claim about what each pattern is able to do."""
    behaviours = load_behaviours(DATA / "behaviours.json")
    tasks = [t for t in load_tasks(DATA / "tasks.json") if t.kind == "lookup"]
    for pattern in (Direct(), Reflect(rounds=1, keep="last", stop=NeverStop()), Debate()):
        for task in tasks:
            run = with_script(pattern, behaviours[task.id]).run(task, verifier=GoldVerifier())
            assert not run.verdict.passed, f"{pattern.name} answered {task.id}"


def test_a_tool_spec_list_is_not_what_makes_a_pattern_tooled() -> None:
    """`tools` says the pattern *ran* one, not that one was offered."""
    spec = ToolSpec(name="lookup", description="d", parameters={"type": "object", "properties": {}})
    assert spec.name == "lookup"
    assert ToolCall(id="1", name="lookup", arguments={}).name == "lookup"
    assert not Direct().tools
