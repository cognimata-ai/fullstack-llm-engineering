"""The grader for Exercise 17. Passes or fails; nothing here is self-assessed.

Every check takes its facts as arguments or reads a committed recording. No
network, no subprocess, no framework, no model -- which is the same thing the
exercise is about: what a runtime does to your tool contract is settled before
the first token.

    make grade PART=part-17-framework-landscape
"""

from __future__ import annotations

from types import ModuleType

import pytest
from fixtures import (
    AUTHORED,
    RECORD_FIELDS,
    RUNTIMES,
    TOOLS,
    ArgumentCheck,
    Bound,
    Contract,
    Observation,
    Param,
    Surface,
    contracts_for,
    load_facts,
    load_observations,
)


@pytest.fixture(scope="session")
def observations() -> dict[str, Observation]:
    return load_observations()


@pytest.fixture(scope="session")
def facts() -> dict[str, object]:
    return load_facts()


def tool(name: str = "plan_steps") -> Contract:
    return AUTHORED[name]


def derived(
    observations: dict[str, Observation], runtime: str, name: str = "plan_steps"
) -> Contract:
    found = observations[runtime].contract(name)
    assert found is not None
    return found


# ===========================================================================
# 1. dropped
# ===========================================================================


def test_dropped_finds_nothing_when_nothing_was_dropped(pf: ModuleType) -> None:
    assert pf.dropped(tool(), tool()) == ()


def test_dropped_names_a_parameter_whose_description_went_missing(pf: ModuleType) -> None:
    want = tool()
    got = Contract(want.name, want.description, (Param("goal_id", "integer"), want.params[1]))
    assert pf.dropped(want, got) == ("goal_id",)


def test_dropped_is_sorted(pf: ModuleType) -> None:
    want = tool()
    got = Contract(
        want.name,
        want.description,
        (Param("goal_id", "integer"), Param("steps", "array", "string")),
    )
    assert pf.dropped(want, got) == ("goal_id", "steps")


def test_dropped_ignores_a_parameter_the_author_never_described(pf: ModuleType) -> None:
    want = Contract("t", "d", (Param("a", "string"),), closed=True)
    got = Contract("t", "d", (Param("a", "string"),), closed=True, runtime="r")
    assert pf.dropped(want, got) == ()


def test_dropped_does_not_report_a_parameter_that_vanished(pf: ModuleType) -> None:
    """That is a different loss, and conflating them hides the worse one."""
    want = tool()
    got = Contract(want.name, want.description, (want.params[0],))
    assert pf.dropped(want, got) == ()


def test_two_runtimes_dropped_both_descriptions(
    pf: ModuleType, observations: dict[str, Observation]
) -> None:
    relocating = sorted(
        name
        for name in RUNTIMES
        if pf.dropped(tool(), derived(observations, name)) == ("goal_id", "steps")
    )
    assert relocating == ["crewai", "langchain-default"]


def test_the_baseline_and_the_careful_runtimes_dropped_nothing(
    pf: ModuleType, observations: dict[str, Observation]
) -> None:
    for name in ("none", "openai-agents", "pydantic-ai", "langchain", "smolagents", "strands"):
        assert pf.dropped(tool(), derived(observations, name)) == (), name


# ===========================================================================
# 2. leaks
# ===========================================================================


def test_a_clean_description_does_not_leak(pf: ModuleType) -> None:
    assert pf.leaks(tool()) is False


def test_an_args_block_in_the_description_leaks(pf: ModuleType) -> None:
    assert pf.leaks(Contract("t", "Do a thing.\n\n    Args:\n        a: A thing.")) is True


def test_a_returns_block_in_the_description_leaks(pf: ModuleType) -> None:
    assert pf.leaks(Contract("t", "Do a thing.\n\nReturns:\n    A thing.")) is True


def test_a_sphinx_param_in_the_description_leaks(pf: ModuleType) -> None:
    assert pf.leaks(Contract("t", "Do a thing.\n\n:param a: A thing.")) is True


def test_an_xml_rewrap_is_not_a_leak(pf: ModuleType) -> None:
    """Deliberate structure for the model is not a pasted docstring."""
    assert pf.leaks(Contract("t", "<summary>Do a thing.</summary>")) is False


def test_three_runtimes_leak(pf: ModuleType, observations: dict[str, Observation]) -> None:
    leaking = sorted(name for name in RUNTIMES if pf.leaks(derived(observations, name)))
    assert leaking == ["crewai", "langchain-default", "strands"]


def test_leaking_and_dropping_are_independent(
    pf: ModuleType, observations: dict[str, Observation]
) -> None:
    strands = derived(observations, "strands")
    assert pf.leaks(strands) is True
    assert pf.dropped(tool(), strands) == ()


# ===========================================================================
# 3. invented
# ===========================================================================


def test_nothing_is_invented_when_the_author_wrote_it(pf: ModuleType) -> None:
    assert pf.invented(tool(), tool()) == ()


def test_a_description_the_author_left_blank_and_a_runtime_filled_is_invented(
    pf: ModuleType,
) -> None:
    want = AUTHORED["plan_steps_bare"]
    got = Contract(
        want.name,
        want.description,
        (
            Param("goal_id", "integer", None, "Parameter goal_id"),
            Param("steps", "array", "string", "Parameter steps"),
        ),
        runtime="r",
    )
    assert pf.invented(want, got) == ("goal_id", "steps")


def test_invented_is_sorted_and_deduplicated(pf: ModuleType) -> None:
    want = Contract("t", "d", (Param("z"), Param("a")))
    got = Contract("t", "d", (Param("z", description="x"), Param("a", description="y")))
    assert pf.invented(want, got) == ("a", "z")


def test_an_argument_the_author_never_mentioned_counts_as_invented(pf: ModuleType) -> None:
    want = Contract("t", "d", ())
    got = Contract("t", "d", (Param("surprise", "string", None, "Parameter surprise"),))
    assert pf.invented(want, got) == ("surprise",)


def test_exactly_one_runtime_invents_on_an_incomplete_docstring(
    pf: ModuleType, observations: dict[str, Observation]
) -> None:
    inventing = []
    for name in RUNTIMES:
        bare = observations[name].incomplete
        if bare is not None and pf.invented(AUTHORED["plan_steps_bare"], bare):
            inventing.append(name)
    assert inventing == ["strands"]


def test_the_invented_descriptions_carry_no_information(
    pf: ModuleType, observations: dict[str, Observation]
) -> None:
    bare = observations["strands"].incomplete
    assert bare is not None
    assert pf.invented(AUTHORED["plan_steps_bare"], bare) == ("goal_id", "steps")
    assert all(p.description == f"Parameter {p.name}" for p in bare.params)


# ===========================================================================
# 4. losses
# ===========================================================================


def test_an_identical_contract_loses_nothing(pf: ModuleType) -> None:
    assert pf.losses(tool(), tool()) == ()


def test_a_dropped_tool_description_is_a_loss(pf: ModuleType) -> None:
    want = tool()
    got = Contract(want.name, "", want.params, closed=True, runtime="r")
    assert [item.kind for item in pf.losses(want, got)] == ["tool_description"]


def test_a_leak_is_a_loss(pf: ModuleType) -> None:
    want = tool()
    got = Contract(want.name, want.description + "\n\nReturns:\n  x", want.params, closed=True)
    assert [item.kind for item in pf.losses(want, got)] == ["docstring_leak"]


def test_an_open_schema_is_a_loss(pf: ModuleType) -> None:
    want = tool()
    got = Contract(want.name, want.description, want.params, closed=False)
    assert [item.kind for item in pf.losses(want, got)] == ["closed"]


def test_a_changed_type_is_a_loss(pf: ModuleType) -> None:
    want = tool()
    got = Contract(
        want.name,
        want.description,
        (Param("goal_id", "string", None, want.params[0].description), want.params[1]),
        closed=True,
    )
    assert [item.kind for item in pf.losses(want, got)] == ["param_type"]


def test_a_list_without_its_element_type_is_a_loss(pf: ModuleType) -> None:
    want = tool()
    got = Contract(
        want.name,
        want.description,
        (want.params[0], Param("steps", "array", None, want.params[1].description)),
        closed=True,
    )
    assert [item.kind for item in pf.losses(want, got)] == ["items_type"]


def test_a_parameter_that_stopped_being_required_is_a_loss(pf: ModuleType) -> None:
    want = tool()
    relaxed = Param("goal_id", "integer", None, want.params[0].description, required=False)
    got = Contract(want.name, want.description, (relaxed, want.params[1]), closed=True)
    assert [item.kind for item in pf.losses(want, got)] == ["required"]


def test_a_vanished_parameter_reports_once(pf: ModuleType) -> None:
    want = tool()
    got = Contract(want.name, want.description, (want.params[0],), closed=True)
    assert [item.kind for item in pf.losses(want, got)] == ["param_missing"]


def test_a_vanished_parameter_names_itself(pf: ModuleType) -> None:
    want = tool()
    got = Contract(want.name, want.description, (want.params[0],), closed=True)
    assert pf.losses(want, got)[0].where == "steps"


def test_a_rewrapped_description_is_not_a_loss(pf: ModuleType) -> None:
    want = tool()
    got = Contract(want.name, f"<summary>{want.description}</summary>", want.params, closed=True)
    assert pf.losses(want, got) == ()


def test_losses_come_back_in_a_fixed_order(pf: ModuleType) -> None:
    """Two runs of the same comparison must produce the same list."""
    want = tool()
    got = Contract(
        want.name,
        want.description + "\n\nArgs:\n  x",
        (Param("goal_id", "string"), Param("steps", "array")),
        closed=False,
    )
    kinds = [item.kind for item in pf.losses(want, got)]
    assert kinds == [
        "docstring_leak",
        "param_description",
        "param_type",
        "param_description",
        "items_type",
        "closed",
    ]


def test_a_tool_level_loss_has_no_where(pf: ModuleType) -> None:
    want = tool()
    got = Contract(want.name, want.description, want.params, closed=False)
    assert pf.losses(want, got)[0].where == ""


def test_three_runtimes_lose_nothing_on_every_tool(
    pf: ModuleType, observations: dict[str, Observation]
) -> None:
    clean = sorted(
        name
        for name in RUNTIMES
        if not any(pf.losses(AUTHORED[t], derived(observations, name, t)) for t in TOOLS)
    )
    assert clean == ["none", "openai-agents", "pydantic-ai"]


def test_the_commonest_loss_is_the_open_schema(
    pf: ModuleType, observations: dict[str, Observation]
) -> None:
    kinds: list[str] = []
    for name in RUNTIMES:
        for name_of_tool in TOOLS:
            kinds += [
                item.kind
                for item in pf.losses(
                    AUTHORED[name_of_tool], derived(observations, name, name_of_tool)
                )
            ]
    assert kinds.count("closed") == 15
    assert kinds.count("closed") > kinds.count("param_description")


def test_two_runtimes_lose_the_same_amount_and_different_things(
    pf: ModuleType, observations: dict[str, Observation]
) -> None:
    """The reason a fidelity rate is never quoted on its own."""
    smol = pf.losses(tool(), derived(observations, "smolagents"))
    strands = pf.losses(tool(), derived(observations, "strands"))
    assert len(smol) < len(strands)
    assert {item.kind for item in smol} != {item.kind for item in strands}


# ===========================================================================
# 5. portable
# ===========================================================================


def test_portable_names_the_clean_runtimes(pf: ModuleType) -> None:
    want = tool()
    clean = Contract(want.name, want.description, want.params, closed=True, runtime="clean")
    lossy = Contract(want.name, want.description, want.params, closed=False, runtime="lossy")
    assert pf.portable(want, [clean, lossy]) == ("clean",)


def test_portable_is_sorted(pf: ModuleType) -> None:
    want = tool()
    made = [
        Contract(want.name, want.description, want.params, closed=True, runtime=r)
        for r in ("zeta", "alpha")
    ]
    assert pf.portable(want, made) == ("alpha", "zeta")


def test_portable_returns_nothing_when_everything_loses(pf: ModuleType) -> None:
    want = tool()
    made = [Contract(want.name, want.description, want.params, closed=False, runtime="a")]
    assert pf.portable(want, made) == ()


def test_the_same_three_runtimes_carry_every_tool(pf: ModuleType) -> None:
    for name_of_tool in TOOLS:
        assert pf.portable(AUTHORED[name_of_tool], contracts_for(name_of_tool)) == (
            "none",
            "openai-agents",
            "pydantic-ai",
        ), name_of_tool


# ===========================================================================
# 6. on_incomplete
# ===========================================================================


def test_an_error_means_the_runtime_refused(pf: ModuleType) -> None:
    assert pf.on_incomplete(None, "ValueError: invalid Google-style docstring") == "raises"


def test_an_error_wins_even_when_a_contract_is_also_given(pf: ModuleType) -> None:
    assert pf.on_incomplete(Contract("t", "d"), "boom") == "raises"


def test_no_parameter_descriptions_means_it_dropped_them(pf: ModuleType) -> None:
    bare = Contract("t", "d", (Param("a", "string"), Param("b", "integer")))
    assert pf.on_incomplete(bare, None) == "drops"


def test_any_parameter_description_means_it_invented_one(pf: ModuleType) -> None:
    filled = Contract("t", "d", (Param("a", "string"), Param("b", "integer", None, "Parameter b")))
    assert pf.on_incomplete(filled, None) == "invents"


def test_a_tool_with_no_parameters_at_all_drops(pf: ModuleType) -> None:
    assert pf.on_incomplete(Contract("t", "d", ()), None) == "drops"


def test_on_incomplete_needs_something_to_read(pf: ModuleType) -> None:
    with pytest.raises(ValueError):
        pf.on_incomplete(None, None)


def test_all_three_behaviours_occur_in_the_recording(
    pf: ModuleType, observations: dict[str, Observation]
) -> None:
    seen = {
        name: pf.on_incomplete(o.incomplete, o.incomplete_error) for name, o in observations.items()
    }
    assert set(seen.values()) == {"raises", "drops", "invents"}
    assert seen["smolagents"] == "raises"
    assert seen["langchain"] == "raises"
    assert seen["strands"] == "invents"
    assert seen["crewai"] == "drops"


def test_writing_the_schema_by_hand_removes_the_parser_not_the_mistake(
    pf: ModuleType, observations: dict[str, Observation]
) -> None:
    observed = observations["none"]
    assert pf.on_incomplete(observed.incomplete, observed.incomplete_error) == "drops"


# ===========================================================================
# 7-9. handling, on_failure, actionable
# ===========================================================================


def test_a_body_that_ran_means_nothing_was_checked(pf: ModuleType) -> None:
    assert pf.handling(ArgumentCheck("r", body_ran=1, returned="{}")) == "executed"


def test_an_exception_out_through_the_caller_is_raised(pf: ModuleType) -> None:
    assert pf.handling(ArgumentCheck("r", body_ran=0, raised="ValidationError")) == "raised"


def test_a_readable_result_is_returned(pf: ModuleType) -> None:
    assert pf.handling(ArgumentCheck("r", body_ran=0, returned="nope")) == "returned"


def test_a_body_that_ran_beats_an_exception(pf: ModuleType) -> None:
    """It ran your code with the wrong type. What happened afterwards is secondary."""
    assert pf.handling(ArgumentCheck("r", body_ran=1, raised="TypeError")) == "executed"


def test_exactly_one_runtime_runs_the_body_with_a_forbidden_argument(
    pf: ModuleType, observations: dict[str, Observation]
) -> None:
    executed = sorted(
        name
        for name, o in observations.items()
        if o.bad_argument is not None and pf.handling(o.bad_argument) == "executed"
    )
    assert executed == ["smolagents"]


def test_that_runtime_published_the_type_it_does_not_enforce(
    pf: ModuleType, observations: dict[str, Observation]
) -> None:
    check = observations["smolagents"].bad_argument
    assert check is not None
    assert pf.handling(check) == "executed"
    param = derived(observations, "smolagents").param("goal_id")
    assert param is not None and param.type == "integer"


def test_three_runtimes_return_a_rejected_argument_as_data(
    pf: ModuleType, observations: dict[str, Observation]
) -> None:
    returning = sorted(
        name
        for name, o in observations.items()
        if o.bad_argument is not None and pf.handling(o.bad_argument) == "returned"
    )
    assert returning == ["none", "openai-agents", "strands"]


def test_a_failing_tool_is_judged_on_the_exception_not_the_body(pf: ModuleType) -> None:
    returned = ArgumentCheck("r", body_ran=1, returned="Error: board is locked")
    raised = ArgumentCheck("s", body_ran=1, raised="RuntimeError: board is locked")
    assert pf.on_failure(returned) == "returned"
    assert pf.on_failure(raised) == "raised"


def test_on_failure_ignores_body_ran(pf: ModuleType) -> None:
    assert pf.on_failure(ArgumentCheck("r", body_ran=0, returned="x")) == "returned"
    assert pf.on_failure(ArgumentCheck("r", body_ran=9, returned="x")) == "returned"


def test_three_runtimes_hand_a_tool_failure_to_the_model(
    pf: ModuleType, observations: dict[str, Observation]
) -> None:
    data = sorted(
        name
        for name, o in observations.items()
        if o.failing_tool is not None and pf.on_failure(o.failing_tool) == "returned"
    )
    assert data == ["none", "openai-agents", "strands"]


def test_actionable_reads_what_the_model_is_shown(pf: ModuleType) -> None:
    assert pf.actionable(ArgumentCheck("r", message="- goal_id: must be an integer"), "goal_id")
    assert not pf.actionable(ArgumentCheck("r", message="An error occurred."), "goal_id")


def test_actionable_is_false_when_nothing_reaches_the_model(pf: ModuleType) -> None:
    assert pf.actionable(ArgumentCheck("r", raised="ValidationError: goal_id"), "goal_id") is False


def test_returning_the_error_and_naming_it_are_different_columns(
    pf: ModuleType, observations: dict[str, Observation]
) -> None:
    naming = sorted(
        name
        for name, o in observations.items()
        if o.bad_argument is not None
        and pf.handling(o.bad_argument) == "returned"
        and pf.actionable(o.bad_argument, "goal_id")
    )
    assert naming == ["none", "strands"]


# ===========================================================================
# 10-12. accounting, absent, bounds_a_resource
# ===========================================================================


def test_accounting_reports_every_field_in_order(pf: ModuleType) -> None:
    got = pf.accounting(Surface("r", "1.0", result=("output",)))
    assert tuple(item.field for item in got) == RECORD_FIELDS


def test_a_field_the_runtime_hands_you_is_a_field(pf: ModuleType) -> None:
    found = {i.field: i for i in pf.accounting(Surface("r", "1.0", result=("final_output",)))}
    assert found["answer"].kind == "field"
    assert found["answer"].path == "final_output"


def test_usage_can_come_off_the_usage_object(pf: ModuleType) -> None:
    found = {i.field: i for i in pf.accounting(Surface("r", "1.0", usage=("cost",)))}
    assert found["cost_usd"].kind == "field"
    assert found["cost_usd"].path == "cost"


def test_a_field_you_must_walk_a_list_for_is_derived(pf: ModuleType) -> None:
    found = {i.field: i for i in pf.accounting(Surface("r", "1.0", result=("new_items",)))}
    assert found["tool_calls"].kind == "derived"
    assert found["tool_calls"].path == "new_items"
    assert found["steps"].kind == "derived"


def test_a_direct_name_beats_a_derivable_one(pf: ModuleType) -> None:
    surface = Surface("r", "1.0", result=("new_items",), usage=("tool_calls",))
    found = {i.field: i for i in pf.accounting(surface)}
    assert found["tool_calls"].kind == "field"
    assert found["tool_calls"].path == "tool_calls"


def test_a_field_with_nothing_behind_it_is_none_with_an_empty_path(pf: ModuleType) -> None:
    found = {i.field: i for i in pf.accounting(Surface("r", "1.0", result=("output",)))}
    assert found["repeats"].kind == "none"
    assert found["repeats"].path == ""


def test_absent_is_sorted(pf: ModuleType) -> None:
    assert pf.absent(Surface("r", "1.0")) == tuple(sorted(RECORD_FIELDS))


def test_accounting_computes_rather_than_asserts(pf: ModuleType) -> None:
    """A field moves the moment somebody records it."""
    assert "tool_errors" in pf.absent(Surface("r", "1.0", result=("output",)))
    assert "tool_errors" not in pf.absent(Surface("r", "1.1", result=("output", "tool_errors")))


def test_the_baseline_records_all_nine(
    pf: ModuleType, observations: dict[str, Observation]
) -> None:
    surface = observations["none"].surface
    assert surface is not None
    assert pf.absent(surface) == ()


def test_the_graph_runtime_records_none_of_them(
    pf: ModuleType, observations: dict[str, Observation]
) -> None:
    surface = observations["langchain"].surface
    assert surface is not None
    assert len(pf.absent(surface)) == 9


def test_three_fields_are_absent_from_every_third_party_runtime(
    pf: ModuleType, observations: dict[str, Observation]
) -> None:
    gaps = [
        set(pf.absent(o.surface))
        for name, o in observations.items()
        if o.surface is not None and name != "none"
    ]
    assert set.intersection(*gaps) == {"tool_errors", "parse_errors", "repeats"}


def test_the_best_third_party_record_still_misses_four(
    pf: ModuleType, observations: dict[str, Observation]
) -> None:
    ranked = sorted(
        (len(pf.absent(o.surface)), name)
        for name, o in observations.items()
        if o.surface is not None and name != "none"
    )
    assert ranked[0] == (4, "pydantic-ai")


def test_a_step_counter_is_not_a_budget(pf: ModuleType) -> None:
    assert pf.bounds_a_resource(Bound("r", "max_steps", ("steps",))) is False


def test_a_token_cap_is_a_budget(pf: ModuleType) -> None:
    assert pf.bounds_a_resource(Bound("r", "limits", ("turns", "tokens"))) is True


def test_a_cost_cap_is_a_budget(pf: ModuleType) -> None:
    assert pf.bounds_a_resource(Bound("r", "limits", ("cost",))) is True


def test_a_stopwatch_bounds_latency_rather_than_spend(pf: ModuleType) -> None:
    assert pf.bounds_a_resource(Bound("r", "max_execution_time", ("steps", "time"))) is False


def test_no_bound_at_all_is_not_a_budget(pf: ModuleType) -> None:
    assert pf.bounds_a_resource(Bound("r")) is False


def test_three_runtimes_bound_a_resource(
    pf: ModuleType, observations: dict[str, Observation]
) -> None:
    budgets = sorted(
        name
        for name, o in observations.items()
        if o.surface is not None and pf.bounds_a_resource(o.surface.bound)
    )
    assert budgets == ["none", "pydantic-ai", "strands"]


# ===========================================================================
# 13. prefix_chars
# ===========================================================================


def test_prefix_chars_is_stable(pf: ModuleType) -> None:
    assert pf.prefix_chars([tool()]) == pf.prefix_chars([tool()])


def test_prefix_chars_grows_with_the_description(pf: ModuleType) -> None:
    want = tool()
    longer = Contract(want.name, want.description + " " * 200, want.params, closed=True)
    assert pf.prefix_chars([longer]) > pf.prefix_chars([want])


def test_prefix_chars_of_nothing_is_the_empty_list(pf: ModuleType) -> None:
    assert pf.prefix_chars([]) == 2


def test_the_dearest_runtime_costs_half_as_much_again(
    pf: ModuleType, observations: dict[str, Observation]
) -> None:
    costs = {name: pf.prefix_chars(list(o.contracts)) for name, o in observations.items()}
    assert costs["pydantic-ai"] == max(costs.values())
    assert max(costs.values()) / min(costs.values()) > 1.4


def test_relocating_the_descriptions_costs_more_than_dropping_them_saves(
    pf: ModuleType, observations: dict[str, Observation]
) -> None:
    costs = {name: pf.prefix_chars(list(o.contracts)) for name, o in observations.items()}
    assert costs["crewai"] > costs["none"]
    assert costs["langchain-default"] > costs["langchain"]


def test_the_recorded_prefix_matches_what_was_measured(
    pf: ModuleType, observations: dict[str, Observation], facts: dict[str, object]
) -> None:
    recorded = facts["prefix_chars"]
    assert isinstance(recorded, dict)
    for name, observed in observations.items():
        assert pf.prefix_chars(list(observed.contracts)) == recorded[name], name


# ===========================================================================
# 14. shortlist
# ===========================================================================


def test_shortlist_keeps_a_runtime_that_clears_every_bar(pf: ModuleType) -> None:
    want = tool()
    good = Observation(
        runtime="good",
        contracts=(
            Contract(want.name, want.description, want.params, closed=True, runtime="good"),
        ),
        bad_argument=ArgumentCheck("good", body_ran=0, returned="no"),
        failing_tool=ArgumentCheck("good", body_ran=1, returned="Error: locked"),
    )
    assert pf.shortlist({"good": good}) == ("good",)


def test_shortlist_drops_a_runtime_that_loses_part_of_the_contract(pf: ModuleType) -> None:
    want = tool()
    lossy = Observation(
        runtime="lossy",
        contracts=(
            Contract(want.name, want.description, want.params, closed=False, runtime="lossy"),
        ),
        bad_argument=ArgumentCheck("lossy", body_ran=0, returned="no"),
        failing_tool=ArgumentCheck("lossy", body_ran=1, returned="Error"),
    )
    assert pf.shortlist({"lossy": lossy}) == ()


def test_shortlist_drops_a_runtime_that_runs_the_body_anyway(pf: ModuleType) -> None:
    want = tool()
    sloppy = Observation(
        runtime="sloppy",
        contracts=(
            Contract(want.name, want.description, want.params, closed=True, runtime="sloppy"),
        ),
        bad_argument=ArgumentCheck("sloppy", body_ran=1, returned="{}"),
        failing_tool=ArgumentCheck("sloppy", body_ran=1, returned="Error"),
    )
    assert pf.shortlist({"sloppy": sloppy}) == ()


def test_shortlist_drops_a_runtime_that_throws_a_tool_failure(pf: ModuleType) -> None:
    want = tool()
    throwing = Observation(
        runtime="throwing",
        contracts=(
            Contract(want.name, want.description, want.params, closed=True, runtime="throwing"),
        ),
        bad_argument=ArgumentCheck("throwing", body_ran=0, returned="no"),
        failing_tool=ArgumentCheck("throwing", body_ran=1, raised="RuntimeError"),
    )
    assert pf.shortlist({"throwing": throwing}) == ()


def test_a_measurement_nobody_took_is_not_a_pass(pf: ModuleType) -> None:
    want = tool()
    unmeasured = Observation(
        runtime="unmeasured",
        contracts=(
            Contract(want.name, want.description, want.params, closed=True, runtime="unmeasured"),
        ),
    )
    assert pf.shortlist({"unmeasured": unmeasured}) == ()


def test_shortlist_is_sorted(pf: ModuleType, observations: dict[str, Observation]) -> None:
    chosen = pf.shortlist(observations)
    assert list(chosen) == sorted(chosen)


def test_two_of_eight_runtimes_clear_all_three_bars(
    pf: ModuleType, observations: dict[str, Observation]
) -> None:
    """And one of the two is not a framework."""
    assert pf.shortlist(observations) == ("none", "openai-agents")


def test_changing_the_tool_does_not_change_the_answer_here(
    pf: ModuleType, observations: dict[str, Observation]
) -> None:
    for name_of_tool in TOOLS:
        assert pf.shortlist(observations, name_of_tool) == ("none", "openai-agents"), name_of_tool
