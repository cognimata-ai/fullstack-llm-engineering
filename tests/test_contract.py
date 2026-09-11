"""The arithmetic over a tool contract, exercised without a framework in sight.

Every function in :mod:`fsllm.contract` takes records and returns records, so
these are ordinary unit tests over small hand-built inputs. The tests that use
the committed recordings live in ``test_ports.py``; the split is the same one
Part 16 drew between ``test_pregel.py`` and ``test_lg.py``.
"""

from __future__ import annotations

import pytest

from fsllm.contract import (
    ALIASES,
    RECORD_FIELDS,
    ArgumentCheck,
    Bound,
    Contract,
    Param,
    Surface,
    absent,
    accounting,
    actionable,
    bounds_a_resource,
    dropped,
    fidelity,
    handling,
    invented,
    leaks,
    losses,
    on_failure,
    on_incomplete,
    portable,
    prefix_chars,
)
from fsllm.errors import ConfigError


def authored_tool() -> Contract:
    return Contract(
        name="plan_steps",
        description="Break a goal into an ordered checklist of steps on the board.",
        params=(
            Param("goal_id", "integer", None, "The id of the goal to break down.", True),
            Param("steps", "array", "string", "Short descriptions of the steps.", True),
        ),
        closed=True,
        strict=True,
        runtime="authored",
    )


# --- reading a schema -------------------------------------------------------


def test_a_json_schema_becomes_a_contract() -> None:
    contract = Contract.from_schema(
        "plan_steps",
        "Break a goal into steps.",
        {
            "type": "object",
            "properties": {
                "goal_id": {"type": "integer", "description": "The id."},
                "steps": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["goal_id"],
            "additionalProperties": False,
        },
        runtime="probe",
    )
    assert contract.names == ("goal_id", "steps")
    assert contract.param("goal_id") is not None
    assert contract.param("goal_id").description == "The id."  # type: ignore[union-attr]
    assert contract.param("steps").items == "string"  # type: ignore[union-attr]
    assert contract.param("steps").required is False  # type: ignore[union-attr]
    assert contract.closed is True


def test_a_title_on_every_property_is_tolerated() -> None:
    """Half the runtimes emit one. A reader that refused would measure itself."""
    contract = Contract.from_schema(
        "t",
        "d",
        {
            "type": "object",
            "properties": {"goal_id": {"title": "Goal Id", "type": "integer"}},
            "required": ["goal_id"],
        },
        runtime="probe",
    )
    assert contract.names == ("goal_id",)


def test_a_missing_required_list_means_nothing_is_required() -> None:
    contract = Contract.from_schema(
        "t", "d", {"type": "object", "properties": {"a": {"type": "string"}}}, runtime="probe"
    )
    assert contract.param("a").required is False  # type: ignore[union-attr]


def test_a_non_object_schema_is_refused() -> None:
    with pytest.raises(ConfigError):
        Contract.from_schema("t", "d", {"type": "array"}, runtime="probe")


def test_a_contract_round_trips_through_json() -> None:
    original = authored_tool()
    assert Contract.from_json(original.to_json()) == original


# --- losses -----------------------------------------------------------------


def test_an_identical_contract_loses_nothing() -> None:
    assert losses(authored_tool(), authored_tool()) == ()


def test_a_dropped_parameter_description_is_a_loss() -> None:
    want = authored_tool()
    got = Contract(
        name=want.name,
        description=want.description,
        params=(Param("goal_id", "integer"), Param("steps", "array", "string")),
        closed=True,
        runtime="lossy",
    )
    kinds = [item.kind for item in losses(want, got)]
    assert kinds.count("param_description") == 2
    assert dropped(want, got) == ("goal_id", "steps")


def test_a_list_arriving_without_its_element_type_is_a_loss() -> None:
    want = authored_tool()
    got = Contract(
        name=want.name,
        description=want.description,
        params=(want.params[0], Param("steps", "array", None, want.params[1].description)),
        closed=True,
        runtime="lossy",
    )
    assert [item.kind for item in losses(want, got)] == ["items_type"]


def test_an_open_schema_is_a_loss() -> None:
    want = authored_tool()
    got = Contract(want.name, want.description, want.params, closed=False, runtime="open")
    assert [item.kind for item in losses(want, got)] == ["closed"]


def test_a_vanished_parameter_reports_once_not_five_times() -> None:
    """The loss is that the argument is gone, not that five of its fields are."""
    want = authored_tool()
    got = Contract(want.name, want.description, (want.params[0],), closed=True, runtime="lossy")
    assert [item.kind for item in losses(want, got)] == ["param_missing"]


def test_a_rewrapped_description_is_not_a_loss() -> None:
    """Two runtimes rewrap the summary. Rewrapping is not dropping."""
    want = authored_tool()
    got = Contract(
        want.name,
        f"<summary>{want.description}</summary>",
        want.params,
        closed=True,
        runtime="xml",
    )
    assert losses(want, got) == ()


def test_a_leaked_docstring_is_reported() -> None:
    want = authored_tool()
    got = Contract(
        want.name,
        want.description + "\n\n    Args:\n        goal_id: The id.\n",
        want.params,
        closed=True,
        runtime="leaky",
    )
    assert leaks(got) is True
    assert [item.kind for item in losses(want, got)] == ["docstring_leak"]


def test_leaking_and_dropping_are_independent() -> None:
    """Measured: one runtime leaks the Returns block and keeps every description."""
    want = authored_tool()
    tidy_but_leaky = Contract(
        want.name,
        want.description + "\n\nReturns:\n    The ids.",
        want.params,
        closed=True,
        runtime="strandsish",
    )
    assert leaks(tidy_but_leaky) is True
    assert dropped(want, tidy_but_leaky) == ()


# --- fidelity ---------------------------------------------------------------


def test_fidelity_of_a_contract_against_itself_is_one() -> None:
    score = fidelity(authored_tool(), authored_tool())
    assert score.rate == pytest.approx(1.0)
    assert score.losses == ()


def test_the_denominator_counts_the_claims_the_author_made() -> None:
    """A well-documented tool has more to lose than a bare one, which is right."""
    rich = fidelity(authored_tool(), authored_tool())
    bare = Contract("t", "", (Param("a"),), closed=False)
    assert fidelity(bare, bare).total < rich.total


def test_a_leak_is_a_loss_but_not_a_denominator() -> None:
    want = authored_tool()
    leaky = Contract(
        want.name, want.description + "\n\nArgs:\n  x", want.params, closed=True, runtime="leaky"
    )
    assert fidelity(want, leaky).total == fidelity(want, want).total
    assert fidelity(want, leaky).kept == fidelity(want, want).kept


def test_two_runtimes_can_score_the_same_and_differ(capsys: pytest.CaptureFixture[str]) -> None:
    """The reason the rate is never returned on its own."""
    want = authored_tool()
    open_only = Contract(want.name, want.description, want.params, closed=False, runtime="a")
    open_and_leaky = Contract(
        want.name, want.description + "\n\nReturns:\n  x", want.params, closed=False, runtime="b"
    )
    first, second = fidelity(want, open_only), fidelity(want, open_and_leaky)
    assert first.rate == second.rate
    assert {item.kind for item in first.losses} != {item.kind for item in second.losses}
    assert "docstring_leak" in second.describe()


def test_portable_names_the_runtimes_that_lose_nothing() -> None:
    want = authored_tool()
    clean = Contract(want.name, want.description, want.params, closed=True, runtime="clean")
    lossy = Contract(want.name, want.description, want.params, closed=False, runtime="lossy")
    assert portable(want, [clean, lossy]) == ("clean",)


# --- invented ---------------------------------------------------------------


def test_a_description_nobody_wrote_is_invented() -> None:
    bare = Contract("plan_steps", "", (Param("goal_id", "integer"),))
    filled = Contract(
        "plan_steps", "", (Param("goal_id", "integer", None, "Parameter goal_id"),), runtime="r"
    )
    assert invented(bare, filled) == ("goal_id",)


def test_a_description_the_author_wrote_is_not_invented() -> None:
    assert invented(authored_tool(), authored_tool()) == ()


# --- on_incomplete ----------------------------------------------------------


def test_refusing_to_build_is_raises() -> None:
    assert on_incomplete(None, "ValueError: invalid Google-style docstring") == "raises"


def test_no_parameter_descriptions_is_drops() -> None:
    bare = Contract("t", "d", (Param("a", "string"), Param("b", "integer")), runtime="r")
    assert on_incomplete(bare, None) == "drops"


def test_any_parameter_description_is_invents() -> None:
    filled = Contract("t", "d", (Param("a", "string", None, "Parameter a"),), runtime="r")
    assert on_incomplete(filled, None) == "invents"


def test_on_incomplete_needs_something_to_read() -> None:
    with pytest.raises(ConfigError):
        on_incomplete(None, None)


# --- handling a bad argument ------------------------------------------------


def test_a_body_that_ran_means_nothing_was_validated() -> None:
    check = ArgumentCheck("smolagentsish", body_ran=1, returned='{"goal_id": "one"}')
    assert handling(check) == "executed"


def test_an_exception_out_through_the_caller_is_raised() -> None:
    assert handling(ArgumentCheck("r", body_ran=0, raised="ValidationError: ...")) == "raised"


def test_a_result_the_model_can_read_is_returned() -> None:
    check = ArgumentCheck("r", body_ran=0, returned="error: goal_id must be an integer")
    assert handling(check) == "returned"


def test_returning_the_error_and_naming_the_argument_are_separate_columns() -> None:
    vague = ArgumentCheck(
        "r",
        returned="An error occurred. Please try again.",
        message="An error occurred. Please try again.",
    )
    precise = ArgumentCheck(
        "s", returned="- goal_id: must be an integer", message="- goal_id: must be an integer"
    )
    assert handling(vague) == handling(precise) == "returned"
    assert actionable(vague, "goal_id") is False
    assert actionable(precise, "goal_id") is True


def test_a_failing_tool_is_classified_on_the_exception_not_the_body() -> None:
    """The body running is what a failing tool does, so it carries no information."""
    returned = ArgumentCheck("r", body_ran=1, returned="Error: board is locked", message="...")
    raised = ArgumentCheck("s", body_ran=1, raised="RuntimeError: board is locked")
    assert handling(returned) == handling(raised) == "executed"
    assert on_failure(returned) == "returned"
    assert on_failure(raised) == "raised"


def test_an_argument_check_round_trips_through_json() -> None:
    check = ArgumentCheck("r", 1, "out", "boom", "msg")
    assert ArgumentCheck.from_json(check.to_json()) == check


# --- the prefix cost --------------------------------------------------------


def test_a_leaked_docstring_costs_more_prefix_than_a_sentence() -> None:
    """One variable at a time: same parameters, longer description.

    The first version of this test also stripped the parameter descriptions from
    the leaky contract, so it compared two contracts differing in two ways and
    failed -- dropping two descriptions saves more than pasting one docstring
    costs. Whether the trade nets out is a question about the real recordings,
    and ``test_ports.py`` asks it there.
    """
    want = authored_tool()
    leaky = Contract(
        want.name,
        want.description + "\n\n    Args:\n        goal_id: The id of the goal to break down.\n",
        want.params,
        closed=True,
        runtime="leaky",
    )
    assert prefix_chars([leaky]) > prefix_chars([want])


def test_the_prefix_cost_is_stable_across_two_identical_calls() -> None:
    assert prefix_chars([authored_tool()]) == prefix_chars([authored_tool()])


# --- the bound --------------------------------------------------------------


def test_a_step_counter_is_not_a_budget() -> None:
    assert bounds_a_resource(Bound("r", "max_steps", ("steps",))) is False


def test_a_token_or_cost_cap_is_a_budget() -> None:
    assert bounds_a_resource(Bound("r", "UsageLimits", ("requests", "tokens", "cost"))) is True


def test_a_stopwatch_bounds_latency_rather_than_spend() -> None:
    assert bounds_a_resource(Bound("r", "max_execution_time", ("steps", "time"))) is False


def test_a_bound_round_trips_through_json() -> None:
    bound = Bound("r", "knob", ("tokens",), "before", True)
    assert Bound.from_json(bound.to_json()) == bound


# --- accounting -------------------------------------------------------------


def test_a_field_the_runtime_hands_you_is_a_field() -> None:
    surface = Surface("r", "1.0", result=("final_output", "stop_reason"), usage=("cost",))
    found = {item.field: item for item in accounting(surface)}
    assert found["answer"].kind == "field"
    assert found["answer"].path == "final_output"
    assert found["stop"].kind == "field"
    assert found["cost_usd"].kind == "field"


def test_a_field_you_must_walk_a_list_for_is_derived() -> None:
    surface = Surface("r", "1.0", result=("new_items",))
    found = {item.field: item for item in accounting(surface)}
    assert found["tool_calls"].kind == "derived"
    assert found["tool_calls"].path == "new_items"
    assert found["steps"].kind == "derived"


def test_a_field_with_nothing_behind_it_is_absent() -> None:
    surface = Surface("r", "1.0", result=("output",))
    assert "tool_errors" in absent(surface)
    assert "repeats" in absent(surface)


def test_accounting_computes_rather_than_asserts() -> None:
    """A field moves the moment somebody records it. Part 16's rule, one level up."""
    before = Surface("r", "1.0", result=("output",))
    after = Surface("r", "1.1", result=("output", "tool_errors"))
    assert "tool_errors" in absent(before)
    assert "tool_errors" not in absent(after)


def test_an_empty_surface_is_missing_everything() -> None:
    assert absent(Surface("graph", "1.0")) == tuple(sorted(RECORD_FIELDS))


def test_every_record_field_has_at_least_its_own_name_as_an_alias() -> None:
    """Otherwise a runtime that spells it our way would be reported as absent."""
    for name in RECORD_FIELDS:
        assert name in ALIASES[name], name


def test_a_surface_round_trips_through_json() -> None:
    surface = Surface("r", "1.0", ("a",), ("b",), Bound("r", "k", ("tokens",), "before", True))
    assert Surface.from_json(surface.to_json()) == surface
