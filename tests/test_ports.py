"""Every claim Part 17 makes about a runtime, checked against the recording.

Two layers, and the asymmetry between them is the dependency decision showing
through:

* **Offline** -- the committed ``data/contracts.json``, which is what the
  chapter quotes and the graded exercise is scored against. Runs everywhere.
* **Live** -- ``langchain_core``, re-derived right now. It arrives with the Part
  16 extra, which CI installs, so a LangChain release that changes what ``@tool``
  makes of a docstring fails this build instead of quietly making the chapter
  wrong. The other five runtimes are not installed anywhere in this repository
  and the tests that would need them assert that they are *not* importable,
  which is the branch every offline reader is on.
"""

from __future__ import annotations

import json
import pathlib

import pytest

from fsllm import ports
from fsllm.contract import (
    absent,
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
    prefix_chars,
)
from fsllm.errors import ConfigError

DATA = (
    pathlib.Path(__file__).resolve().parents[1] / "parts" / "part-17-framework-landscape" / "data"
)

needs_langchain = pytest.mark.skipif(
    not ports.available("langchain"), reason="the langgraph extra is not installed"
)


@pytest.fixture(scope="module")
def observations() -> dict[str, ports.Observation]:
    return ports.load_observations(DATA / "contracts.json")


@pytest.fixture(scope="module")
def facts() -> dict[str, object]:
    raw: dict[str, object] = json.loads((DATA / "facts.json").read_text(encoding="utf-8"))
    return raw


# --- the recording itself ---------------------------------------------------


def test_every_runtime_was_recorded(observations: dict[str, ports.Observation]) -> None:
    assert set(observations) == set(ports.RUNTIMES)
    assert len(ports.RUNTIMES) == 8


def test_every_runtime_derived_every_tool(observations: dict[str, ports.Observation]) -> None:
    for name, observed in observations.items():
        assert len(observed.contracts) == len(ports.PROBE_TOOLS), name


def test_every_observation_carries_the_version_it_was_taken_at(
    observations: dict[str, ports.Observation],
) -> None:
    for name, observed in observations.items():
        assert observed.version, name


def test_a_file_with_no_declared_source_is_refused(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "contracts.json"
    path.write_text(json.dumps({"observations": []}), encoding="utf-8")
    with pytest.raises(ConfigError, match="declares no 'source'"):
        ports.load_observations(path)


def test_an_authored_file_is_refused_where_a_recording_is_required(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "contracts.json"
    path.write_text(json.dumps({"source": "authored", "observations": []}), encoding="utf-8")
    with pytest.raises(ConfigError, match="must be recorded"):
        ports.load_observations(path)


# --- what the stimulus claims -----------------------------------------------


def test_the_authored_contract_matches_the_docstrings_it_claims_to_read() -> None:
    """The one place this part could measure its own typing mistake instead."""
    for fn in ports.PROBE_TOOLS:
        for name, text in ports.AUTHORED_DESCRIPTIONS[fn.__name__].items():
            assert text in (fn.__doc__ or ""), f"{fn.__name__}/{name}"


def test_the_authored_contract_is_closed_and_strict() -> None:
    for fn in ports.PROBE_TOOLS:
        contract = ports.authored(fn.__name__)
        assert contract.closed is True
        assert contract.strict is True


def test_an_unknown_tool_has_no_authored_contract() -> None:
    with pytest.raises(ConfigError):
        ports.authored("no_such_tool")


# --- what each runtime kept -------------------------------------------------


def test_three_runtimes_lose_nothing_and_five_lose_something(
    observations: dict[str, ports.Observation],
) -> None:
    report = ports.compare(observations)
    assert report.clean() == ("none", "openai-agents", "pydantic-ai")


def test_the_commonest_loss_is_an_open_schema(
    observations: dict[str, ports.Observation],
) -> None:
    """Five of eight ship ``additionalProperties`` open. Part 04's ``harden`` closes it."""
    open_schemas = sorted(
        name
        for name, observed in observations.items()
        if not (observed.contract("plan_steps") or ports.authored("plan_steps")).closed
    )
    assert len(open_schemas) == 5
    assert "none" not in open_schemas


def test_two_runtimes_score_the_same_and_lose_different_things(
    observations: dict[str, ports.Observation],
) -> None:
    """Why the report publishes losses. Measured, not hypothetical."""
    report = ports.compare(observations)

    def rate(name: str) -> float:
        rows = report.for_runtime(name)
        return sum(r.kept for r in rows) / sum(r.total for r in rows)

    def kinds(name: str) -> set[str]:
        return {item.kind for row in report.for_runtime(name) for item in row.losses}

    assert rate("smolagents") == pytest.approx(rate("strands"))
    assert kinds("smolagents") != kinds("strands")


def test_two_runtimes_relocate_the_descriptions_into_the_tool_description(
    observations: dict[str, ports.Observation],
) -> None:
    relocating = sorted(
        name
        for name, observed in observations.items()
        if (contract := observed.contract("plan_steps")) is not None
        and "Args:" in contract.description
    )
    assert relocating == ["crewai", "langchain-default"]
    for name in relocating:
        contract = observations[name].contract("plan_steps")
        assert contract is not None
        assert dropped(ports.authored("plan_steps"), contract) == ("goal_id", "steps")


def test_one_runtime_leaks_a_section_and_keeps_every_description(
    observations: dict[str, ports.Observation],
) -> None:
    contract = observations["strands"].contract("plan_steps")
    assert contract is not None
    assert leaks(contract) is True
    assert dropped(ports.authored("plan_steps"), contract) == ()


def test_the_default_of_one_library_is_its_lossy_branch(
    observations: dict[str, ports.Observation],
) -> None:
    """Same decorator, same function. ``parse_docstring`` defaults to False."""
    good = observations["langchain"].contract("plan_steps")
    default = observations["langchain-default"].contract("plan_steps")
    assert good is not None and default is not None
    want = ports.authored("plan_steps")
    assert len(losses(want, default)) > len(losses(want, good))
    assert dropped(want, good) == ()
    assert dropped(want, default) == ("goal_id", "steps")


def test_a_normalised_contract_says_it_is_normalised(
    observations: dict[str, ports.Observation],
) -> None:
    """smolagents emits its own ``inputs`` dict, not JSON Schema."""
    for contract in observations["smolagents"].contracts:
        assert contract.schema_native is False
    for contract in observations["pydantic-ai"].contracts:
        assert contract.schema_native is True


# --- the incomplete docstring -----------------------------------------------


def test_all_three_behaviours_on_an_incomplete_docstring_occur(
    observations: dict[str, ports.Observation],
) -> None:
    behaviours = {
        name: on_incomplete(observed.incomplete, observed.incomplete_error)
        for name, observed in observations.items()
    }
    assert set(behaviours.values()) == {"raises", "drops", "invents"}
    assert behaviours["smolagents"] == "raises"
    assert behaviours["langchain"] == "raises"
    assert behaviours["strands"] == "invents"


def test_the_inventing_runtime_wrote_a_description_nobody_asked_for(
    observations: dict[str, ports.Observation],
) -> None:
    """A field that is present, useless, and passes every check for presence."""
    bare = observations["strands"].incomplete
    assert bare is not None
    assert invented(ports.authored("plan_steps_bare"), bare) == ("goal_id", "steps")
    assert all(item.description.startswith("Parameter ") for item in bare.params)


def test_writing_the_schema_by_hand_removes_the_parser_not_the_mistake(
    observations: dict[str, ports.Observation],
) -> None:
    """The baseline drops a missing description as silently as three frameworks do."""
    observed = observations["none"]
    assert on_incomplete(observed.incomplete, observed.incomplete_error) == "drops"


# --- a forbidden argument ---------------------------------------------------


def test_exactly_one_runtime_runs_the_body_with_a_forbidden_argument(
    observations: dict[str, ports.Observation],
) -> None:
    executed = sorted(
        name
        for name, observed in observations.items()
        if observed.bad_argument is not None and handling(observed.bad_argument) == "executed"
    )
    assert executed == ["smolagents"]


def test_that_runtime_published_the_type_it_does_not_enforce(
    observations: dict[str, ports.Observation],
) -> None:
    contract = observations["smolagents"].contract("plan_steps")
    assert contract is not None
    param = contract.param("goal_id")
    assert param is not None and param.type == "integer"
    check = observations["smolagents"].bad_argument
    assert check is not None and '"goal_id": "one"' in (check.returned or "")


def test_returning_the_error_and_naming_the_argument_are_different_columns(
    observations: dict[str, ports.Observation],
) -> None:
    returning = sorted(
        name
        for name, observed in observations.items()
        if observed.bad_argument is not None and handling(observed.bad_argument) == "returned"
    )
    assert returning == ["none", "openai-agents", "strands"]
    naming = sorted(
        name
        for name in returning
        if actionable(observations[name].bad_argument, "goal_id")  # type: ignore[arg-type]
    )
    assert naming == ["none", "strands"]


def test_a_failing_tool_is_data_on_three_runtimes_and_an_exception_on_five(
    observations: dict[str, ports.Observation],
) -> None:
    outcomes = {
        name: on_failure(observed.failing_tool)
        for name, observed in observations.items()
        if observed.failing_tool is not None
    }
    assert sorted(k for k, v in outcomes.items() if v == "returned") == [
        "none",
        "openai-agents",
        "strands",
    ]
    assert len([v for v in outcomes.values() if v == "raised"]) == 5


# --- the prefix cost --------------------------------------------------------


def test_the_same_three_tools_cost_half_as_much_again_on_one_runtime(
    observations: dict[str, ports.Observation],
) -> None:
    costs = {name: prefix_chars(list(o.contracts)) for name, o in observations.items()}
    assert max(costs.values()) / min(costs.values()) > 1.4
    assert max(costs, key=lambda k: costs[k]) == "pydantic-ai"


def test_relocating_the_descriptions_costs_more_than_dropping_them_saves(
    observations: dict[str, ports.Observation],
) -> None:
    """The trade the unit test deliberately did not try to settle."""
    costs = {name: prefix_chars(list(o.contracts)) for name, o in observations.items()}
    assert costs["crewai"] > costs["none"]
    assert costs["langchain-default"] > costs["langchain"]


# --- the bound --------------------------------------------------------------


def test_every_runtime_has_a_bound_and_most_of_them_count_occasions() -> None:
    budgets = sorted(r for r in ports.RUNTIMES if bounds_a_resource(ports.BOUNDS[r]))
    assert budgets == ["none", "pydantic-ai", "strands"]


def test_the_gate_precedes_the_call_on_exactly_one_third_party_runtime() -> None:
    early = sorted(r for r in ports.RUNTIMES if ports.BOUNDS[r].gate == "before")
    assert early == ["none", "pydantic-ai"]


def test_a_breach_returns_the_run_so_far_on_two_runtimes() -> None:
    partial = sorted(r for r in ports.RUNTIMES if ports.BOUNDS[r].partial)
    assert partial == ["none", "strands"]


def test_one_runtime_bounds_wall_clock_and_that_is_not_a_budget() -> None:
    crewai = ports.BOUNDS["crewai"]
    assert "time" in crewai.counts
    assert bounds_a_resource(crewai) is False


# --- the record -------------------------------------------------------------


def test_three_of_part_thirteens_fields_are_absent_from_every_runtime(
    observations: dict[str, ports.Observation],
) -> None:
    """Not hidden -- absent. The three are what Parts 13 to 15 are built on."""
    gaps = [
        set(absent(observed.surface))
        for name, observed in observations.items()
        if observed.surface is not None and name != "none"
    ]
    assert set.intersection(*gaps) == {"tool_errors", "parse_errors", "repeats"}


def test_the_baseline_records_all_nine(observations: dict[str, ports.Observation]) -> None:
    surface = observations["none"].surface
    assert surface is not None
    assert absent(surface) == ()


def test_the_graph_runtime_records_none_of_them(
    observations: dict[str, ports.Observation],
) -> None:
    """Part 16's finding, restated by the same instrument: a checkpoint holds channels."""
    surface = observations["langchain"].surface
    assert surface is not None
    assert len(absent(surface)) == 9


def test_the_best_third_party_record_still_misses_four(
    observations: dict[str, ports.Observation],
) -> None:
    ranked = sorted(
        (
            (len(absent(o.surface)), name)
            for name, o in observations.items()
            if o.surface is not None and name != "none"
        )
    )
    assert ranked[0] == (4, "pydantic-ai")


# --- the gates --------------------------------------------------------------


def test_none_of_the_five_ported_runtimes_is_installed_here() -> None:
    """The branch every offline reader is on, asserted rather than assumed."""
    for name in ("smolagents", "openai-agents", "pydantic-ai", "strands", "crewai"):
        assert ports.available(name) is False, name
        assert ports.version(name) is None
        with pytest.raises(ConfigError, match="does not install it"):
            ports.derive(name, ports.plan_steps)


def test_an_unknown_runtime_is_refused() -> None:
    with pytest.raises(ConfigError, match="unknown runtime"):
        ports.available("autogen")


def test_every_runtime_has_an_import_a_distribution_and_a_bound() -> None:
    for name in ports.RUNTIMES:
        assert name in ports.IMPORTS
        assert name in ports.DISTRIBUTIONS
        assert name in ports.BOUNDS


# --- live: the one row CI re-derives ----------------------------------------


@needs_langchain
def test_the_live_langchain_derivation_still_matches_the_recording(
    observations: dict[str, ports.Observation],
) -> None:
    for fn in ports.PROBE_TOOLS:
        live = ports.derive("langchain", fn)
        recorded = observations["langchain"].contract(fn.__name__)
        assert recorded is not None
        assert live == recorded, fn.__name__


@needs_langchain
def test_the_live_default_is_still_the_lossy_branch() -> None:
    good = ports.derive("langchain", ports.plan_steps)
    default = ports.derive("langchain-default", ports.plan_steps)
    want = ports.authored("plan_steps")
    assert dropped(want, good) == ()
    assert dropped(want, default) == ("goal_id", "steps")
    assert leaks(default) is True


@needs_langchain
def test_the_live_opt_in_still_refuses_an_incomplete_docstring() -> None:
    with pytest.raises(ValueError, match="docstring"):
        ports.derive("langchain", ports.plan_steps_bare)


@needs_langchain
def test_the_live_bound_knob_still_exists() -> None:
    for name in ("none", "langchain", "langchain-default"):
        assert ports.verify_bound(name) is None


@needs_langchain
def test_the_probe_wrapper_does_not_hide_the_signature() -> None:
    """The bug the generator's properties caught, kept as a regression.

    Every runtime builds its argument model from :func:`inspect.signature`. A
    counter attached without ``functools.wraps`` presents ``(*args, **kwargs)``,
    so every runtime derives an empty schema and accepts anything -- and the
    measurement reports that three runtimes do no validation when they all do.
    """
    check = ports.probe_argument("langchain", ports.plan_steps, {"goal_id": "one", "steps": ["a"]})
    assert check.body_ran == 0
    assert handling(check) == "raised"


def test_the_footprint_is_the_evidence_for_not_installing_them() -> None:
    """Lives here rather than in the grader: it checks the fixture, not the learner."""
    raw = json.loads((DATA / "footprint.json").read_text(encoding="utf-8"))
    assert raw["source"] == "recorded"
    rows = raw["footprints"]
    assert len(rows) == 5
    assert sum(int(row["size_mb"]) for row in rows) == 907
    assert sum(int(row["wheels"]) for row in rows) == 352
    heaviest = max(rows, key=lambda row: int(row["size_mb"]))
    assert heaviest["runtime"] == "crewai"
    assert "onnxruntime" in " ".join(heaviest["inference_runtime"])
    assert all(not row["inference_runtime"] for row in rows if row["runtime"] != "crewai")


@needs_langchain
def test_our_own_derivation_loses_nothing() -> None:
    for fn in ports.PROBE_TOOLS:
        assert fidelity(ports.authored(fn.__name__), ports.derive("none", fn)).losses == ()
