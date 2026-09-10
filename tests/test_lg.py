"""Does our model of the semantics actually model LangGraph's?

Two layers, and both matter:

* **Offline** -- our runs against the committed recording. Runs everywhere,
  including without the extra, and is what the graded exercise stands on.
* **Live** -- our runs against the library, right now. Skipped when the extra is
  absent; CI installs it, so a LangGraph release that changes one of these
  semantics fails this build rather than quietly making the chapter wrong.
"""

from __future__ import annotations

import json
import pathlib

import pytest

from fsllm import lg
from fsllm.pregel import (
    END,
    Command,
    GraphError,
    GraphLimits,
    GraphSpec,
    InvalidUpdate,
    MemoryCheckpointer,
    NodeSpec,
    Schema,
    as_spec,
    dropped,
    interface,
    load_specs,
    lost_writes,
    replays,
    shape,
)

DATA = pathlib.Path(__file__).resolve().parents[1] / "parts" / "part-16-langgraph" / "data"
BOUND = 25

needs_langgraph = pytest.mark.skipif(
    not lg.available(), reason="the langgraph extra is not installed"
)


@pytest.fixture(scope="module")
def specs() -> dict[str, GraphSpec]:
    return {s.name: s for s in load_specs(DATA / "specs.json")}


@pytest.fixture(scope="module")
def observations() -> dict[str, lg.Observation]:
    return lg.load_observations(DATA / "observations.json")


@pytest.fixture(scope="module")
def ours(specs) -> dict[str, tuple]:
    """Run every spec on our model, resuming the one that interrupts."""
    out: dict[str, tuple] = {}
    for name, spec in specs.items():
        graph = as_spec(spec, checkpointer=MemoryCheckpointer())
        limits = GraphLimits(max_supersteps=BOUND)
        try:
            first = graph.invoke(dict(spec.inputs), limits=limits, thread=name)
        except InvalidUpdate:
            continue
        if first.interrupted and spec.resume is not None:
            out[name] = (
                first,
                graph.invoke(Command(resume=spec.resume), limits=limits, thread=name),
            )
        else:
            out[name] = (first,)
    return out


# --- the fixtures themselves ----------------------------------------------


def test_the_fixture_declares_where_it_came_from(observations):
    raw = json.loads((DATA / "observations.json").read_text(encoding="utf-8"))
    assert raw["source"] == "recorded"
    assert raw["version"], "a claim about a library needs the version it was measured on"
    assert all(o.version for o in observations.values())


def test_load_observations_refuses_an_authored_file(tmp_path):
    path = tmp_path / "obs.json"
    path.write_text(json.dumps({"source": "authored", "observations": []}), encoding="utf-8")
    with pytest.raises(GraphError):
        lg.load_observations(path)


def test_load_observations_refuses_a_file_with_no_source(tmp_path):
    path = tmp_path / "obs.json"
    path.write_text(json.dumps({"observations": []}), encoding="utf-8")
    with pytest.raises(GraphError):
        lg.load_observations(path)


def test_there_are_ten_specs_and_ten_recordings(specs, observations):
    assert len(specs) == 10
    assert set(specs) == set(observations)


# --- offline conformance ---------------------------------------------------


def test_our_model_conforms_to_the_recording_on_every_spec_it_finished(ours, observations):
    report = lg.conformance(ours, observations)
    assert report.differing() == (), report.render()
    assert report.rate == 1.0


def test_the_bound_is_a_declared_difference_not_a_conformance_failure(ours, observations):
    agreement = lg.agree(ours["runaway_cycle"], observations["runaway_cycle"])
    assert agreement.agrees
    assert any("partial trace" in n for n in agreement.notes)
    # ...and the substance of the difference: they keep nothing, we keep the run.
    assert observations["runaway_cycle"].error == "GraphRecursionError"
    assert ours["runaway_cycle"][0].stop == "supersteps"
    assert len(ours["runaway_cycle"][0].values["log"]) == BOUND


def test_the_recording_shows_the_loud_half_of_the_unreduced_key(observations):
    assert observations["unreduced_parallel"].error == "InvalidUpdateError"
    assert "findings" in observations["unreduced_parallel"].message
    # A raised superstep has no stable account of what got through, so the
    # comparison stops at the outcome and says so rather than pretending.
    agreement = lg.agree(
        as_spec(  # a trace of the same graph, minus the collision
            GraphSpec(
                name="unreduced_parallel",
                channels={"findings": "add", "log": "add"},
                nodes=(
                    NodeSpec("search", writes={"findings": ["from-search"], "log": ["search"]}),
                    NodeSpec("browse", writes={"findings": ["from-browse"], "log": ["browse"]}),
                ),
                entry=("search", "browse"),
                edges=(("search", END), ("browse", END)),
                inputs={"findings": [], "log": []},
            )
        ).invoke({"findings": [], "log": []}),
        observations["unreduced_parallel"],
    )
    assert any("not compared" in n for n in agreement.notes)


def test_and_the_silent_half_on_the_same_schema(observations, ours):
    seq = observations["unreduced_sequential"]
    assert seq.error is None
    assert seq.values["findings"] == ["from-browse"]
    assert len(lost_writes(ours["unreduced_sequential"][0])) == 1


def test_a_rename_reorders_the_reduced_list_in_the_library(observations):
    assert observations["name_order"].values["seq"] == ["B", "S"]
    assert observations["name_order_renamed"].values["seq"] == ["S", "B"]


def test_tasks_are_recorded_as_a_multiset_because_the_order_is_not_stable(observations):
    for name, got in observations.items():
        assert list(got.tasks) == sorted(got.tasks), name


def test_the_library_puts_two_hundred_sends_in_two_supersteps(observations, ours):
    wide = observations["fan_out_wide"]
    assert wide.supersteps == 2
    assert len(wide.tasks) == 201
    assert shape(ours["fan_out_wide"][0]) == (1, 200)


def test_the_library_replays_the_interrupted_node_body_exactly_once(observations, ours):
    assert observations["interrupt_resume"].replays == {"review": 1}
    assert replays(*ours["interrupt_resume"]) == {"review": 1}


def test_the_library_does_not_double_the_channel_writes(observations):
    assert observations["interrupt_resume"].values["log"] == ["before", "review", "after"]


def test_the_recorded_subgraph_drops_both_directions_in_silence():
    raw = json.loads((DATA / "subgraph.json").read_text(encoding="utf-8"))
    assert raw["source"] == "recorded"
    assert raw["raised"] is False
    outer = Schema.of(**dict.fromkeys(raw["outer_channels"]))
    inner = Schema.of(**dict.fromkeys(raw["inner_channels"]))
    assert interface(outer, inner) == ("out",)
    assert dropped(outer, inner) == (("ask",), ("secret",))
    # The parent's 'ask' never reached the child, so the child answered "?".
    assert raw["values"]["out"] == "answered:?"
    assert "secret" not in raw["values"]


# --- the measured facts ----------------------------------------------------


@pytest.fixture(scope="module")
def facts() -> dict:
    raw = json.loads((DATA / "facts.json").read_text(encoding="utf-8"))
    assert raw["source"] == "recorded"
    assert raw["version"]
    return raw


def test_the_default_depth_bound_is_not_the_number_the_pool_quotes(facts):
    assert facts["default_recursion_limit"] == 10007
    assert facts["recursion_limit_counts"] == "supersteps"


def test_durability_destabilises_the_execution_order(facts):
    # One order over 100 runs without a checkpointer; more than one with.
    assert facts["distinct_execution_orders_plain"] == 1
    assert facts["distinct_execution_orders_durable"] > 1
    # And the state never moved either way, which is the half that is safe.
    assert facts["distinct_reduced_values"] == 1


def test_a_checkpoint_carries_no_accounting_at_all(facts):
    assert facts["accounting_in_checkpoints"] == {
        "usage": False,
        "cost": False,
        "prompt_tokens": False,
        "attempts": False,
    }
    assert "usage" not in facts["checkpoint_fields"]
    assert set(facts["checkpoint_metadata_keys"]) == {"parents", "source", "step"}


def test_a_durable_checkpointer_is_not_in_the_box(facts):
    assert facts["durable_checkpointer_in_the_box"] is False


# --- the report ------------------------------------------------------------


def test_a_disagreement_is_reported_rather_than_swallowed(ours, observations):
    wrong = lg.Observation(
        spec="name_order",
        values={"seq": ["S", "B"]},  # the renamed graph's answer
        error=None,
        message="",
        tasks=("browse", "search"),
        supersteps=1,
        version="fake",
    )
    agreement = lg.agree(ours["name_order"], wrong)
    assert not agreement.agrees
    assert not agreement.values
    assert "differs on values" in agreement.describe()


def test_the_report_renders_every_spec(ours, observations):
    rendered = lg.conformance(ours, observations).render()
    assert "conformance:" in rendered
    for name in ours:
        assert name in rendered


def test_an_empty_report_does_not_divide_by_zero():
    assert lg.Report(()).rate == 0.0


# --- the gate --------------------------------------------------------------


def test_available_and_version_agree_with_each_other():
    assert (lg.version() is not None) == lg.available()


@pytest.mark.skipif(lg.available(), reason="the extra is installed")
def test_without_the_extra_the_live_entry_points_say_so_clearly():
    with pytest.raises(GraphError) as excinfo:
        lg.build(
            GraphSpec(
                name="x",
                channels={"log": "add"},
                nodes=(NodeSpec("a", writes={"log": ["a"]}),),
                entry=("a",),
                edges=(("a", END),),
            )
        )
    assert "extra" in str(excinfo.value)


# --- live: the same checks against the library as it is right now -----------


@needs_langgraph
def test_live_the_library_still_behaves_the_way_we_recorded_it(specs, ours):
    fresh = {
        name: lg.observe(spec, resume=spec.resume, recursion_limit=BOUND)
        for name, spec in specs.items()
    }
    report = lg.conformance(ours, fresh)
    assert report.differing() == (), report.render()


@needs_langgraph
def test_live_the_recording_matches_the_installed_library(specs, observations):
    for name, spec in specs.items():
        fresh = lg.observe(spec, resume=spec.resume, recursion_limit=BOUND)
        was = observations[name]
        assert fresh.values == was.values, name
        assert fresh.error == was.error, name
        assert fresh.tasks == was.tasks, name
        assert fresh.supersteps == was.supersteps, name


@needs_langgraph
def test_live_the_default_recursion_limit_still_matches_the_recording():
    """It is 10007 on 1.2.11, and settable from the environment.

    Recorded because it is the single most-quoted number about this library and
    the pool's sources all say 25. If a release moves it, this test says so.
    """
    from langgraph._internal._config import DEFAULT_RECURSION_LIMIT

    assert DEFAULT_RECURSION_LIMIT >= 25
    assert DEFAULT_RECURSION_LIMIT == 10007, "the default moved; update the chapter"


@needs_langgraph
def test_live_a_checkpoint_still_carries_no_accounting(specs):
    graph = lg.build(specs["reduced_sequential"], checkpointer=_saver())
    config = {"configurable": {"thread_id": "acct"}}
    graph.invoke(dict(specs["reduced_sequential"].inputs), config)
    blob = repr(list(graph.get_state_history(config))).lower()
    for absent in ("usage", "cost", "prompt_tokens", "attempts"):
        assert absent not in blob


def _saver():
    from langgraph.checkpoint.memory import InMemorySaver

    return InMemorySaver()


@needs_langgraph
def test_live_sqlite_durability_is_not_in_the_box():
    """`langgraph` does not ship a durable checkpointer. Worth knowing before you promise one."""
    with pytest.raises(ImportError):
        import langgraph.checkpoint.sqlite  # noqa: F401
