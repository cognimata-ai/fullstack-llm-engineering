"""The state semantics, checked without a framework, a model or a network."""

from __future__ import annotations

import json
from operator import add as op_add
from typing import Annotated

import pytest
from typing_extensions import TypedDict

from fsllm.pregel import (
    ADD,
    END,
    START,
    Channel,
    Command,
    FileCheckpointer,
    GraphError,
    GraphLimits,
    GraphSpec,
    InvalidUpdate,
    MemoryCheckpointer,
    NodeSpec,
    Pregel,
    Schema,
    Send,
    StateGraph,
    accounting,
    add,
    add_unique,
    as_spec,
    dropped,
    fork,
    history,
    interface,
    interrupt,
    keep_max,
    last_value,
    load_specs,
    lost_writes,
    order_sensitive,
    replays,
    schema_of,
    shape,
    union,
)


class Findings(TypedDict):
    findings: list
    log: Annotated[list, op_add]


def _writer(name: str) -> object:
    def node(state):
        return {"findings": [f"from-{name}"], "log": [name]}

    return node


def _parallel() -> Pregel:
    g = StateGraph(Findings)
    g.add_node("search", _writer("search"))
    g.add_node("browse", _writer("browse"))
    g.add_edge(START, "search")
    g.add_edge(START, "browse")
    g.add_edge("search", END)
    g.add_edge("browse", END)
    return g.compile()


def _sequential(reducer=None) -> Pregel:
    schema = schema_of(Findings)
    if reducer is not None:
        schema = Schema({**schema.channels, "findings": Channel("findings", reducer, list)})
    g = StateGraph(schema)
    g.add_node("search", _writer("search"))
    g.add_node("browse", _writer("browse"))
    g.add_edge(START, "search")
    g.add_edge("search", "browse")
    g.add_edge("browse", END)
    return g.compile()


# --- reducers --------------------------------------------------------------


def test_a_key_with_no_reducer_is_the_defect_and_the_schema_says_so():
    assert schema_of(Findings).unreduced() == ("findings",)


def test_last_value_keeps_the_incoming_write():
    assert last_value(["old"], ["new"]) == ["new"]


def test_add_is_concatenation_and_tolerates_a_missing_side():
    assert add(["a"], ["b"]) == ["a", "b"]
    assert add(None, ["b"]) == ["b"]
    assert add(["a"], None) == ["a"]


def test_add_unique_drops_duplicates_but_is_still_order_sensitive():
    # Dedup and commutativity are different properties. The instrument, not a
    # comment, is what says so.
    assert add_unique(["a"], ["a", "b"]) == ["a", "b"]
    assert order_sensitive(add_unique, [["a"], ["b"], ["a"]], []) is True


def test_union_is_the_one_list_reducer_that_survives_a_reordering():
    assert order_sensitive(union, [["a"], ["b"], ["a"]], []) is False
    assert order_sensitive(ADD, [["a"], ["b"]], []) is True
    assert order_sensitive(keep_max, [1, 5, 3]) is False


def test_order_sensitive_says_nothing_about_a_single_write():
    assert order_sensitive(add, [["a"]], []) is False


def test_schema_of_reads_annotated_reducers_the_way_a_runtime_does():
    schema = schema_of(Findings)
    assert schema.channels["log"].reduced is True
    assert schema.channels["findings"].reduced is False
    assert schema.channels["findings"].empty() == []


# --- the two halves of the unreduced-key defect ----------------------------


def test_two_writers_in_one_superstep_are_a_loud_error():
    with pytest.raises(InvalidUpdate) as excinfo:
        _parallel().invoke({"findings": [], "log": []})
    assert "findings" in str(excinfo.value)


def test_the_same_schema_on_a_path_loses_the_write_in_silence():
    trace = _sequential().invoke({"findings": [], "log": []})
    assert trace.stop == "end"
    assert trace.values["findings"] == ["from-browse"]  # search's write is gone
    assert trace.values["log"] == ["search", "browse"]


def test_lost_writes_is_the_instrument_that_finds_the_silent_half():
    trace = _sequential().invoke({"findings": [], "log": []})
    lost = lost_writes(trace)
    assert len(lost) == 1
    assert lost[0].channel == "findings"
    assert lost[0].lost_from == "search"
    assert lost[0].kept_from == "browse"
    assert "overwritten" in lost[0].describe()


def test_one_word_of_schema_fixes_it():
    trace = _sequential(reducer=ADD).invoke({"findings": [], "log": []})
    assert trace.values["findings"] == ["from-search", "from-browse"]
    assert lost_writes(trace) == ()


def test_lost_writes_refuses_a_trace_that_cannot_say_what_was_reduced():
    trace = _sequential().invoke({"findings": [], "log": []})
    with pytest.raises(GraphError):
        lost_writes(
            type(trace)(
                supersteps=trace.supersteps, values=trace.values, stop=trace.stop, schema=None
            )
        )


# --- superstep semantics ---------------------------------------------------


def test_a_node_reads_the_state_as_of_the_start_of_its_superstep():
    class S(TypedDict):
        seen: Annotated[list, op_add]
        n: list

    g = StateGraph(S)
    g.add_node("a", lambda s: {"seen": [("a", list(s["n"]))], "n": ["written-by-a"]})
    g.add_node("b", lambda s: {"seen": [("b", list(s["n"]))]})
    g.add_edge(START, "a")
    g.add_edge(START, "b")
    g.add_edge("a", END)
    g.add_edge("b", END)
    trace = g.compile().invoke({"seen": [], "n": []})
    # b ran beside a and saw the *pre-superstep* value, not a's write.
    assert dict(trace.values["seen"]) == {"a": [], "b": []}


def test_parallel_writes_combine_in_node_name_order_not_declaration_order():
    class S(TypedDict):
        seq: Annotated[list, op_add]

    g = StateGraph(S)
    g.add_node("zebra", lambda s: {"seq": ["Z"]})  # declared first
    g.add_node("alpha", lambda s: {"seq": ["A"]})
    g.add_edge(START, "zebra")
    g.add_edge(START, "alpha")
    g.add_edge("zebra", END)
    g.add_edge("alpha", END)
    assert g.compile().invoke({"seq": []}).values["seq"] == ["A", "Z"]


def test_a_superstep_with_only_END_in_it_is_not_a_superstep():
    trace = _sequential().invoke({"findings": [], "log": []})
    assert shape(trace) == (1, 1)
    assert trace.rounds == 2


# --- Send fan-out and the bounds -------------------------------------------


def _fan(n: int) -> tuple[Pregel, dict]:
    class F(TypedDict):
        items: list
        done: Annotated[list, op_add]

    g = StateGraph(F)
    g.add_node("dispatch", lambda s: {})
    g.add_node("work", lambda s: {"done": [s["item"]]})
    g.add_conditional_edges(
        "dispatch", lambda s: [Send("work", {"item": i}) for i in s["items"]], ["work"]
    )
    g.add_edge(START, "dispatch")
    g.add_edge("work", END)
    return g.compile(), {"items": list(range(n)), "done": []}


def test_a_superstep_counter_cannot_see_the_width_of_a_superstep():
    graph, state = _fan(200)
    trace = graph.invoke(state, limits=GraphLimits(max_supersteps=3))
    assert trace.stop == "end"  # three supersteps was plenty
    assert shape(trace) == (1, 200)  # and 201 node bodies ran
    assert trace.width == 201


def test_max_tasks_is_the_bound_that_does_see_it():
    graph, state = _fan(200)
    trace = graph.invoke(state, limits=GraphLimits(max_supersteps=3, max_tasks=50))
    assert trace.stop == "tasks"
    assert "max_tasks=50" in trace.detail


def test_a_breach_returns_the_record_rather_than_throwing_it_away():
    class C(TypedDict):
        log: Annotated[list, op_add]

    g = StateGraph(C)
    g.add_node("spin", lambda s: {"log": ["spin"]})
    g.add_edge(START, "spin")
    g.add_edge("spin", "spin")
    trace = g.compile().invoke({"log": []}, limits=GraphLimits(max_supersteps=7))
    assert trace.stop == "supersteps"
    assert len(trace.values["log"]) == 7  # every completed round is still there
    assert "max_supersteps=7" in trace.detail


def test_max_writes_also_returns_a_partial_record():
    graph, state = _fan(20)
    trace = graph.invoke(state, limits=GraphLimits(max_writes=5))
    assert trace.stop == "writes"


def test_a_limit_below_one_is_refused():
    with pytest.raises(GraphError):
        GraphLimits(max_supersteps=0)
    with pytest.raises(GraphError):
        GraphLimits(max_tasks=0)


# --- interrupt and resume --------------------------------------------------


class Review(TypedDict):
    log: Annotated[list, op_add]
    approved: Annotated[list, op_add]


def _review_graph(effects: list[str], checkpointer=None) -> Pregel:
    def before(state):
        effects.append("before")
        return {"log": ["before"]}

    def review(state):
        effects.append("review-pre")  # the side effect, above the interrupt
        answer = interrupt({"question": "approve?"})
        effects.append("review-post")
        return {"log": ["review"], "approved": [answer]}

    def after(state):
        effects.append("after")
        return {"log": ["after"]}

    g = StateGraph(Review)
    g.add_node("before", before)
    g.add_node("review", review)
    g.add_node("after", after)
    g.add_edge(START, "before")
    g.add_edge("before", "review")
    g.add_edge("review", "after")
    g.add_edge("after", END)
    return g.compile(checkpointer=checkpointer or MemoryCheckpointer())


def test_interrupt_stops_the_run_and_hands_back_its_question():
    graph = _review_graph([])
    trace = graph.invoke({"log": [], "approved": []}, thread="t")
    assert trace.stop == "interrupt"
    assert trace.interrupted is True
    assert trace.interrupt == {"question": "approve?"}
    assert trace.values["log"] == ["before"]  # review's writes were discarded


def test_resuming_re_runs_the_node_body_from_the_top():
    effects: list[str] = []
    graph = _review_graph(effects)
    graph.invoke({"log": [], "approved": []}, thread="t")
    graph.invoke(Command(resume="yes"), thread="t")
    # This is the finding: the line above interrupt() ran twice.
    assert effects == ["before", "review-pre", "review-pre", "review-post", "after"]
    assert effects.count("review-pre") == 2
    assert effects.count("before") == 1


def test_the_channel_writes_do_not_double_even_though_the_body_did():
    graph = _review_graph([])
    graph.invoke({"log": [], "approved": []}, thread="t")
    final = graph.invoke(Command(resume="yes"), thread="t")
    assert final.values["log"] == ["before", "review", "after"]
    assert final.values["approved"] == ["yes"]


def test_replays_spans_the_thread_because_one_trace_cannot_see_it():
    graph = _review_graph([])
    first = graph.invoke({"log": [], "approved": []}, thread="t")
    second = graph.invoke(Command(resume="yes"), thread="t")
    assert replays(first) == {}  # neither trace alone
    assert replays(second) == {}
    assert replays(first, second) == {"review": 1}  # the thread does


def test_an_interrupted_superstep_is_not_a_completed_one():
    graph = _review_graph([])
    first = graph.invoke({"log": [], "approved": []}, thread="t")
    assert len(first.supersteps) == 2
    assert first.rounds == 1
    assert tuple(t.node for t in first.done) == ("before",)


def test_resuming_needs_a_checkpointer():
    g = StateGraph(Review)
    g.add_node("a", lambda s: {"log": ["a"]})
    g.add_edge(START, "a")
    g.add_edge("a", END)
    with pytest.raises(GraphError):
        g.compile().invoke(Command(resume="x"))


# --- checkpoints, history, forking -----------------------------------------


def _counter_graph(checkpointer) -> Pregel:
    class C(TypedDict):
        log: Annotated[list, op_add]
        n: list

    g = StateGraph(C)
    g.add_node("a", lambda s: {"log": ["a"], "n": ["1"]})
    g.add_node("b", lambda s: {"log": ["b"], "n": ["2"]})
    g.add_edge(START, "a")
    g.add_edge("a", "b")
    g.add_edge("b", END)
    return g.compile(checkpointer=checkpointer)


def test_history_is_newest_first_and_numbered_from_the_input():
    saver = MemoryCheckpointer()
    _counter_graph(saver).invoke({"log": [], "n": []}, thread="h")
    steps = [c.step for c in history(saver, "h")]
    assert steps == sorted(steps, reverse=True)
    assert steps[-1] == 0


def test_a_checkpoint_holds_the_channels_and_nothing_else():
    saver = MemoryCheckpointer()
    _counter_graph(saver).invoke({"log": [], "n": []}, thread="h")
    latest = history(saver, "h")[0]
    assert set(latest.values) == {"log", "n"}
    assert "usage" not in latest.to_json()
    assert "cost" not in latest.to_json()


def test_a_file_checkpointer_survives_the_object_that_wrote_it(tmp_path):
    path = tmp_path / "cp.jsonl"
    saver = FileCheckpointer(path)
    _counter_graph(saver).invoke({"log": [], "n": []}, thread="h")
    reopened = FileCheckpointer(path)  # a different process, in effect
    assert reopened.get("h") is not None
    assert reopened.get("h").values["log"] == ["a", "b"]
    assert len(reopened.list("h")) == len(saver.list("h"))


def test_a_memory_checkpointer_does_not():
    saver = MemoryCheckpointer()
    _counter_graph(saver).invoke({"log": [], "n": []}, thread="h")
    assert MemoryCheckpointer().get("h") is None


def test_fork_moves_the_thread_head_rather_than_making_a_branch():
    saver = MemoryCheckpointer()
    graph = _counter_graph(saver)
    graph.invoke({"log": [], "n": []}, thread="h")
    original_leaf = history(saver, "h")[0]
    earlier = next(c for c in history(saver, "h") if c.step == 1)

    forked = fork(saver, "h", earlier.id, {"n": ["forked"]})

    assert saver.get("h").id == forked.id  # the head moved
    assert saver.get("h").values["n"] == ["forked"]
    assert saver.get("h", original_leaf.id) is not None  # still reachable by id
    assert forked.parent == earlier.id


def test_forking_an_unknown_checkpoint_is_an_error():
    saver = MemoryCheckpointer()
    _counter_graph(saver).invoke({"log": [], "n": []}, thread="h")
    with pytest.raises(GraphError):
        fork(saver, "h", "nope", {})


# --- subgraph schemas ------------------------------------------------------


def test_a_subgraphs_interface_is_the_intersection_of_the_two_schemas():
    outer = Schema.of(ask=None, out=None)
    inner = Schema.of(secret=None, out=None)
    assert interface(outer, inner) == ("out",)
    assert dropped(outer, inner) == (("ask",), ("secret",))


def test_a_subgraph_that_shares_nothing_has_no_interface_and_no_error():
    outer = Schema.of(a=None)
    inner = Schema.of(b=None)
    assert interface(outer, inner) == ()


# --- accounting ------------------------------------------------------------


def test_a_graph_run_cannot_produce_part_13s_numbers():
    trace = _sequential().invoke({"findings": [], "log": []})
    missing = accounting(trace).missing()
    for gone in ("usage", "cost_usd", "tool_errors", "attempts"):
        assert gone in missing


def test_and_the_remedy_is_to_make_the_number_a_channel():
    class WithUsage(TypedDict):
        log: Annotated[list, op_add]
        usage: Annotated[list, op_add]

    g = StateGraph(WithUsage)
    g.add_node("a", lambda s: {"log": ["a"], "usage": [{"in": 10, "out": 4}]})
    g.add_edge(START, "a")
    g.add_edge("a", END)
    trace = g.compile().invoke({"log": [], "usage": []})
    report = accounting(trace)
    assert "usage" not in report.missing()
    assert [f.source for f in report.fields if f.name == "usage"] == ["channel"]
    assert "cost_usd" in report.missing()  # nothing else moved


def test_the_accounting_table_renders():
    trace = _sequential().invoke({"findings": [], "log": []})
    assert "usage" in accounting(trace).table()


# --- building and validating -----------------------------------------------


def test_a_graph_with_no_entry_point_will_not_compile():
    g = StateGraph(Findings)
    g.add_node("a", _writer("a"))
    with pytest.raises(GraphError):
        g.compile()


def test_an_edge_to_an_unknown_node_will_not_compile():
    g = StateGraph(Findings)
    g.add_node("a", _writer("a"))
    g.add_edge(START, "a")
    g.add_edge("a", "nowhere")
    with pytest.raises(GraphError):
        g.compile()


def test_a_reserved_name_is_refused():
    g = StateGraph(Findings)
    with pytest.raises(GraphError):
        g.add_node(START, _writer("x"))


def test_a_duplicate_node_is_refused():
    g = StateGraph(Findings)
    g.add_node("a", _writer("a"))
    with pytest.raises(GraphError):
        g.add_node("a", _writer("a"))


def test_writing_a_channel_that_is_not_in_the_schema_is_an_error():
    g = StateGraph(Findings)
    g.add_node("a", lambda s: {"nope": 1})
    g.add_edge(START, "a")
    g.add_edge("a", END)
    with pytest.raises(GraphError):
        g.compile().invoke({"findings": [], "log": []})


def test_input_naming_an_unknown_channel_is_an_error():
    with pytest.raises(GraphError):
        _sequential().invoke({"nope": []})


def test_a_command_can_redirect_from_inside_the_node():
    class C(TypedDict):
        log: Annotated[list, op_add]

    g = StateGraph(C)
    g.add_node("a", lambda s: Command(update={"log": ["a"]}, goto="c"))
    g.add_node("b", lambda s: {"log": ["b"]})
    g.add_node("c", lambda s: {"log": ["c"]})
    g.add_edge(START, "a")
    g.add_edge("a", "b")
    g.add_edge("b", END)
    g.add_edge("c", END)
    trace = g.compile().invoke({"log": []})
    assert trace.values["log"] == ["a", "c"]  # goto wins over the fixed edge


def test_a_branch_returning_something_odd_is_refused():
    g = StateGraph(Findings)
    g.add_node("a", _writer("a"))
    g.add_conditional_edges("a", lambda s: 17, [END])
    g.add_edge(START, "a")
    with pytest.raises(GraphError):
        g.compile().invoke({"findings": [], "log": []})


# --- specs -----------------------------------------------------------------


def test_a_spec_round_trips_through_json():
    spec = GraphSpec(
        name="x",
        channels={"log": "add"},
        nodes=(NodeSpec("a", writes={"log": ["a"]}),),
        entry=("a",),
        edges=(("a", END),),
        inputs={"log": []},
    )
    assert GraphSpec.from_json(spec.to_json()) == spec


def test_a_spec_builds_a_runnable_graph():
    spec = GraphSpec(
        name="x",
        channels={"log": "add"},
        nodes=(NodeSpec("a", writes={"log": ["a"]}),),
        entry=("a",),
        edges=(("a", END),),
        inputs={"log": []},
    )
    assert as_spec(spec).invoke({"log": []}).values["log"] == ["a"]


def test_load_specs_refuses_a_file_with_no_declared_source(tmp_path):
    path = tmp_path / "specs.json"
    path.write_text(json.dumps({"specs": []}), encoding="utf-8")
    with pytest.raises(GraphError):
        load_specs(path)
