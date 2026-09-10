"""Build Part 16's fixtures by running both runtimes and comparing them.

Two files come out of this, and they play different roles:

``specs.json``
    Ten graphs described as data. Neither runtime wrote them, which is the
    point: :mod:`fsllm.pregel` and real LangGraph both build from this file, so
    a conformance result is about the semantics rather than about a translation
    step. Declared ``"source": "authored"``.

``observations.json``
    What LangGraph actually did with each of them, on a named version.
    Declared ``"source": "recorded"``, and :func:`fsllm.lg.load_observations`
    refuses a file that says anything else -- the same rule Part 10 set for
    rewrites and Part 11 for judgments.

Nine properties are checked before either file is written. They are the claims
the chapter, the exercise and the capstone all rest on, so if the library
changes its mind this script fails loudly rather than the fixtures quietly
becoming fiction.

Run it with the extra installed::

    uv run --extra langgraph python parts/part-16-langgraph/data/make_fixtures.py

It is deterministic: run it twice and the files are byte-identical apart from
the recorded LangGraph version.
"""

from __future__ import annotations

import json
import pathlib
import sys

from fsllm import lg
from fsllm.pregel import (
    END,
    Command,
    GraphLimits,
    GraphSpec,
    InvalidUpdate,
    MemoryCheckpointer,
    NodeSpec,
    Schema,
    as_spec,
    dropped,
    interface,
    lost_writes,
    replays,
    shape,
)

HERE = pathlib.Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# The ten graphs
# ---------------------------------------------------------------------------

SPECS: tuple[GraphSpec, ...] = (
    # 1 + 2. One schema, two topologies. This pair is the whole part in miniature.
    GraphSpec(
        name="unreduced_parallel",
        channels={"findings": "last_value", "log": "add"},
        nodes=(
            NodeSpec("search", writes={"findings": ["from-search"], "log": ["search"]}),
            NodeSpec("browse", writes={"findings": ["from-browse"], "log": ["browse"]}),
        ),
        entry=("search", "browse"),
        edges=(("search", END), ("browse", END)),
        inputs={"findings": [], "log": []},
        note="two writers, one superstep: the unreduced key is a loud error",
    ),
    GraphSpec(
        name="unreduced_sequential",
        channels={"findings": "last_value", "log": "add"},
        nodes=(
            NodeSpec("search", writes={"findings": ["from-search"], "log": ["search"]}),
            NodeSpec("browse", writes={"findings": ["from-browse"], "log": ["browse"]}),
        ),
        entry=("search",),
        edges=(("search", "browse"), ("browse", END)),
        inputs={"findings": [], "log": []},
        note="the same schema on a path: the write is lost and nothing says so",
    ),
    # 3. The fix, so the pair above has a third column.
    GraphSpec(
        name="reduced_sequential",
        channels={"findings": "add", "log": "add"},
        nodes=(
            NodeSpec("search", writes={"findings": ["from-search"], "log": ["search"]}),
            NodeSpec("browse", writes={"findings": ["from-browse"], "log": ["browse"]}),
        ),
        entry=("search",),
        edges=(("search", "browse"), ("browse", END)),
        inputs={"findings": [], "log": []},
        note="one word of schema, and both findings survive",
    ),
    # 4 + 5. A rename, and nothing else.
    GraphSpec(
        name="name_order",
        channels={"seq": "add"},
        nodes=(
            NodeSpec("browse", writes={"seq": ["B"]}),
            NodeSpec("search", writes={"seq": ["S"]}),
        ),
        entry=("browse", "search"),
        edges=(("browse", END), ("search", END)),
        inputs={"seq": []},
        note="two parallel writers; note which value lands first",
    ),
    GraphSpec(
        name="name_order_renamed",
        channels={"seq": "add"},
        nodes=(NodeSpec("zoom", writes={"seq": ["B"]}), NodeSpec("search", writes={"seq": ["S"]})),
        entry=("zoom", "search"),
        edges=(("zoom", END), ("search", END)),
        inputs={"seq": []},
        note="the same graph with 'browse' renamed to 'zoom'; the list order flips",
    ),
    # 6 + 7. Depth against width.
    GraphSpec(
        name="fan_out_small",
        channels={"items": "last_value", "done": "add"},
        nodes=(
            NodeSpec("dispatch", sends="work"),
            NodeSpec("work", writes={"done": []}, send_from="item"),
        ),
        entry=("dispatch",),
        edges=(("work", END),),
        inputs={"items": [0, 1, 2, 3, 4, 5, 6, 7], "done": []},
        note="eight Sends: two supersteps, nine tasks",
    ),
    GraphSpec(
        name="fan_out_wide",
        channels={"items": "last_value", "done": "add"},
        nodes=(
            NodeSpec("dispatch", sends="work"),
            NodeSpec("work", writes={"done": []}, send_from="item"),
        ),
        entry=("dispatch",),
        edges=(("work", END),),
        inputs={"items": list(range(200)), "done": []},
        note="two hundred Sends, still two supersteps: recursion_limit sees nothing",
    ),
    # 8. The authored lesson: interrupt() inside an ordinary node.
    GraphSpec(
        name="interrupt_resume",
        channels={"log": "add", "approved": "add"},
        nodes=(
            NodeSpec("before", writes={"log": ["before"]}),
            NodeSpec(
                "review",
                writes={"log": ["review"]},
                interrupt_with={"question": "approve this plan?"},
            ),
            NodeSpec("after", writes={"log": ["after"]}),
        ),
        entry=("before",),
        edges=(("before", "review"), ("review", "after"), ("after", END)),
        inputs={"log": [], "approved": []},
        resume="yes",
        note="the node holding the interrupt runs twice; the channel writes do not",
    ),
    # 9. A cycle with no exit -- the bound, and what each runtime does at it.
    GraphSpec(
        name="runaway_cycle",
        channels={"log": "add"},
        nodes=(NodeSpec("spin", writes={"log": ["spin"]}),),
        entry=("spin",),
        edges=(("spin", "spin"),),
        inputs={"log": []},
        note="no stop condition: we return a partial trace, the library raises",
    ),
    # 10. A cycle that does stop, so the bound is not the only way out.
    GraphSpec(
        name="bounded_cycle",
        channels={"log": "add"},
        nodes=(
            NodeSpec("spin", writes={"log": ["spin"]}, goto="done"),
            NodeSpec("done", writes={"log": ["done"]}),
        ),
        entry=("spin",),
        edges=(("done", END),),
        inputs={"log": []},
        note="Command(goto=) leaves the cycle from inside the node",
    ),
)


# ---------------------------------------------------------------------------
# The subgraph observation, which is not a GraphSpec
# ---------------------------------------------------------------------------


def observe_subgraph() -> dict[str, object]:
    """Record what a subgraph with a different schema actually does.

    Not expressible as a :class:`GraphSpec` -- a spec describes one graph -- so
    it is recorded on its own and predicted by :func:`fsllm.pregel.interface`
    and :func:`fsllm.pregel.dropped`, which are pure functions of the two
    schemas.
    """
    if not lg.available():
        raise SystemExit("this needs the langgraph extra")
    from langgraph.graph import END as LG_END
    from langgraph.graph import START as LG_START
    from langgraph.graph import StateGraph as LGStateGraph
    from typing_extensions import TypedDict

    class Inner(TypedDict):
        secret: str
        out: str

    class Outer(TypedDict):
        ask: str
        out: str

    def inner_node(state: dict) -> dict:
        return {"secret": "hidden", "out": "answered:" + str(state.get("ask", "?"))}

    inner = LGStateGraph(Inner)
    inner.add_node("i", inner_node)
    inner.add_edge(LG_START, "i")
    inner.add_edge("i", LG_END)

    outer = LGStateGraph(Outer)
    outer.add_node("sub", inner.compile())
    outer.add_edge(LG_START, "sub")
    outer.add_edge("sub", LG_END)
    result = dict(outer.compile().invoke({"ask": "q", "out": ""}))
    return {
        "outer_channels": sorted(Outer.__annotations__),
        "inner_channels": sorted(Inner.__annotations__),
        "values": result,
        "raised": False,
        "version": lg.version() or "",
    }


# ---------------------------------------------------------------------------
# Facts about the library that are not about any one graph
# ---------------------------------------------------------------------------

ORDER_RUNS = 100


def measure_facts() -> dict[str, object]:
    """Four things the pool's sources state wrongly, or do not state at all.

    Each is measured here rather than quoted, and written into ``facts.json``
    with the version it was measured on -- so a LangGraph release that moves one
    of them breaks this script instead of quietly making the chapter wrong.
    """
    from langgraph._internal._config import DEFAULT_RECURSION_LIMIT

    order_spec = next(s for s in SPECS if s.name == "name_order")

    def order_run(durable: bool) -> tuple[set[tuple[str, ...]], set[str]]:
        """Execution orders and reduced values over ORDER_RUNS identical runs.

        Deliberately not sorted: the whole question is whether the order moves.
        """
        from langgraph.checkpoint.memory import InMemorySaver

        orders: set[tuple[str, ...]] = set()
        values: set[str] = set()
        for i in range(ORDER_RUNS):
            saver = InMemorySaver() if durable else None
            graph = lg.build(order_spec, checkpointer=saver)
            config = {"configurable": {"thread_id": f"order-{i}"}} if durable else None
            stream = (
                graph.stream(dict(order_spec.inputs), config, stream_mode="updates")
                if config
                else graph.stream(dict(order_spec.inputs), stream_mode="updates")
            )
            seen: list[str] = []
            for chunk in stream:
                seen.extend(n for n in chunk if not n.startswith("__"))
            orders.add(tuple(seen))
            final = (
                graph.get_state(config).values if config else graph.invoke(dict(order_spec.inputs))
            )
            values.add(json.dumps(dict(final), sort_keys=True))
        return orders, values

    plain_orders, plain_values = order_run(durable=False)
    durable_orders, durable_values = order_run(durable=True)
    reduced = plain_values | durable_values

    try:
        import langgraph.checkpoint.sqlite  # noqa: F401

        durable_in_the_box = True
    except ImportError:
        durable_in_the_box = False

    checkpointer = __import__(
        "langgraph.checkpoint.memory", fromlist=["InMemorySaver"]
    ).InMemorySaver()
    graph = lg.build(
        next(s for s in SPECS if s.name == "reduced_sequential"), checkpointer=checkpointer
    )
    config = {"configurable": {"thread_id": "facts"}}
    graph.invoke(dict(SPECS[2].inputs), config)
    snapshot = next(iter(graph.get_state_history(config)))
    blob = repr(list(graph.get_state_history(config))).lower()

    return {
        "default_recursion_limit": DEFAULT_RECURSION_LIMIT,
        "default_recursion_limit_source": (
            "langgraph/_internal/_config.py: "
            'DEFAULT_RECURSION_LIMIT = int(getenv("LANGGRAPH_DEFAULT_RECURSION_LIMIT", "10007"))'
        ),
        "recursion_limit_counts": "supersteps",
        "order_runs": ORDER_RUNS,
        "distinct_execution_orders_plain": len(plain_orders),
        "distinct_execution_orders_durable": len(durable_orders),
        "distinct_reduced_values": len(reduced),
        "execution_orders_seen": sorted(list(o) for o in plain_orders | durable_orders),
        "checkpoint_fields": sorted(snapshot._fields),
        "checkpoint_metadata_keys": sorted(snapshot.metadata),
        "accounting_in_checkpoints": {
            name: (name in blob) for name in ("usage", "cost", "prompt_tokens", "attempts")
        },
        "durable_checkpointer_in_the_box": durable_in_the_box,
        "version": lg.version() or "",
    }


# ---------------------------------------------------------------------------
# Running our side
# ---------------------------------------------------------------------------


BOUND = 25
"""The superstep bound both runtimes are asked to honour, so the columns compare.

Not a default anywhere. LangGraph 1.2.11's default is **10007**, read from
``langgraph/_internal/_config.py`` -- ``DEFAULT_RECURSION_LIMIT =
int(getenv("LANGGRAPH_DEFAULT_RECURSION_LIMIT", "10007"))`` -- which is not the
25 every tutorial in the audited pool quotes, this repository's Part 15 notes
included. Quote a bound with the version you read it on.
"""


def run_ours(spec: GraphSpec) -> tuple[object, str]:
    """Run one spec on :mod:`fsllm.pregel`, resuming it when it interrupts.

    Returns ``(traces_or_None, error)``. A thread, not an invocation, is the
    unit: a node interrupted in one call and resumed in the next ran twice, and
    neither trace alone can say so.
    """
    graph = as_spec(spec, checkpointer=MemoryCheckpointer())
    limits = GraphLimits(max_supersteps=BOUND)
    try:
        first = graph.invoke(dict(spec.inputs), limits=limits, thread=spec.name)
    except InvalidUpdate as exc:
        return None, f"InvalidUpdate: {exc}"
    if first.interrupted and spec.resume is not None:
        second = graph.invoke(Command(resume=spec.resume), limits=limits, thread=spec.name)
        return (first, second), ""
    return (first,), ""


# ---------------------------------------------------------------------------
# The properties
# ---------------------------------------------------------------------------


def check(label: str, ok: bool, detail: str = "") -> bool:
    mark = "ok  " if ok else "FAIL"
    print(f"  [{mark}] {label}" + (f" -- {detail}" if detail else ""))
    return ok


def verify(
    ours: dict[str, object],
    errs: dict[str, str],
    obs: dict[str, lg.Observation],
    sub: dict[str, object],
    facts: dict[str, object],
) -> bool:
    """Eleven claims. Each one is load-bearing somewhere in the part."""
    print("\nproperties")
    good = True

    good &= check(
        "1. every spec ran on both runtimes",
        len(obs) == len(SPECS) and len(ours) + len(errs) == len(SPECS),
        f"{len(SPECS)} specs",
    )

    par, seq = obs["unreduced_parallel"], obs["unreduced_sequential"]
    good &= check(
        "2. one schema, two topologies: the parallel one raises, the path does not",
        par.error == "InvalidUpdateError" and seq.error is None,
        f"parallel={par.error} sequential={seq.error or 'no error'}",
    )
    good &= check(
        "2b. and our model makes the same call",
        "InvalidUpdate" in errs.get("unreduced_parallel", "")
        and "unreduced_sequential" not in errs,
    )

    lost_seq = lost_writes(ours["unreduced_sequential"][0])  # type: ignore[index]
    lost_red = lost_writes(ours["reduced_sequential"][0])  # type: ignore[index]
    good &= check(
        "3. the silent path loses exactly one write; the reducer loses none",
        len(lost_seq) == 1 and len(lost_red) == 0,
        f"{len(lost_seq)} lost unreduced, {len(lost_red)} lost reduced",
    )
    good &= check(
        "3b. and the library agrees on what survived",
        seq.values is not None and seq.values["findings"] == ["from-browse"],
        f"findings={seq.values['findings'] if seq.values else None}",
    )

    a, b = obs["name_order"], obs["name_order_renamed"]
    good &= check(
        "4. renaming one node reorders the reduced list, in the library",
        a.values is not None
        and b.values is not None
        and a.values["seq"] == ["B", "S"]
        and b.values["seq"] == ["S", "B"],
        f"{a.values['seq'] if a.values else None} -> {b.values['seq'] if b.values else None}",
    )
    good &= check(
        "4b. and in ours",
        ours["name_order"][0].values["seq"] == ["B", "S"]  # type: ignore[index]
        and ours["name_order_renamed"][0].values["seq"] == ["S", "B"],  # type: ignore[index]
    )

    wide = obs["fan_out_wide"]
    good &= check(
        "5. width is unbounded by depth: 200 Sends in 2 supersteps",
        wide.supersteps == 2 and len(wide.tasks) == 201,
        f"{wide.supersteps} supersteps, {len(wide.tasks)} tasks",
    )
    good &= check(
        "5b. and our shape() says the same",
        shape(ours["fan_out_wide"][0]) == (1, 200),  # type: ignore[index]
        f"shape={shape(ours['fan_out_wide'][0])}",  # type: ignore[index]
    )

    ir = obs["interrupt_resume"]
    good &= check(
        "6. the interrupted node's body runs twice, in the library",
        ir.replays == {"review": 1},
        f"replays={dict(ir.replays)}",
    )
    good &= check(
        "6b. and the channel writes do not double",
        ir.values is not None and ir.values["log"] == ["before", "review", "after"],
        f"log={ir.values['log'] if ir.values else None}",
    )

    ir_ours = ours["interrupt_resume"]
    good &= check(
        "6c. and our model replays it exactly once too",
        replays(*ir_ours) == {"review": 1},  # type: ignore[misc]
        f"replays={dict(replays(*ir_ours))}",  # type: ignore[misc]
    )

    run = obs["runaway_cycle"]
    ours_run = ours["runaway_cycle"][0]  # type: ignore[index]
    good &= check(
        "7. at the bound the library raises and we return a partial record",
        run.error == "GraphRecursionError"
        and ours_run.stop == "supersteps"
        and len(ours_run.values["log"]) == BOUND,
        f"library={run.error} keeps nothing; ours stop={ours_run.stop} "
        f"keeps {len(ours_run.values['log'])} writes",
    )

    down, up = dropped(
        Schema.of(**dict.fromkeys(sub["outer_channels"])),  # type: ignore[arg-type]
        Schema.of(**dict.fromkeys(sub["inner_channels"])),  # type: ignore[arg-type]
    )
    values = sub["values"]
    good &= check(
        "8. a subgraph's interface is the schema intersection, and the rest is silent",
        interface(
            Schema.of(**dict.fromkeys(sub["outer_channels"])),  # type: ignore[arg-type]
            Schema.of(**dict.fromkeys(sub["inner_channels"])),  # type: ignore[arg-type]
        )
        == ("out",)
        and down == ("ask",)
        and up == ("secret",)
        and values["out"] == "answered:?"  # type: ignore[index]
        and "secret" not in values,  # type: ignore[operator]
        f"shared=out, dropped down={down} up={up}, result={values['out']!r}",  # type: ignore[index]
    )

    good &= check(
        "10. durability destabilises the execution order; the reduced values never move",
        facts["distinct_execution_orders_plain"] == 1
        and facts["distinct_execution_orders_durable"] > 1
        and facts["distinct_reduced_values"] == 1,
        f"{facts['distinct_execution_orders_plain']} order without a checkpointer, "
        f"{facts['distinct_execution_orders_durable']} with one, "
        f"{facts['distinct_reduced_values']} reduced value over {ORDER_RUNS} runs each",
    )
    good &= check(
        "11. the default depth bound is not the 25 the pool quotes",
        facts["default_recursion_limit"] == 10007
        and not any(facts["accounting_in_checkpoints"].values())  # type: ignore[union-attr]
        and facts["durable_checkpointer_in_the_box"] is False,
        f"default={facts['default_recursion_limit']}, "
        f"accounting in checkpoints={facts['accounting_in_checkpoints']}, "
        f"durable in the box={facts['durable_checkpointer_in_the_box']}",
    )

    traces = {k: v for k, v in ours.items() if v is not None}
    report = lg.conformance(traces, obs)  # type: ignore[arg-type]
    good &= check(
        "9. conformance on every spec our model finished",
        report.rate == 1.0,
        f"{report.rate:.3f}; " + ("; ".join(a.describe() for a in report.differing()) or "no gaps"),
    )
    return bool(good)


# ---------------------------------------------------------------------------


def main() -> int:
    if not lg.available():
        print("this needs the langgraph extra: uv run --extra langgraph python ...")
        return 2
    print(f"langgraph {lg.version()}")

    ours: dict[str, object] = {}
    errs: dict[str, str] = {}
    obs: dict[str, lg.Observation] = {}
    print("\nrunning both runtimes")
    for spec in SPECS:
        trace, err = run_ours(spec)
        if err:
            errs[spec.name] = err
        else:
            ours[spec.name] = trace
        obs[spec.name] = lg.observe(spec, resume=spec.resume, recursion_limit=BOUND)
        got = obs[spec.name]
        print(
            f"  {spec.name:<22} library: "
            f"{got.error or 'ok':<22} {len(got.tasks):>4} tasks / {got.supersteps} supersteps"
        )

    facts = measure_facts()
    print(
        f"\n  library facts: default recursion_limit={facts['default_recursion_limit']}; "
        f"over {ORDER_RUNS} runs of one two-node graph, execution orders = "
        f"{facts['distinct_execution_orders_plain']} without a checkpointer and "
        f"{facts['distinct_execution_orders_durable']} with one, "
        f"reduced values = {facts['distinct_reduced_values']}; "
        f"durable checkpointer in the box = {facts['durable_checkpointer_in_the_box']}"
    )

    sub = observe_subgraph()
    print(f"  {'subgraph_isolation':<22} library: {'ok':<22} {sub['values']}")

    if not verify(ours, errs, obs, sub, facts):
        print("\nrefusing to write: a property failed")
        return 1

    (HERE / "specs.json").write_text(
        json.dumps(
            {
                "source": "authored",
                "note": (
                    "Ten graphs described as data so fsllm.pregel and langgraph "
                    "build the same one. Neither runtime is the source."
                ),
                "specs": [s.to_json() for s in SPECS],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    lg.save_observations(
        HERE / "observations.json",
        [obs[s.name] for s in SPECS],
        note=(
            "What LangGraph did with each spec in specs.json. Recorded by "
            "make_fixtures.py, which verifies nine properties first."
        ),
    )
    (HERE / "subgraph.json").write_text(
        json.dumps({"source": "recorded", **sub}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (HERE / "facts.json").write_text(
        json.dumps({"source": "recorded", **facts}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print("\nwrote specs.json, observations.json, subgraph.json, facts.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
