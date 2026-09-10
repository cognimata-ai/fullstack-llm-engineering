"""Part 16 -- break the graph, then make it durable.

Run it:

    FSLLM_PATH=fake uv run python parts/part-16-langgraph/worked_example.py

Offline and deterministic. There is no model in this file at all -- which is the
point of the part, not an economy. A graph runtime's job is to decide what your
state ends up being given a schema, a topology and a set of writes, and that is
a determinate question. Every number below is a fact about the semantics, and
every one of them was checked against real LangGraph 1.2.11 before it was
written down (``data/make_fixtures.py``, eleven properties).

Seven labs, in the order the findings arrived:

1. **The schema is the defect, and the topology decides whether you hear about
   it.** One unreduced ``findings: list``, two topologies. Parallel: an
   exception. Sequential: a wrong answer, no error, no warning.

2. **The instrument.** ``lost_writes`` -- the writes a run computed and threw
   away. No graph runtime reports this, because from the inside nothing went
   wrong.

3. **Reducers, and the order they combine in.** Which is node-*name* order, so
   a rename reorders your list. And a second measurement that separates the
   half that is safe from the half that is not.

4. **Depth is not width.** A ``recursion_limit`` of three admits a two-hundred
   way fan-out. Part 13 said a step cap is not a budget; here the default cap
   is 10,007 and there is no width cap at all.

5. **interrupt() inside a hand-written node** -- the lesson nothing in the
   audited pool writes -- and the number that comes with it: everything above
   the interrupt runs ``1 + resumes`` times.

6. **Durable, and what durability costs.** A file checkpointer, a restart, a
   fork that is not a copy, and one measured surprise.

7. **The accounting.** Which of Part 13's record fields survive the move to a
   graph, computed rather than asserted -- and the one-line remedy.
"""

from __future__ import annotations

import json
import pathlib
import tempfile
from collections.abc import Callable, Mapping
from operator import add as op_add
from typing import Annotated, Any

from typing_extensions import TypedDict

from fsllm.pregel import (
    ADD,
    END,
    START,
    Channel,
    Command,
    FileCheckpointer,
    GraphLimits,
    InvalidUpdate,
    MemoryCheckpointer,
    Schema,
    Send,
    StateGraph,
    accounting,
    add_unique,
    dropped,
    fork,
    history,
    interface,
    interrupt,
    lost_writes,
    order_sensitive,
    replays,
    schema_of,
    shape,
    union,
)

DATA16 = pathlib.Path(__file__).resolve().parent / "data"

State = Mapping[str, Any]
Update = dict[str, Any]


def rule(title: str) -> None:
    print(f"\n{'=' * 74}\n{title}\n{'=' * 74}")


# ---------------------------------------------------------------------------
# The graph the ToC asks for: three nodes, one unreduced list.
# ---------------------------------------------------------------------------


class Research(TypedDict):
    """A research graph's state, written the way people write it.

    ``findings`` has no reducer. That is not a typo and it is not rare: the
    production agentic-RAG state schema in the audited pool declares eleven keys
    and gives exactly one of them a reducer.
    """

    topic: list
    findings: list  # <- the defect
    log: Annotated[list, op_add]


def searcher(state: State) -> Update:
    return {"findings": [f"search: three papers on {state['topic'][0]}"], "log": ["search"]}


def browser(state: State) -> Update:
    return {"findings": [f"browse: two blog posts on {state['topic'][0]}"], "log": ["browse"]}


def writer(state: State) -> Update:
    return {"log": [f"write({len(state['findings'])} findings)"]}


def research_graph(*, parallel: bool, reducer: Any = None, checkpointer: Any = None) -> Any:
    schema = schema_of(Research)
    if reducer is not None:
        schema = Schema({**schema.channels, "findings": Channel("findings", reducer, list)})
    g = StateGraph(schema)
    g.add_node("search", searcher)
    g.add_node("browse", browser)
    g.add_node("write", writer)
    if parallel:
        g.add_edge(START, "search")
        g.add_edge(START, "browse")
        g.add_edge("search", "write")
        g.add_edge("browse", "write")
    else:
        g.add_edge(START, "search")
        g.add_edge("search", "browse")
        g.add_edge("browse", "write")
    g.add_edge("write", END)
    return g.compile(checkpointer=checkpointer)


START_STATE = {"topic": ["retrieval"], "findings": [], "log": []}


class Fan(TypedDict):
    items: list
    done: Annotated[list, op_add]


def fan_graph(width: int = 200) -> tuple[Any, Update]:
    """One dispatcher and ``width`` Sends. Two supersteps, ``width + 1`` tasks."""
    g = StateGraph(Fan)
    g.add_node("dispatch", lambda s: {})
    g.add_node("work", lambda s: {"done": [s["item"]]})
    g.add_conditional_edges(
        "dispatch", lambda s: [Send("work", {"item": i}) for i in s["items"]], ["work"]
    )
    g.add_edge(START, "dispatch")
    g.add_edge("work", END)
    return g.compile(), {"items": list(range(width)), "done": []}


class Approve(TypedDict):
    plan: list
    approved: Annotated[list, op_add]
    log: Annotated[list, op_add]


def approval_graph(effects: list[str]) -> Any:
    """Three nodes, the middle one pausing for a human. ``effects`` records body entries."""

    def draft(state: State) -> Update:
        effects.append("draft: built the plan")
        return {"plan": ["delete 4 files"], "log": ["draft"]}

    def review(state: State) -> Update:
        effects.append("review: POSTED THE PLAN TO SLACK")  # the side effect
        answer = interrupt({"plan": state["plan"], "question": "approve?"})
        effects.append("review: recorded the decision")
        return {"approved": [answer], "log": ["review"]}

    def apply(state: State) -> Update:
        effects.append("apply: did the work")
        return {"log": ["apply"]}

    g = StateGraph(Approve)
    g.add_node("draft", draft)
    g.add_node("review", review)
    g.add_node("apply", apply)
    g.add_edge(START, "draft")
    g.add_edge("draft", "review")
    g.add_edge("review", "apply")
    g.add_edge("apply", END)
    return g.compile(checkpointer=MemoryCheckpointer())


class Seq(TypedDict):
    seq: Annotated[list, op_add]


def order_demo(first: str, second: str) -> list[str]:
    """Two parallel writers. ``first`` is declared first and writes ``"B"``.

    Returns the reduced list, so a rename's effect on it is one call away.
    """
    g = StateGraph(Seq)
    g.add_node(first, lambda s: {"seq": ["B"]})
    g.add_node(second, lambda s: {"seq": ["S"]})
    g.add_edge(START, first)
    g.add_edge(START, second)
    g.add_edge(first, END)
    g.add_edge(second, END)
    return list(g.compile().invoke({"seq": []}).values["seq"])


class Job(TypedDict):
    log: Annotated[list, op_add]
    n: list


def fork_demo() -> tuple[Any, Any, Any]:
    """Run, rewind, fork. Returns ``(head after the fork, the orphaned leaf, the fork)``."""
    g = StateGraph(Job)
    g.add_node("a", lambda s: {"log": ["a"], "n": ["a"]})
    g.add_node("b", lambda s: {"log": ["b"], "n": ["b"]})
    g.add_edge(START, "a")
    g.add_edge("a", "b")
    g.add_edge("b", END)
    saver = MemoryCheckpointer()
    g.compile(checkpointer=saver).invoke({"log": [], "n": []}, thread="job-1")

    leaf = history(saver, "job-1")[0]
    earlier = next(c for c in history(saver, "job-1") if c.step == 1)
    forked = fork(saver, "job-1", earlier.id, {"n": ["forked"]})
    return saver.get("job-1").values, saver.get("job-1", leaf.id).values, forked


class Metered(TypedDict):
    findings: Annotated[list, op_add]
    log: Annotated[list, op_add]
    usage: Annotated[list, op_add]


def metered_run() -> Any:
    """The same graph with ``usage`` made a channel. One line of schema."""
    g = StateGraph(Metered)
    g.add_node("search", lambda s: {"findings": ["f"], "log": ["search"], "usage": [{"in": 900}]})
    g.add_edge(START, "search")
    g.add_edge("search", END)
    return g.compile().invoke({"findings": [], "log": [], "usage": []})


def facts() -> dict[str, Any]:
    """The measured facts about LangGraph 1.2.11, recorded by data/make_fixtures.py."""
    return json.loads((DATA16 / "facts.json").read_text(encoding="utf-8"))


def subgraph_recording() -> dict[str, Any]:
    return json.loads((DATA16 / "subgraph.json").read_text(encoding="utf-8"))


def lab1() -> None:
    rule("1. One schema, two topologies")
    print(f"the schema's unreduced channels: {schema_of(Research).unreduced()}\n")
    print("  'topic' is unreduced and that is correct -- the caller writes it once")
    print("  and nothing else ever does. 'findings' is unreduced and that is the")
    print("  defect. The schema cannot tell them apart; only you can.\n")

    print("(a) search and browse in parallel -- both write in one superstep")
    try:
        research_graph(parallel=True).invoke(START_STATE)
    except InvalidUpdate as exc:
        print(f"    InvalidUpdate: {exc}")

    print("\n(b) the same schema, the same two nodes, one after the other")
    trace = research_graph(parallel=False).invoke(START_STATE)
    print(f"    stop={trace.stop}  log={trace.values['log']}")
    print(f"    findings = {trace.values['findings']}")
    print("    ...search's finding is gone. No exception. The writer saw one finding.")
    print("\n    The defect is in the schema. Whether you hear about it is decided")
    print("    by the topology, which is a much later decision made by somebody else.")


def lab2() -> None:
    rule("2. lost_writes: the number no runtime reports")
    trace = research_graph(parallel=False).invoke(START_STATE)
    for lost in lost_writes(trace):
        print(f"  {lost.describe()}")
        print(f"    discarded: {lost.lost_value}")
        print(f"    kept     : {lost.kept_value}")
    print(f"\n  summary: {trace.summary()}")

    fixed = research_graph(parallel=False, reducer=ADD).invoke(START_STATE)
    print("\n  with `findings: Annotated[list, add]` -- one word of schema:")
    print(f"    findings = {fixed.values['findings']}")
    print(f"    lost     = {len(lost_writes(fixed))}")
    print(f"    log      = {fixed.values['log']}")

    par = research_graph(parallel=True, reducer=ADD).invoke(START_STATE)
    print("\n  and the parallel topology now runs too, in one superstep fewer:")
    print(f"    shape {shape(par)} against {shape(fixed)}, findings = {par.values['findings']}")


def lab3() -> None:
    rule("3. Reducers, and the order they combine in")

    print("  two parallel writers, 'B' declared first in both graphs:")
    print(f"    nodes browse + search -> {order_demo('browse', 'search')}")
    print(f"    the same graph, browse renamed to zoom -> {order_demo('zoom', 'search')}")
    print("\n  Writes combine in node-NAME order, not declaration order. Renaming a")
    print("  node reorders the contents of a reduced list, and every test you wrote")
    print("  against the old order now fails in a file nobody touched.")

    print("\n  So the property that matters is whether the reducer cares:")
    writes = [["a"], ["b"], ["a"]]
    for name, reducer in (("add", ADD), ("add_unique", add_unique), ("union", union)):
        print(f"    order_sensitive({name:<11}) = {order_sensitive(reducer, writes, [])}")
    print("  add_unique deduplicates and is still order-sensitive: it keeps first")
    print("  arrival. Dedup and commutativity are different properties.")

    lib = facts()
    print(f"\n  Measured against LangGraph {lib['version']}, {lib['order_runs']} runs each:")
    print(
        f"    distinct execution orders, no checkpointer : {lib['distinct_execution_orders_plain']}"
    )
    print(
        f"    distinct execution orders, with one        : {lib['distinct_execution_orders_durable']}"
    )
    print(f"    distinct reduced values, either way        : {lib['distinct_reduced_values']}")
    print("  Making the graph durable destabilises the order your nodes RUN in.")
    print("  It never destabilises the state they compute. Side effects are on the")
    print("  wrong side of that line.")


def lab4() -> None:
    rule("4. Depth is not width")
    graph, state = fan_graph(200)

    loose = graph.invoke(state, limits=GraphLimits(max_supersteps=3))
    print(f"  max_supersteps=3 -> stop={loose.stop}, shape={shape(loose)}, tasks={loose.width}")
    print("  Three was plenty. Two hundred and one node bodies ran inside it.")

    lib = facts()
    print(f"\n  LangGraph's own default is {lib['default_recursion_limit']}, not the 25 that")
    print("  every tutorial quotes. Read from the library, not from the docs:")
    print(f"    {lib['default_recursion_limit_source']}")
    print(f"  ...and it counts {lib['recursion_limit_counts']}, so the shipped default")
    print(f"  admits {lib['default_recursion_limit']} rounds, each an unbounded number of calls.")

    tight = graph.invoke(state, limits=GraphLimits(max_supersteps=3, max_tasks=50))
    print(f"\n  max_tasks=50 -> stop={tight.stop}")
    print(f"    {tight.detail}")
    print(f"    and the record survives the breach: {tight.summary()}")
    print("  Part 13's rule, one layer up: bound the resource, and hand back the")
    print("  record rather than throwing it away with the exception.")


def lab5() -> None:
    rule("5. interrupt() inside a hand-written node")

    effects: list[str] = []
    graph = approval_graph(effects)

    first = graph.invoke({"plan": [], "approved": [], "log": []}, thread="pr-42")
    print(f"  stop={first.stop}")
    print(f"  the graph is asking: {first.interrupt}")
    print(f"  state so far: log={first.values['log']}  approved={first.values['approved']}")
    print("  review's writes were discarded -- an interrupted task commits nothing.")

    second = graph.invoke(Command(resume="yes"), thread="pr-42")
    print(f"\n  resumed with Command(resume='yes') -> log={second.values['log']}")
    print(f"  approved={second.values['approved']}")

    print("\n  and now the part people are surprised by:")
    for line in effects:
        print(f"    {line}")
    print(f"\n  replays across the thread: {dict(replays(first, second))}")
    print("  The line above interrupt() ran TWICE. The channel writes did not")
    print("  double, because the interrupted task's writes were thrown away and")
    print("  re-made -- so a non-idempotent reducer is safe here and your Slack")
    print("  post is not. Everything above an interrupt runs 1 + resumes times.")
    print("  Put the side effect below the interrupt, or make it idempotent.")


def lab6() -> None:
    rule("6. Durable, and what durability actually gives you")

    class Job(TypedDict):
        log: Annotated[list, op_add]
        n: list

    def step(name: str) -> Callable[[State], Update]:
        return lambda s: {"log": [name], "n": [name]}

    def build(checkpointer: Any) -> Any:
        g = StateGraph(Job)
        g.add_node("a", step("a"))
        g.add_node("b", step("b"))
        g.add_edge(START, "a")
        g.add_edge("a", "b")
        g.add_edge("b", END)
        return g.compile(checkpointer=checkpointer)

    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "thread.jsonl"
        build(FileCheckpointer(path)).invoke({"log": [], "n": []}, thread="job-1")
        print(f"  wrote {len(path.read_text().splitlines())} checkpoints to disk")

        # A different object, standing in for a different process.
        reopened = FileCheckpointer(path)
        print("  after a restart, a brand-new checkpointer reads the same thread:")
        for cp in history(reopened, "job-1"):
            print(f"    step {cp.step}  next={cp.next!s:<12} values={cp.values}")

        print("\n  a MemoryCheckpointer would have had nothing:")
        print(f"    {MemoryCheckpointer().get('job-1')}")

        print("\n  forking: rewind to step 1 and change the state")
        leaf = history(reopened, "job-1")[0]
        earlier = next(c for c in history(reopened, "job-1") if c.step == 1)
        forked = fork(reopened, "job-1", earlier.id, {"n": ["forked"]})
        print(f"    forked from step {earlier.step}, parent={forked.parent == earlier.id}")
        print(f"    the thread's head is now: {reopened.get('job-1').values}")
        print(f"    the original leaf still reads: {reopened.get('job-1', leaf.id).values}")
        print("\n  Read that again. update_state does not make a branch beside the")
        print("  old one -- it MOVES THE HEAD. The original leaf is still in the")
        print("  history and still reachable by id, but every call that asks the")
        print("  thread for 'the current state' now gets the fork. If you want two")
        print("  live branches you need two threads.")

    lib = facts()
    print(f"\n  Two things to know before promising durability on LangGraph {lib['version']}:")
    print(f"    a durable checkpointer ships in the box: {lib['durable_checkpointer_in_the_box']}")
    print("      (InMemorySaver is the default in every tutorial, and it is not one)")
    print(f"    a checkpoint's fields: {', '.join(lib['checkpoint_fields'])}")
    print(f"    its metadata keys   : {', '.join(lib['checkpoint_metadata_keys'])}")


def lab7() -> None:
    rule("7. The accounting: what a graph run cannot tell you")
    trace = research_graph(parallel=False, reducer=ADD).invoke(START_STATE)
    report = accounting(trace)
    print(report.table())
    print(f"\n  missing entirely: {', '.join(report.missing())}")
    print("\n  Those are the fields Parts 13 to 15 built on. AgentRun.cost_usd priced")
    print("  a loop; ToolResult.ok made 'stop=tool_errors' possible; Completion.attempts")
    print("  separated a retry from a repair. A checkpoint holds channels, so anything")
    print("  you did not make a channel is not in it.")

    after = accounting(metered_run())
    print("\n  The remedy is one line of schema. Add `usage` as a reduced channel and")
    print("  have the node that calls the model write to it:")
    usage_source = next(f.source for f in after.fields if f.name == "usage")
    print(f"    usage    -> {usage_source}")
    print(f"    still missing: {', '.join(after.missing())}")
    print("\n  Nothing else moved, because nothing else was written down. That is the")
    print("  honest summary of the trade: a graph runtime gives you durability,")
    print("  forking and fan-out, and takes the whole of your accounting unless you")
    print("  put it back by hand.")

    outer = Schema.of(ask=None, out=None)
    inner = Schema.of(secret=None, out=None)
    sub = json.loads((DATA16 / "subgraph.json").read_text(encoding="utf-8"))
    print(f"\n  Subgraphs work the same way. Interface = {interface(outer, inner)}")
    down, up = dropped(outer, inner)
    print(f"    never reaches the subgraph: {down}    never comes back: {up}")
    print(f"    LangGraph {sub['version']} on exactly this pair returned {sub['values']}")
    print("    -- 'answered:?' because the child never saw 'ask', and no error at all.")


def main() -> None:
    print(__doc__.split("Seven labs")[0].strip())
    for lab in (lab1, lab2, lab3, lab4, lab5, lab6, lab7):
        lab()
    rule("What to take away")
    print(
        "A graph runtime swaps your control flow for channels and supersteps.\n"
        "Everything it gives you and everything it takes follows from that:\n\n"
        "  * The schema decides what survives. The topology decides whether a\n"
        "    mistake in the schema is an exception or a wrong answer.\n"
        "  * Writes combine in node-name order, so a reducer that cares about\n"
        "    order is coupled to your identifiers. order_sensitive() asks.\n"
        "  * recursion_limit counts supersteps and defaults to 10,007. Nothing\n"
        "    counts tasks, and one superstep is unbounded in width.\n"
        "  * interrupt() replays its node from the top. Channel writes are safe;\n"
        "    side effects are not.\n"
        "  * update_state moves a thread's head. It is not a copy.\n"
        "  * A checkpoint holds channels. Your cost, your retries and your tool\n"
        "    outcomes are not channels unless you make them channels."
    )


if __name__ == "__main__":
    main()
