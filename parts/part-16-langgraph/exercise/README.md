# Exercise 16 — break the graph, then make it durable

Eleven functions in `starter.py`. Sixty-four graded checks.

```bash
make grade PART=part-16-langgraph     # red until you finish
```

Everything runs offline, and — deliberately — **without LangGraph**. The library
is an optional extra in this repo, and a grader that needed it would be a grader
that stops running for anyone who skipped the install. What stands in for it is
`../data/observations.json`: what real LangGraph 1.2.11 did with ten graphs
described in `../data/specs.json`, recorded by a committed generator that
verifies eleven properties before it writes a byte.

That arrangement is the point rather than a workaround. A graph runtime's job is
to decide what your state ends up being, given a schema, a topology and a set of
writes. That is arithmetic. It can be checked, so it can be got wrong on purpose
and caught — which is the same move Part 13 made on a text grammar and Part 14
on control flow.

## What you are building

**Group one — the schema is the defect.** `unreduced`, `collides`, `discarded`.

A `findings: list` with no reducer is on *last value wins*. Two nodes writing it
**in one superstep** is an exception — LangGraph raises `InvalidUpdateError`,
and so should you. The same two nodes **one after the other** is a wrong answer:
one finding survives, nothing raises, and the run reports success.

Same schema. Same two nodes. The topology decides which one you get, and the
topology is usually a much later decision made by somebody else. So `unreduced`
looks at the schema alone, and `discarded` finds the losses the runtime cannot
see — because from its point of view nothing went wrong.

Keep the two apart. A collision means the run did not finish, so it is not also
a loss; counting it in both places reports one defect as two.

**Group two — reducers, and the order they combine in.** `combine_order`,
`depends_on_order`.

Measured, over a hundred runs: a superstep's writes combine in **node-name
order**. Not declaration order, not execution order. Declare `browse` before
`search` and you get `["B", "S"]`; rename `browse` to `zoom` and the same graph
gives you `["S", "B"]`, in a file nobody touched.

So the property worth having is whether the reducer cares. `depends_on_order`
folds every permutation and asks. Watch the near-miss: a reducer that
*deduplicates* is still order-sensitive, because it keeps first arrival. Dedup
and commutativity are different properties, and reaching for the first does not
get you the second.

**Group three — depth is not width.** `shape`, `admits`.

`recursion_limit` counts supersteps. A limit of three admits a two-hundred-way
`Send` fan-out, because that is two rounds and two hundred and one node bodies.
And the shipped default is not the 25 every tutorial quotes — it is **10007**,
read out of `langgraph/_internal/_config.py` and recorded in `../data/facts.json`.

Part 13 found that `max_steps` is not a budget because the resource and the
counter are different quantities. This is the same sentence one layer up, plus a
second gap: nothing counts tasks at all.

**Group four — durability.** `bodies_run`, `replayed`.

`interrupt()` re-runs its node **from the top**. Everything above the call
happens `1 + resumes` times. The channel writes are safe — an interrupted task's
writes are discarded and re-made, so a non-idempotent reducer does not
double-count — and the line that posted to Slack has no such protection.

A **thread** is the unit here, not an invocation: the body ran once before the
interrupt and once after, in two different runs, and neither run alone can say
so. Neither can LangGraph's own event stream, which is why this is a counter you
write rather than a field you read.

**Group five — what the move costs you.** `unaccounted`, `conforms`.

A checkpoint holds channels. `AgentRun.cost_usd`, `ToolResult.ok`,
`Completion.attempts`, `AgentRun.repeats` — the fields Parts 13 to 15 were built
on — are not channels, so they are gone. Compute the answer from the run rather
than returning a fixed list, because the remedy is exactly that a field leaves
the list once somebody makes it a channel, and a learner should be able to watch
that happen.

`conforms` is the last one, and it is the check that keeps the other ten honest:
run our arithmetic, hold it against the recording, and report the disagreements.
Compare the task list as a **multiset**, not a sequence — durability
destabilises the order a superstep's tasks execute in (one order over 100 runs
without a checkpointer, more than one with), while never moving the state they
compute. And an interrupted round did not complete, so it is not a superstep the
library counted.

## Rules

- **No LangGraph, no network, no model, no clock.** Every check takes the facts
  it needs as arguments; the fixture loaders read committed JSON.
- **Read `fixtures.py` first.** `Schema`, `Chan`, `Run`, `Round`, `Write`,
  `Loss`, `Bound` and `Observation` are written down once there so the starter,
  the solution and the grader cannot drift.
- **Sorted means sorted.** Several of these return sorted tuples, and the
  grader checks it. That is not fussiness: `combine_order` returning a sorted
  tuple *is* the finding.

## Where to look when you are stuck

`worked_example.py` in the part directory runs all seven labs and prints the
numbers. `fsllm.pregel` is the same semantics as a library, and reading it is
allowed — but the functions here are deliberately not the same shape, so it will
not answer the exercise for you.
