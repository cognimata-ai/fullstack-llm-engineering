# Capstone v0.16 — the research step is a graph, and the graph is audited

```bash
FSLLM_PATH=fake  uv run python parts/part-16-langgraph/capstone/app.py --demo
FSLLM_PATH=local uv run python parts/part-16-langgraph/capstone/app.py
```

v0.15 gave the agent loop a supervisor: detectors at the step boundary, a cap
stack that reports which of its layers ever fires, and two endings — `stuck` and
`governed` — that v0.14 could not name. All of it rests on a loop you can read,
because Parts 13 to 15 wrote the loop by hand.

v0.16 rewrites the research step as a **state graph** and then asks what that
cost. Seven new commands, and the last one is the one that keeps the other six
honest.

## What changed

### `/flow [topic]` — the research step, superstep by superstep

Three nodes. `search` and `browse` each write a finding; `write` reads them.
The state schema declares `findings: list`, with no reducer, which is how people
write it — the production agentic-RAG schema in the audited pool declares eleven
keys and gives exactly one of them a reducer.

```
research graph on 'retrieval evaluation', findings has no reducer
  superstep 0: search  (2 write(s))
  superstep 1: browse  (2 write(s))
  superstep 2: write   (1 write(s))
  stop=end  shape=(1, 1, 1)  tasks=3
  findings kept: 1 of 2
  stop=end supersteps=3 tasks=3 writes=5 lost=1
  discarded, with nothing anywhere reporting it:
    findings: search's write in superstep 0 was overwritten by browse in superstep 1
```

The run succeeded. The writer node saw one finding. Nothing raised, nothing
warned, and the only reason there is a last line at all is that the trace keeps
the writes.

### `/lost` — one schema, two topologies

```
  parallel   : InvalidUpdate -- At key 'findings': can receive only one value per step
  sequential : stop=end, and the writer saw 1 finding of 2
               lost = 1, reported by nothing
  with a reducer on `findings`:
               findings = 2 of 2, lost = 0
```

Same schema. Same two nodes. One of them is an exception and the other is a
wrong answer that reports success.

The check a graph runtime performs is **per superstep**, not per schema: it can
see the problem only when it is holding both writes at once. Put the two writers
on a path and the same defect is invisible. So the defect lives in the schema,
and the topology — a much later decision, usually somebody else's — decides
whether you ever hear about it.

### `/reduce` — the order writes combine in

```
  browse + search      -> ['B', 'S']   (browse declared first)
  zoom + search        -> ['S', 'B']   (zoom declared first)
```

Node-**name** order. Not declaration order, not execution order. One rename, in
a file nobody touched, and the reduced list is reversed.

So the property worth having is whether the reducer cares:

```
  add          order-sensitive
  add_unique   order-sensitive
  union        stable
```

`add_unique` deduplicates and is *still* order-sensitive, because it keeps first
arrival. Dedup and commutativity are different properties, and reaching for the
first does not get you the second.

And one measurement that separates the safe half from the unsafe one —
100 identical runs of a two-node graph, against LangGraph 1.2.11:

```
  execution orders: 1 with no checkpointer, 2 with one
  reduced values  : 1, either way
```

**Making a graph durable destabilises the order its nodes run in.** It never
destabilises the state they compute. Your side effects are on the wrong side of
that line — which is exactly what `/approve` is about.

### `/durable` — durable has to mean it outlives the process

```
wrote 4 checkpoints to thread.jsonl
after a restart:
  step 3  next=()           log=['search', 'browse', 'write(2 findings)']
  ...
a MemoryCheckpointer would have had: None
```

The file is read back by an object that never saw the run. `InMemorySaver` is
the default in every tutorial and clears no part of that bar — and on LangGraph
1.2.11 a durable checkpointer is **not in the box** (`langgraph.checkpoint.sqlite`
is a separate package).

### `/fork` — rewinding is a move, not a copy

```
  the thread's head is now  : topic=['something else'] log=['search']
  the original leaf still reads: log=['search', 'browse', 'write(2 findings)']
```

`update_state` on a past checkpoint appends a checkpoint whose parent is the old
one and **makes it the thread's head**. The original leaf is still in the history
and still reachable by id, and every call that asks the thread for its current
state now gets the fork. "Time travel" reads like a copy and is a move. Two live
branches need two threads.

### `/approve [plan]` — a human in the middle, written by hand

`interrupt()` inside an ordinary node. Nothing in the audited pool does this:
`langchain-academy` has only the deprecated static form, and `ed-donner` reaches
it through the `create_agent` / `HumanInTheLoopMiddleware` wrapper.

```
what the node bodies actually did:
  draft: prepared 'delete 4 stale documents from the index'
  review: NOTIFIED THE REVIEWER (the side effect)
  review: NOTIFIED THE REVIEWER (the side effect)
  review: recorded the decision
  apply: did the work

replays across the thread: {'review': 1}
```

The reviewer was notified **twice**. Resuming re-runs the node body from the
top, so everything above the `interrupt()` happens `1 + resumes` times.

The channel writes did not double: the interrupted task's writes were discarded
and re-made, so a non-idempotent reducer is safe. The notification is not. Put
the side effect below the interrupt, or make it idempotent — and note that a
thread, not an invocation, is the unit that can see this. Neither run alone
knows the body ran twice, and neither does LangGraph's own event stream, because
an interrupted task emits no update.

### `/conform` — and this is the command that matters

```
ten graphs, run here and recorded on langgraph 1.2.11
conformance: 9/9 specs agree
refused by both runtimes (InvalidUpdate): unreduced_parallel
```

Every number above is produced by `fsllm.pregel`, which is a **model** of a
state graph's semantics rather than a reimplementation of LangGraph. A model
nobody checks is folklore, so `data/specs.json` describes ten graphs as data —
neither runtime is the source — and `data/observations.json` records what the
real library did with each of them.

The one declared difference is not a disagreement: at a bound we return a
partial trace and LangGraph raises `GraphRecursionError` and returns nothing.
That is Part 13's rule about `AgentRun`, one layer up.

## The bound moved with it

`GraphLimits` carries `max_tasks` alongside `max_supersteps`, because
`recursion_limit` counts **supersteps** and cannot see the width of one. A limit
of three admits a two-hundred-way `Send` fan-out: two rounds, two hundred and
one node bodies.

And the shipped default is not the 25 that every tutorial in the pool quotes. It
is **10007**, read out of `langgraph/_internal/_config.py`:

```python
DEFAULT_RECURSION_LIMIT = int(getenv("LANGGRAPH_DEFAULT_RECURSION_LIMIT", "10007"))
```

Part 13 found that `max_steps` is not a budget, because the resource and the
counter are different quantities. This is the same sentence one layer up, plus a
second gap that has no equivalent in a loop: nothing counts tasks at all.

## What the move costs, plainly

A checkpoint holds channels. It carries `values`, `next`, `metadata`
(`source`, `step`, `parents`), `tasks` and `interrupts` — and no usage, no cost,
no attempt count, no per-tool outcome. So `AgentRun.cost_usd`, `ToolResult.ok`,
`Completion.attempts` and `AgentRun.repeats`, which are what `/bill`, `/bound`,
`/fault` and `/stuck` are built on, have no source inside a graph.

The remedy is one line of schema: make the number a channel and have the node
that calls the model write to it. `fsllm.pregel.accounting` computes the answer
from the run rather than asserting it from a table, precisely so that a learner
can add `usage` and watch it move from `none` to `channel` — and watch nothing
else move, because nothing else was written down.

**v0.16 does not make the graph the default.** `/agent`, `/pattern` and the rest
still run the hand-written loop, because that loop is where the accounting is.
The graph is the second arm, and `/conform` is the reason you can believe what
either of them says — the same shape as Part 12's decision to publish the graph
retrieval arm beside hybrid rather than instead of it.

## Honest limits

- The graph commands run on `fsllm.pregel`. `langgraph` is an optional extra and
  the product does not require it; what makes that honest is `/conform`, plus
  `tests/test_lg.py`, which runs the same comparison against the **installed**
  library in CI so a release that changes one of these semantics fails the build.
- `/flow` is a research step, not the retrieval pipeline. Nothing in v0.16 moved
  `/search`, `/eval` or `/regress`, and `baseline.json` is unchanged.
- Nothing here measures a model. Every number in these seven commands is a fact
  about state semantics, which is the part a vendor's next checkpoint cannot
  move — and the reason there is no dual-path caveat on any of them.
