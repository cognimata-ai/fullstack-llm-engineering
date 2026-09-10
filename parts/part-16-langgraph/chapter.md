---
title: "Part 16 — LangGraph in depth"
subtitle: "Channels, supersteps, and the accounting you gave up"
---

# What you actually bought

Parts 13 to 15 built an agent by hand. A loop, a tool registry, a bound, a
record — and every one of those is a Python statement you can read, step
through, and count. `AgentRun` knows what it spent. `ToolResult.ok` knows
whether a tool did its job. `Limits` knows five different ways to stop.

A graph runtime takes the control flow away. In its place you get two things:
**channels** and **supersteps**. Your nodes no longer call each other; they
return updates, and the runtime decides what the state becomes. Your loop is no
longer a `while`; it is a sequence of bulk-synchronous rounds.

Everything you gain from that trade — durability across process restarts, time
travel, fan-out, a human in the middle — follows from that one substitution. So
does everything you lose, and what you lose is the whole of Part 13's
accounting.

That makes the useful question about a graph framework narrower and much more
answerable than "is it good". The question is: **given a schema, a topology and
a set of writes, what does my state end up being?** That is determinate. It
needs no model, no API key and no network to answer, which means it can be
checked — and a thing that can be checked can be got wrong on purpose and
caught.

This part measures LangGraph's state semantics. Not its ergonomics, not its
ecosystem, not how nice the API feels. Every number below was produced by
running LangGraph 1.2.11 and reading what came out.

# The schema is the defect

Here is a research graph. Three nodes: two of them find things, one of them
writes the answer.

```
class Research(TypedDict):
    topic: list
    findings: list          # <- no reducer
    log: Annotated[list, add]
```

`findings` has no annotation, so it gets the default reducer, which is *last
value wins*. It is not a list that accumulates. It is a slot that is overwritten.

That is not a contrived mistake. The production agentic-RAG state schema in the
audited pool — `jamwithai/production-agentic-rag-course`, `src/services/agents/state.py` —
declares **eleven keys and gives exactly one of them a reducer**. `messages` has
`add_messages`. `sources`, `relevant_sources`, `relevant_tool_artefacts`,
`grading_results` and `metadata` are bare `List`s and `Dict`s on last-value.

Now wire the two finders two different ways and run both.

**In parallel** — both write in one superstep:

```
InvalidUpdateError: At key 'findings': Can receive only
one value per step. Use an Annotated key to handle
multiple values.
```

**On a path** — `search`, then `browse`:

```
{'findings': ['from-browse'], 'log': ['search', 'browse']}
```

No exception. No warning. The run reports success, and the node that writes the
answer sees one finding instead of two.

Read that pair again, because it is the whole part in miniature. **The schema is
identical.** The two nodes are identical. What differs is the topology, and the
topology decides whether the defect is a loud failure or a quiet wrong answer.

The reason is that the check a graph runtime performs is **per superstep**, not
per schema. It can see the collision only while it is holding both writes at
once, about to apply them. Put the writers in different rounds and there is
nothing to notice: `last_value` did exactly what it says on the label.

So the honest place to look for this defect is the schema, on its own, before
anything runs:

```
>>> schema_of(Research).unreduced()
('findings', 'topic')
```

Two of them, and only one is a bug. `topic` is written once by the caller and
never again, so last-value is correct for it. `findings` is written by two nodes,
so last-value throws work away. **The schema cannot tell those apart. Only you
can** — which is why "list every unreduced key and justify each one" is a real
review step and "does it crash" is not.

## The instrument nobody ships

The parallel case needs no instrument; it raises. The sequential case needs one,
and no graph runtime has it, because from the runtime's point of view nothing
went wrong.

```
>>> lost_writes(trace)
findings: search's write in superstep 0 was
overwritten by browse in superstep 1
   discarded: ['search: three papers on retrieval']
   kept     : ['browse: two blog posts on retrieval']
```

`fsllm.pregel.Trace` keeps every write, so "which of them did this run compute,
pay for, and then throw away" is arithmetic over the record. It is the same
family of instrument as `fsllm.rerank.rescued` (which results did this stage
save?), `fsllm.patterns.contributions` (which participant changed the outcome?)
and `fsllm.govern.attribution` (which cap ever fired?). In each case the
framework reports what happened and the instrument reports what it *cost*.

One rule keeps the number meaningful: writes inside a single superstep are not
counted as losses. Two of those on an unreduced channel are the collision, and
the run did not finish. Counting them in both places would report one defect as
two.

# Reducers, and the order they combine in

Give `findings` a reducer and both survive. So far so obvious. The interesting
question is *which* reducer, and the answer turns on something you would not
think to look at.

A superstep can have several nodes writing one channel. In what order are their
writes combined? Not declaration order. Measured against LangGraph 1.2.11:

```
nodes browse + search       -> ['B', 'S']
browse renamed to zoom      -> ['S', 'B']
```

Both graphs declare the `B` writer first. Both do the same two units of work and
produce the same two values. The only difference is one node's **name** — and
the contents of the reduced list are reversed.

Writes combine in **node-name order**. So if your reducer cares about order,
your data depends on your identifiers, and a refactor that renames a node
changes a result in a file nobody touched. Every test written against the old
order fails, and the failure points somewhere else.

The defence is not to memorise the rule. It is to ask whether the reducer cares:

```
>>> order_sensitive(add, [["a"], ["b"], ["a"]], [])
True
>>> order_sensitive(add_unique, [["a"], ["b"], ["a"]], [])
True
>>> order_sensitive(union, [["a"], ["b"], ["a"]], [])
False
```

`order_sensitive` folds every permutation of the same writes and asks whether
they all agree. It is a property check in the family of
`fsllm.metrics.rewards_truncation` and `fsllm.graph.internally_split`: take the
thing the code silently relies on, state it as a question about a function, and
answer it by trying.

Note the middle row, because it is the trap. `add_unique` deduplicates — and it
is **still** order-sensitive, because it keeps first arrival. Deduplication and
commutativity are different properties, and reaching for the first does not get
you the second. `union` (combine and sort) is the one that survives, and it pays
for that by being unable to keep duplicates or sequence. That is why it is not
the default, and why the default is worth measuring.

## The half that is safe, and the half that is not

There is a second measurement here, and it took a hundred runs to state
precisely. Running one two-node graph a hundred times, with and without a
checkpointer:

| Setup | Exec orders | Reduced values |
|---|---|---|
| no checkpointer | 1 | 1 |
| with one | 2 | 1 |

**Adding durability destabilises the order your nodes execute in.** It never
destabilises the state they compute.

So a superstep's tasks are concurrent, and the moment you make the graph durable
the order you observe from outside a node — logs, print order, anything the node
does to the world — varies between runs. The reduced state does not, because the
writes are collected and combined by name after the fact.

That line runs directly through the human-in-the-loop feature two sections down.
Your reducer is on the safe side of it. Your side effects are not.

# Depth is not width

LangGraph bounds a run with `recursion_limit`. It counts **supersteps**.

```
>>> graph.invoke(state, {"recursion_limit": 3})
500 tasks completed
```

Three supersteps. Five hundred node bodies, because `Send` fan-out puts as many
tasks as you like inside one round: one superstep to dispatch, one to do the
work. If each of those tasks calls a model, `recursion_limit=3` has authorised
five hundred model calls.

And the shipped default is not the 25 that every tutorial in the audited pool
quotes. Read out of the library rather than the documentation:

```
# langgraph/_internal/_config.py
DEFAULT_RECURSION_LIMIT = int(getenv(
    "LANGGRAPH_DEFAULT_RECURSION_LIMIT", "10007"))
```

**10007**, and settable from an environment variable. A cycle with no stop
condition runs ten thousand rounds before anything objects.

Part 13 found that `max_steps` is not a budget, because a step that searches
returns three passages and a step of arithmetic returns nine characters — the
resource and the counter are different quantities. This is the same sentence one
layer up, plus a second gap that has no equivalent in a loop: **nothing counts
tasks at all.** A superstep counter is blind to the width of a superstep, and
width is where a fan-out lives.

`fsllm.pregel.GraphLimits` carries both, and there is a third difference worth
naming. At the bound:

```
GraphRecursionError: Recursion limit of 25 reached
without hitting a stop condition
```

and nothing comes back. No partial state, no record of what the run did with the
twenty-five rounds it was given. Part 13 built `AgentRun` to return a **partial
run** on a breach rather than throw from inside a loop that loses its
transcript, and `GraphLimits` keeps that: a breach returns the `Trace`, with
every completed round still in it. With a checkpointer the thread's state does
survive on LangGraph — but the exception still carries no usage, no partial
result and no reason beyond the count.

# `interrupt()`, written where a node can reach it

Human-in-the-loop is the feature people adopt a graph runtime *for*, and it is
the one the audited pool teaches least well. `langchain-academy`'s module 2 has
only the deprecated static form (`interrupt_before`). `ed-donner/agents` reaches
it exclusively through the `create_agent` / `HumanInTheLoopMiddleware` wrapper.
Nothing in the pool writes `interrupt()` inside a hand-written node — so here it
is, at the raw `StateGraph` level, with the number that comes with it.

```
def review(state):
    notify_reviewer(state["plan"])
    answer = interrupt({"question": "approve?"})
    return {"approved": [answer], "log": ["review"]}
```

Run it, then resume with `Command(resume="yes")`, and count what the node bodies
actually did:

```
draft:  built the plan
review: NOTIFIED THE REVIEWER
review: NOTIFIED THE REVIEWER
review: recorded the decision
apply:  did the work
```

The reviewer was notified **twice**.

`interrupt()` does not suspend a coroutine. It abandons the task, and resuming
re-runs the node body **from the top**, with the call returning the resumed value
instead of stopping. Everything above the interrupt happens `1 + resumes` times.

The reassuring half: the channel writes did not double. The interrupted task's
writes were discarded and re-made, so `log` reads `['draft', 'review', 'apply']`
and a non-idempotent reducer does not double-count. That is a real guarantee and
worth knowing.

The unreassuring half: your `requests.post` has no such protection. The runtime
can roll back a channel because it owns the channel. It cannot roll back an
email.

So the rule is: **put the side effect below the interrupt, or make it
idempotent** — and check which one you did:

```
>>> replays(first, resumed)
{'review': 1}
```

Two details about that call. It takes the whole **thread**, not one invocation,
because the body ran once before the pause and once after in two different
`invoke` calls, and neither of them alone can say so. And LangGraph's own event
stream cannot say so either: an interrupted task emits no update, and its
checkpoint records the round once however many times the body ran. This is a
counter you write, not a field you read.

# Durability, and what it actually stores

A checkpoint is the channel values between two supersteps, plus what comes next.
On LangGraph 1.2.11 a `StateSnapshot` carries:

| Field | Holds |
|---|---|
| `values` | the channels |
| `next` | pending nodes |
| `metadata` | step + source |
| `tasks` | pending tasks |
| `interrupts` | pending pauses |

That is the whole of it. Read that list again with Part 13 in mind and the next
section writes itself.

Two practical notes first. **`InMemorySaver` is not durable** — it is the default
in every tutorial and it clears no part of the bar the word sets. And on 1.2.11
a durable checkpointer is **not in the box**: `langgraph.checkpoint.sqlite` is a
separate package, so "make it durable" is a second dependency decision, not a
line of config.

## Forking is a move, not a copy

Time travel is the demo everyone runs and nobody checks. Rewind to an earlier
checkpoint, change the state, carry on:

```
head before : {'log': ['a', 'b'], 'n': 2}
head after  : {'log': [], 'n': 100}
```

`update_state` on a past checkpoint does not create a branch beside the existing
one. It appends a checkpoint whose parent is the old one and **makes that the
thread's head**. The original leaf is still in the history and still reachable
*by checkpoint id*, but every call that asks the thread for "the current state"
now gets the fork.

If you want two live branches, you need two threads. The name "time travel"
suggests a copy; the operation is a move.

## Subgraphs talk over the intersection

A subgraph is not a function call. It does not take arguments and it does not
return a value. It reads the channels it declares that its parent also has, and
writes the channels it declares that its parent also has — and everything
outside that intersection is dropped, in both directions, in silence.

Measured: a parent with `{ask, out}` and a child with `{secret, out}`:

```
{'ask': 'q', 'out': 'answered:?'}
```

The child asked for `ask`, which it had not declared, and got nothing — so it
answered `"answered:?"`. The child wrote `secret`, which the parent had not
declared, and it did not come back. No error was raised. The run succeeded and
the answer is wrong, which is the same failure shape as the unreduced key, one
level up.

`interface(outer, inner)` and `dropped(outer, inner)` are pure functions of the
two schemas and will tell you this before anything runs.

# The accounting you gave up

Here is the honest bill for the whole trade. `accounting()` takes a finished run
and reports, for each field Parts 13 to 15 were built on, where a graph could get
it:

| Field | Source | Why |
|---|---|---|
| `steps` | graph | a superstep |
| `stop` | graph | on the trace |
| `tool_calls` | none | no tool node |
| `tool_errors` | none | no `ok` |
| `usage` | none | nothing counts |
| `cost_usd` | none | follows usage |
| `attempts` | none | inside a node |
| `repeats` | none | needs signatures |

Seven of nine, gone. Not hidden — **absent**. A checkpoint holds channels, so
anything you did not make a channel is not in it.

Take them one at a time, because the reasons differ:

- **`tool_calls`** — a graph has nodes. It has no idea which of them calls a
  tool, so it cannot count tool calls without you telling it.
- **`tool_errors`** — Part 13's finding was that both audited loops returned tool
  failures as result *strings* and neither recorded that a failure had happened,
  which is why `ToolResult.ok` exists and why `stop='tool_errors'` is possible.
  A graph has the same gap: a failed tool is a value in a channel.
- **`usage` and `cost_usd`** — no graph runtime counts a token. And the quadratic
  is still there: a cyclic graph re-sends its whole message channel every round,
  exactly as Part 13's loop did, and `price_loop`'s arithmetic still applies.
  Nothing inside the graph performs it.
- **`attempts`** — the retry ladder lives inside a node and is invisible outside
  it.
- **`repeats`** — needs the call signatures `fsllm.stuck.signature` builds, and
  a graph does not build them.
- **`interventions`** — Part 15's `Supervisor` attaches at a loop's step
  boundary. A graph's equivalent is a conditional edge or an `interrupt()`, and
  neither of those can *observe without deciding*.

## Where does a supervisor attach?

Part 15's `Supervisor` is one method: given the run state and the results that
just came back, return an `Intervention` or `None`. It sits at the loop's step
boundary, it can see everything the run has done, and — this is the load-bearing
part — **it can observe without deciding**. A detector that says "this looks
stuck, but carry on" is a legitimate and common answer, and it is how
`fsllm.govern.attribution` can report that four of five cap layers never fired.

A graph has two places to put that, and neither is the same shape.

A **conditional edge** runs between supersteps and can route a run anywhere,
including to a node that stops it. What it cannot do is nothing: an edge function
must return a destination, so every invocation is a decision. You can return
"carry on", but you have written a router, not an observer, and the distinction
matters when you want to score the observer as a classifier the way Parts 09, 11,
12, 14 and 15 all did.

An **`interrupt()`** stops the run and hands control out. That is the right shape
for a supervisor that wants a human, and the wrong shape for one that wants to
watch — it costs the replay described above every time it fires.

Neither can see what Part 15's supervisor saw, either, because of the previous
section: `usage`, `ok` and the call signatures are not in the state unless you
put them there. A `DetectorCap` inside a graph is a node that reads a `history`
channel that some other node has been faithfully appending to.

That is not a defect in LangGraph. It is the same trade in a third costume: the
runtime manages state, so a supervisor is something you express *as* state.

## The remedy

The remedy is one line of schema per number:

```
usage: Annotated[list, add]
```

Have the node that calls the model write to it, and `usage` moves from `none` to
`channel`. Nothing else moves, because nothing else was written down.
`accounting` computes its answer from the run rather than asserting it from a
table precisely so you can watch that happen — the same discipline as
`fsllm.pregel.lost_writes` computing a loss rather than warning about one.

**This is the real content of "a framework hides the arithmetic".** Not that it
is doing something sneaky; it is doing exactly what it says. It is that the
record it keeps is a record of *state*, and cost is not state unless you make it
state.

# How to check a claim about a framework

Every number in this chapter is a claim about a library, and a claim nobody
checks is a claim that rots on the next release. So the last piece is the
apparatus that keeps them honest, and it generalises past LangGraph.

`fsllm.pregel` is a small executable **model** of these semantics: supersteps
over reduced channels, with the whole run recorded. It is not a reimplementation
and does not try to be. It exists so that four rules are inspectable rather than
folklore — a node reads the state as of the start of its superstep; a reducer
decides what happens when several writes arrive; two writes to an unreduced
channel in one superstep are an error and in different supersteps are silent;
an interrupt discards its task's writes and replays its body.

Three rules make comparing it to the real thing honest:

**Neither runtime is the source.** `data/specs.json` describes ten graphs as
data. Both runtimes build from that file. If our model were the source, a
conformance result would only prove we can translate ourselves.

**Disagreements get published, not hidden.** `conformance()` returns every case
that differs. A model of a framework that matched everywhere would either be the
framework or be untested.

**The recording is not the product.** `langgraph` is an optional extra here, not
a dependency, behind the same `available()` gate as `fastembed` and `docling`.
Offline, the committed recording stands in — which makes the measurement
reproducible without making it fictional, the rule this repo set in Part 07 and
has kept since.

On the ten graphs, our model and LangGraph 1.2.11 agree on final channel values,
error class, task multiset and superstep count. The one declared difference is
the bound: we return a partial trace, the library raises. That is recorded as a
note rather than a failure, because it is a deliberate design difference and
saying so is more useful than scoring it.

Two details of the comparison are findings in their own right. Task lists are
compared as a **multiset**, not a sequence, because the execution order is not
stable — that hundred-run measurement again. And an interrupted round is not
counted as a completed superstep, because the library counts it once and our
model records both attempts; both records are true, and the comparison has to
say which question it is asking.

# What to take from this

A graph runtime swaps your control flow for channels and supersteps, and
everything else follows:

- **The schema decides what survives.** The topology only decides whether a
  mistake in the schema is an exception or a wrong answer. List your unreduced
  keys and justify each one.
- **Writes combine in node-name order**, so an order-sensitive reducer couples
  your data to your identifiers. Ask `order_sensitive` rather than remembering.
- **Durability destabilises execution order and never state.** Side effects are
  on the wrong side of that line.
- **`recursion_limit` counts supersteps and ships at 10007.** Nothing counts
  tasks. Bound the resource, and hand back the record on a breach.
- **`interrupt()` replays its node from the top.** Channel writes are protected;
  everything else runs `1 + resumes` times, and only a counter you write can see
  it.
- **`update_state` moves a thread's head.** It is not a copy.
- **A checkpoint holds channels.** Your cost, your retries, your tool outcomes
  and your repeat detection are not channels unless you make them channels.

None of that is an argument against using a graph runtime. Durability across
restarts, forking, `Send` fan-out and a resumable human-in-the-loop are real
capabilities, and writing them by hand is weeks of work you would get wrong. The
argument is narrower and more useful: **know which of your instruments the move
costs you, and put them back deliberately.** v0.16 keeps the hand-written loop
as the default for exactly that reason, and adds the graph beside it — the same
call Part 12 made when it published the graph retrieval arm next to hybrid
rather than instead of it.

Part 17 ports one agent to five runtimes. That comparison is only worth reading
if you already know what a runtime *is*, which is what this part was for.
