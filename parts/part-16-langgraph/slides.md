% Part 16 — LangGraph in depth
% Fullstack LLM Engineering

# What you actually bought

## The trade, in one sentence

- Parts 13–15: a loop you can read, step through, count
- A graph runtime takes the control flow away
- In its place: **channels** and **supersteps**
- Durability, forking, fan-out, human-in-the-loop
- ...and the whole of Part 13's accounting

::: notes
Everything gained and everything lost follows from that one substitution. This
part is about which is which.
:::

## So measure the semantics, not the ergonomics

- Given a schema, a topology and a set of writes —
  what does the state end up being?
- Determinate. No model, no key, no network.
- Checkable means it can be got wrong on purpose
- Same move as Part 13 (a grammar) and 14 (cost shapes)
- Every number here: LangGraph 1.2.11, run and read

# The schema is the defect

## One key, written by two nodes

```
class Research(TypedDict):
    topic: list
    findings: list        # <- no reducer
    log: Annotated[list, add]

```

- No annotation means *last value wins*
- Not a list that accumulates. A slot overwritten.

## Not a contrived mistake

- `jamwithai` production agentic-RAG `state.py`
- **11 keys, exactly one reducer** (`messages`)
- `sources`, `grading_results`, `relevant_sources`,
  `metadata`: bare `List`/`Dict` on last-value
- Safe today only because that graph is sequential
- Add one `Send` fan-out and eight keys break

## Same schema, two topologies

```
PARALLEL   -> InvalidUpdateError: At key 'findings':
              can receive only one value per step

PATH       -> {'findings': ['from-browse']}
              no error. no warning. success.

```

- The check is per **superstep**, not per schema

## Look at the schema, before anything runs

```
>>> schema_of(Research).unreduced()
('findings', 'topic')

```

- Two unreduced keys, and only one is a bug
- `topic`: written once by the caller. Correct.
- `findings`: written twice. Throws work away.
- The schema cannot tell them apart. You can.

## The instrument nobody ships

```
>>> lost_writes(trace)
findings: search's write in superstep 0 was
overwritten by browse in superstep 1

```

- From the runtime's view, nothing went wrong
- Same family as `rescued`, `contributions`,
  `attribution`: what did this cost?

# Reducers

## A rename reverses your list

```
browse + search     ->  ['B', 'S']
browse renamed zoom ->  ['S', 'B']

```

- Writes combine in node-**name** order
- Not declaration order. Not execution order.
- Your data now depends on your identifiers

## So ask whether the reducer cares

```
order_sensitive(add)        -> True
order_sensitive(add_unique) -> True
order_sensitive(union)      -> False

```

- `add_unique` dedupes and keeps first arrival
- **Dedup is not commutativity**

## Durability moves one of them, not the other

| Setup | Orders | Values |
|---|---|---|
| no checkpointer | 1 | 1 |
| with one | 2 | 1 |

::: notes
100 identical runs of one two-node graph, each way. Adding a checkpointer
destabilises the order the nodes execute in and never the state they compute.
Your reducer is on the safe side of that line. Your side effects are not.
:::

# Depth is not width

## recursion_limit counts supersteps

```
graph.invoke(state, {"recursion_limit": 3})
-> 500 tasks completed

```

- One superstep to dispatch, one to fan out
- 500 model calls authorised by a limit of 3
- Nothing anywhere counts tasks

## And the default is not 25

```
# langgraph/_internal/_config.py
DEFAULT_RECURSION_LIMIT = int(getenv(
  "LANGGRAPH_DEFAULT_RECURSION_LIMIT", "10007"))

```

- Every tutorial in the pool says 25
- Read the library, not the docs
- Part 13: a step cap is not a budget. Again.

## A breach should hand back the record

```
GraphRecursionError: Recursion limit of 25 reached
-> nothing comes back

GraphLimits -> partial Trace, every round kept

```

- Part 13's rule about `AgentRun`, one layer up

# The human in the middle

## interrupt(), inside a hand-written node

```
def review(state):
    notify_reviewer(state["plan"])
    answer = interrupt({"question": "approve?"})
    return {"approved": [answer]}

```

- `langchain-academy`: deprecated static form only
- `ed-donner`: only via the middleware wrapper

## The reviewer is notified twice

```
draft:  built the plan
review: NOTIFIED THE REVIEWER
review: NOTIFIED THE REVIEWER
review: recorded the decision

```

- Resuming re-runs the node body **from the top**
- Above the interrupt: `1 + resumes` times

## Which half is safe

```
>>> replays(first, resumed)
{'review': 1}

```

- Channel writes **did not** double — discarded, re-made
- Your `requests.post` has no such protection
- Takes the **thread**: one run cannot see it
- Neither can LangGraph's event stream

# Durability

## Forking is a move, not a copy

```
head before : {'log': ['a','b'], 'n': 2}
head after  : {'log': [], 'n': 100}

```

- `update_state` makes the fork the thread's **head**
- Original leaf: orphaned, reachable only by id
- Two live branches need two threads

## What a checkpoint holds

| Field | Holds |
|---|---|
| `values` | the channels |
| `next` | pending nodes |
| `metadata` | step + source |
| `tasks` | pending tasks |
| `interrupts` | pending pauses |

::: notes
That is the whole of it. No usage, no cost, no attempts, no per-tool outcome.
Also: InMemorySaver is not durable, and on 1.2.11 a durable checkpointer is not
in the box — langgraph.checkpoint.sqlite is a separate package.
:::

# The bill

## Seven of nine, gone

| Field | Source |
|---|---|
| `steps` | graph |
| `stop` | graph |
| `tool_calls` | none |
| `usage` / `cost_usd` | none |
| `attempts` / `repeats` | none |

::: notes
Not hidden — absent. A checkpoint holds channels, so anything you did not make
a channel is not in it. tool_errors has no ToolResult.ok; usage is uncounted
and the prompt is still quadratic; attempts live inside a node.
:::

## The remedy is one line of schema

```
usage: Annotated[list, add]

>>> accounting(run)
usage    -> channel
still missing: tool_calls, cost_usd, attempts...

```

- Nothing else moved. Nothing else was written down.

# Checking a framework claim

## Three rules that make it honest

- **Neither runtime is the source** — `specs.json` is
- **Disagreements published**, not hidden
- **The recording is not the product** — `available()`
- 10 graphs, agreeing on values, error, tasks, steps
- CI runs it against the installed library too

## What to take away

- The schema decides what survives; the topology only
  decides whether you hear about it
- Writes combine by node name — ask `order_sensitive`
- `recursion_limit` counts supersteps, ships at 10007
- `interrupt()` replays its node from the top
- `update_state` moves a head. It is not a copy.
- A checkpoint holds channels. Put your meters back.
