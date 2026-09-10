# Part 16 — references, and what we changed

## Sources

Three, all on `CLAUDE.md`'s adapt-freely list. Every licence was re-read from the
repository's own `LICENSE` file at source on **2026-09-10**, not from GitHub
metadata:

| Repo | Licence at source | Used for |
|---|---|---|
| `langchain-ai/langchain-academy` | MIT | reducer lesson shape |
| `ed-donner/agents` | MIT | HITL, checkpointers |
| `jamwithai/production-agentic-rag-course` | MIT | a real state schema |

LangGraph itself is MIT. The version every number in this part was measured on
is **1.2.11**, with `langchain-core` 1.6.2, and it is recorded in
`data/facts.json`, `data/observations.json` and each `Observation`.

### `langchain-ai/langchain-academy`, `module-2/`

Read: `state-schema.ipynb`, `state-reducers.ipynb`, `multiple-schemas.ipynb`,
`trim-filter-messages.ipynb`.

**What we took.** The shape of the reducer lesson — a `TypedDict` state, one
key, then the same key written by parallel nodes, then `Annotated[list, add]` as
the fix — is theirs, and it is the right shape. `state-reducers.ipynb` builds
exactly that progression, including the `InvalidUpdateError` demonstration and a
`reduce_list` that tolerates `None` on either side.

**What we changed, and why.**

1. **We added the sequential case.** The notebook shows two parallel nodes
   raising `InvalidUpdateError` and stops there, which leaves the reader with
   "the framework catches this". It does not. The same schema on a path loses a
   write in silence, and that is the case you will actually ship. `data/specs.json`
   carries both (`unreduced_parallel`, `unreduced_sequential`) so the pair is
   measured rather than asserted.
2. **We added `lost_writes`.** The silent case needs an instrument, and nothing
   in the pool has one.
3. **We measured the combine order.** No source states it. It is node-name
   order, and a rename reverses a reduced list (`name_order` vs
   `name_order_renamed` in the fixture).
4. **`multiple-schemas.ipynb` covers input/output schemas; we covered the
   subgraph case**, which is the one that fails silently in both directions.
   `data/subgraph.json` records a parent asking a child for a key the child never
   declared: the answer came back `"answered:?"` with no error at all.

**Not taken.** No code was copied. The notebooks' `display(Image(...))` mermaid
rendering needs a network round-trip to a rendering service, which no artifact in
this repository is allowed to require.

**What is not there.** `module-2` contains **no `interrupt(`, no `Send(`, no
`MemorySaver` and no `get_state_history`** — verified by scanning every code cell
of the four notebooks. The ToC's claim that this source has only the deprecated
static human-in-the-loop form is confirmed.

### `ed-donner/agents`, `4_langchain_langgraph/`

Read: `5_lab5.ipynb`, `3_lab3.ipynb`.

**What we took.** The framing of human-in-the-loop as a *product* decision
rather than an API — that a graph pausing for approval is the point, and the
thread is what makes it resumable.

**What we changed, and why.** Both labs reach `interrupt` exclusively through
`create_agent` with `HumanInTheLoopMiddleware` (`Command` appears twice in
`5_lab5.ipynb`, `HumanInTheLoop` twice, `create_agent` three times, and
`interrupt(` **zero** times). That wrapper is a good default and a bad teacher:
it hides the replay. Part 16 writes `interrupt()` inside an ordinary node body
and counts what the body did, which is how the `1 + resumes` number appears at
all.

**Known-broken, re-verified.** `CLAUDE.md` records that this repo's notebooks
ship with zero saved outputs. Confirmed again: `5_lab5.ipynb` has 16 code cells
and **0** saved outputs; `3_lab3.ipynb` has 13 and **0**. Nothing was copied
from an unexecuted cell.

### `jamwithai/production-agentic-rag-course`

Read: `src/services/agents/state.py`, `src/services/agents/agentic_rag.py`.

**What we took.** The finding, and it is the best thing in the pool for this
part. `AgentState` declares **eleven keys and gives exactly one of them a
reducer** — `messages: Annotated[list[AnyMessage], add_messages]`. The other ten,
including `sources`, `relevant_sources`, `relevant_tool_artefacts`,
`grading_results` and `metadata`, are bare `List`s and `Dict`s on last-value.

So the ToC's "deliberately unreduced `findings: list`" is not a teaching
contrivance. It is what the production example in the pool ships.

**What we checked before saying so.** `agentic_rag.py` builds an entirely
sequential graph — `guardrail → retrieve → tool_retrieve → grade_documents →
generate_answer`, with a conditional cycle back through `rewrite_query`. There
is no parallel edge and no `Send`. So the schema is safe **because of the
topology**, not because of the schema, and the safety is one optimisation away
from evaporating: fan the document grader out over documents — the obvious
reason to reach for a graph runtime — and eight of its keys are collisions.

Two further observations, stated because they bear on this part's subject and
not as criticism of a course with different goals:

- `workflow.compile()` is called with **no checkpointer**, so the production
  example has no durability and no resumability at all.
- The retry cycle is bounded by a `retrieval_attempts` counter held in state — a
  hand-rolled `max_steps` — plus LangGraph's `recursion_limit`, which as this
  part measures defaults to 10007.

**Not taken.** No code was copied. `fsllm.pregel`'s schema handling is authored.

## What we author, and why

The ToC says: *"(1) A complete `interrupt()`/`Command(resume=)` lesson at the
raw-StateGraph level. `langchain-academy` only has the deprecated static form;
`ed-donner` only has it via the `create_agent`/`HumanInTheLoopMiddleware`
wrapper. Nothing in the pool writes `interrupt()` inside a hand-written node."*

Verified at source, as above. Delivered in `worked_example.py` lab 5, the
notebook's section 5, the capstone's `/approve`, and `fsllm.pregel.interrupt`.

Beyond that we authored the whole of both modules, and the reason is the one the
last three parts have each found in a different costume: **the checkable thing
here is arithmetic, and the framework does not expose it.**

- `src/fsllm/pregel.py` — a small executable model of the state semantics, plus
  the instruments: `lost_writes`, `shape`, `replays`, `order_sensitive`,
  `accounting`, `interface`/`dropped`, and `GraphLimits` with a width bound.
- `src/fsllm/lg.py` — the bridge to the real library and the conformance check.

## The dependency decision

**LangGraph is an optional extra, admitted to CI.** `[project.optional-dependencies]`
gains `langgraph = ["langgraph>=1.0"]`; `import fsllm` never touches it;
`fsllm.lg.available()` gates every live entry point, the same pattern
`fastembed` and `docling` sit behind.

It differs from those two in one respect, and the difference is the reason for
the decision. `CLAUDE.md` excludes them for three reasons: they bring an
inference runtime, CI runs `uv sync --all-extras`, and `import fsllm` must stay
clean. Only the third applies here. Measured: `langgraph>=1.0` resolves to 36
wheels and **53 MB** of pure Python — no torch, no CUDA, seconds to install.

So it goes in, and that admission is the point rather than a concession:
`tests/test_lg.py` runs the conformance check against the **installed** library
on every push. A claim this repository makes about LangGraph's semantics fails
the build when the library changes its mind, instead of quietly becoming false.

The graded exercise does **not** use it. A grader that needed an optional extra
would stop running for anyone who skipped the install, so the exercise is scored
against `data/observations.json` — the recording. Same rule as everywhere else in
this repo: *a recording makes a measurement reproducible; it does not make a
product.*

## Fixtures

`data/make_fixtures.py` runs both runtimes over the same declarative specs,
verifies **eleven properties**, and refuses to write if one of them fails. It
regenerates byte-identically (md5 checked).

| File | Source | Holds |
|---|---|---|
| `specs.json` | authored | 10 graphs as data |
| `observations.json` | recorded | what LangGraph did |
| `subgraph.json` | recorded | schema isolation |
| `facts.json` | recorded | version-level facts |

`specs.json` is authored and declares it. It is deliberately not written by
either runtime: if our model were the source, conformance would only prove we
can translate ourselves. `load_specs` and `load_observations` both refuse a file
with no declared `source`, and `load_observations` additionally refuses one that
does not say `"recorded"` — the rule Part 10 set for rewrites and Part 11 for
judgments, here doing a second job: it distinguishes a file recorded from the
library from a file somebody wrote to make a test pass.

The eleven properties, in the order they run:

1. Every spec runs on both runtimes.
2. One schema, two topologies: the parallel one raises, the path does not — and
   (2b) our model makes the same call.
3. The silent path loses exactly one write and the reduced one loses none — and
   (3b) the library agrees on which value survived.
4. Renaming one node reverses the reduced list, in the library (4b) and in ours.
5. 200 `Send`s in 2 supersteps, 201 tasks — and (5b) our `shape` says the same.
6. The library replays the interrupted node's body exactly once (6b) without
   doubling the channel writes, and (6c) our model replays it once too.
7. At the bound the library raises and keeps nothing; we return a partial trace
   holding all 25 rounds.
8. A subgraph's interface is the schema intersection, and the rest is dropped
   silently in both directions.
9. Conformance is 1.000 on every spec our model finished.
10. Durability destabilises the execution order and never the reduced values.
11. The default depth bound is 10007, no checkpoint carries any accounting, and
    no durable checkpointer ships in the box.

## Measurements this part is standing on

Every one was taken by running LangGraph 1.2.11.

- **The unreduced key is loud in parallel and silent on a path.** Same schema,
  same nodes. `InvalidUpdateError` vs `{'findings': ['from-browse']}`.
- **Writes combine in node-name order.** `browse`+`search` → `['B','S']`; rename
  `browse` to `zoom` and the same graph gives `['S','B']`.
- **Execution order is a different question from combine order.** 100 identical
  runs of one two-node graph: **1** distinct execution order without a
  checkpointer, **2** with one, and **1** distinct set of reduced values either
  way. Durability destabilises what your nodes do to the outside world and never
  what they compute.
- **`recursion_limit` counts supersteps.** A limit of 3 admitted a 500-way
  `Send` fan-out. Nothing counts tasks.
- **The default `recursion_limit` is 10007, not 25.** Read from
  `langgraph/_internal/_config.py:32`:
  `DEFAULT_RECURSION_LIMIT = int(getenv("LANGGRAPH_DEFAULT_RECURSION_LIMIT", "10007"))`.
  Every tutorial in the audited pool says 25.
- **`interrupt()` replays its node body from the top.** The statement above the
  call ran twice across one resume; the node before it ran once; the channel
  writes did not double.
- **The replay is invisible from outside the node.** The update stream emits
  nothing for an interrupted task and the checkpoint records the round once, so
  the only way to see it is to instrument the bodies.
- **`update_state` moves a thread's head.** History went 4 → 5 checkpoints and
  `get_state(thread)` returned the fork; the original leaf stayed reachable only
  by checkpoint id.
- **A checkpoint carries no accounting.** `StateSnapshot` fields are `values`,
  `next`, `config`, `metadata`, `created_at`, `parent_config`, `tasks`,
  `interrupts`; metadata keys are `source`, `step`, `parents`. Scanning the whole
  history for `usage`, `cost`, `prompt_tokens` and `attempts` finds none of them.
- **A durable checkpointer is not in the box.** `langgraph.checkpoint.sqlite`
  raises `ImportError`; it is a separate package.
- **Subgraph schemas isolate silently in both directions.** Parent `{ask, out}`,
  child `{secret, out}` → `{'ask': 'q', 'out': 'answered:?'}`, no error.

## Conformance, and the one declared difference

`fsllm.pregel` and LangGraph 1.2.11 agree on all ten specs: final channel
values, error class, task multiset and superstep count.

The bound is a **declared difference**, recorded as a note rather than scored as
a failure: at `max_supersteps` we return a partial `Trace` with every completed
round in it, and LangGraph raises `GraphRecursionError` and returns nothing.
That is Part 13's rule about `AgentRun` applied one layer up, and calling it a
conformance failure would be scoring a deliberate design decision.

Two details of the comparison are findings in their own right:

- **Task lists are compared as a multiset**, because the execution order is not
  stable under a checkpointer. A sequence comparison here was flaky, and the
  flake is the measurement.
- **An interrupted round is not a completed superstep.** The library counts it
  once; our trace records both attempts. Both records are true, and the
  comparison has to say which question it is asking. `Superstep.completed` and
  `Trace.rounds` exist for exactly that.

## Known gaps

Stated rather than papered over.

- **No model produced any of this.** Every number is a fact about state
  semantics, which is deliberate — it is the part a vendor's checkpoint cannot
  move — but it means nothing here measures how a graph behaves under a real
  model's choices. That is Part 17's and Part 18's ground.
- **`fsllm.pregel` is a model, not a reimplementation.** It conforms on ten
  graphs of a declared shape. It has no async, no streaming, no store, no
  retry policy per node, no subgraph *execution* (only the schema-interface
  arithmetic), and its `Send` fan-out runs in order rather than concurrently.
  A conformance result is a claim about the specs in `specs.json`, no wider.
- **The subgraph case is not a `GraphSpec`.** A spec describes one graph, so the
  subgraph observation is recorded on its own and predicted by two pure
  functions of the two schemas. It is not in the conformance loop.
- **The 10007 default is version-pinned and environment-overridable.**
  `LANGGRAPH_DEFAULT_RECURSION_LIMIT` changes it, so the number is a fact about
  an unconfigured 1.2.11 and `tests/test_lg.py` asserts it so a move is loud.
- **Property 10 is statistical.** Two distinct execution orders over 100 durable
  runs is overwhelming in practice but not a proof; a run that happened to
  produce one order would fail the generator, which is the safe direction.
- **Nothing here bounds a real fan-out.** `GraphLimits.max_tasks` refuses to
  start a superstep that is too wide; it does not stop one in flight, because
  `Pregel` runs tasks in order. Part 15's known gap about concurrency is
  narrowed, not closed.
- **`interventions` has no graph equivalent and we did not invent one.** The
  chapter says where a `Supervisor` would attach — a conditional edge, which
  cannot observe without deciding, or an `interrupt()`, which costs a replay —
  and leaves it there.
