# Multi-agent orchestration, and the case against it

A team is one agent per box on a diagram plus a **boundary** between every pair
of boxes. The diagram is the part you can draw in thirty seconds, and it is the
part every comparison in the pool compares. The boundary is the part that costs
money and loses information, and nobody measures it.

That asymmetry is the whole of this part. Five repositories in the audit build a
multi-agent system; every one of them builds *only* the multi-agent system.
Nobody builds the same task twice — once as one agent holding all the tools, once
as a team — and prices both. So the interesting question has already been assumed
by the time the first diagram is drawn, and what the comparisons that do exist
compare is one org chart against another.

We are going to build the baseline, price four shapes against it, and separate
three kinds of number that are usually reported in one column.

## Three kinds of number, and why they have to stay apart

Every part since 13 has gone looking for a subject a vendor's next checkpoint
cannot move: a grammar, a set of cost shapes, a detector's arithmetic, a graph
runtime's state semantics, a tool contract. Part 18 has a problem those did not,
because the result the topic asks for is an **accuracy and cost comparison**, and
accuracy comparisons move when a vendor ships.

The answer is not to avoid the accuracy column. It is to label it, and to put the
weight of the finding somewhere else.

| class | what it is | can a checkpoint move it? |
|---|---|---|
| arithmetic | closed forms over the topology | no — computed before a token |
| measured | what a scripted run spent | no — the model is fixed |
| fixture | accuracy | it is a fact about `behaviours.json` |

The **fixture** row is Part 14's move, unchanged: one authored behaviour per task,
rendered into every arm, so that any difference between two arms belongs to the
arms. Part 14 said in so many words which of its columns were real; so does this
one. `fsllm.team.load_behaviours` refuses a file that does not declare a
`source`, the rule Part 10 settled on `rewrites.json`.

The **arithmetic** row is where the finding actually lives, and it turns out to be
larger than expected. Three of the four things this part measures need no model
at all.

## The delegation packet is a contract surface

Part 17 measured what a *runtime* makes of the tool you wrote: eight frameworks
handed the same three Python functions with the same docstrings derived eight
different contracts, and five of eight left `additionalProperties` open without
saying so. That boundary sits between your Python and the JSON a model receives.

A multi-agent system has a second boundary of exactly the same kind, one level
up. When a supervisor delegates, everything the worker will ever know about the
task has to cross a **packet** — because the worker does not share the
supervisor's conversation, and that is precisely what makes it a separate agent
rather than a function call. Whatever the packet drops is gone.

`bryanyzhu`'s delegation lesson writes that packet down as nine fields: who the
specialist is, what it must do, what is already known, what it may use, what it
must respect, what it may spend, what it must return, and how much further it may
delegate. `fsllm.handoff.Packet` is those nine, typed.

Here is what the best-regarded implementation in the pool actually sends.
`ed-donner`'s deep-research manager runs a planner that produces a **typed**
`WebSearchItem` with a `query` and a `reason`, and then:

```
input_message = (
    f"Search term: {item.query}\n"
    f"Reason for searching: {item.reason}"
)
result = await Runner.run(search_agent, input_message)
```

Two fields, flattened into one prose string. And `search_agent`'s own
instructions open *"Given a search term"*, so the second of the two has no
consumer at all.

This is not carelessness, and it is worth being precise about why, because
"somebody wrote it badly" is not a finding. `fsllm.handoff.structural` counts the
fields a dialect has **no slot for**, from the format alone:

| dialect | slots | loses |
|---|---|---|
| `prose` | 2 of 9 | seven, structurally |
| `labelled` | 9 of 9 | only on collision |
| `json` | 9 of 9 | nothing here |

The seven `prose` has nowhere to put are `context`, `tools`, `constraints`,
`max_steps`, `max_usd`, `returns` and `depth`.

A structural loss cannot be fixed by writing the delegation more carefully.
The slot does not exist. That is what the middle column counts, and it is the
same finding Part 13 recorded about a one-slot tool grammar — `tool_name[input]`
has no key and no room for a second value, so every tool in a bracket-dialect
registry takes one string — arriving one level up. A two-slot boundary carrying a
nine-field intent has to put something somewhere.

The other kind of loss is *collisional*: a field the dialect does carry, lost
because the content ran into the framing. A constraint with a newline in it, an
empty item in a context list. Those are escaping bugs and they are fixable.
Keeping the two apart is what makes the prose row an argument about design rather
than an argument about care.

### Measuring it with no model in it

Part 13 measured a text tool grammar by rendering exactly what the format asks
for and reading it back, so that any loss belonged to the grammar rather than to
the model. The same move: `render` writes a packet the way a *perfectly
compliant* supervisor would, `parse` reads it the way the worker's loop would,
and `survives` asks whether the same request came out.

```python
from fsllm.handoff import losses, round_trip, survives

survives(packet, dialect="prose")
losses(packet, round_trip(packet, dialect="labelled"))
```

`losses` returns `fsllm.contract.Loss` records. The same record type as Part 17's,
deliberately: this is the same measurement at a different boundary, and giving it
a parallel type would invite the two tables to be read as unrelated findings.

Ten packets in two declared layers — four the topologies actually build, six
written to be awkward in ways a real supervisor is awkward:

| layer | prose | labelled | json |
|---|---|---|---|
| derived | 0/4 | 4/4 | 4/4 |
| authored | 1/6 | 4/6 | 6/6 |

Two layers, never one blended rate — Part 13's rule on its grammar cases, Part
11's on its judgment layers. And one row is worth reading twice. The single
authored packet that `prose` keeps whole carries **only** a role and an
objective, which are the two fields prose has. The dialect that lost nothing is
the one that had nothing to lose, and a role plus an objective is the *"look into
this"* delegation `bryanyzhu`'s lesson opens by warning about.

Unlike Part 13's two text dialects, which scored an identical 0.800 and lost
**disjoint** cases, these three are totally **ordered**. The reason is the table
above: those two framed one slot two ways, these differ in how many slots they
have. Reporting the ordering and not manufacturing a disjointness is the honest
version.

### An empty field is not a loss

`Packet.populated` is the denominator everywhere in this module, and it has to
be. If a supervisor never filled in `constraints`, the boundary did not drop
them, and counting it as a loss would score an under-specified delegation as a
lossless one — which is exactly backwards, since under-specification is the
failure mode the source warns about first.

## Four shapes, and what each costs before it runs

`fsllm.team` builds four. `Solo` is one agent holding every tool: the baseline.
`Pipeline` is a fixed chain with no router — `ed-donner`'s deep-research manager,
which plans, fans out and writes, with the sequence in Python rather than in a
model. `Delegated` is a supervisor choosing a specialist per subtask.
`Blackboard` is workers reading and writing one shared store, which is
`NirDiamant`'s `SharedMemoryPool` mechanism over `ed-donner`'s `board.py`.

`team_shape` prices each from its constructor:

| shape | calls | prompt | prefixes | budget set by |
|---|---|---|---|---|
| solo | 1..4 | `O(n^2)` | 1 | you |
| pipeline | 4..16 | `O(m*n^2)` | 4 | you |
| delegated | 2..11 | `O(d^2 + d*n^2)` | 5 | **the model** |
| blackboard | 4..16 | `O(r*p^2)` | 4 | you |

Three things in that table are the point.

**The prefix is paid per member.** A solo agent pays one system-plus-tools block
on every step of one conversation. A team of *m* pays *m* of them. Part 13 priced
a stable prefix at 0.76x of no cache, and an **unstable** one at 1.24x — dearer
than not caching at all, with no error and no symptom but a hit rate nobody
checks. A team has that many prefixes to keep byte-stable rather than one, which
multiplies the number of places that failure can happen by the number of boxes on
the diagram.

**A blackboard's prompt is quadratic in the participants while its call count is
linear.** Every member's prompt holds every other member's postings, so doubling
the team quadruples the bill and the call count says it doubled. Part 14 measured
exactly this arithmetic for a shared-board debate and nobody carries it forward.
`NirDiamant`'s namespaces and per-agent permissions are what bound it: a member
scoped to two namespaces reads two, not *p*. That is a coordination mechanism
rather than a memory design — memory is Stage 4's subject — and it is the reason
`Blackboard` carries a `reads` scope at all.

**Only `delegated` has its budget set by the model.** The number of delegations is
the output of the supervisor's own first call, so no constructor setting prices
it. `max_delegations` caps it and, exactly as Part 14 found for Plan-and-Solve,
capping does not bound the work — it **truncates the list**, and the supervisor
answers from whichever specialists it happened to reach first. The same shape as
Part 12's partial graph answering a confident 3.

## What the arms have to share, or the comparison measures the wiring

Part 14 found three of its four patterns scoring 0/5 on lookup tasks because they
could not call a tool. That is a wiring fact and it reads as a reasoning one, so
`Row.tools` became the column that stops the rows being read as one experiment.

The same discipline here, and one column more.

`Solo`'s registry is the **union** of the specialists' allowlists —
`team_tools(MEMBERS)` is a constructor, not a caption. One scripted model drives
every arm. And then:

> **"The same bound" is ambiguous for a team, and the ambiguous reading is the
> flattering one.**

`max_steps=4` given to a solo agent means four model calls. `max_steps=4` given
to a supervisor *and* to each of three workers means up to sixteen. Nobody writes
"we gave the team four times the budget", and everybody does it, because
`max_steps` is a per-loop setting and a team is several loops.

`TeamLedger` carries `bound` as a column with values `per-team` and `per-member`,
and `comparable()` refuses a comparison across them:

```
solo vs delegated
  solo is bounded per-team and delegated
  per-member, so delegated was given up
  to 3x the budget
```

It returns a string rather than raising, because the right answer is usually
*compare them anyway and put this in the caption* — which is what Part 14 did
with its own refusal.

## The ledger

Eight support-triage tasks over the shared 58-document corpus, five derived from
it and three authored, with four tools split one per specialist:

```
topology        bound  agents passed calls prefix tokens
solo         per-team       1    8/8    22      1   2876
pipeline   per-member       4    8/8    78      4   7000
delegated  per-member       3    8/8    50      3   5107
blackboard per-member       4    8/8    78      4   7000
```

`passed` is **fixture**. Every other column is **measured**, against a scripted
model, which makes it a fact about the topology.

```
vs solo      accuracy    tokens   agents
pipeline       +0.000     2.43x    4 v 1
delegated      +0.000     1.78x    3 v 1
blackboard     +0.000     2.43x    4 v 1
```

And notice what the negative result is *not*. It is not "the team was worse at
the task". With a lossless boundary every arm answers identically, because the
work is the same work. The team paid between 1.8x and 2.4x for boundaries the
single agent does not have. **That is a stronger claim than losing on accuracy,
because it does not depend on the tasks being hard enough to separate anyone.**

Ten tasks cannot separate two topologies on accuracy anyway, and
`compare_topologies` returns an interval that says so out loud. The cost columns
need no interval; they are arithmetic.

## Where the accuracy does go

Hold everything fixed — same specialists, same tools, same scripted model, same
bound — and change only how the supervisor writes the packet:

```
dialect   joins  fields lost  logistics said
labelled  4 of 4           0  nine, eleven, fifteen
prose     0 of 4           9  "I was not told which…"
```

Four out of four, or none, on all four joins identically.

The mechanism is not a coincidence and it is worth spelling out. Each of those is
a **join**: the catalogue specialist learns that SKU-0907 comes from Meridian
Components, and the logistics specialist turns a supplier into a lead time. The
second hop needs the name the first hop found. `prose` has no slot for `context`,
so the logistics specialist is asked for a lead time and never told whose.

It **says so**, which is the best available case. `data/behaviours.json` authored
that refusal, and the chapter has to be clear that this is an authored behaviour
like any other: we wrote down that a compliant worker replies *"I was not told
which supplier"*. A worker that guessed instead would be a different and worse
authored behaviour. The one thing it would not be is a worker that knew.

This is also where Part 14's hardest lesson gets applied rather than quoted. Part
14 found that a fixture must not contradict the mechanism it measures — a debate
whose participants cannot read each other has to be scripted so that nobody
changes their mind, because rendering a different claim per round lets the fixture
assert what the mechanism forbids. The same trap is here and it is sharper: a
script that answered "nine" regardless of whether the supplier's name crossed the
boundary would hide this entire section behind a string. So
`fsllm.team.script_for` takes the **received packet** as an argument, and a
behaviour declares per member the facts it needs and what it says when they are
missing.

The solo agent never has this problem. The first hop's answer is already in its
conversation. That is what a conversation is.

## The context tax

`context_tax` prices the crossings in one run and attributes each token to the
boundary that charged it:

```
topology       prefix  restated  reports  interpret        =
solo                0         0        0          0        0
pipeline         2947       348       83         83     3461
delegated        2296        80       65         65     2506
blackboard       2947       348       83         83     3461
```

Solo's row is zero **by construction rather than by measurement**. There is one
prefix, no packet and no report, so there is nothing to attribute. That is the
comparison: the tax is the definition of what the extra agents cost, and the
baseline's is empty.

Two of the four columns are structural and two are fixable.

`prefix` is what having more than one agent means. `restated` is the price of a
worker not sharing your conversation — structural for what the worker genuinely
needs, avoidable for anything sent just in case, which is why the source's packet
section opens with *don't dump the parent transcript*.

`reports` and `interpretation` are what a result contract is **for**. A worker
that returns prose against a packet that asked for a field costs the supervisor
another model call to read it. The lesson names this — *"unstructured outputs
force the parent to call the model again to interpret them, a second hidden cost
on every delegation"* — and nothing in the pool counts it. It is `+1` call per
delegation, so a fan of five specialists is five extra calls before the synthesis
step, and the synthesis prompt then carries every worker's full prose because
nothing narrowed it.

`classify_return` puts a name on what came back, in the only four classes the
evidence supports: `ok`, `recoverable` (it ran, the shape is wrong — retry once
with a corrective packet), `permanent` (another attempt reproduces it — route
elsewhere), and `unknown`. That last one is deliberate. The source calls the
hardest case *silent* — output validates, answer is wrong — and naming it
`silent` here would claim this function detects it. It does not and it cannot: a
well-shaped wrong answer and a well-shaped right one are the same object to every
check in the module. Catching it needs a verifier with independent access to the
evidence, which is an argument `classify_return` deliberately does not take, so
that nobody reads `unknown` as a clean bill of health.

This is Part 15's rule at a new boundary: **classify a fault or do not retry it.**
A supervisor with one counter over every kind of worker failure retries a missing
credential three times and gives up on a schema slip a single sentence would have
fixed.

## Which member got stuck

Part 13 gave a run nine numbers. A team has nine per member, and the
system-level answer exists only if somebody writes the addition.

```
member        steps  calls  errors  repeats
coordinator       1      0       0        0
catalogue         4      3       0        2

stuck_member -> catalogue: repeat at result 1,
  lookup called with identical arguments twice
the team total says: 2 repeats across 2 agents
```

The total is the number every framework reports. The **name** is the one you can
act on, and it exists only because `TeamRun` keeps each member's `AgentRun`
instead of flattening them into a sum.

And this is where Part 17's measurement becomes the strongest argument in the
part. Seven third-party agent runtimes were handed the identical three functions
and asked what their run records carry. `tool_errors`, `parse_errors` and
`repeats` are absent from **all seven** — not hidden, absent. Those three are what
`classify_fault` and every Part 15 detector read. So you can port the org chart to
any of them and you will port the bounds away with it: the diagram survives, the
instrument that finds the stuck member does not.

`visibility()` computes that roll-up from the run rather than asserting it from a
table, so a field moves from opaque to answerable the moment somebody records it
— `fsllm.pregel.accounting` and `fsllm.contract.accounting` in a third costume,
for the same stated reason.

`stuck_member` returns the **first** member in run order that fires, not every
one. A supervisor that keeps re-delegating to a stuck worker lights up both, and
the earlier one is the one to act on: Part 09's blame-the-earliest-stage.

## A routing failure has to be visible

`Delegated._route` matches the members the supervisor's reply named, on token
boundaries rather than as substrings — a specialist called `one` is inside "done"
and "phone", and `fsllm.rag.fact_in` settled that rule in Part 09.

A reply naming nobody routes to **nobody**. Zero delegations, visible in the
record. The tempting fallback is "route to everybody", and it is wrong for the
reason Part 12 gave about a partial graph: falling back to everybody turns a
routing failure into a pipeline and hides it in the cost column, where it looks
like an expensive success. The capstone's `/delegate` says so in words when it
happens.

## So when is a team worth it?

Not never, and the source is clearer about this than most. Delegate when the
subtask needs its own context, when it must isolate side effects, when it wants a
cheaper model or a tighter tool set, or when several subtasks are genuinely
parallel. Every one of those is a reason the boundary *buys* something, and every
one of them is checkable before you build.

`tighter()` is the cheapest of the checks and the one most often skipped: is the
worker's allowlist actually narrower than the parent's? A specialist handed every
tool the supervisor has is not a specialist. It is a second prefix.

What this part adds is the other half of the ledger, priced:

- One prefix per member, on every step of every member's conversation.
- Every fact the supervisor already knows, re-sent in a packet.
- Every worker's prose, read back into the supervisor's conversation.
- One extra model call per delegation, unless the result contract crossed.
- On a text boundary, whichever of the nine fields that boundary has no slot for.

The source's own line is the one to keep: *the cheapest improvement most teams
skip is to ask whether each delegation is replacing a tool call that would have
been cheaper.* Nobody in the pool measures that. `earns_its_keep` is the
measurement, and it drags the comparability caveat along with the multiple rather
than leaving it beside it — because a multiple quoted without the caveat is the
number that makes the supervisor look good.

## What to take away

- **Price the org chart before you draw it.** `team_shape` and `context_tax` are
  closed forms, and the packet's losses are a property of the format. None of it
  needs a model, so none of it moves when a vendor ships.
- **The boundary is the product.** Four arms answered identically here and
  differed only in what they paid to move facts between agents. Change the
  dialect and the same team answers four joins or none.
- **Give every arm the same tools, the same model and the same bound — then
  notice that the last one is ambiguous.** Per-member is `agents` times
  per-team, and the ambiguous reading is the one that flatters the team.
- **A team's record is nine numbers per member, and the roll-up is arithmetic
  somebody has to write.** No third-party runtime has three of those nine at all,
  which is what you lose along with the diagram you gained.
