% Part 18 — Multi-agent orchestration, and the case against it
% Fullstack LLM Engineering

# The question nobody asks

## A team is a diagram plus a boundary

- the diagram is what every comparison compares
- the boundary is what costs money and loses facts
- five repos in the pool build a multi-agent system
- every one of them builds **only** that

::: notes
Nobody builds the same task twice — once as one agent with all the tools,
once as a team — and prices both. So the interesting question has been
assumed by the time the first box is drawn.
:::

## Three kinds of number

| class | moved by a checkpoint? |
|---|---|
| arithmetic | no — computed before a token |
| measured | no — the model is scripted |
| fixture | it is a fact about the file |

::: notes
Part 18's topic asks for an accuracy comparison, and accuracy moves when a
vendor ships. The answer is to label the column and put the weight of the
finding on the other two.
:::

## What is arithmetic here

- the packet's losses — a property of the format
- the call count — a closed form per shape
- the prefix count — one per member
- the context tax — tokens, attributed

::: notes
Three of the four things this part measures need no model at all. That is
more than expected when the section was planned.
:::

# The delegation packet

## Nine fields

```
role        objective     context
tools       constraints   max_steps
max_usd     returns       depth

```

- everything the worker will ever know
- it does not share your conversation
- that is what makes it an agent, not a call

::: notes
bryanyzhu's DelegationPacket, written down as data so that "how many
crossed" is a number rather than an impression.
:::

## What the pool actually sends

```
input_message = (
  f"Search term: {item.query}\n"
  f"Reason for searching: {item.reason}"
)
result = await Runner.run(search_agent, msg)

```

- the planner produced a **typed** two-field object
- the manager flattened it into prose
- the receiver's prompt says "Given a search term"

::: notes
So the second of the two fields has no consumer at all. This is the
best-regarded implementation in the pool.
:::

## Structural, not careless

| dialect | slots | loses |
|---|---|---|
| prose | 2 of 9 | seven, structurally |
| labelled | 9 of 9 | only on collision |
| json | 9 of 9 | nothing here |

::: notes
A structural loss is a field the format cannot carry; writing more
carefully does not help. Part 13's one-slot tool grammar, one level up.
:::

## Measured with no model in it

```
survives(packet, dialect="prose")
losses(packet, round_trip(packet, "labelled"))

```

- render as a compliant supervisor would
- parse as the worker's loop would
- any loss is the format's

::: notes
Part 13 measured a tool grammar exactly this way. `losses` returns Part
17's own Loss records — same measurement, different boundary.
:::

## Ten packets, two layers

| layer | prose | labelled | json |
|---|---|---|---|
| derived | 0/4 | 4/4 | 4/4 |
| authored | 1/6 | 4/6 | 6/6 |

::: notes
Never one blended rate. And the one packet prose keeps whole carries only
a role and an objective — the dialect that lost nothing had nothing to
lose, and that is the "look into this" delegation the source warns about.
:::

# Four shapes, priced

## Before a token is spent

| shape | calls | prefixes |
|---|---|---|
| solo | 1..4 | 1 |
| pipeline | 4..16 | 4 |
| delegated | 2..11 | 5 |
| blackboard | 4..16 | 4 |

::: notes
The prefix column is the one a single-agent cost model does not have. A
prefix is paid on every step of every member's conversation.
:::

## The prefix is paid per member

- solo pays one, on every step of one chat
- a team of m pays m of them
- Part 13: stable 0.76x, **unstable 1.24x**
- dearer than no cache, with no error

::: notes
A team multiplies the number of places that failure can happen by the
number of boxes on the diagram. Nothing reports it but a hit rate.
:::

## A blackboard is quadratic

```
calls   r * p          linear
prompt  O(r * p^2)     quadratic

```

- every member's prompt holds every other's
- doubling the team quadruples the bill
- the call count says it doubled

::: notes
Part 14 measured exactly this for a shared-board debate. NirDiamant's
namespaces are what bound it: scope a member to two, not p.
:::

## Only one budget is set by the model

- delegations are the supervisor's first output
- a cap does not bound it, it **truncates** it
- the answer comes from whoever was reached first
- Part 14's Plan-and-Solve finding, one up

::: notes
Same shape as Part 12's partial graph answering a confident 3.
:::

# The comparison

## What the arms must share

- same tools — solo's registry is the **union**
- same scripted model
- same bound… and that word is ambiguous

::: notes
Part 14 found three of four patterns scoring 0/5 for want of a tool loop,
and reported it as the wiring fact it was.
:::

## "The same bound" flatters the team

```
max_steps = 4

solo         4 model calls
supervisor   4 calls
+ 3 workers  4 calls each   = 16

```

- nobody writes "we gave the team 4x the budget"
- everybody does it

::: notes
max_steps is a per-loop setting and a team is several loops. TeamLedger
carries `bound` as a column and refuses to average across it.
:::

## The ledger

```
topology     bound  agents pass calls tokens
solo      per-team       1  8/8    22   2876
pipeline    per-mbr      4  8/8    78   7000
delegated   per-mbr      3  8/8    50   5107
blackboard  per-mbr      4  8/8    78   7000

```

- `pass` is fixture; everything else is measured

::: notes
1.8x to 2.4x the tokens across three to four agents, for the same answers.
:::

## The negative result is not "worse"

- with a lossless boundary, every arm agrees
- the team paid for boundaries solo does not have
- that does not need the tasks to be hard
- ten tasks cannot separate anyone on accuracy

::: notes
A stronger claim than losing on accuracy, because it does not depend on
the task set being able to tell two arms apart.
:::

# Where accuracy does go

## One thing changed: the dialect

```
dialect   joins answered   fields lost
labelled          4 of 4             0
prose             0 of 4             9

```

- same specialists, tools, model, bound
- only the packet's format differs

::: notes
Everything else held fixed. This is the whole accuracy story in one
table.
:::

## Because a join needs the first hop

- catalogue learns: 0907 → Meridian
- logistics turns a supplier into a lead time
- prose has no slot for `context`
- so it is asked whose, and never told

::: notes
It says "I was not told which supplier" — and that refusal is authored
too. A worker that guessed would be a worse authored behaviour. The one
thing it would not be is a worker that knew.
:::

## Solo never has this problem

- the first hop's answer is in its conversation
- that is what a conversation is

::: notes
The fixture has to respect the mechanism: script_for takes the *received*
packet, or the fixture would assert the boundary is lossless.
:::

# The context tax

## Four columns, two fixable

```
topology    prefix restated reports interp
solo             0        0       0      0
pipeline      2947      348      83     83
delegated     2296       80      65     65
blackboard    2947      348      83     83

```

::: notes
Solo's row is zero by construction, not by measurement: there is one
prefix, no packet and no report, so there is nothing to attribute.
:::

## Which is which

- **prefix** — what more than one agent means
- **restated** — not sharing your conversation
- **reports** — prose you read back
- **interpret** — a call to read that prose

::: notes
The last two are what a result contract is for. The source names the
hidden interpretation call and nothing in the pool counts it.
:::

## Classify a return or do not retry it

- `ok` · `recoverable` · `permanent` · `unknown`
- `unknown` is honest, not detection
- a right and a wrong well-shaped answer are one object

::: notes
The source calls the hard case "silent". Naming it that here would claim
we detect it. Catching it needs a verifier — an argument classify_return
deliberately does not take.
:::

# Who got stuck

## Nine numbers, per member

```
member       steps calls errors repeats
coordinator      1     0      0       0
catalogue        4     3      0       2

stuck_member -> catalogue

```

::: notes
The total is what every framework reports. The name is what you can act
on, and it exists only because the run keeps each member's record.
:::

## What a port costs you

- Part 17: seven runtimes, the same three tools
- `tool_errors`, `parse_errors`, `repeats`
- absent from **all seven** — not hidden, absent
- those three are what every detector reads

::: notes
Port the org chart and you port the bounds away. The diagram survives;
the instrument that finds the stuck member does not.
:::

## A routing failure must be visible

- a reply naming nobody routes to **nobody**
- falling back to "everybody" is a pipeline
- and the cost column would never say so

::: notes
Part 12's rule about a partial graph. Match member names on token
boundaries, too: a specialist called `one` is inside "done" and "phone".
:::

# So when is a team worth it?

## The boundary has to buy something

- its own context, or isolated side effects
- a cheaper model, or a tighter tool set
- genuinely parallel subtasks

::: notes
All four are checkable before you build. `tighter()` is the cheapest: is
the worker's allowlist actually narrower than the parent's?
:::

## And here is the other half

- one prefix per member, every step
- every known fact, re-sent in a packet
- every report, read back into your chat
- +1 call per delegation without a contract
- whatever fields the dialect cannot carry

::: notes
The source's own line: the cheapest improvement most teams skip is asking
whether each delegation replaces a tool call that would have been cheaper.
:::

## Take away

- price the org chart before you draw it
- the boundary is the product
- "the same bound" is ambiguous for a team
- the roll-up is arithmetic somebody must write

::: notes
Four arms answered identically and differed only in what they paid to
move facts between agents.
:::
