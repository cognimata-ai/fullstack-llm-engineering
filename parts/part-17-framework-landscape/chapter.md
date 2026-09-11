% Part 17 — The framework landscape: one agent, five runtimes
% Fullstack LLM Engineering

## The matrix nobody measured

Search for a comparison of agent frameworks and you will find the same artifact
every time. Four names down the left, four columns across the top — core
abstraction, best fit, worst fit, state model — and a picture. The best one in
the audited pool is `rohitg00/ai-engineering-from-scratch`, whose lesson on
agent framework tradeoffs is genuinely well written, opens with a good line
("everything else is glue you write twice"), and illustrates itself with
`assets/framework-matrix.svg`.

Open the SVG. It is four circles at hand-chosen coordinates on two axes labelled
*branching style: explicit — LLM-selected* and *state: ephemeral — durable*.
There are no gridlines with numbers on them, because there are no numbers.
LangGraph is at `cx=200, cy=120` because somebody typed 200 and 120.

This is not a criticism of that author. It is a description of the genre. Every
framework comparison in the pool compares **topology**: a graph against an org
chart against a chat room against a box with tools hanging off it. Those are
real differences, they are the right things to think about when you sketch an
architecture, and they are also — this is the problem — the part you can write
yourself in thirty lines. A state machine is a dictionary and a while loop. A
role is a system prompt. A group chat is a list and a turn counter. The lesson's
own pre-build checklist ends with the honest version of this: *if the task is
two LLM calls and a tool, write thirty lines of plain Python; no framework is
cheaper than no framework.*

So the columns everyone compares are the columns you could replace. What about
the part you cannot?

Between your Python function and the JSON the model actually receives there is a
layer you did not write and cannot easily replace: the framework's introspection
of your tool. It reads your signature, parses your docstring, decides what to
call each field, decides whether to close the schema, decides what to do when
the model sends something the schema forbids, and decides what to hand you back
when the run ends. None of that is visible from outside. None of it is in any
matrix. And all of it is **arithmetic** — settled before the first token, with
no model involved, which means it can be measured, and because it can be
measured it can be got wrong on purpose and caught.

That is the subject of this part, and it is the same move Parts 13 to 16 each
made in a different costume. Part 13 measured a text dialect's **grammar** with
no model at all. Part 14 measured four patterns' **cost shapes** as closed
forms. Part 15 measured a detector's **arithmetic** against labelled
trajectories. Part 16 measured a graph runtime's **state semantics** against a
declarative spec. Each time the trick was the same: find the part of the subject
that a vendor's next model checkpoint cannot move, and measure that.

## The experiment

One task. `ed-donner/agents` ships a small SQLite todo board and, on top of it,
the same worker written twice — once for Strands and once for Pydantic AI. Same
board, same three tools, same instruction string, two frameworks. That file pair
is where this part starts, and the observation that starts it is small: the
author wrote the *same three tools two different ways*. The Strands version
carries a Google-style `Args:` block for every argument. The Pydantic AI version
folds all of it into one summary line.

Both are correct. Neither is lazy. They differ because the two runtimes read
docstrings differently, and a working engineer discovered that by trying it.

So the experiment writes it down. Three functions — `show_todos`,
`plan_steps(goal_id, steps)`, `complete_task(task_id, result)` — with the most
informative docstring the convention allows, and hands them **unchanged** to
eight runtimes:

```
none               fsllm.agent.ToolLoop, no framework
langchain          @tool(parse_docstring=True)
langchain-default  @tool(), which is the default
smolagents         1.26.0
openai-agents      0.22.2
pydantic-ai        2.42.0
strands            1.55.1
crewai             1.15.21
```

Eight rows for seven runtimes, because LangChain appears twice and the reason
is the first finding. `none` is the baseline: Part 13's loop, with the argument
schema written out as a Pydantic model rather than derived from anything.
`langchain` is there because it is the tool layer LangGraph builds on, so Part
16's runtime is placed without being re-taught.

The stimulus is the source, not any runtime. If one framework's output were the
reference, this would only measure how far the other seven are from that one.
The reference is the contract the *author* wrote, which every runtime is scored
against by subtraction.

The docstrings are deliberately the best case. Measuring what each runtime keeps
from a badly written docstring would make them all look equally lossy, which is
the mistake of measuring your own input rather than the thing under test.

## What survived

Here is `plan_steps`, three ways, in the description field the provider renders
at the top of the tool definition:

```
none          Break a goal into an ordered checklist...
pydantic-ai   <summary>Break a goal into an ordered...
crewai        Break a goal into an ordered...\n\n    Args:\n
```

Three treatments, and every runtime does one of them:

| Treatment | Runtimes |
|---|---|
| keep the summary | none, langchain, smolagents, openai-agents |
| rewrap it | pydantic-ai, strands |
| paste the docstring | crewai, langchain-default |

**Keeping** the summary is what you probably expect. **Rewrapping** is
deliberate structure for the model — Pydantic AI emits `<summary>` and
`<returns>` tags; Strands appends the raw `Returns:` block. **Pasting** puts the
whole docstring in, `Args:` header, source indentation, `Returns:` and all.

Pasting matters because of what goes with it. Score every derivation against the
authored contract, counting each claim it makes — the description, and for each
argument its type, its element type, its description and its requiredness, plus
whether the schema is closed:

| Runtime | Kept | Lost |
|---|---|---|
| none | 23/23 | — |
| openai-agents | 23/23 | — |
| pydantic-ai | 23/23 | — |
| langchain | 20/23 | open schema |
| smolagents | 20/23 | open schema |
| strands | 20/23 | open, leak |
| langchain-default | 16/23 | open, leak, descriptions |
| crewai | 16/23 | open, leak, descriptions |

Read the last two rows carefully. The information did not go missing. It was
**relocated** — out of the per-argument `description` field, which a provider
renders beside each argument in the tool definition it shows the model, and into
one blob of prose at the top. A model choosing between three tools sees the blob
of prose; a model filling in `goal_id` sees `integer` and nothing else.

Now read `smolagents` and `strands`. They score **identically** — 20 of 23 — and
they lose different things. One ships an open schema; the other ships an open
schema *and* leaks a section header. A table of rates would rank them equal and
tell you nothing about which defect you were buying.

This is the third part running to arrive at the same rule from a different
direction. Part 10's `rescued` counted what fusion recovered rather than
reporting a mean. Part 15's `attribution` reported how many runs each cap bound
that no other cap would have, and printed four zeros. Part 16's `conformance`
published disagreements instead of a rate. Here the instrument returns the
`losses` list and attaches the rate to it, so the rate cannot be quoted on its
own.

And the commonest loss, across all eight rows and all three tools, is not the
dramatic one. It is `additionalProperties`: **five of eight leave the schema
open**. No strict mode, no closed object. Part 04 wrote `harden()` for exactly
this and called an open schema a suggestion rather than a contract; five
runtimes ship the suggestion.

## The default is the lossy branch

LangChain is in the table twice, and it is the most useful row in the part.

`@tool` takes a keyword argument called `parse_docstring`. With it set to
`True`, LangChain parses the Google-style block, gives every argument its
description, and keeps the tool description to the summary — 20 of 23, losing
only the closed schema. With it left alone, LangChain pastes the raw docstring
into the description and derives **no parameter descriptions at all** — 16 of
23.

`parse_docstring` defaults to `False`.

One library, one decorator, one function, two settings, and the default is the
lossy one. Nothing warns you. The tool builds, the agent runs, the model calls
it, and the per-argument contract you carefully wrote is sitting in the wrong
field.

Set it to `True` and LangChain gains the other behaviour worth having: it
**raises** on a docstring without an `Args:` section, rather than quietly
deriving less. Which brings us to the second column.

## The docstring you did not finish writing

Take the same function and delete the `Args:` block. Three things happen across
the eight runtimes:

| Behaviour | Runtimes |
|---|---|
| raises | langchain, smolagents |
| drops | none, crewai, openai-agents, pydantic-ai, langchain-default |
| invents | strands |

**Raises** is the friendliest. `smolagents` refuses to build the tool at all,
with a `DocstringParsingException` naming the undocumented argument. The failure
lands at import time, on your machine, with your name on it. You cannot ship it.

**Drops** is the common case: the tool is built, the model gets types and no
meaning, and nothing anywhere says so.

**Invents** is the one to watch. Strands writes the description for you, and
what it writes is `"Parameter goal_id"`. That field is now *present*. It passes
any automated check for presence. It carries exactly zero information to the
model. It is the same shape as Part 11's positive control that could never fire
on a three-point scale, and Part 15's governor layer that had never bound a run
— a value that exists is not evidence that anything happened.

The baseline is not exempt, and it is worth saying so plainly. `fsllm`'s tools
take a Pydantic model, so "an incomplete docstring" means you left a
`Field(description=...)` off. Nothing complains there either; the schema goes
out without it. **Writing the schema by hand removes the parser, not the
mistake.**

## When the model breaks the contract

Every runtime in the table publishes a schema saying `goal_id` is an integer.
Call the tool with `goal_id="one"` and see what each one does. Not read from
documentation — executed, with the function body counting its own entries:

| Runtime | Handling | Names it? |
|---|---|---|
| none | returned | yes |
| strands | returned | yes |
| openai-agents | returned | no |
| langchain | raised | — |
| pydantic-ai | raised | — |
| crewai | raised | — |
| smolagents | **executed** | — |

**smolagents runs the function body with the string.** Its own derived schema
says `integer`; nothing checks it. Whatever happens next happens inside your
code, at whatever line first assumes an int. That is Part 13's rule with a
sharper edge: a schema constrains an argument's shape only where something
enforces the shape, and here nothing does.

Three runtimes return the failure as data the model can read, which is the
behaviour Part 13 argued for — an agent that cannot read its own errors cannot
correct them. Five raise out through the caller, which is safe but pushes the
decision up a level: whether the model ever hears about it is now the loop's
problem, and an uncaught exception ends the run and takes the transcript with
it.

And of the three that return it, one does not say which argument was wrong. The
OpenAI Agents SDK's default error function hands the model `"An error occurred
while running the tool. Please try again. Error: Invalid JSON input for tool
plan_steps"`. Part 13 measured the difference this makes: a model told only
"error" retries the same broken call, and a model told "`goal_id` must be an
integer" fixes it. So *"the error reaches the model"* and *"the error is
useful"* are two columns, and a single tick mark merges them. Two runtimes of
eight clear both — and one of them is not a framework.

### A different question, and a different classifier

Now ask the other half: a tool that runs correctly and then fails — a locked
board, a missing credential, a rate limit.

| Outcome | Runtimes |
|---|---|
| returned as data | none, openai-agents, strands |
| raised out | the other five |

Note that this needs a *different* classifier from the one above, and getting
that wrong is instructive. The first version of this part's fixture reused the
same function for both. For a failing tool the body always runs — that is what a
failing tool does — so the classifier that keys on "did the body run" reported
that all eight runtimes "executed". True, and useless. A classifier is only
meaningful over the population it was built for; this is the same lesson as Part
06's function-word check abstaining below sixty words and Part 11's lexical
groundedness check depending on how the corpus spells its numbers.

## What is on the record at the end

Part 13's `AgentRun` carries nine numbers off every run: the answer, the step
count, the stop reason, usage, cost, tool calls, tool errors, parse errors and
repeats. Part 16 asked how many survive a move to a graph runtime and found that
seven of them have no source in a checkpoint at all, because a checkpoint holds
channels.

Ask the same question of seven agent runtimes, by introspecting what each one's
result type actually exposes:

| Runtime | Reachable |
|---|---|
| none | 9/9 |
| pydantic-ai | 5/9 |
| smolagents | 4/9 |
| openai-agents | 4/9 |
| strands | 3/9 |
| crewai | 3/9 |
| langchain | 0/9 |

The answer is much better than a graph runtime's and it is still not complete,
and the *shape* of what is missing is the finding. Three fields are absent from
**every one of the seven**:

```
tool_errors   parse_errors   repeats
```

Not hidden — absent. There is nothing to compute them from.

Those three are precisely what the last two parts were built on. `ToolResult.ok`
is the one boolean that makes `stop='tool_errors' tool_errors=3 repeats=2`
printable at all, and it is what `classify_fault` reads to give a rate limit
three attempts and a missing credential none. The repeat buffer is what every
doom-loop detector in Part 15 reads — `RepeatDetector` is a ring buffer of call
signatures and nothing else.

So the honest summary of porting an agent to any of these seven runtimes is:
**you port the loop and you port the bounds away**. Not because the frameworks
are careless, but because none of them models a tool failure as distinct from a
tool result, which is the same gap Part 13 found in both audited loops and is
apparently the default design everywhere.

The remedy is not exotic. `accounting` computes the table from what was
introspected rather than asserting it from a list, exactly as
`fsllm.pregel.accounting` does one part down, so a field moves from `none` to
`field` the moment somebody records it. Add `tool_errors` to a result type and
the table updates itself.

### What the bound counts

The other half of the record is the bound, and here the runtimes divide in a way
no matrix mentions:

| Runtime | Counts | Gate |
|---|---|---|
| none | steps, tokens, cost | before |
| pydantic-ai | requests, tokens, cost | before |
| strands | turns, tokens | after |
| crewai | steps, time | after |
| smolagents | steps | after |
| openai-agents | turns | after |
| langchain | supersteps | after |

Part 13's finding was that `max_steps` is not a budget: four pairs of runs
inverted on prompt total as the step cap rose, because a step that searches
returns three passages and a step of arithmetic returns nine characters. A step
counter bounds the number of times you may be surprised, not the size of the
surprise.

Two third-party runtimes bound a resource rather than an occasion. One of them —
Pydantic AI — carries a `cost_limit` and a flag literally named
`count_tokens_before_request`, which is this repository's first invariant
arrived at independently: the gate precedes the call, because reserving after
the call makes it a report. Strands documents the opposite in its own docstring:
caps are checked at the top of each loop iteration, so the request that breached
the cap has already been paid for. Both are defensible; only one of them can
refuse to spend money it has not spent yet.

CrewAI is the interesting third case. It bounds `max_execution_time`, which is a
real thing to want and is not a budget — a stopwatch bounds how long you wait,
not what you spend. Folding it in with tokens and dollars would let a stopwatch
count as a cost cap.

And two runtimes return the run so far when a bound fires, rather than throwing
an exception from inside a loop that owns the only copy of the transcript.
Part 13 made that argument about `AgentRun`; Part 16 made it about
`GraphRecursionError`. It stays true.

## What the port costs before it runs

`rohitg00`'s checklist says *budget the framework overhead; every framework is
another dependency*, and then moves on. It is a measurable claim. Resolved and
installed, one throwaway environment each:

| Runtime | Wheels | MB |
|---|---|---|
| openai-agents | 38 | 44 |
| smolagents | 27 | 48 |
| strands | 54 | 66 |
| pydantic-ai | 99 | 95 |
| crewai | 134 | 654 |

Together: 352 wheels and 907 MB. Part 16's LangGraph, for scale, is 36 wheels
and 53 MB of pure Python.

CrewAI is thirteen times LangGraph, and what is in the difference is the part
worth knowing: `chromadb`, `onnxruntime` and `tokenizers`. Expressing roles and
tasks brings an ONNX inference runtime and a vector database into your image.
That is not a criticism of the abstraction; it is a fact about the install, and
it is the kind of fact a matrix cell reading *"Roles + tasks"* is structurally
unable to carry.

There is a second cost, smaller and paid far more often. The tool block is a
prefix: it goes out on every step of every run, and a loop re-sends its whole
conversation each step, which Part 13 measured as quadratic in the step count.
The same three functions, encoded by each runtime:

```
langchain           887 chars
smolagents          887
none                974
openai-agents       974
strands            1035
langchain-default  1090
crewai             1108
pydantic-ai        1281
```

A factor of 1.44 between the cheapest and the dearest, for the identical three
functions. Two things in that column are worth a second look. Pydantic AI is the
dearest *and* one of the three that lose nothing — the XML wrapping is
information, and it costs. And relocating the descriptions costs **more than
dropping them saves**: `crewai` at 1,108 is dearer than `none` at 974, despite
sending no parameter descriptions at all, because it pastes an indented `Args:`
block into three separate tool descriptions instead.

## The decision

Four columns, all measured, none of them a feature checkbox. Turn them into a
decision with the criteria written down:

1. It sends the contract you wrote.
2. It checks an argument against the schema it published.
3. A tool failure reaches the model as data it can read.

Against the eight rows:

```
none           SHIP
openai-agents  SHIP
strands        loses part of the contract
pydantic-ai    throws tool failures away
langchain      loses the contract; throws failures away
smolagents     loses the contract; no argument check;
               throws failures away
crewai         loses the contract; throws failures away
```

Two of eight, and one of the two is not a framework.

That is a result, not a slogan, and the difference matters. It is not "write it
yourself" — the OpenAI Agents SDK clears every bar and brings a real runtime
with handoffs, sessions and guardrails. It is that the columns worth choosing on
are not the columns the landscape compares, and once you put the real ones in a
table the ranking is not the one the matrices imply.

Change a bar and the answer changes. Somebody who needs a durable checkpointer
more than a closed schema should get a different list, and should be able to
point at the line they changed to get it. What they cannot do is get a different
list by disagreeing about which framework feels more production-ready.

## Why none of them is installed

Part 16 admitted `langgraph` as an optional extra that CI installs, after
measuring it: 36 wheels, 53 MB, pure Python, no inference runtime. Only one of
this repository's three exclusion reasons applied, and admitting it was the
point — `tests/test_lg.py` re-runs the conformance check against the installed
library on every push, so a release that changes those semantics fails the build
instead of quietly making a chapter wrong.

Part 17 wants five more, and the same arithmetic gives the opposite answer. Two
of the three reasons apply: one of them brings an inference runtime, and CI runs
`uv sync --all-extras`, which means an extra is not optional where it matters.
Nine hundred megabytes on every CI run, to measure something that does not
change between runs, is not a trade worth making.

So the shape is `fsllm.lg`'s, one level up. `fsllm.ports` holds one adapter per
runtime behind an `available()` gate; `data/make_fixtures.py` builds a throwaway
environment per runtime, installs it **at a pinned version** alongside this
package, runs `fsllm.ports.probe` inside it, verifies twenty-one properties and
refuses to write if one fails. The adapters that run are the library's adapters,
not a copy in a script, because a generator holding its own copy of the code is
a generator whose output can drift from the module the chapter is about.

One row is not a recording. `langchain_core` arrives with the Part 16 extra, so
its derivation is re-taken live on every push, and a LangChain release that
changes what `@tool` makes of a docstring fails this build. Seven rows are
recordings and one is checked; that asymmetry is stated rather than smoothed
over.

And the five ports themselves are real files you can run —
`runtimes/worker_*.py`, one per runtime, each with the exact one-line edit that
points it at Ollama or any OpenAI-compatible server. `uv run --with
crewai==1.15.21 python worker_crewai.py` builds the environment for that one
command and throws it away, which is how a comparison stays honest without
becoming a dependency.

## What this does not measure

Stated rather than papered over.

**No model produced any of this.** Every number is a fact about framework code,
which is deliberate — it is the part a checkpoint cannot move — but it means
nothing here tells you which runtime a model behaves better *in*. That question
needs the same task, the same model and enough runs for an interval, and it
would have to be re-run every time a vendor ships.

**The ports were not run against a model in CI.** They are correct as written
and each was checked against its runtime's own API at the pinned version, but
"this file runs and produces a good board" is a claim this repository does not
make about them.

**Three of the seven runtimes have whole abstractions this measurement ignores.**
CrewAI's crews and processes, the OpenAI SDK's handoffs and sessions, Strands'
hooks and session managers. Those are the topology columns, and they are real;
the argument here is that they are also the columns you could write, not that
they are worthless.

**Two runtimes are named and not ported.** AutoGen and Agno appear in
`rohitg00`'s four and are measured here only for footprint — 11 wheels and 30 MB,
31 wheels and 48 MB. Five ports at twelve hours was the budget.

**A normalised contract is one step further from the wire.** smolagents does not
emit JSON Schema; it emits its own `inputs` dict, which its prompt template
renders into text. What reaches the model there is one layer past what this part
reads, and the recording says `schema_native: false` so nobody has to ask.

**Every number is quoted at a version.** smolagents 1.26.0, openai-agents
0.22.2, pydantic-ai 2.42.0, strands-agents 1.55.1, crewai 1.15.21,
langchain-core 1.6.2. A claim about what a framework does to your tools without
a version is not a claim anybody can check — the same discipline as quoting an
index parameter with the `n` it was measured at.

## What to take from this

A framework's core abstraction is what you put on the whiteboard. The contract
surface is what you ship. They are different things, the second one is the one
you cannot write yourself, and it is measurable in an afternoon with no model,
no key and no network.

Measure it. Publish the losses and not the rate. Write the decision rule down so
that disagreeing with it means changing a line rather than changing an opinion.
And check the default: one of the eight rows in this table is a library's own
`@tool` decorator, run the way its documentation shows it, quietly throwing away
every argument description you wrote.
