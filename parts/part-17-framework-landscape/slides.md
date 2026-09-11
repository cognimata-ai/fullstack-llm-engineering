% Part 17 — The framework landscape: one agent, five runtimes
% Fullstack LLM Engineering

# The matrix nobody measured

## Every framework comparison compares topology

- a graph, an org chart, a chat room, a box with tools
- all real, all things you can write in thirty lines
- the best one in the pool illustrates itself with an SVG

```
<circle cx="200" cy="120" r="46"/>
<text>LangGraph</text>

```

- LangGraph is at 200, 120 because somebody typed it
- no gridlines with numbers, because there are no numbers

::: notes
`rohitg00/ai-engineering-from-scratch` — a genuinely well-written lesson whose
figure is four hand-placed bubbles on two unlabelled axes. Not a criticism of
the author; a description of the genre.
:::

## The part you cannot write yourself

```
your function  ->  ???  ->  the JSON the model sees

```

- it reads your signature and parses your docstring
- it decides what to call each field
- it decides whether to close the schema
- it decides what happens when the model breaks it
- it decides what you get back at the end

::: notes
None of that is visible from outside. None of it is in any matrix. All of it is
arithmetic, settled before the first token.
:::

## The move, for the fifth part running

| Part | Measured | With |
|---|---|---|
| 13 | a grammar | no model |
| 14 | cost shapes | closed forms |
| 15 | a detector | labelled runs |
| 16 | state semantics | a spec |
| 17 | a tool contract | no model |

::: notes
Find the part of the subject a vendor's next checkpoint cannot move, and measure
that.
:::

# The experiment

## One task, eight ways

- ed-donner's board: three tools, one instruction string
- the same author wrote the same tools **two ways**
- Strands got a Google `Args:` block; Pydantic AI did not
- so: hand all eight runtimes the identical functions

```
none  langchain  langchain-default  smolagents
openai-agents  pydantic-ai  strands  crewai

```

::: notes
Eight rows for seven runtimes. `none` is Part 13's loop; `langchain` is the tool
layer LangGraph builds on, so Part 16 is placed without being re-taught.

The reference is the contract the *author* wrote, not any runtime's output —
otherwise you only measure distance from one framework. The docstrings are the
best case on purpose: a bad one makes every runtime look equally lossy, which is
measuring your own input rather than the thing under test.
:::

# What survived

## Three treatments of the description

| Treatment | Runtimes |
|---|---|
| keep the summary | none, langchain, smolagents, openai-agents |
| rewrap it | pydantic-ai, strands |
| paste the docstring | crewai, langchain-default |

::: notes
Pasting puts `Args:`, source indentation and `Returns:` into the field the
provider renders at the top of the tool.
:::

## The losses

| Runtime | Kept | Lost |
|---|---|---|
| none / openai-agents / pydantic-ai | 23/23 | — |
| langchain / smolagents | 20/23 | open schema |
| strands | 20/23 | open, leak |
| langchain-default / crewai | 16/23 | open, leak, descriptions |

::: notes
The information is not lost — it is relocated out of the per-argument field and
into one blob of prose.
:::

## Two rows, same score, different defect

```
smolagents  20/23  open schema
strands     20/23  open schema + leak

```

- a rate would rank them equal and tell you nothing
- Part 10 `rescued`, Part 15 `attribution`, Part 16 `conformance`
- publish the losses; attach the rate to them

::: notes
Third part running to reach the same rule from a different direction.
:::

## The commonest loss is the quiet one

```
additionalProperties: false

```

- five of eight leave the schema **open**
- no strict mode, no closed object
- Part 04 wrote `harden()` for exactly this
- an open schema is a suggestion, not a contract

# The default is the lossy branch

## One library, twice

```
@tool(parse_docstring=True)   20/23
@tool()                       16/23

```

- `parse_docstring` defaults to `False`
- the default pastes the docstring and derives no
  argument descriptions
- nothing warns you; the tool builds and the agent runs
- set it True and it also **raises** on a bad docstring

::: notes
The most useful row in the part: the failure mode is one keyword away, and the
default is the wrong side of it.
:::

# The docstring you did not finish

## Delete the Args: block

| Behaviour | Runtimes |
|---|---|
| raises | langchain, smolagents |
| drops | none, crewai, openai-agents, pydantic-ai |
| invents | strands |

::: notes
`drops` also covers langchain-default. The list is trimmed to fit.
:::

## The one to watch is not the one that raises

```
"description": "Parameter goal_id"

```

- present, useless, passes every check for presence
- Part 11's control that could never fire
- Part 15's cap that had never bound a run
- a value that exists is not evidence of anything

## The baseline is not exempt

```
goal_id: int = Field(description="...")

```

- leave the `description=` off and nothing complains
- the schema goes out without it
- writing the schema by hand removes the **parser**,
  not the mistake

# Breaking the contract

## plan_steps(goal_id="one")

| Runtime | Handling | Names it? |
|---|---|---|
| none / strands | returned | yes |
| openai-agents | returned | no |
| langchain / pydantic-ai / crewai | raised | — |
| smolagents | executed | — |

::: notes
Executed, not read from documentation. The function body counts its own entries.
:::

## Its own schema said integer

- smolagents runs the body with the string
- whatever happens next happens **inside your code**
- a schema constrains a shape only where something
  enforces the shape
- and "reaches the model" is not "is useful":
  one of three names no argument at all

::: notes
Part 13: a model told only "error" retries the same broken call; a model told
"goal_id must be an integer" fixes it.
:::

## A failing tool needs a different classifier

```
handling(failing_tool) -> "executed" x8

```

- the body always runs — that is what failing means
- so `body_ran` carries no information here
- this part's first fixture reported exactly that
- 3 of 8 return it as data; 5 raise it out

# The record, and the bound

## Which of Part 13's nine survive

| Runtime | Reachable |
|---|---|
| none | 9/9 |
| pydantic-ai | 5/9 |
| smolagents / openai-agents | 4/9 |
| strands / crewai | 3/9 |
| langchain | 0/9 |

## Three are absent from all seven

```
tool_errors   parse_errors   repeats

```

- not hidden — **absent**
- `ok` is what `classify_fault` reads
- `repeats` is what every doom-loop detector reads
- port the loop and you port the bounds away

::: notes
None of them models a tool failure as distinct from a tool result — the same gap
Part 13 found in both audited loops.
:::

## What the bound counts

| Runtime | Counts | Gate |
|---|---|---|
| none | steps, tokens, cost | before |
| pydantic-ai | requests, tokens, cost | before |
| strands | turns, tokens | after |
| crewai | steps, time | after |
| smolagents / openai-agents | steps / turns | after |

::: notes
`count_tokens_before_request` is this repo's first invariant, arrived at
independently. Strands documents the opposite in its own docstring: caps are
checked at the top of each iteration, so the breaching request is already paid
for.

`max_execution_time` bounds how long you wait, not what you spend — a stopwatch
is not a budget, and neither is `max_steps`. Two of the eight return the run so
far at a breach instead of throwing the transcript away with an exception.
:::

# What the port costs

## Installed once

| Runtime | Wheels | MB |
|---|---|---|
| openai-agents | 38 | 44 |
| smolagents | 27 | 48 |
| strands | 54 | 66 |
| pydantic-ai | 99 | 95 |
| crewai | 134 | 654 |

::: notes
Together: 352 wheels, 907 MB. LangGraph is 36 wheels and 53 MB.
:::

## What is in the difference

```
chromadb  onnxruntime  tokenizers

```

- roles and tasks bring an ONNX inference runtime
- and a vector database, into your image
- a matrix cell reading "Roles + tasks" cannot
  carry that

## And the prefix, on every step

```
langchain           887 chars
none                974
crewai             1108
pydantic-ai        1281

```

- x1.44 for the identical three functions
- the dearest is one of the three that lose nothing
- relocating costs more than dropping saves

# The decision

## Three bars, written down

- it sends the contract you wrote
- it checks an argument against its own schema
- a tool failure reaches the model as data

```
none           SHIP
openai-agents  SHIP

```

- two of eight, and one is not a framework

::: notes
Not "write it yourself" — the OpenAI SDK clears every bar. The point is that the
columns worth choosing on are not the ones the landscape compares.

Change a bar and the answer changes: somebody who needs a durable checkpointer
more than a closed schema should point at the line they would change. What they
cannot do is get a different list by disagreeing about which one *feels* more
production-ready. A decision rule, not a ranking.
:::

## Why none of them is installed

- Part 16 admitted langgraph: 36 wheels, one reason
- these five: 352 wheels, 907 MB, two reasons
- adapters behind `available()`, recordings committed
- generator pins versions and refuses to write
- one row re-derived live in CI, seven recorded

::: notes
`langchain_core` arrives with the Part 16 extra, so a release that changes
`@tool` fails this build.
:::

## What it does not measure

- **no model produced any of this** — deliberate,
  and it means nothing here says which runtime a
  model behaves better *in*
- the ports were not run against a model in CI
- topology columns are real; they are also the ones
  you could write
- every number is quoted at a version

## Take away

- the abstraction is what you whiteboard
- the contract surface is what you ship
- measure it: no model, no key, no network
- publish the losses, not the rate
- and check the default — one row in this table is a
  library's own decorator, run as documented,
  throwing away every description you wrote
