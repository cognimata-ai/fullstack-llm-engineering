% Part 13 — The agent loop from scratch
% Fullstack LLM Engineering

# Fifteen lines, and then the hard part

## The whole of an agent

```
ask the model
did it want a tool?
  yes -> run it, append, ask again
  no  -> that was the answer

```

- both audited loops fit on one screen
- so does ours; the loop is not the part

::: notes
One source says so in its own docstring: strip away the CLI polish and what
remains is surprisingly simple. It is right. A part that spent ten hours on a
`while` statement would be a bad part.
:::

## Four questions neither can answer

- **why did it stop?** one returns `None`
  for "answered" and for "gave up"
- **what did that cost?** no token counted
- **which tool failed?** errors are strings
- **has it asked this before?** nothing looks

::: notes
Both reference implementations hold exactly one thing: the message array. That
is the finding, and everything in this part is one of those four questions made
into a number.
:::

# The format, measured without a model

## One channel, two jobs

```
Thought: I need the price first.
Action: lookup[SKU-0907]
Observation: 9.99   <- the loop writes
                       this line

```

- `Action:` `Observation:` `Final Answer:`
- ordinary characters, **no escape**
- an argument holding one is the framing

## Round-trip, no model involved

| layer | cases | bracket | json |
|---|---|---|---|
| derived | 24 | 1.000 | 1.000 |
| authored | 10 | 0.800 | 0.800 |
| blended | 34 | 0.941 | 0.941 |

::: notes
Render a request the way a perfectly compliant model would, parse it back with
the most forgiving parser the grammar allows. A failure is a property of the
format, so no prompt fixes it. Read the layers, never the blend — blending
moves the number towards the larger layer, which is Part 12's per-relation
lesson again.
:::

## Same rate, different failures

| dialect | what it lost |
|---|---|
| bracket | `Action:` in a thought |
| bracket | a two-argument call |
| json | a fence in an argument |
| json | `Final Answer:` in a thought |

::: notes
A rate alone says these formats are equivalent. They are differently broken. A
report with one column hides that, which is why `lost` carries labels rather
than a count.
:::

## One slot decides your whole registry

- `tool_name[input]` has no key and no
  room for a second value
- so every tool takes **one string**
- the source's registry is
  `{name, description, func}` — no schema
- Part 04's `ToolSpec` has nothing to hold

::: notes
It reads like a simplification for teaching. It is not a choice at all — the
grammar decided it. You can push one step further: with exactly one parameter
the registry knows what to call the slot. Two parameters is where the dialect
stops being an option.
:::

# Two loops, one task

## Twelve scenarios, three loops

| loop | right | agrees |
|---|---|---|
| native | 12 | 12 |
| bracket | 12 | 10 |
| json | 11 | 9 |

::: notes
Scripted model, so the decisions are identical in all three and any difference
belongs to the loop. Part 09's rule one layer up.
:::

## The null is the honest half

- 8 of 12 collide with nothing
- all three take the **identical path**
- native tool calling is **not** a
  capability upgrade
- it is a failure-mode upgrade

::: notes
Anything you can do with one you can do with the other, right up until a value
contains the wrong character.
:::

## Read the trace, not the answer

- bracket answers 12 of 12 **and**
  disagrees with native twice
- both times a tool call was destroyed
- the rest of the script ran anyway
- right number, less work than reported
- only the tool trace says so

## Four collisions, four combinations

| quoted | bracket | json |
|---|---|---|
| `Observation:` | lost | lost |
| a code fence | ok | lost |
| `Final Answer:` | ok | lost |
| `Action:` | lost | ok |

::: notes
Every one is a user quoting a string that happens to be some dialect's framing
— an error message, a code fence, a phrase from a support macro. The oldest
format survives two the newer one loses. Neither dominates.
:::

# The stop sequence

## Both sides of one trap

- pass `stop=["Observation:"]` or the model
  writes the tool result itself
- that is a **request**, not a guarantee
- so cut it yourself — and cut the
  **transcript**, not only the parse
- now point that at a user who quoted
  `Observation: stock code not recognised`

## The search that did not happen

| loop | ran |
|---|---|
| bracket | lookup, calculate |
| json | lookup, calculate |
| native | search, lookup, calculate |

::: notes
Cut and you destroy the argument; do not cut and the model writes its own
results. There is no setting that is right, because there is one channel. That
is the entire case for native tool calls, and it is structural not statistical.
:::

## What native actually guarantees

- **not** "it cannot hallucinate" — a
  native loop can answer with 0 tools too
- it cannot carry a **fabricated result**
- a result needs the id of its call
- a model cannot mint an id we issued
- unrepresentable beats tested-for

# The bill, and the record

## `max_steps` is not a budget

| scenario | steps | prompt |
|---|---|---|
| quoted-fence | 4 | 1386 |
| desk-kit | 5 | 686 |
| two-cables | 3 | 277 |

::: notes
Four pairs invert. A step is not a unit of anything: one step that searches
returns three passages, three steps of arithmetic return nine characters. A
step cap bounds how often you are billed, not how much.
:::

## Linear cap, quadratic bill

```
max_steps=4    3,200 prompt tokens
max_steps=8   11,520
max_steps=16  43,520

```

- the loop re-sends the whole conversation
- so bound the **resource**, before the call
- `CostMeter` already prices the worst case

## The prefix row nobody prints

| plan | vs no cache |
|---|---|
| prefix only | 0.75x |
| prefix + rolling | 0.43x |
| unstable prefix | **1.24x** |

::: notes
An unstable prefix is a timestamp, a session id, a step counter, or a tool list
from a set. Nothing is read, everything is written at 1.25x. No error, no
warning — the hit rate is the only symptom, and nobody checks the hit rate of a
thing they believe is working.
:::

## A tool failure is data, and counted

```
stop='tool_errors'
tool_errors=3
repeats=2

```

- returning the error to the model is right
- **not recording it** is the defect
- the fix here is not a better bound:
  do not register a tool that always fails

## What v0.13 ships, and what it defers

- 7 stop reasons, not 2
- `ok` on every tool result
- a fingerprint on the prefix
- a ring buffer that **counts** repeats
  and deliberately does not act
- what a repeat *means* is Part 15

::: notes
The scenarios are authored and the file says so, so four-in-twelve is a fact
about the fixture. The mechanism is structural and transfers. And the reading is
not "delete the text loop" — on a 1B model with no tool API it is the only thing
that works.
:::
