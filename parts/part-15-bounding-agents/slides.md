% Part 15 — How agents fail, and how to bound them
% Fullstack LLM Engineering

# Break it, then bound it

## The run that would not stop

```
step_limit in 24 step(s)
24 tool call(s), 24 failed
repeats counted: 23
answer: (none)

```

- 24 model calls, 24 tool calls, 24 failures, no answer
- one tool needs a credential that is not set
- the model kept calling it, which is **correct behaviour**
- the run ended because a ceiling happened to be set

::: notes
Part 13 established that a tool failure comes back as data the model can read.
This is what happens when nothing acts on the fact that it keeps failing.
:::

## Everything needed to stop was already recorded

- `ToolResult.ok` was false on all 24
- 23 signatures were already in the ring buffer
- Part 13 counted both and acted on neither, on purpose

> "Counted and reported, **not** acted on — deciding what a repeat means is
> Part 15's subject."

::: notes
Quoting Limits.repeat_window's own docstring. This part is that decision.
:::

## Nobody in the pool implements this

- three sources describe doom-loop detection
- `bryanyzhu` states the rule, names the case it misses, implements neither
- ToC: *"several repos describe it; none implement it"*

Measured here with **no model running** — a detector is a pure function of a
trajectory.

# Two rules, one line apart

## Consecutive versus window

```
lookup -> quote -> lookup ->
quote -> lookup -> quote

```

- **consecutive** — the last *k* calls are byte-identical
- **window** — some call occurs *k* times in the trailing *w*
- three consecutive identical calls never happen there
- and never will, at any length

::: notes
An agent oscillating between two tools. The rule as stated never fires on it.
:::

## The window has to be wider than the cycle

| window | fires at |
|---|---|
| 4 | never |
| 5 | call 4 |
| 6 | call 4 |

::: notes
Three occurrences of a period-two cycle span five calls. Limits.repeat_window
defaults to 4 — the better mechanism, one call short of being usable.
:::

## And here is what the wider window costs

```
read(cfg) -> write(cfg, v1) ->
read(cfg) -> write(cfg, v2) ->
read(cfg)

```

- the same read three times in five calls
- every one of them correct: the file changed
- labelled **healthy**, and the window rule fires on it

::: notes
bryanyzhu's own Ch.03 point about idempotency keys, from the other side: a
deliberate repeat at a different turn must be allowed through.
:::

## One event bought, one event paid

| rule | recall | fp-rate |
|---|---|---|
| consecutive | 0.333 | 0.000 |
| window | 0.444 | 0.059 |

::: notes
Over 26 labelled trajectories. They disagree on exactly two rows: the
oscillation and the edit loop.
:::

# The walk equality cannot see

## One argument marching

- same tool, same argument keys, one key moving
- `read(f, 0)` -> `read(f, 100)` -> `read(f, 200)`
- every call different, so a ring buffer sees a busy agent

Is `"SKU-0907"` a number? Say yes and three lookups in
ascending order become a doom loop.

::: notes
marching() requires the whole value to be numeric. That refusal also means a
one-slot text dialect, which carries every argument as a string, hides the
offset entirely.
:::

## Two walks, one corpus, one difference

| | walk-absent | walk-found |
|---|---|---|
| label | stuck | healthy |
| offsets | 0 … 1000 | 0 … 1000 |
| novelty | .65 .68 .51 | .66 .64 .51 |
| walk check | fires at 2 | fires at 2 |

::: notes
The only difference is whether the string being looked for is in the file, and
the generator verifies that in both directions. Nothing in the trajectory can
see it. That is why the answer is a budget as well as a detector.
:::

# No progress in what came back

## Novelty: one regex, no model

- share of a result's words no earlier result contained
- first result is 1.0; an empty result is 0.0
- word **sets**, not characters — a JSON envelope repeats punctuation

Catches four rewordings returning one passage, which
byte-for-byte equality cannot see.

## A metric has a domain of validity

| | k=1 | k=3 |
|---|---|---|
| novelty | .00 .00 .00 | .17 .24 .33 |
| stall check | fires at 3 | silent |

::: notes
The same loop from a search tool returning three passages instead of one. Same
failure, invisible to the same instrument, because of a setting on somebody
else's tool.
:::

## Loosening it costs the same healthy run

| floor | stuck | killed |
|---|---|---|
| 0.10 | 4 | none |
| 0.20 | 4 | edit loop |
| 0.35 | 5 | edit loop |

::: notes
Every way of catching more repetition catches the edit-verify loop. It is a
legitimate repetition, so this is not a coincidence.
:::

# A detector is a classifier

## Both error rates, over 26 labelled runs

| detector | recall | fp-rate | lead |
|---|---|---|---|
| repeat | 0.444 | 0.059 | 0.8 |
| walk | 0.333 | 0.118 | 4.3 |
| stall | 0.444 | 0.000 | 0.2 |
| union | 0.889 | 0.176 | 2.0 |

::: notes
The union catches 8 of 9 stuck runs and aborts one working run in six. A
union's precision is the price of its recall.
:::

## `lead` is a column recall does not contain

- stall: fp-rate 0.000, best kappa in the table
- stall: **lead 0.2 calls** — right, and right too late
- walk: worse everywhere else, saves 4.3 calls per firing

A detector that fires on the last call prevented nothing,
and no confusion matrix can say so.

## The layers disagree, so publish them

| detector | derived | authored |
|---|---|---|
| repeat | +0.265 | +0.500 |
| walk | +0.368 | **+0.000** |
| stall | +0.491 | +0.500 |

::: notes
Exactly chance on the authored layer. The blend is +0.241 and describes
neither. Part 13 shipped 1.000 and 0.800 rather than 0.941 for this reason.
:::

## The expensive direction is not the obvious one

- a **miss** costs the tail of a quadratic bill
- a **false positive** costs the answer
- a user with no answer is not a user any more

And the three lose **disjoint** cases — publish the members,
never only the blend.

# Five layers, one of which fires

## The audited cost governor, run verbatim

```
no caps    turns=10000  $239.52  max_turns
monthly    turns=10000  $239.52  ran out
layered    turns=  200  $  4.32  max_turns

```

- rows one and two are the same run
- the request cap is 10k against an 8k turn
- the velocity limit is $5/min against $0.048/min

::: notes
Three of five layers never fire. Every configuration that stops at all stops on
max_turns — the plain iteration cap.
:::

## A cap that edits the accounting

```
if tok > gov.max_tokens_per_request:
    tok = gov.max_tokens_per_request
run.tokens += tok

```

- clips the **number**, not the request
- the turn happens; the ledger records the cap
- Part 14's truncated plan, in different clothes

## The column it needs

```
request<10000  fired 0/201  marginal 0
steps<200      fired 1/201  marginal 1
spend<$50      fired 0/201  marginal 0
velocity<$5    fired 0/201  marginal 0
spend<$500     fired 0/201  marginal 0

```

::: notes
marginal = runs this cap bound that no other cap would have. An instrument that
has never fired is an assertion — Part 11's rule, third costume.
:::

## The settings were wrong, not the argument

| stack | turns | spend |
|---|---|---|
| five layers | 200 | $4.31 |
| request < 4k | 30 | $0.23 |
| velocity 3c/min | 39 | $0.44 |

::: notes
Traffic burns $0.015/min, the runaway burns $0.048/min. A rate between the two
catches the loop in minutes and never touches the traffic. A session cap is a
distance; a velocity cap is a speed.
:::

# One counter, two populations

## Classify, or do not retry

```
args, obs, _ = execute_tool(name, args)

```

- `max_tool_errors` gives every failure the same three attempts
- a rate limit deserves three; a missing credential deserves none
- unrecognised is **permanent** — the rule `fsllm.retry` keeps
- the audited loop computes the class and discards it

::: notes
The audited error-handling loop computes the classification and discards it
into an underscore. A tool failure must be data AND counted.
:::

## Where a bound attaches

- the step boundary: results in, next call not yet priced
- `BaseLoop` gained one optional `supervisor` field
- `StopReason` gained `stuck` and `governed`
- `Limits` stays the **outer** bound: tighten, never loosen

An intervention can stop the run, or **nudge** it and continue.

## The grace call

```
without grace: 3 steps, step_limit, none
with    grace: 4 steps, answer

```

- one call, once per run, never on `tool_errors`
- three steps of evidence and nothing to show for them is
  the worst outcome available

::: notes
Described by bryanyzhu via OpenClaw, implemented by nobody in the pool. What
the best effort is worth is the model's business; this measures the loop.
:::

# What to take

## Seven things

- a detector is a classifier; the expensive error aborts a working run
- `lead` belongs beside precision and recall
- three detectors, disjoint losses — publish the members
- some stuck states are not detectable; for those, budget
- a cap is consulted before the spend, or it is a report
- a layer that has never fired is not a layer
- classify a fault or do not retry it

::: notes
Part 16 rebuilds this in LangGraph, and the bounds are the first thing a
framework hides.
:::
