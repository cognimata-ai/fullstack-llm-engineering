% Part 26 — Observability: spans, traces and root-cause
% Fullstack LLM Engineering

# The run that sends no signal

## A wrong answer raises nothing

- no exception, no error status, no retry
- the usual time, the usual money, the usual call count
- every dashboard panel stays flat

::: notes
Set the scene before any machinery. The failure mode an LLM product actually has
is not a crash, and every alarm in the audited pool is an alarm about crashes.
:::

## What the pool ships

- two repositories write the span table, neither implements it
- one wires OpenTelemetry and gets **one** hand-made span
- one tours a hosted dashboard
- nobody walks a wrong answer back to a cause

::: notes
The gap is not laziness. Finding out why is most of this part.
:::

# The tree

## A trace is where and when

```
agent.run
  agent.step
    model.call
    tool.lookup

```

- two levels deep **by construction**
- parent and child mean *happened during*
- they never mean *caused*

## A root is not an orphan

- **root** — no parent. Two means context did not propagate.
- **orphan** — parent named, absent. It was dropped.
- different fix, and a list view shows neither
- the SDK exports **children before parents**

::: notes
A child ends first, so it is exported first. Anything walking the arriving list
in order reports every child as an orphan.
:::

## The clock does not add up, twice

```
covered = union of the children's intervals
gap     = parent  - covered
overlap = sum     - covered

```

- **gap** — time no child covers. Nobody can optimise it.
- **overlap** — two children at once. Not an error.
- both zero on a clean run, which is why you compute them

## Two subtractions, one corpus

| trace | gap | overlap |
|---|---|---|
| clean | 0ms | 0ms |
| concurrent | 0ms | 260ms |
| gap | 200ms | 0ms |

::: notes
A trace with concurrency has a child total larger than its root, which reads as
an arithmetic error to anyone adding up a span list. The union is the right
denominator.
:::

# The ladder

## Eight stages, earliest first

- routing, arguments, tool_error, empty
- **truncation**, evidence, synthesis, fabrication
- truncation sits *before* evidence on purpose
- a cut result is a result that lacks the fact

::: notes
Check the evidence first and you report the symptom, sending an engineer to a
retriever that is working perfectly.
:::

## Explain, then blame

```
FIRED  truncation   cut, fact not in what survived
FIRED  evidence     'BS-6218' is in no tool result
abst.  synthesis    the fact never arrived

```

- **7 of 11** injured runs break more than one stage
- so the short-circuit is a decision, not a formality
- three stages abstain rather than fire

## Right, and still blamed

- one answer carries *"40 units in stock in Leeds"*
- one is right because the catalogue was pasted in
- no answer-level check sees either
- the second one is wrong next release, unchanged

::: notes
The trace has no tool span at all. Every answer assertion passes.
:::

# Proving it

## A cause is a claim with a consequence

```
repair that stage alone
  -> does the answer become right?

```

- confirmed and sole — actionable. **9 of 11**
- confirmed with alternatives — over-determined. 1
- not confirmed — broken and insufficient. 1

## The honest limit of blame-the-earliest

- *blame the earliest* says **where to look**
- it never said fixing it is enough
- one run: cut at a limit AND narrowed to one passage
- only repairing both together fixes it

::: notes
Part 09's rule, stated with evidence for the first time. Reading the trace would
never have told you which of the three cases you were in.
:::

# What you would have seen

## Six panels, nine wrong answers

| panel | moves on |
|---|---|
| latency | 0 of 16 |
| cost | 0 of 16 |
| errors | 1 of 16 |
| accuracy | 9 of 16 |

::: notes
Accuracy moves only with a judge wired in, and Part 24 measured that judge at
kappa +0.115 against a human reading.
:::

## The sampling recipe everybody publishes

| policy | kept | of 11 |
|---|---|---|
| always-on | 16/16 | 11 |
| on-error | 1/16 | 1 |
| head-10% | 2/16 | 1 |
| the recipe | 3/16 | 2 |

## Two of eleven

- the recipe is good advice **about crashes**
- a wrong answer files itself in the 10% bucket
- the trace with the lie looks exactly healthy
- design retention around the failure you have

# The conventions

## Checked, not quoted

- **60 of 60** gen_ai attributes are deprecated
- no stable module — only a private path
- **no attribute for cost.** Four token kinds, no money
- two the audited chapter quotes do not exist

## A dot, not an underscore

```
written  gen_ai.usage.cache_read_input_tokens
actual   gen_ai.usage.cache_read.input_tokens

```

- nothing validates an attribute key
- the span exports cleanly and the metric reads zero
- the same chapter calls it *critical from day one*

## Which of the nine survive

| field | source |
|---|---|
| usage | attribute |
| cost | custom |
| tool_calls | tree |
| parse_errors | none |

::: notes
Sixth costume, after a checkpoint, five runtimes, a process boundary and a
manifest. Four of nine are recoverable from the tree rather than stored, which
is a better answer than any previous boundary gave.
:::

## Redaction costs the assertion runner

- the rule is right: keep payloads out of the sink
- `repeats` compares tool arguments across calls
- Part 25's `args_match` reads them directly
- the trace you may keep is not the trace the runner needs

# The wire

## One canary, six places

- attributes, name, events, message — four kinds of place
- six hits across three spans
- an `attributes`-only redactor leaves three
- the argument is copied into the next prompt too

## OTLP is a specification

- stdlib writer; the SDK is an extra CI installs
- 14 wheels, 8 MB — smallest runtime in the tree
- the gRPC exporter is 26 MB, for localhost
- content agrees on every span

## The check earns its place

```
ours vs the SDK encoder      4/4
ours vs MessageToDict        0/4

```

- OTLP/JSON wants **hex** ids, not base64
- the Python SDK ships no JSON exporter
- accepted by nothing, and nothing tells you

# Take away

## Five things

- a tree answers where and when; the why needs a ladder
- blame the earliest, then **prove it by repair**
- a wrong answer sends no signal — 1 of 9 visible
- check a convention rather than quoting it
- redaction and assertions want opposite things

::: notes
Part 27 takes the numbers these spans now carry and turns them into a budget.
:::
