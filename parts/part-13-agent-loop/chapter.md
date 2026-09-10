---
title: "The agent loop from scratch"
subtitle: "Part 13 · Stage 3 opens — fifteen lines, and everything around them"
author: "Cognimata · Fullstack LLM Engineering"
---

# Fifteen lines, and then the hard part

Here is the whole of an agent:

```
ask the model
did it want a tool?
  yes -> run it, append the result, ask again
  no  -> that was the answer
```

That is not a simplification. Both implementations this curriculum audits fit on
one screen and one of them says so proudly in its own docstring: *strip away the
CLI polish, the progress bars, the permission system, and what remains is
surprisingly simple.* It is right. The loop is easy, it has been easy since
2022, and a part that spent ten hours on it would be a part about a `while`
statement.

So this part is about what the loop has to **carry**, and the audited pool
carries none of it. Both reference implementations hold exactly one thing — the
message array — which means neither can answer any of the four questions you ask
about a run the moment it is not a demo:

*Why did it stop?* One of them returns `None` when the model finished and `None`
when it ran out of steps, so "answered" and "gave up" are the same value to the
caller. A failure rate is then not merely unmeasured; it is unmeasurable.

*What did that cost?* Neither counts a token. Both cap steps, and a step is not
a unit of anything.

*Which tool failed?* Both return their tool errors as ordinary result strings —
which is *right*, because the model has to read and recover from them — and
neither records that it happened. A missing API key and a real answer have the
same type.

*Has it asked this before?* Nothing looks.

Everything below is one of those four, made into a number.

## Two dialects, and a property that needs no model

Before providers had a tool-calling API, an agent asked for a tool by writing
about it, and the loop parsed the request back out of the prose. Two dialects of
that idea are in the pool and they are different enough to measure separately.

The **bracket** dialect writes `Action: lookup[SKU-0907]` and stops with
`Finish[19.98]`. The **JSON-blob** dialect writes `Action:` followed by a fenced
object with `action` and `action_input` keys, and stops with `Final Answer:`.
Both still work, and on a small local model with no tool API they are the only
thing that works, so neither is a museum piece.

Both share one property, and it is the subject of this half of the part: **the
control channel and the payload channel are the same channel.** `Action:`,
`Observation:`, `Final Answer:`, the brackets and the fence are ordinary
characters with no escape. An argument containing one is indistinguishable from
the framing that carries it.

That is a fact about a grammar, not about a model, which means it can be
measured without a model at all. Render a request the way a *perfectly
compliant* model would write it, parse it back with the most forgiving parser
the grammar allows, and ask whether the same request came out. A failure there
cannot be prompted away, because the model was not the thing that lost the
information.

Over thirty-four cases in two declared layers:

| layer | cases | bracket | json |
|---|---|---|---|
| derived | 24 | 1.000 | 1.000 |
| authored | 10 | 0.800 | 0.800 |
| blended | 34 | 0.941 | 0.941 |

The derived layer is every catalogue lookup the corpus can express. It is the
happy path and it survives everything. The authored layer is ten awkward
arguments, each labelled with the piece of framing it collides with and a note
saying why a user would ever send it.

Read the layers, never the blend. Blending moves the number towards whichever
layer is larger and says nothing about either — the same reasoning that made
Part 12 print extraction recall per relation.

And then read the *failures*, because the two dialects score identically and
lose completely different cases:

| dialect | what it lost |
|---|---|
| bracket | `Action:` in a thought |
| bracket | a two-argument call |
| json | a fence in an argument |
| json | `Final Answer:` in a thought |

A rate alone would say these formats are equivalent. They are not; they are
differently broken, and a table with one column would have hidden it.

Three of those four are parsing accidents. The fourth is not.

## The one-slot grammar, and why every tool takes one argument

`tool_name[input]` has one slot and no key. There is nowhere to put a second
value and no name to call the first one by.

So a registry written for the bracket dialect has one string parameter per tool
— and that is exactly what the source has: a registry storing `{name,
description, func}`, with no schema anywhere, and a search tool whose signature
is `search(query: str) -> str`. It reads like a simplification for teaching. It
is not a choice at all. **The grammar decided it.**

Everything Part 04 built has nothing to attach to. `ToolSpec`, `harden`,
`validate_tool_call`, the repair loop: all of it assumes an object of named
arguments, and a one-slot grammar cannot carry one. You can push it one step
further than the sources do — if a tool has exactly *one* parameter, the
registry knows what to call the slot, so the value can still be validated. This
part does that, and it takes the bracket dialect from losing every named
argument to losing only the genuinely impossible. But a tool that wants two
values is where the dialect stops being an option, and no amount of parsing
changes it.

Notice what that does to the tool registry in this part: three tools,
`calculate`, `lookup` and `search`, each taking exactly one argument. That was
not a design decision about elegance. It is what a comparison against the
bracket dialect *forces*, and saying so out loud is more useful than a registry
that quietly has the same shape for reasons nobody wrote down.

## Two loops, one task

Now the same twelve tasks through three loops — native tool calls and both
dialects — with a scripted model in all three.

Scripted, because Part 09's rule applies one layer up: hold the model fixed and
stupid, and every difference you then measure belongs to the pipeline rather
than to a vendor's next checkpoint. Each scenario is a question and the sequence
of tool calls a correct run makes; the loops render that same sequence into their
own dialect, so the model made identical decisions in all three and any
divergence is the loop's.

| loop | right | agrees with native |
|---|---|---|
| native | 12 | 12 |
| bracket | 12 | 10 |
| json | 11 | 9 |

Start with the null, because it is the honest half. Eight of the twelve
scenarios have arguments that collide with nothing, and on all eight the three
loops take the identical path and return the identical answer. **Native tool
calling is not a capability upgrade. It is a failure-mode upgrade.** Anything
you can do with one you can do with the other, right up until a value contains
the wrong character.

Then read the *second* column rather than the first. The bracket loop answers
all twelve correctly and agrees with native on ten. Both of its disagreements
are runs where a tool call was destroyed, the rest of the script ran anyway, and
the right number came out of a run that did less work than it reported. Nothing
in the answer says so. Only the tool trace does — which is the argument for
keeping one on the record.

The four collisions, and every one is a user quoting a string that happens to be
some dialect's framing:

| scenario | bracket | json |
|---|---|---|
| `Observation:` quoted | lost | lost |
| a code fence quoted | ok | lost |
| `Final Answer:` thought | ok | lost |
| `Action:` thought | lost | ok |

Four collisions, four different combinations, and neither dialect dominates the
other. The oldest and crudest of the three formats survives two that the newer
one loses, because its markers are rarer — which is a real result and not a
recommendation. What it means is that "which text format should I use" has no
answer without knowing what your arguments look like.

The json loop's worst case is worth reading on its own. On `final-in-thought`
the model's *reasoning* mentions the phrase `Final Answer:` — a completely
natural thing to write when the user asked what that phrase means in their
support macro — and the parser, seeing the stop marker before the action marker,
ends the run at step zero. The result is a confident answer, delivered fast,
with **zero tool calls**. That is the quietest failure in this part, and the
only thing that catches it is a record that counts tool calls.

## The stop sequence, and the trap on both sides of it

A text loop has to tell the provider to stop generating at `Observation:`. The
source's own documentation says why: without it the model writes `Observation:`
and then writes the observation too, inventing the tool result rather than
waiting for it, and answers from what it invented.

So the loop passes `stop=["Observation:"]`. That is a *request*. A proxy that
drops the parameter, a local server that ignores it, a streaming path that emits
the token anyway — any of them and the model's fiction arrives intact. So the
loop must apply the cut itself, and it must apply it to the **transcript** as
well as to the parser. A loop that truncates what it parses and then writes the
full reply back into the conversation has performed the check and kept the thing
it was checking for. That was a real bug in this part's first draft, found by
running the demonstration rather than by reading the code, and the regression
test is `test_the_cut_reaches_the_transcript_and_not_only_the_parser`.

| loop | invented observations left |
|---|---|
| cut by the loop | 0 |
| provider trusted | 1 |

Note what the trusting run is *not*: obviously broken. The tool still ran, the
answer is still right, and the only trace is a line of the model's own prose
sitting one turn above the real result, in the same channel and the same shape.
Nothing downstream can tell which of the two a later answer came from.

Now point that defence at a question that needs the word. A user pastes the
error their till printed — `Observation: stock code not recognised` — and asks
what it means. The correct action is a search for exactly that string:

| loop | ran |
|---|---|
| bracket | lookup, calculate |
| json | lookup, calculate |
| native | search, lookup, calculate |

The cut lands in the middle of the argument, the action no longer parses, and
the search silently does not happen. Cut and you destroy the argument; do not
cut and the model writes its own results. **There is no setting that is right**,
because there is one channel — which is the entire case for native tool calls,
and it is structural rather than statistical.

The native loop's guarantee is worth stating precisely, because it is narrower
than "it cannot hallucinate". A native loop can also answer without calling
anything; models do that and the tool-call count is the tell either way. What it
cannot have is a *fabricated tool result*, because a tool result carries the id
of the call it answers and a model cannot mint an id the loop never issued. That
is Part 10's rule again: a shape that makes the mistake unrepresentable beats a
test for the instances you thought of.

## A tool failure is data, and it is counted

Both sources return tool errors as strings. Here is the one from the audited
search tool, in English: *"Error: SEARCH_API_KEY is not configured in the .env
file."*

Returning that to the model is correct. An agent that cannot read its own errors
cannot correct them, and a tool that raises through the loop kills a run the
model could have recovered from. The defect is that the string is *all* that
happens. A configuration failure, a schema violation and a real answer are the
same type, so nothing counts failures, and an agent hammering a permanently
broken tool is indistinguishable from an agent working.

`ToolResult` carries `ok`. That one boolean is what turns this run into a
report:

```
--- step 0
  ERR web_search{...} -> {"error": "RuntimeError: ...
--- step 1
  ERR web_search{...} -> {"error": "RuntimeError: ...
--- step 2
  ERR web_search{...} -> {"error": "RuntimeError: ...
A: (none)   [tool_errors: 3 tool calls failed]

stop='tool_errors'  tool_errors=3  repeats=2
```

Three numbers a loop holding only the message array cannot produce. And the fix
for that particular run is not a better bound: offering a tool that always fails
costs a step every single time the model chooses it, so the answer is to not
register it. The registry's job is to make the cost visible.

Two smaller things the registry does that the sources do not. It **validates
before it executes**, with the four failures told apart — a model told only
"error" retries the same broken call, and a model told "`expression` must be a
string" fixes it. And it **says when it truncated**, because a 50 KB tool result
silently cut to 50 000 characters is a fact the model never learns it is
missing.

A word on the calculator, since it is the tool everyone writes as
`eval(expression)`. That is arbitrary code execution driven by a string a model
wrote — and inside an agent loop, that string can have come from a document the
model just retrieved. Walking the parse tree and refusing every node outside a
fixed set is fifteen lines. What it is *not* is a denylist: one audited tool
blocks five dangerous substrings and then runs the command with `shell=True`,
which is a guess about what an attacker will type. And a closed set of syntax
nodes is still not a closed set of *costs* — `2 ** 10 ** 10` is four tokens of
perfectly valid arithmetic, so the exponent is bounded too.

The general form is Part 04's rule, one layer up: **a schema constrains the
shape of an argument, not its meaning.** `{"command": {"type": "string"}}`
validates every shell command ever written.

## `max_steps` is not a budget

Every loop in the pool bounds itself with a step count, and it is the weakest of
the available bounds for a reason that shows up immediately in the data.

Twelve runs, their step counts against the prompt tokens they actually sent:

| scenario | steps | prompt |
|---|---|---|
| quoted-fence | 4 | 1386 |
| find-then-price | 4 | 1051 |
| desk-kit | 5 | 686 |
| difference | 4 | 433 |
| two-cables | 3 | 277 |

Four pairs invert: a four-step run sent twice what a five-step run sent. **A
step is not a unit of anything.** One step that searches returns three passages;
three steps of arithmetic return nine characters. A step cap bounds the number
of times you are billed, not the amount.

And then the shape of the bill, which is the half that surprises people. An
agent loop re-sends its entire conversation every step, so an *n*-step run sends
the prompt *n* times and the total is quadratic in *n*:

```
max_steps=4    3,200 prompt tokens
max_steps=8   11,520
max_steps=16  43,520
```

Doubling the step ceiling roughly quadruples the prompt. The cap is linear in
the thing the bill is quadratic in.

So bound the resource, and bound it **before the call**. `fsllm.meter.CostMeter`
already prices the worst case of a pending request and refuses it before any
network traffic; the loop uses that meter rather than adding a second gate, and
catches the `BudgetExceeded` so a breach ends the run with `stop="cost_limit"`
and a partial record instead of an exception thrown from inside a loop that then
loses its own transcript.

The token cap is honest about being weaker. It is checked before a step and can
still be crossed *by* a step, because the size of a reply is not known until it
arrives. Only the money gate prices the pending call.

## The prefix, and why a loop is where caching bites

The quadratic is also the opportunity. Every step's prompt is the previous
step's prompt plus a little, so almost all of it is a prefix that has been sent
before — and Part 05's whole subject was that a prefix which has been sent
before can be read from cache at a tenth of the input rate.

One run's measured trajectory, priced four ways:

| plan | cost | vs none |
|---|---|---|
| no cache | $0.0036 | 1.00x |
| prefix only | $0.0027 | 0.76x |
| prefix + rolling | $0.0015 | 0.43x |
| unstable prefix | $0.0044 | **1.24x** |

Three of those rows are the arithmetic you would expect. The fourth is the one
this part exists to warn about. An "unstable prefix" is the same cache markers
over a system prompt that changes between requests — a timestamp, a session id,
a step counter, or a tool list assembled from a set so its order moves. Nothing
is ever read, everything is written at 1.25x, and it costs **more than not
caching at all**. There is no error. There is no warning. The hit rate is the
only symptom, and nobody looks at the hit rate of a thing they believe is
working.

So `AgentRun` carries a `prefix_sha`, the loop refuses a prefix that moves
mid-run, and `assert_stable` refuses an unsorted tool list before the run starts.
The fingerprint deliberately hashes the tools **in the order given** — sorting
inside the hash would give an unsorted list a stable fingerprint and hide the
exact defect the fingerprint exists to catch.

One audited implementation builds its system prompt as an f-string interpolating
`Path.cwd()`. That is stable within a session and different in every deployment,
which is the mildest possible version of this and still enough to mean two
machines running the same agent share no cache.

Two honest limits on that table. The ratios do not depend on the token counter's
calibration, because both rows count the same tokens; the dollars are arithmetic
over a published rate card and an offline estimate. And a real cache also misses
on the first call of every session and on every TTL expiry, so read the rolling
row as a ceiling on what caching can do for a loop rather than as what it did.

## What the record carries, and what it deliberately does not do

`AgentRun` is to a loop what `Completion` is to a call: the uniform record
everything downstream reads. Part 14's patterns compare runs, Part 15 bounds
them, Part 26 turns them into trace spans, and none of that is possible against
a list of dicts.

It carries a stop reason from seven values rather than two, every step with its
completion and its tool results, the accumulated usage and cost, the prefix
fingerprint, and a ring buffer of recent tool calls.

That last one comes with a deliberate omission. The buffer notices that the last
three calls were byte-identical and reports `repeats=2`. It does **not** act on
it. Deciding what a repeat means — a stuck agent, or a perfectly sensible
re-read after an edit — is Part 15's subject, and answering it here would settle
it by accident and quietly, in a module nobody would think to look in.

## What this part does not claim

The twelve scenarios are **authored**. A person decided what the model does at
each step, and `data/scenarios.json` declares it; `load_scenarios` refuses a file
that does not, which is the rule Part 10 settled on `rewrites.json`. So "four
collisions out of twelve" is a fact about this fixture and not a failure rate to
expect. What transfers is the mechanism, and the mechanism is structural: a
grammar whose delimiters are ordinary characters cannot carry an argument that
contains them.

Nothing here measures whether a real model *follows* either format, which is the
other half of choosing between them and needs a model. The generator verifies
what it can check without one — that every scenario needs more than one tool
call, and that every gold answer is what the tools actually returned rather than
something typed in beside them.

And the reading of all this is not "delete the text loop". On a 1B model with no
tool-calling API it is the only thing that works, and Stage 1's rule still holds:
a part that only works with a paid key is not finished. The useful conclusion
from the grammar table is *which arguments to keep away from a text dialect*, and
the useful conclusion from the twelve scenarios is that on everything else the
two designs are the same loop.

The loop was always fifteen lines. What Stage 3 is about is the fifteen hundred
around them, and Part 13's share of that is the record: seven stop reasons, an
`ok` on every tool result, a fingerprint on the prefix, and a count of the
questions the agent has already asked.
