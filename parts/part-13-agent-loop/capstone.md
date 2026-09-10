# Capstone v0.13 — it decides whether to look anything up

v0.12 answered from your documents and could prove the retrieval got better.
Every one of those versions retrieved on a **fixed schedule**: route, retrieve,
rerank, read, answer, whether or not the question needed a document. v0.13 hands
the model a registry and lets it choose.

```bash
FSLLM_PATH=fake uv run python parts/part-13-agent-loop/capstone/app.py --demo
FSLLM_PATH=local uv run python parts/part-13-agent-loop/capstone/app.py
```

## What changed

| | v0.12 | v0.13 |
|---|---|---|
| retrieval | always | a tool the model may pick |
| the graph arm | a router decided | so is this |
| why a run ended | n/a | 7 reasons, on the record |
| a failed tool | a JSON string | a JSON string **and** `ok=False` |
| a repeated call | invisible | counted, not acted on |
| the prefix | checked at startup | fingerprinted every step |
| what a run cost | per call | `/bill`, four ways |

## The five commands

**`/agent <question>`** runs the loop and prints what it did, not only what it
said.

```
--- step 0
  ok  walk_graph{"question": "..."} -> {"answer": "Meridian Components quotes ...
--- step 1
A: Nine working days.   [answer: the model stopped asking for tools]

    [native] answer in 2 step(s) | 1 tool call(s), 0 failed | 454 tokens
    prefix 33ecbf1a480ef73a
```

The transcript is not debugging output. An answer assembled from a sequence of
decisions nobody can see is *less* auditable than the single retrieval it
replaced, which at least named its chunks — the same argument v0.12 made for
printing the walk.

Four tools: v0.4's `lookup_order` and `convert_temperature`, plus `search_docs`
(v0.10's hybrid retriever) and `walk_graph` (v0.12's graph arm). The routing
decision v0.12 shipped as a *classifier* is now also available as a decision the
model makes, and both of its costs stay visible — a wasted call, or a question
answered from nothing.

**`/loops`** is the measurement, and it is the one thing here that runs the same
on every path, because its model is scripted.

```
12 scripted tasks, one script each, three loops reading it:
    native   agrees with native on 12/12 (and on 8/8 that collide with nothing)
    bracket  agrees with native on 10/12 (and on 8/8 that collide with nothing)
    json     agrees with native on  9/12 (and on 8/8 that collide with nothing)
```

The second number is the point. On the eight tasks whose arguments hold none of a
dialect's framing, all three loops take the identical path. **Native tool calling
is a failure-mode upgrade, not a capability one.**

The other four are what one shared channel costs, and none of them is a model
being weak — each is a user quoting an error message, a code fence or a phrase
from a support macro:

```
quoted-observation: bracket and json both ran [lookup, calculate],
                    not [search, lookup, calculate]
final-in-thought:   json ran [], not [lookup, calculate]
action-in-thought:  bracket lost the search; json kept it
```

`/loops` uses its **own** three-tool registry rather than the product's, and says
so. A loop comparison needs a fixed task set and a fixed toolset, or the thing
being compared changes every time the product does. Pointing the scripts at
`lookup_order` and `walk_graph` made every call an unknown tool and every run
stop on `tool_errors` — a measurement of the mismatch rather than of the loops.
That was the first version of this command and the numbers looked plausible.

**`/dialect [native|bracket|json]`** switches the loop and says what that dialect
will do to your arguments:

```
bracket  8/10  lost: a thought mentioning Action:, a two-argument call
json     8/10  lost: a query holding a code fence, a thought mentioning Final Answer:
native  10/10  lost: nothing
```

Same rate, different failures. A single number would call these equivalent.

**`/bill`** prices the last run's measured token trajectory four ways:

```
no cache            686 fresh    0 read    0 written  $0.0036  1.00x
prefix only         431 fresh  204 read   51 written  $0.0027  0.76x
prefix + rolling      0 fresh  504 read  182 written  $0.0015  0.43x
unstable prefix       0 fresh    0 read  686 written  $0.0044  1.24x
```

A loop re-sends its whole conversation every step, so the prompt total is
quadratic in the step count while `max_steps` is linear in it. That is what makes
caching worth more here than anywhere else in this product — and what makes the
last row worth printing. An unstable prefix is the same markers over a system
prompt that moves: a timestamp, a session id, a step counter, a tool list built
from a set. Nothing is ever read, everything is written at 1.25x, and it costs
**more than not caching at all**, with no error and no symptom except a hit rate
nobody checks.

**`/bound`** prints the four axes and what each one actually bounds. Only the
money gate prices the *pending* call, which is why a breach ends the run with
`stop="cost_limit"` and a partial record rather than an exception thrown from
inside a loop that then loses its own transcript.

## The change that was not obvious

`ok` on a tool result, and it is one boolean.

v0.4's `run_tool` already returned failures as JSON with a `retry_hint`, which is
right: an agent that cannot read its own errors cannot correct them. What it did
not do is record that a failure had happened. So a missing credential, a schema
violation and a real answer had the same type, nothing could count failures, and
an agent hammering a permanently broken tool was indistinguishable from an agent
working.

```
stop='tool_errors'  tool_errors=3  repeats=2
```

Three numbers that were not available in any previous version. And the fix for
that run is not a better bound: offering a tool that always fails costs a step
every time the model chooses it, so the answer is to not register it. The
registry's job is to make the cost visible.

`repeats` is counted and **not acted on**. What a repeat means — a stuck agent,
or a sensible re-read after an edit — is Part 15's question, and answering it
here would settle it by accident, in a module nobody would think to look in.

## What running it found

**A recording is not a product, and this is the version where that finally bit.**
`search_docs` hands the query a *model* chose to the recorded encoder, and the
committed vectors cover the corpus chunks and the fifty frozen questions —
nothing else. Every version through v0.12 only ever searched with a question off
the eval set, so the gap never showed. v0.13's search tool degrades to the
lexical arm and says which arm answered. Degrading is safe here, because a
lexical ranking is a worse ranking rather than a wrong answer; `walk_graph` is
the other side of the same rule and returns nothing rather than guessing, because
an edge nobody read is a hole.

**A shared fixture named relative to the file reading it breaks for the third
time.** `DATA12` was `parents[1] / "data"`, so copying this file into Part 13's
directory pointed it at a directory with no bridge documents and no gold triples.
Nothing raised. The graph came back with 54 documents instead of 58 and 132
relations instead of 161, and printed a line saying extraction quality was
unknown. Every one of those is a plausible number. Only the corpus count gave it
away. The rule, now on the record three times: **name a shared fixture by the
part that owns it.**

## Try it

```
/agent Is order ORD-4417 on its way?
/agent What is the replacement lead time on SKU-0907?
/loops
/dialect bracket
/dialect native
/bill
/bound
/route
```

The second `/agent` is the interesting one on a real path: the answer is a join,
so a model that reaches for `search_docs` gets the wrong supplier's lead time and
a model that reaches for `walk_graph` gets the right one. v0.12 made that choice
with a classifier scored on seventy-four labelled questions. v0.13 lets the model
make it, and the two are worth running against each other before you decide which
you want in front of a customer.

## What is still not measured

**Whether the model's choice is any good.** `/route` scores v0.12's classifier
against labelled questions. Nothing scores the *model's* routing, because that
needs a model and a labelled set of its decisions — which is a real experiment
and it is Part 14's, not this one's.

**`/agent` on the fake path answers in one step with zero tool calls**, because
the offline provider does not choose tools. That is left visible rather than
special-cased: a run that answers a two-lookup question with no tool calls is
exactly the failure the record exists to expose, and hiding it here would be
teaching the opposite of the point. `/loops` is the measurement that runs
everywhere.

**The twelve scripted tasks are authored.** `data/scenarios.json` declares it and
`load_scenarios` refuses a file that does not. So four-collisions-in-twelve is a
fact about the fixture; the mechanism is what transfers.

**Nothing here bounds a doom loop.** The ring buffer counts; Part 15 decides.
