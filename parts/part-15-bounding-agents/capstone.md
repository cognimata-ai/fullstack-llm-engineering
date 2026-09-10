# Capstone v0.15 — the loop now decides when to stop trying

v0.13 gave the product a loop that counts what goes wrong. v0.14 made that loop
one of four ways to spend a call. v0.15 is the half Part 13 deliberately left
out: acting on the count.

```bash
FSLLM_PATH=fake uv run python parts/part-15-bounding-agents/capstone/app.py --demo
FSLLM_PATH=local uv run python parts/part-15-bounding-agents/capstone/app.py
```

## What changed

| | v0.14 | v0.15 |
|---|---|---|
| a repeated call | counted | acted on |
| a tool failure | one counter | two populations |
| the bounds | four axes | plus a supervisor |
| a cap stack | n/a | audited, not listed |
| ending on a ceiling | no answer | a grace call |

## Break it first

`/runaway` registers a fifth tool with no credential and lets the loop have it.

```
unbounded : step_limit in 24 step(s) | 24 tool calls, 24 failed
            23 repeats counted -- and acted on by none of them

stack        steps  prompt tokens  no-cache $  ends on
unbounded       24         11,598      0.0586  step_limit
faults           1             84      0.0004  tool_errors
doom loop        3            355      0.0019  stuck
both             1             84      0.0004  tool_errors
```

Everything needed to stop that run was already on the record in v0.13. Every
result had `ok=False`; every signature after the second was already in the ring
buffer. The run ended because a step ceiling happened to be set.

Read the last column of the token row rather than the step count. A loop
re-sends its whole conversation every step, so the bill is **quadratic** in the
step count while a step cap is linear in it. Stopping at step one rather than
twenty-four does not save twenty-three twenty-fourths of the money — it saves
essentially all of it.

## `/detect` — three detectors, both error rates

Nothing in the audited pool implements doom-loop detection; three sources
describe it. This scores three implementations against twenty-six labelled
trajectories in two declared layers.

```
detector                    layer     n   recall  fp-rate  lead   wasted
repeat[window,k=3,w=6]      derived   18  0.200   0.000    1.0    3.8
repeat[window,k=3,w=6]      authored   8  0.750   0.250    0.7    3.0
walk[w=3]                   derived   18  0.400   0.077    5.5    1.3
walk[w=3]                   authored   8  0.250   0.250    2.0    1.7
stall[w=3,f=0.1]            derived   18  0.400   0.000    0.0    4.7
any-of[repeat, walk, stall] all       26  0.889   0.176    2.0    1.0
```

**The union is the best detector here and it aborts one working run in six.**
That is the number to be willing to say out loud before wiring one into a
product, and it is the reason the app's default stack puts the fault cap first.

`lead` is the column precision and recall do not contain: the stall detector has
a false-positive rate of zero, the best kappa in the table, and a lead of 0.2
calls. It is right, and it is right too late to save anything.

And the rule as `bryanyzhu` states it — *"the last three tool calls have
identical names and identical arguments"* — differs from the ring-buffer version
on exactly two rows: an oscillation it cannot see, and an edit-and-verify loop
it correctly leaves alone. One event bought, one event paid.

## `/stuck` — pointed at the run you just did

```
24 tool call(s): ['web_search', 'web_search', ... ]
    repeat[window,k=3,w=6]  identical arguments 3 times (in the last 3)
                            fires at call 2; 21 call(s) came after it
    walk[w=3]               silent
    stall[w=3,f=0.1]        3 results added at most 10% new words
                            fires at call 3; 20 call(s) came after it
```

Which detector fired, at which call, and how many calls came after it. On a run
the supervisor stopped, it also prints what the supervisor did.

## `/govern` — audit the stack, do not list it

`rohitg00`'s five-layer cost governor, translated one cap at a time, with its
own settings, on its own runaway profile:

```
request<10000   fired 0/201  marginal 0   <- never fires
steps<200       fired 1/201  marginal 1
spend<$50       fired 0/201  marginal 0   <- never fires
velocity<$5/min fired 0/201  marginal 0   <- never fires
spend<$500      fired 0/201  marginal 0   <- never fires
```

Four of the five never fire once, and the one that binds is the plain iteration
cap the source calls the weakest of the five. **An instrument that has never
fired is an assertion** — Part 11's rule, in a third costume after
`fsllm.rerank.rescued` and `fsllm.patterns.contributions`.

The layering argument is right; the settings were wrong. `/govern` also prints
the same caps set where they can reach the workload: a request cap at 4,000
stops the runaway at the turn it begins for one eighteenth of the money, and a
velocity cap between the traffic's $0.015/min and the runaway's $0.048/min
catches the loop within minutes without touching the traffic.

## `/fault` — one counter over two populations

`Limits.max_tool_errors` gives a missing credential the three attempts a rate
limit deserves. `classify_fault` reads a field the registry already sets, gives
a permanent fault **zero** attempts, and treats an unrecognised failure as
permanent — the rule `fsllm.retry` already keeps one layer down.

```
24 tool result(s): 24 permanent
    permanent  web_search: RuntimeError  (x24)
```

The fix for a tool that always fails is not a better bound. Do not register it.

## The supervisor

Every agent command now runs under one, attached at the step boundary — after
the results are in, before the next call is priced.

```
faults<0p/3t                ends the run with stop='tool_errors'
any-of[repeat, walk, stall] ends the run with stop='stuck'
```

`Limits` stays the **outer** bound: a supervisor tightens it and can never
loosen it. `/supervise off` disarms it so the two can be compared.

`StopReason` gained `stuck` and `governed`, because v0.14 could only report "a
supervisor decided this was going nowhere" as a step limit in disguise — the
same argument Part 13 made for having seven values rather than two.

## The grace call

Described by `bryanyzhu` via OpenClaw, implemented by nobody in the pool. When a
ceiling is one short, tell the model to answer from what it has.

```
without grace: 3 steps, stop='step_limit', answer=(none)
with    grace: 4 steps, stop='answer',     answer=...
```

Three steps of evidence and nothing to show for them is the worst outcome
available for a run that already paid for three steps of evidence. One call
converts it into a best effort. It fires once per run and never on
`tool_errors` — a run whose tools are broken has nothing to summarise.

## What v0.15 still cannot do

Unchanged in kind from v0.14, and worth restating rather than footnoting.

`/agent` on the **fake** path answers without choosing tools, because the
offline provider does not choose them. That is left visible rather than
special-cased.

Every rate `/detect` prints is a fact about `data/trajectories.json`, which
declares its two layers and says in its own header that its labels are a
person's reading of whether the agent was making progress. **No model produced
those trajectories.** What is measured is the detector's arithmetic and the cap
stack's order of operations — the parts a vendor's next checkpoint cannot move.

And the walk detector cannot distinguish a doomed page-through from a working
one, because nothing can: the fixture carries both, generated from one document
by one function, and the only difference is whether the string being looked for
is in the file. That is why v0.15 ships a bound as well as a detector.
