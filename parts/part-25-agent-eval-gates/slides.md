% Part 25 — Agent evaluation and CI regression gates
% Fullstack LLM Engineering

# Nobody ships the runner

## What this part builds

```
must_call     forbidden_calls
order         args_match
max_steps     max_cost_usd

```

- one repo writes the schema down in full
- every other repo pays a model for an opinion
- so we implement it, and add a seventh
- every number here: no model, no key, offline

::: notes
The ToC calls this the single biggest authoring job in the curriculum. It turns
out not to be the `for` loop — it is a third outcome, and the difference between
two questions that look like one.
:::

## An assertion that cannot fail is not a check

```
published corpus:  50 runs, 1 tool, 52 calls
this part:         20 runs, 4 tools, 42 calls

```

- `order` needs two tools; there is one
- `forbidden` has nothing to forbid
- step cap 8 against a worst run of 2
- cost cap $0.10 against a worst run of $0.0033

::: notes
The only public agent-trajectory corpus in the pool. Four of the six published
assertions cannot fail on the data the schema is illustrated with. A runner that
reports them green is not wrong — it is uninformative in a way its own output
cannot express.
:::

## So OUTCOMES has three values

```
pass          it was exercised and held
fail          it was exercised and did not
inapplicable  nothing exercised it

```

- every audited harness returns two
- the third one is reported as green
- `coverage` belongs beside every pass rate

::: notes
Part 15's `attribution` printed four zeros against a five-layer cost governor.
This is the eval-set version of the same sentence: a layer that has never fired
is not a layer.
:::

# What the pool ships instead

## One judge call per run, two scores

```
answer_score      45 good / 5 bad
trajectory_score  49 good / 1 bad

```

- Part 24: **six** items must change hands
- this column produced **one**
- $0.053 and 29k input tokens
- and 4 of the 5 bad answers got a good trajectory

::: notes
Not a bad rubric. An uninformative measurement. Three of the rubric's own
bullets cannot fire on this corpus — nothing to forbid, nothing duplicated — and
the judge sees the answer and the trajectory in one prompt, so the two scores are
not independent.
:::

## The most brittle assertion is the recommended one

```
query == question          0 of 52
query inside question      0 of 52
every content word present 14 of 52

```

- guidance is `contains` over a model-written string
- `exact` scores zero
- default is Part 09's token-boundary rule
- a fabricated `2` lives inside `SKU-0902`

::: notes
`MATCHERS` keeps all four so the choice is made rather than inherited.
:::

## The cases nobody can assert on

```
22 trajectory cases -> 121 steps
85 distinct, mean 12.4 words
0 naming anything callable

```

- same repo ships 30 routing cases: exact match
- the trajectory set is English for a human
- "Verify customer and order details using email"
- no slot for a tool name, so no assertion reaches it

::: notes
Part 18's `structural` at a fourth boundary. The two sets are in one directory,
written by one person, and one is machine-checkable only because it happens to
be a classification. That is why the runner does not exist.
:::

## Two defects, both of which leave a suite green

```
forbidden        tool names, or answer text?
forbidden_tools  same thing, different row
forbidden_calls  same thing again

```

- three spellings across eight example rows
- one spelling, two populations
- a loader keyed on one ignores the rest
- an assertion nobody parsed is one that passes

::: notes
`ALIASES` records the spellings, `AMBIGUOUS` records the overload, and an
unrecognised key raises. Same rule as refusing a fixture with no declared
source: refuse what you cannot read.
:::

# Two questions that look like one

## Applicability belongs to the run

```
order(lookup -> calculate)
run called lookup only
-> inapplicable, not pass

```

- the ordering was never exercised
- `must_call` is the assertion for a missing tool
- a case with nothing applied did not pass

::: notes
It reported that this run cannot decide the question the case asks, which is a
different sentence and the one a gate has to read.
:::

## Reachability belongs to the harness

```
live        it can fail
vacuous     it can never fail
impossible  it can never pass

```

- decidable with no run and no model
- `forbidden` a tool nobody registered: vacuous
- cap looser than the loop's own: vacuous
- `must_call` a renamed tool: impossible

::: notes
The third one is how a gate tells a rotted suite from a broken product. Those
two problems have different owners.
:::

## Measured on this suite

| harness | live | vacuous | impossible |
|---|---|---|---|
| baseline | 107 | 15 | 0 |
| renamed | 86 | 24 | 12 |

::: notes
Renaming `search` to `find_docs` breaks six cases permanently, and it is visible
before anything runs. All fifteen vacuous assertions forbid `web_search`, which
was removed from the registry — green by construction ever since.
:::

## A cap has an operating point at both ends

```
max_steps     cap 2      worst 2       1.00x
max_cost_usd  cap 0.005  worst 0.0004 12.20x

```

- 17 caps pinned exactly; 14 at twice anything seen
- pinned blocks the next benign extra step
- idle is a comment
- same case carries one of each

::: notes
Part 24 said a judge's threshold is a decision about which error you would
rather make. A cap is the same object, and nobody sweeps it.
:::

# The assertion that had to be added

## A failed call still carries its name

```
delete a tool from the registry:
  six published assertions   0 fail
  with must_succeed         11 fail

```

- `ToolRegistry.run` fills in the requested name
- which is right — errors must reach the model
- Part 13's `ToolResult.ok` has nowhere to attach
- `unchecked_failures` finds the gap

::: notes
Part 20 asked the same question of Part 17's eight instruments: most transfer,
one does not, one has to be added. Report the addition, not the rate.
:::

# What zero tolerance costs

## "Hard fail: any case that previously passed. Period."

| cases | 0.5% | 1% | 2% |
|---|---|---|---|
| 25 | 0.118 | 0.222 | 0.397 |
| 60 | 0.260 | 0.453 | 0.702 |
| 135 | 0.492 | 0.743 | 0.935 |

::: notes
135 cases is that same document's own published plan. At one per cent flake it
blocks three clean releases in four. And growing the suite makes it worse — a
team adding a case per fixed bug is walking up that column.
:::

## Turn it round

```
5% false-block budget, 135 cases
-> flake below 0.00038
-> one flake in 2,632 runs, per case

```

- nothing with a model is within 2 orders
- so zero tolerance is sound over **deterministic** assertions
- and never over an LLM-judge suite
- the two halves of this part join here

::: notes
This is the whole argument for building the runner, and it is arithmetic rather
than taste. The honest ways out are an allowance — three regressions brings 135
cases to 0.047 — or re-running the red cases.
:::

## A percentage is not a percentage

| cases | written | needed | realised |
|---|---|---|---|
| 60 | 0.950 | 57 | 0.950 |
| 30 | 0.950 | 29 | 0.967 |
| 25 | 0.950 | 24 | 0.960 |

::: notes
Two of the five suites in the published plan are held to a number their own size
cannot represent. Nobody has ever been told their 95% gate is a 96.7% gate by
the gate itself.
:::

# A gate is a classifier — the eleventh

## Fourteen labelled releases

```
label = is the fact still in what the
        tools returned?

```

- rename, delete, narrow, cap, paste, reword
- each re-executed against the real tools
- set membership, no model, no reader
- not "was the answer right" — that is authored

::: notes
Part 19's `headroom`, Part 22's `reach` and Part 23's `ceiling` at a fourth
boundary. Scoring the authored answers would measure the author.
:::

## Both error rates, on their own populations

| gate | lift | ships bad | blocks ok |
|---|---|---|---|
| tool_call | +0.071 | 1/6 | 4/8 |
| regression | +0.357 | 1/6 | 0/8 |
| both | +0.143 | 0/6 | 4/8 |

::: notes
The trajectory suite on its own scores barely above the constant. Read the rows
against each other: the interesting part is not which is better, it is that they
get different releases wrong.
:::

## They are blind in opposite directions

```
narrow the retriever
  -> identical call sequence, 2 answers lost

paste the catalogue into the prompt
  -> every answer right, nothing read

```

- one release each, out of fourteen
- neither suite is wrong about what it measures
- publish both rows

::: notes
The second is the whole positive case for trajectory assertions — the right
answer for the wrong reason. Part 13 recorded the same shape when a bracket loop
answered 12 of 12 out of a run that did less work than it reported.
:::

## The four false blocks

```
2x tool rename  -> the suite rotted
2x extra step   -> the cap was pinned

```

- give step caps two steps of slack
- lift +0.071 -> +0.214, false ships unchanged
- the operating-point argument, on a cap

::: notes
Two of the four are fixable by setting the cap with stated headroom; the other
two are what the third verdict is for.
:::

# The third verdict

## ship, block, undecided

```
naive     block      11 cases that passed now fail
guarded   undecided  22 assertions can never pass

```

- both block — neither error rate moves
- what changes is which file you open
- `on_undecided` is an argument, not a default

::: notes
`"ship"` makes the gate decorative exactly when it matters, and measured here it
ships three broken releases. `"block"` stops releases for reasons the release
did not cause. `"raise"` puts a person in the loop. Pick one in the repository
rather than in somebody's head.
:::

## The baseline nobody specifies

```
one break, three releases:
  pinned   blocks 3, forgives 0
  rolling  blocks 1, forgives 6

```

- rolling forgives after exactly one block
- so a suite can lose a case a release, forever
- neither is wrong; "the baseline" says neither

::: notes
Rolling is what you want when the eval set is churning and pinned is what you
want when it is not. A plan that says neither has left the decision to whoever
wrote the CI job.
:::

# What to take away

## Six things

```
surface -> coverage -> reach -> gate

```

- measure the tool surface before writing assertions
- three outcomes; a boolean runner cannot say so
- reachability needs no run — it names the right file
- a hard gate over a flaky suite blocks clean releases
- the two suites catch disjoint regressions
- say what happens when the gate cannot decide

::: notes
Part 26 turns these runs into spans and walks a wrong answer to root cause. Part
27 prices the whole thing in production.
:::
