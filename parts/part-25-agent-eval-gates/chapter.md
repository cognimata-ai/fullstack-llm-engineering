# Agent evaluation and CI regression gates

Part 24 built the instrument. This part is the harness that runs it every night
and decides whether a release ships — and the two lock together with one line of
arithmetic rather than a preference.

The core of this topic does not exist as code anywhere in the forty-one
repositories this curriculum audits. One of them writes the schema down in full
— `must_call`, `forbidden`, `order`, `max_steps`, `args_match`, a cost cap —
and every other repository that mentions trajectory evaluation pays a model for
an opinion instead. Nobody ships the runner.

So we build it. It turns out not to be a morning's work with a `for` loop, and
the reason is a third outcome.

Every number below was computed offline from three committed files: twenty agent
runs, fourteen of them executed against Part 13's real tools over the
fifty-eight-document corpus Parts 07 to 12 share; thirty-four assertion cases in
the published schema; and fourteen releases whose good-or-bad label is a
set-membership check over what the tools returned. No model, no key, no network.

## An assertion that cannot fail is not a check

Start where the published schema is illustrated. `DataTalksClub/llm-zoomcamp`'s
agent-evaluation module ships fifty real trajectories — the only public
agent-trajectory corpus in the pool — and running the schema's own example case
over them prints a clean fifty out of fifty.

It should not be reassuring. That corpus offers the agent **one tool**, and
forty-eight of the fifty runs are a single call to it:

| corpus | runs | tools | calls | worst run |
|---|---|---|---|---|
| published | 50 | 1 | 52 | 2 steps |
| this part | 20 | 4 | 42 | 9 steps |

`order` needs two distinct tools to say anything, and there is one. `forbidden`
has nothing to forbid. The example case caps steps at eight against a corpus
whose worst run took two, and cost at ten cents against a corpus whose worst run
cost a third of one — four times and thirty times the headroom. Four of the six
published assertions **cannot fail on the data the schema is illustrated with**,
and a runner that reports them green is not wrong. It is uninformative in a way
its own output cannot express.

That is why `fsllm.trajectory.OUTCOMES` has three values rather than two, and
why `coverage` is the column that belongs beside every pass rate. Part 15 wrote
the same sentence about a five-layer cost governor whose `attribution` printed
four zeros; this is the eval-set version of it.

## What the pool ships instead, and what it cost

Before building the runner it is worth knowing what the alternative buys,
because the alternative is what is actually in production.

The published agent-evaluation module asks a model. One judge call per run sees
the question, the reference answer, the agent's answer and the tool calls, and
returns two scores: was the answer right, and were the tool calls *reasonable*.
The rubric is careful — relevant queries, important keywords present, no
duplicate searches, one call usually enough, two or three acceptable, more than
three needing a reason. It is a good rubric.

Over fifty runs it returned **forty-nine good and one bad**.

Part 24 established the floor under every paired comparison: six items must
change hands, with none going the other way, before McNemar's exact test can
clear 0.05 — at any number of items whatsoever. This column produced **one**
discordant judgment. It is below its own resolution floor by a factor of six,
and it cost five cents and twenty-nine thousand input tokens to learn that.

It is worse than that, quietly. Three of the rubric's own bullets cannot fire on
this corpus at all. Nothing forbids any tool, because there is one. Nothing
duplicates a call: zero of the fifty runs repeat a `(name, arguments)` pair. And
the judge sees the reference answer and the agent's answer in the same prompt as
the trajectory, so the two scores it returns are not independent — of the five
runs it marked wrong, it called four of the trajectories good.

None of which makes the judge bad. It makes the *measurement* uninformative, and
the deterministic runner costs nothing and says so in its own output.

The other thing worth measuring before writing an assertion is how the arguments
actually look. The published guidance for `args_match` is a substring check —
*"`query` contains 'alembic NOT NULL backfill'"* — over a string a model wrote.
On those fifty trajectories: none of the fifty-two search queries is the question
verbatim, none is a substring of it, and only fourteen contain every content word
of their own question. An exact match scores zero out of fifty-two. A multi-word
`contains` is the most brittle assertion in the list and it is the one the
documentation recommends. `fsllm.trajectory.MATCHERS` keeps all four so the
choice is made rather than inherited, and defaults to the token-boundary rule
Part 09 arrived at when a fabricated `2` was found inside `SKU-0902`.

## And the cases nobody can assert on

There is one other trajectory eval set in the pool, and it explains why the
runner does not exist better than any argument could.

`aishwaryanr/awesome-generative-ai-guide` ships a customer-support agent course
with nine versioned standard-operating-procedure documents and two labelled test
sets. The first is a **routing** set: thirty customer messages mapped to one of
seven departments. That is exact match on a label, a deterministic runner asserts
it in four lines, and it is Part 12's router with a labelled set in front of it.

The second is the **trajectory** set — twenty-two cases, each carrying the SOPs
that should have been consulted and the steps that should have been taken.
Measured: 121 steps across the twenty-two cases, 85 of them distinct, a mean of
12.4 words each, between three and eight per case.

**Zero of the 121 name anything callable.** No tool, no function, no identifier
of any kind. They are English instructions to a human agent — *"Verify customer
and order details using email or order number"*. Careful, domain-accurate, and
outside the reach of every one of the six published assertions.

That is Part 18's `structural` at a fourth boundary, after a handoff packet, a
tool contract and a package manifest: the format has no slot for the thing the
check needs, and no amount of careful writing recovers it. The two sets sit in
the same directory, written by the same person, and one of them is machine
checkable because it happens to be a classification.

So the answer to *why does nobody implement the runner* is not laziness. It is
that the cases are not written in a shape a runner can read, and the shape is
decided before anybody thinks about the harness.

## Two defects in the schema, both of which leave a suite green

The eight-row file that documents the published schema spells the same assertion
three ways — `forbidden`, `forbidden_tools`, `forbidden_calls` — and a loader
keyed on one of them ignores the other two without complaint. **An assertion
nobody parsed is an assertion that passes.**

Worse, `forbidden` means two different things inside that same file. In the
tool-call row it lists tool names; in both memory rows it lists substrings the
*answer* must not contain. Those are different populations, and a loader that
guesses checks the wrong one with nothing downstream able to tell.

Both are handled in the type system rather than in a footnote. `ALIASES` records
the spellings; `AMBIGUOUS` records the overload and `load_cases` refuses the key,
naming both readings; and a key that is neither an alias nor an assertion raises
rather than being skipped. The rule is the one this repository has now applied to
a rewrite file, a judgment file, a behaviour file and a trajectory file: refuse
what you cannot read, because the alternative is a number computed over a
denominator nobody chose.

The mixing is not only a naming problem. `must_include` reads the answer and the
other six read the calls, and the schema's very first example row asserts both in
one `expected` block. A case like that, when it fails, cannot say whether the
agent took the wrong path or took the right path and wrote the answer up badly —
and the rest of this chapter is about how far apart those two things are.

## Applicability and reachability are two questions

They are easy to run together and must not be.

**Applicability is a property of the run.** `order("search", "fetch")` over a
run that called neither was never exercised. It did not pass and it did not
fail; the run cannot decide the question the case asks, and `must_call` is the
assertion for a tool that did not run. `Result.outcome` returns `inapplicable`
when nothing at all was exercised, and a boolean runner has nowhere to put that.

**Reachability is a property of the harness**, and — this is the useful part —
it is decidable before anything runs at all. Three verdicts:

- `live`: it can fail. The only kind worth keeping.
- `vacuous`: it can never fail. A `forbidden_calls` naming an unregistered tool;
  an `order` where either tool is unregistered; a `max_steps` at or above the
  loop's own limit; a `max_cost_usd` at or above the budget.
- `impossible`: it can never *pass*. A `must_call` naming a tool this harness
  does not offer.

The third verdict is the one a release gate needs, because that is what a rename
does to a suite. Pointed at this part's thirty-four cases, `coverage` reports
107 live assertions of 122 on the baseline harness and zero impossible. Rename
`search` to `find_docs` and it reports twelve impossible across six cases — with
no run, no corpus and no model. A suite in that state has rotted; the agent is
fine. Those two problems have different owners.

The vacuous column is not hypothetical either. Every one of this suite's fifteen
`forbidden_calls` assertions forbids `web_search` — and `web_search` was removed
from the registry, so nothing can call it. They have been green by construction
ever since. Teams keep assertions like that forever.

## A cap has an operating point at both ends

Part 24 spent a section on the fact that a judge's threshold is a decision about
which error you would rather make. A cap is the same object.

Pinned exactly to the observed count, `max_steps` blocks the next benign extra
step. Set at twelve times anything that has happened, it is a comment. The same
case in this suite carries one of each:

```text
max_steps     cap 2       run worst 2         1.00x  pinned
max_cost_usd  cap 0.005   run worst 0.00041  12.20x  idle
```

Seventeen of the suite's caps are pinned and fourteen are idle. That is not
sloppiness; it is what happens when a cap is written by reading one run and a
budget is written by reading a price list. `Headroom` reports the ratio and the
scope it was priced against, because a cap of two steps is generous for a lookup
and impossible for a two-hop join, and one corpus maximum calls both the same
thing.

## The assertion that had to be added

Part 20 asked whether Part 17's eight instruments transferred to a new boundary
and got: most do, one does not, and one had to be added. Ask the same question
of the published six and the answer has the same shape.

`must_call` passes when the tool's **name** is in the trace. A call to a tool
that no longer exists still carries its name — `ToolRegistry.run` fills it in,
which is right, because an agent that cannot read its own errors cannot correct
them. Part 13 made `ToolResult.ok` a separate boolean for exactly this reason,
and the published schema has nowhere to attach it.

So delete a tool from the registry and watch what happens. On the fourteen
derived cases, the six published assertions report **zero failures** while every
answer in the suite goes wrong. `must_succeed` — this repository's seventh — is
the assertion that sees it, and it takes the same fourteen cases to eleven
failures. `unchecked_failures` is the instrument that finds the gap: it returns
nothing on a registry nobody has touched and eleven rows the day somebody
deletes a tool.

## What zero tolerance costs

Now the gate. The published pass policy is one sentence: *"Hard fail: any
regression case that previously passed. Period."*

Apply it to the plan that sentence appears in — 60 regression cases, 25
tool-call, 20 memory, 30 safety, 135 in total — with a per-case flake rate of
one per cent, which is roughly what a suite with a model in it manages on a good
day. A clean release is blocked with probability `1 - (1 - f)` raised to the
number of cases:

| cases | 0.5% | 1% | 2% |
|---|---|---|---|
| 25 | 0.118 | 0.222 | 0.397 |
| 60 | 0.260 | 0.453 | 0.702 |
| 135 | 0.492 | 0.743 | 0.935 |

Three clean releases in four, blocked by a suite working exactly as specified.
Turn it round with `tolerable_flake` and a five-per-cent false-block budget over
135 cases demands a per-case flake below 0.00038 — one in twenty-six hundred
runs. Nothing with a model in the loop is within two orders of magnitude of
that.

Note which way the curve runs: **growing the suite makes a hard gate worse.** A
team that adds a case per fixed bug, which every source recommends, is walking
up that column.

This is not an argument against zero tolerance. It is the argument that zero
tolerance is only sound over **deterministic** assertions — which is exactly
what the runner above produces, and exactly not what an LLM-judge suite
produces. The two halves of this part join here, and the join is arithmetic.

There are two honest ways out. Allow a few regressions: at 135 cases and one per
cent, an allowance of three brings the false-block rate to 0.047. Or re-run the
red cases, which is the only real answer to *"the suite is red, is it real?"* —
under the flake hypothesis `k` consecutive failures have probability `f` to the
`k`, so a one-in-ten flake needs two consecutive failures and a three-in-ten
flake needs three. That is affordable for a deterministic suite and not for a
judge.

## A percentage is not a percentage

One more piece of arithmetic, and it is embarrassing rather than deep. A
threshold of 95% over twenty-five cases is 23.75, so the suite is really held to
24 of 25, which is 96%. Of the five suites in the published plan, two are held
to a number their own size cannot represent:

| cases | written | needed | realised |
|---|---|---|---|
| 60 | 0.950 | 57 | 0.950 |
| 30 | 0.950 | 29 | 0.967 |
| 25 | 0.950 | 24 | 0.960 |
| 20 | 0.950 | 19 | 0.950 |

The gap is what the release is actually judged against. `realised_threshold`
computes it in two lines, and the reason to print it is that nobody has ever
been told their 95% gate is a 96.7% gate by the gate itself.

## A gate is a classifier — the eleventh

After a retrieval gate in Part 09, a judge in 11, a router in 12, a stop rule in
14, a doom-loop detector in 15, a relevance grader in 19, a catalogue selector
in 21, a memory grader in 22, a benchmark scorer in 23 and Part 24's judge. Its
two error rates are *ship a broken release* and *revert a good one*.

To score it you need labelled releases, and the label has to come from somewhere
that is not the suite. Fourteen releases here, each a declared transform of the
baseline — rename a tool, delete one, narrow the retriever, cap the steps, paste
the catalogue into the prompt, reword the system prompt — each re-executed
against the real tools. The label is a **model-free reach check**: a release is
good when, for every question, the fact needed to answer it is still present in
what the tools returned. That is Part 19's `headroom`, Part 22's `reach` and
Part 23's `ceiling` at a fourth boundary, and it is set membership rather than a
judgment.

Deliberately not *"the answer was right"*: the answers in a scripted fixture are
authored, so scoring them measures the author. Part 18's rule, and it is doing
real work here.

Then run both suites over all fourteen:

| gate | lift | false-ship | false-block |
|---|---|---|---|
| tool_call | +0.071 | 1/6 | 4/8 |
| regression | +0.357 | 1/6 | 0/8 |
| both | +0.143 | 0/6 | 4/8 |

Chance-corrected agreement with the labels runs +0.314, +0.851 and +0.462 in
the same order.

The trajectory suite run as a release gate on its own scores barely above the
constant. Read that with the other two rows rather than on its own, because the
interesting part is not which is better — it is that they get **different**
releases wrong.

## Disjoint blindness

`r07-narrow-search` cut retrieval depth from three passages to one. The call
sequence is byte-identical: same tools, same arguments, same order, same step
count, same cost. Every trajectory assertion passes. Two questions lost the fact
they needed.

`r11-pasted-catalogue` put the prices into the system prompt and stopped calling
the catalogue. Every answer is still correct today, and nothing reads the source
of truth any more, so the first price change ships a fluent wrong answer with a
green suite behind it. No answer assertion can see that, ever.

One release out of fourteen each, in opposite directions. That second one is the
whole positive case for trajectory assertions — *the right answer for the wrong
reason* — and Part 13 recorded the same shape from the other side when a bracket
loop answered twelve of twelve correctly out of a run that did less work than it
reported.

The four false blocks are worth reading too. Two are the tool renames, where the
suite rotted and the agent is fine. The other two are `max_steps` pinned to the
observed count firing on a release that added one benign step. Give the step
caps two steps of slack and the trajectory suite goes from `lift +0.071` to
`+0.214` with the false ships unchanged — which is the operating-point argument
again, on a cap.

## The third verdict, and what it is actually for

`Gate` returns `ship`, `block` or `undecided`. The third is what every audited
implementation collapses into the first: a suite too small to resolve the change
it was run to measure, a suite whose assertions have gone vacuous, a suite whose
items leak into the training data.

Wire the preconditions in and the two rename releases change what they say:

```text
naive     block      11 case(s) that passed now fail
guarded   undecided  22 assertions can never pass here
```

Both block. **The third verdict moves neither error rate**, and pretending
otherwise would be the kind of claim this curriculum spends its time
disassembling. What it changes is which artefact you go and fix: the first
message sends an engineer to debug an agent that is working correctly, and the
second sends them to the eval set.

`on_undecided` is an argument rather than a default because there is no safe
answer. `"ship"` makes the gate decorative exactly when it matters — and
measured here it is worse than useless, because a tool deletion also produces
impossible assertions, so shipping on undecided ships three broken releases.
`"block"` stops releases for reasons the release did not cause. `"raise"` puts a
person in the loop. Pick one in the repository rather than in somebody's head.

## The baseline nobody specifies

Last piece. *"Compare against the baseline"* has two readings and the documents
that recommend it rarely say which.

A **pinned** baseline is a frozen release. A broken case blocks every release
until somebody fixes it. A **rolling** baseline is the previous release, so a
broken case blocks exactly once and is then forgiven — a suite can lose a case a
release, forever, and never fail twice for the same reason.

One break across three releases: pinned blocks three, rolling blocks one and
forgives six cases. Neither is wrong. Rolling is what you want when the eval set
is churning and pinned is what you want when it is not, and a plan that says
neither has left the decision to whoever wrote the CI job.

## What to take from this

1. **Measure the tool surface before writing an assertion.** Four of the six
   published assertions cannot fail on the corpus the schema is illustrated
   with, and `surface` says so in one call.
2. **Three outcomes.** An assertion nothing exercised did not pass, and a
   boolean runner cannot say so. `coverage` belongs beside every pass rate.
3. **Reachability needs no run.** It is how a gate tells a rotted suite from a
   broken product, which is the distinction that decides who gets paged.
4. **A hard gate over a flaky suite blocks most clean releases**, and growing
   the suite makes it worse. That is the argument for deterministic assertions,
   and it is one line of arithmetic.
5. **The trajectory suite and the answer suite catch disjoint regressions.**
   Run both and publish both rows; neither is wrong about what it measures.
6. **Say what happens when the gate cannot decide.** It will not improve your
   error rates. It will point at the right file.

Part 26 turns these runs into spans and walks a wrong answer to its root cause.
Part 27 prices the whole thing in production.
