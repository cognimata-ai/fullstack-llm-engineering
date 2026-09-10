# Capstone v0.14 — the loop is now one of four ways to spend a call

v0.13 turned the pipeline into a loop and gave the model a registry. That was one
pattern. v0.14 builds the other three by hand, puts all of them on one ten-task
benchmark, and prints what each one costs beside what it got right.

```bash
FSLLM_PATH=fake uv run python parts/part-14-agentic-patterns/capstone/app.py --demo
FSLLM_PATH=local uv run python parts/part-14-agentic-patterns/capstone/app.py
```

## What changed

| | v0.13 | v0.14 |
|---|---|---|
| patterns | one loop | six arms, one interface |
| the bill | per run | closed form, before the task |
| tool access | assumed | a column in the ledger |
| a critique | n/a | scored, or refused |
| the plan | n/a | compared with the trace |
| a debate | n/a | and whether it was one |

## The five commands

**`/bench`** runs every arm over ten tasks on a scripted model and prints the two
halves separately, because they are checked by different instruments.

```
the arithmetic-plus-lookup half -- a gold string, and no verifier
    pattern          tools  tasks  passed  calls   tokens
    direct              no      5       0      5      486
    reflect             no      5       0     25     3343
    plan-and-solve      no      5       0     17     2244
    debate              no      5       0     35     4620
    react              yes      5       5     19     2506
```

The `tools` column is the one that decides whether two rows may be compared at
all. Three of these six patterns cannot call a tool, so on a question whose
answer is a number in the catalogue they are not a worse agent — they are not an
agent. Read the cost columns as facts about the patterns and the `passed` column
as a fact about `behaviours.json`, which is authored and says so.

**`/pattern <name> <question>`** runs one pattern live and prints the closed form
beside what the run actually cost:

```
    the closed form said 1..4 calls (1 + len(plan), cap 8);
    the run made 3
    prompt total grows as O(n^2), and the budget is set
    by the model
```

Plan-and-Solve is the only one of the five whose budget line says *the model*.
Its cost is `1 + len(plan)`, and the plan is the output of the first call.

**`/reflect`** runs the same loop over the same candidates four ways:

```
    verifier stop, keep best   4 calls  score 1.00  (converged)
    sentinel stop, keep last   2 calls  score 0.50  (converged)
    no stop, keep last         5 calls  score 0.25  (exhausted)
    no stop, keep best         5 calls  score 1.00  (exhausted)
```

Row three is `hello-agents`' shape with its early exit disabled: five model calls
to return the worst of the three candidates it produced, because it returns
`get_last_execution()` and the loop had already scored them all.

Row two is that loop as shipped. It stopped after two calls because the critic's
rejection — *"I would not say there is no need for improvement here"* — contains
the phrase the loop watches for. `/reflect` then scores that rule against eight
labelled critic replies and reports **both** error rates, because a stop rule is
a classifier, the same as v0.9's retrieval gate and v0.11's judge.

**`/plan`** compares what each run said it would do with what it did:

```
    react   two-docks     0.000  followed the plan, and it was right
    react   kvm-kit       0.500  ignored the plan and was right anyway
    plan…   webcam-gap    1.000  ignored the plan and was wrong
```

Both halves are records this product already keeps. The two off-diagonal
readings are the reason to compute it: a plan followed exactly to a wrong answer
is a **planner** failure that no executor work fixes, and a plan ignored on the
way to a right answer means the planning call — one model call on every request —
bought nothing, which every metric that reads only the answer reports as success.

Plan-and-Solve diverges on all five tasks it planned, because its plan names
tools its executor cannot call. Nothing in the answer says so.

Where a plan named no tool and a run called none, the instrument **abstains**:
that scores a flawless `0.000` and means nothing, so the ledger records `None`.

**`/team`** asks whether the collaboration collaborated:

```
share=False  6 calls -> 'about 195 pounds'
    changed minds: nobody
share=True   6 calls -> 'about 195 pounds'
    r1 pricer   about 195 pounds  <- changed
    changed minds: ['pricer']

without analyst   changed the answer
without sceptic   changed nothing
without pricer    changed nothing
```

With no shared board every participant is handed the identical prompt each round,
so nothing they say can be a response to anything and `changed_minds` is empty
**by construction**. Six calls to produce three claims — which is what every
multi-agent implementation in the audited pool actually is.

And the two instruments fire on different people: the one who changed their mind
is not the one whose vote decides. Contribution measures aggregation rather than
persuasion, so it is a lower bound, which is why both columns are printed.

## The path constant, for the fourth time

`DATA13` was `parents[1] / "data"` in v0.13, which was right there. Copying this
file into Part 14 made the same expression resolve to *this* part's data
directory — which exists, and holds ten benchmark tasks rather than twelve
scenarios. `/loops` would have found no `scenarios.json` and printed a shorter
table with no error.

Every shared fixture path in this file is now named by the part that owns it.
`DATA14` is the only relative one, because it is this part's own.

## What did not change

Retrieval, the graph, the router, the eval set, the judge, the loop. v0.14 adds
patterns *around* the loop and touches nothing underneath it, which is why
`baseline.json` is unchanged and `/regress` still passes against it.

## What is still honest about the limits

`/agent` and `/pattern` on the **fake** path answer without choosing tools,
because the offline provider does not choose them. That is left visible rather
than special-cased — a run that answers a two-lookup question with zero tool
calls is exactly the failure the record exists to expose.

Everything `/bench`, `/reflect`, `/plan` and `/team` report runs on a *scripted*
model. So the cost columns are facts about the patterns and the accuracy column
is a fact about `data/behaviours.json`. A scripted model cannot show that
reflection improves an answer. What it can show is what each pattern costs and
what each pattern does with a verdict once it has one, and those are the findings.
