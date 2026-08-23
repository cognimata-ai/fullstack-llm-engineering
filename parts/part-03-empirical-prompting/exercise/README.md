# Exercise 03 — Prove it or drop it

You have a recorded eval: 30 customer-support routing cases, two system prompts,
five repeats each. Three hundred calls, already made, already scored.

One pass over that log shows **73.3% for the old prompt and 93.3% for the new
one**. Twenty points. Somebody is about to put it in a changelog.

Write the arithmetic that decides whether they may.

## What to build

Edit `starter.py`. Nothing calls a model — every function is a log in, a number
out, which is why the grader runs offline in under a second.

| Function | Does |
|---|---|
| `success_rates(outcomes, variant)` | per-case success rate over the repeats |
| `paired_cases(outcomes, baseline, candidate)` | pair the runs case by case, **refuse** anything unpaired |
| `discordant_counts(pairs)` | `(b, c)` — the cases the two prompts disagree about |
| `mcnemar_exact(b, c)` | two-sided exact p-value on those disagreements |
| `bootstrap_delta_ci(pairs, ...)` | percentile interval for the mean per-case delta |
| `cohens_kappa(a, b)` | chance-corrected agreement between two annotators |
| `power_at(n_cases, ...)` | how often an eval this size would notice a real gain |

`fixtures.py` holds the logs and the two record types. You do not edit it.

## Six mistakes the grader is looking for

Each has a test named after it. If you are stuck, read the test name.

**Comparing runs that are not paired.** Two calls errored out of the candidate
run — malformed JSON, a timeout, a rate limit that exhausted the ladder. The
cases they errored on are ones the candidate handles badly, which is *why* it
garbled the output. Score it on the 28 that survived and its mean rate reads
90.0% instead of 86.7%. Three points of improvement, conjured by two missing
rows. `paired_cases` must refuse, not repair: you cannot know how the missing
case would have gone.

**Counting cases instead of disagreements.** McNemar's `n` is `b + c`, the
number of times the two prompts *disagreed* — never the number of cases. Cases
both prompts get right carry no information about which is better. An
implementation that reaches for `len(pairs)` will call almost anything
significant, and one test adds forty always-correct cases specifically to catch
it.

**Bootstrapping the wrong unit.** Resample **cases**, carrying each case's two
rates together. The prompts saw the same messages, so the case is what would
have differed had you drawn another eval set. Resampling the 300 individual
calls independently across the two arms breaks the pairing and answers a
question about two unrelated experiments.

**Collapsing a case to one bit too early.** A case is a *rate* over its repeats,
not a boolean. Majority vote has its place — that is what `discordant_counts`
does — but the per-case rate is the only record of run-to-run variance the eval
contains, and the interval needs it.

**Reading raw agreement as label quality.** Two reviewers agreeing 88% of the
time sounds like solid ground truth. When both answer "acceptable" nine times in
ten, most of that agreement is arithmetic; kappa lands near 0.27. Bad labels put
a ceiling on every number measured against them, and no test downstream lifts
it.

**Reaching for the global RNG.** `random.seed()` outside your function must not
change your answer. Take a `seed` and build your own `random.Random`.

## The order the numbers come in

```
outcomes -> paired_cases  (refuses unpaired input)
         -> discordant_counts -> mcnemar_exact  ->  p-value
         -> bootstrap_delta_ci                  ->  interval
```

A claim needs both. A p-value under 0.05 with an interval that reaches below
zero is a contradiction worth investigating, not a result worth shipping — which
is why `report()` demands both before it will say `ESTABLISHED`.

## Run it

```bash
make grade PART=part-03-empirical-prompting
```

Then see the whole protocol on the same log, plus the power table and the error
analysis:

```bash
uv run python parts/part-03-empirical-prompting/worked_example.py
```

## Done when

The grader passes, and you can answer this without running anything: *the
candidate prompt genuinely fixes 15% of cases and breaks 5% of them. Roughly how
often does a 30-case eval notice?*

If your answer is anything above one in five, run `power_at` and read the number
again.
