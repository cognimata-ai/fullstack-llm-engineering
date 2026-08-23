---
title: "Prompting as an empirical discipline"
subtitle: "Part 03 · Stage 1 — Talking to models"
author: "Cognimata · Fullstack LLM Engineering"
---

# The twenty-point improvement

Here is a thing that happens every week, in every company that has shipped
anything with a language model in it.

Someone builds a classifier — a router, say, that reads a customer's message and
picks the department it belongs to. The first prompt is minimal: the department
names, a request for JSON. They run it over thirty test cases and get 73%.

They read the failures. The pattern is obvious: *refund status* keeps going to
RETURNS when it belongs in BILLING, *password reset* keeps going to ACCOUNT
MANAGEMENT when it belongs in TECHNICAL SUPPORT. So they write a better prompt —
one-line descriptions per department, three explicit disambiguation rules. They
run it over the same thirty cases and get 93%.

Twenty points. It goes in the changelog. The prompt ships.

Everything in that story is competent except the last two sentences, and this
part is about why. The measurement was made once, on thirty cases, against a
model that does not return the same answer twice. Run it again and you might get
90%, or 83%. Run the *old* prompt again and you might get 80%. The difference
between the two prompts is real or it is not, and one pass over thirty cases
cannot tell you which — not because the arithmetic is hard, but because nobody
does it.

Part 02 ended on a promise: *report an eval result over repeats, and Part 03
makes this precise.* This is that. Ten hours, no GPU, and — for once — the free
path is the better one, because the thing you are learning to measure is
variance, and a local model gives you plenty for nothing.

## What a prompt is made of

The technique layer first, briefly, because it is the half that every course
covers and the half that matters least.

A prompt has parts, and they are not interchangeable.

**The system prompt** carries the role, the constraints and the output contract.
It is stable across requests, which makes it the natural cache prefix (Part 05)
and the natural unit of versioning (this part's capstone). Put the durable
instructions here and the per-request material in the user turn — mixing them
means the cache never hits and the diff between two versions is unreadable.

**Delimiters** matter more than they should. A model that has to guess where
your document ends and your instruction begins will sometimes guess wrong, and
"sometimes" is the operative word: the failure is intermittent, so it survives
your testing. Fence retrieved text, user-supplied text and examples explicitly.
This is also the first line of defence against prompt injection, which Part 19
takes seriously.

**Few-shot examples** teach format far better than they teach judgement. Two or
three examples will pin an output shape almost perfectly. They will not teach a
model a policy it does not already have, and a badly chosen example set teaches
its own distribution: if all four of your examples route to BILLING, expect more
BILLING. When you need a guaranteed shape, a schema beats examples — Part 04.

**Chain of thought is no longer something you ask for.** "Think step by step"
was load-bearing on models that did not reason by default. On current Claude
models, thinking is a first-class request parameter with its own budget and its
own billing, controlled by `output_config.effort`, and on Opus 5 it is on unless
you turn it off. Asking a thinking model to think step by step in the prompt
gets you two reasoning passes, one of which you are paying for twice. Set the
effort level instead.

That is most of it. The techniques are not hard and they are well documented
everywhere. What is hard — and what almost nothing in the public literature
does — is knowing whether the change you just made helped.

## The eval is the artifact

The prompt is not the thing you are building. The prompt is disposable; you will
rewrite it a dozen times, and the twelfth version will be better than the first
in ways you could not have predicted. What has to survive is the instrument that
tells you which version is better.

So the eval set is the artifact, and it should be built like one.

**Freeze it before you tune.** An eval you edit while tuning is not measuring
your prompt any more; it is measuring the agreement between your prompt and your
current opinion about what the prompt should do. If a case turns out to be
mislabelled, fix it — and then re-run every prior version against the corrected
set, because the old numbers are now incomparable.

**Cover the four kinds of case.** Clear cases, where any competent prompt
succeeds and which exist to catch catastrophic regressions. Ambiguous cases,
where two labels are defensible and which is where all the interesting movement
is. Adversarial cases, where the surface features point at the wrong answer —
*"Your prices are ridiculous!"* is a PRODUCT INQUIRY that reads like an
ESCALATION. And negative cases, where the right answer is to refuse or defer.

An eval of only clear cases saturates at 95% and stops being informative on day
two. An eval of only hard cases has so much label noise that nothing is ever
significant. You want both, and you want to know the mix, because a 5-point
improvement concentrated entirely in the clear cases is a different result from
5 points spread across the ambiguous ones.

**Hold some of it back.** If you tune against every case you have, you have
fitted the prompt to the eval, and the number it reports is no longer a
prediction about anything. Split it — two thirds to tune against, one third
untouched until you think you are finished. The held-out number is the one you
are allowed to quote.

## Is the ground truth real?

Before any statistics: someone decided what the right answer was for each case.
Was that decision reproducible?

Take two people, give them the same hundred borderline routings, ask each
whether the label is acceptable. Suppose they agree 88 times. That sounds like
solid ground.

It is not, and the reason is that both of them said "acceptable" about nine
times in ten. Two annotators with that habit will agree by accident most of the
time — you can compute how often from their marginal rates alone, and here it is
83.6%. Their 88% is barely above the floor.

**Cohen's kappa** is that subtraction:

$$\kappa = \frac{p_o - p_e}{1 - p_e}$$

where $p_o$ is the observed agreement and $p_e$ is the agreement two annotators
with those label frequencies would reach by chance. For the pair above, kappa is
**0.27**. Conventionally, below 0.4 is poor to fair; 0.6 to 0.8 is substantial.
Twenty-seven hundredths is not ground truth. It is two people guessing in
roughly the same direction.

This matters more than any test downstream of it, because label noise puts a
hard ceiling on measured accuracy. If your annotators only agree at κ = 0.27, no
prompt can score above the noise, and every improvement you measure is partly an
improvement at predicting one particular annotator's mood. Fix the labels — write
a rubric, adjudicate the disagreements, re-label — before you tune anything.

The single-sentence version, and the one worth remembering: *raw agreement is
not agreement.* Across all forty-one repositories this curriculum audits,
"kappa" and "inter-annotator" appear only as passing mentions, and not one has a
worked example. That is why this one is written from scratch.

## Run it more than once

Now the variance.

Part 02 established that `temperature=0` on a hosted model is low variance, not
no variance: floating-point addition is not associative, batch composition
decides the reduction order, and a last-bit difference flips the argmax on a
near-tie. The source this part adapts sets `temperature=0.1` and scores one run.
On current Claude models you cannot set temperature at all, so there is no dial
that makes the problem go away.

So run each case *n* times and record each outcome separately. Not the average —
each outcome. A case is then a **success rate**, not a boolean, and the
difference between a case at 5/5 and a case at 3/5 is exactly the information a
single pass throws away.

Here is the router log from this part's data directory: thirty cases, two
prompts, five repeats each. Three hundred calls, viewed three ways.

| View | `sp-001` | `sp-002` | Delta | *p* |
|---|---|---|---|---|
| One pass | 73.3% | 93.3% | +20.0 | 0.109 |
| Majority of five | 80.0% | 83.3% | +3.3 | 1.000 |
| Mean per-case rate | 77.3% | 86.7% | +9.3 | interval spans zero |

Same three hundred calls. The first row is the changelog entry. The third row is
what happened. The next two sections derive the p-values and the interval.

Fourteen of the thirty cases changed their answer between repeats. Not exotic
cases — TC002 (*"tracking says delivered but I never got it"*), TC013 (*"I want
to cancel my subscription"*), TC015 (*"the promo code isn't working"*). Ordinary
support messages sitting near a boundary, where the model is genuinely unsure
and the sampler decides. On any given run, some of them land your way.

## Is the difference real?

The two prompts saw the same thirty messages. That makes this a **paired**
comparison, and paired comparisons have their own test — one that is both
simpler and much more honest than comparing two accuracy figures.

Split the cases four ways:

|  | `sp-002` right | `sp-002` wrong |
|---|---|---|
| **`sp-001` right** | *a* — both | *b* — only the baseline |
| **`sp-001` wrong** | *c* — only the candidate | *d* — both |

The cases in *a* and *d* tell you nothing about which prompt is better. Both got
them right; both got them wrong. Every scrap of evidence about the difference
lives in *b* and *c*, and the only question is whether the split between them is
more lopsided than a coin would produce.

That is **McNemar's test**. Under the null hypothesis the candidate is neither
better nor worse, so each disagreement is a fair coin flip, and the count
falling each way is Binomial(*b* + *c*, 0.5). The two-sided exact p-value is
twice the smaller tail.

Now the number that should change how you read every eval you have ever seen.
The single pass gave *b* = 2 and *c* = 8:

```python
# the single pass gave b=2 and c=8, so n = 10 disagreements
tail = comb(10, 0) + comb(10, 1) + comb(10, 2)  # 1 + 10 + 45
p_value = 2 * tail / 2**10  # 112 / 1024 = 0.109
```

Twenty points of headline improvement, and it does not clear 0.05. Not
marginally — it is more than twice the threshold. Eight-to-two looks decisive
until you notice that eight-to-two is what a fair coin gives you about one time
in nine.

And over five repeats, with the flakiness averaged out, *b* = 3 and *c* = 4. The
p-value is **1.000**. There is nothing there at all.

One trap worth naming because it is the difference between a right answer and a
confident wrong one: *n* is the number of **disagreements**, not the number of
cases. Reach for `len(cases)` — thirty instead of ten — and the same split
returns a p-value orders of magnitude smaller, and you will publish it. The
grader for this part adds forty cases that both prompts always get right,
specifically to catch that.

## The interval, and what it resamples

A p-value answers one question: *could chance have produced this?* It does not
tell you how big the effect is, and "not significant" is not the same as "no
difference". For the size you want an interval.

The mean per-case delta here is +9.3 points. To put an interval around it,
**bootstrap**: draw thirty cases with replacement from your thirty, recompute the
mean delta, do that ten thousand times, and read off the 2.5th and 97.5th
percentiles. That gives **[−5.3, +25.3]**.

Read that interval carefully, because it is the honest summary of this entire
eval. The candidate prompt might be twenty-five points better. It might be five
points *worse*. Thirty cases cannot distinguish those, and any sentence that
picks one of them is fiction.

The implementation detail that decides whether the interval means anything:
**resample the case, not the observation.** Each draw takes one case and carries
*both* of its rates — baseline and candidate — together. That is what preserves
the pairing. The two prompts saw the same messages, so the thing that would have
been different had you built a different eval set is *which messages you chose*,
and the case is therefore the unit that varies.

Resample the three hundred individual calls instead — a hundred and fifty from
one arm, a hundred and fifty from the other, shuffled independently — and you
have modelled two unrelated experiments that happened to use the same task. The
pairing is gone, and with it most of the precision the paired design bought you.
Nothing errors. The interval is simply the wrong width.

## How many cases would have been enough?

This is the constructive question, and it has a computable answer that almost
nobody computes before commissioning the labelling.

Simulate. Suppose the candidate genuinely fixes some fraction of cases and
breaks some smaller fraction. Draw an eval of *n* cases under those
probabilities, run McNemar on it, and see whether it clears 0.05. Do that a few
thousand times and the fraction that clear is the test's **power**: how often an
eval that size would notice an effect that is really there.

Three candidates: one that fixes 15% of cases and breaks 5% (net **+10 points**),
one that fixes 8% and breaks 2% (net **+6**), and one that fixes and breaks 10%
each (**no real effect**).

| True effect | n=30 | n=50 | n=100 | n=200 | n=400 |
|---|---|---|---|---|---|
| +10 points | 10% | 25% | 57% | 88% | 99% |
| +6 points | 2% | 9% | 35% | 74% | 96% |
| No effect | 1% | 2% | 2% | 3% | 3% |

Read the first row again. A prompt change that genuinely improves ten percent of
your traffic, evaluated on thirty cases, is detected **one time in ten**. Nine
times out of ten the eval reports nothing and you conclude the change did not
help — and then you keep the change anyway, because the accuracy number went up,
because of course it did, on some of those nine runs.

The bottom row is the false-positive rate, and it is under 0.05 rather than on
it. The exact test is conservative by construction: with a discrete statistic
you cannot always hit the threshold exactly, so it errs toward not claiming
things. That is the right direction for the error to run.

Practical reading of the table: **thirty cases is a smoke test, not an eval.**
It will catch a change that breaks everything. It will not adjudicate between
two reasonable prompts. If you want to detect improvements in the five-to-ten
point range — which is the range real prompt work lives in — budget for two
hundred cases and be pleased if you get away with a hundred.

## Four more ways to fool yourself

**Trying eight prompts and reporting the winner.** If you generate eight
variants and pick the one with the highest score, you have selected on noise,
and the winner's advantage is inflated by exactly the amount of noise you
selected for. This is the winner's curse, and it is why the eight-variant sweep
that produced your best number needs its winner re-measured on held-out cases
before you believe the number. Alternatively, adjust the threshold for the
number of comparisons — a Bonferroni correction divides α by the number of
variants, so eight prompts need p < 0.00625 each — but re-measuring on a holdout
is cheaper to explain and harder to get wrong.

**Contamination.** Your eval cases came from somewhere. If they came from a
public dataset, a blog post, or a GitHub repository — and the routing set in
this part came from exactly that — then they may be in the model's pretraining
data, and a model that has seen the answer key is not being evaluated. This is
not hypothetical for benchmark suites, and it is the reason a good eval set
contains cases from your own traffic that have never been published. The
strongest evidence that you have this problem is a model doing conspicuously
better on the public half of your set than on the private half. Check for it.

**Reporting the tuning number.** The score on the cases you tuned against is a
description of how well you tuned, not a prediction of how the prompt will do on
traffic. Quote the holdout number. If you have looked at the holdout more than
twice, it is no longer a holdout.

**Comparing runs that are not paired.** This is the subtle one, and it is a
plumbing failure rather than a statistical one. Calls fail — malformed JSON, a
timeout, a rate limit that exhausts the retry ladder. If the failed case simply
drops out of one run, the two runs no longer cover the same cases, and since
failures cluster on hard inputs, dropping them raises the accuracy of whichever
run failed more. In this part's fixtures, two dropped rows take the candidate
from 86.7% to 90.0% for free. Refuse the comparison rather than repairing it;
you cannot know how the missing case would have gone.

## What an eval costs

Thirty cases, five repeats, two prompts is three hundred calls. That is not
free, and the arithmetic is worth doing before you start rather than after the
invoice.

Assume 200 input tokens per call — a short system prompt plus a support
message — and 80 output tokens of JSON. The local path is free by construction;
the rest are Anthropic list rates from `fsllm.pricing`.

| Model | 300 calls | 8,000 calls |
|---|---|---|
| any Ollama model | $0.00 | $0.00 |
| `claude-haiku-4-5` | $0.18 | $4.80 |
| `claude-sonnet-5` | $0.54 | $14.40 |
| `claude-opus-5` | $0.90 | $24.00 |

The right-hand column is what this part's own advice costs: 200 cases, ten
repeats, four prompt variants. Twenty-four dollars is nothing against an
engineer's afternoon, which is the point — the reason people run thirty-case
evals is not money, it is that nobody told them thirty was too few.

Three qualifications, because a cost table that is too clean is its own kind of
lie.

**Thinking is billed as output.** On Opus 5 thinking is on by default, and an
adaptive-thinking model doing a classification task can easily emit several
hundred reasoning tokens before the eighty tokens of JSON. Set
`output_config.effort` to `low` for routing work and re-measure; the difference
is a multiple, not a percentage.

**Prompt caching will not save you here.** The obvious optimisation — the system
prompt is identical across all 150 calls of a variant, so cache it — does not
apply. There is a minimum cacheable prefix, it is per model, and this system
prompt of 200 tokens is under every one of them: 512 tokens on Opus 5, 1,024 on
Sonnet 5, 4,096 on Haiku 4.5. Below the floor a `cache_control` marker is
ignored without an error. Part 05 covers when caching does apply, how the
floors differ, and how to verify it happened.

**The Batch API halves it.** An eval is the canonical batch workload: hundreds
of independent requests, no user waiting. Fifty percent off, at the cost of
latency you do not care about.

And on the local path all of this is zero, which is why the exercise for this
part is graded entirely offline, and why the recorded log in `data/` is committed
rather than regenerated. It is synthetic and it says so in its own metadata —
because a chapter that quotes a p-value has to let you re-derive it, and a
recording of a live run is only as reproducible as the provider's weights on the
day it was taken.

## The protocol

Everything above, as a checklist you can actually follow.

1. **Write the eval set before the prompt.** Cover clear, ambiguous, adversarial
   and negative cases. Two hundred if you can; a hundred if you must.
2. **Check the labels.** Two annotators, Cohen's kappa, a rubric if κ < 0.6.
3. **Hold a third of it back.** Do not look at it.
4. **Run each case at least five times.** Record every outcome, not the mean.
5. **Pair the comparison and refuse it if it does not pair.** A case missing
   from one run invalidates the run, not just the case.
6. **McNemar on the disagreements, bootstrap on the cases.** Report both. Report
   the interval even when the p-value is small — especially then.
7. **Say "not established" when it is not established.** The point estimate can
   go in the notes; it does not go in the changelog.
8. **Before you commission the next eval, run the power calculation.** It costs
   nothing and it will usually tell you the eval you were about to build is too
   small.

## What you have at the end

McNemar's exact test, a case-level bootstrap, Cohen's kappa and a simulated
power curve, written from scratch in stdlib Python and verified by sixty
assertions — including the unpaired-comparison trap that turns two dropped rows
into three points of improvement.

A router eval harness with `run_eval(prompt, variant, n_repeats)` that runs on
all three paths and reserves against a budget before its first call, because
three hundred calls is a number worth gating.

And a v0.3 chat product whose system prompt is a **versioned artifact carrying
its own evidence** — where promoting a prompt to default requires a recorded
verdict, and where the verdict is allowed to say *not established*, because most
of the time that is the truth.

The claim this part leaves you with is deliberately unsatisfying: the improved
prompt may well be better, and thirty cases cannot show it. Learning to say that
sentence out loud, in a room where someone wants the twenty-point number, is
most of what makes prompting a discipline rather than an argument.

Next: getting the model to return a shape you can rely on — schemas, tool
definitions, and what to do when the JSON comes back wrong for the third time.
