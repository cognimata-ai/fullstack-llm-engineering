# Part 27 — Cost and latency engineering

## The complaint, and why it is not quite right

The table of contents for this curriculum says Part 27 is the topic where the
audited pool is thinnest relative to the promise, and it makes a specific
charge: not one of the forty-one repositories reads
`cache_creation_input_tokens` or `cache_read_input_tokens` off a real response.
Every course has a section on prompt caching. None of them measures one.

That charge is true. It is also not quite the right complaint, and finding out
why is most of this part.

Suppose you read the field. It comes back zero. What have you learned? You have
learned that the cache did not read. You have not learned **which** of four
separately-fixable things went wrong, and two of the four are indistinguishable
on the wire no matter how carefully you log:

- **You never asked.** No `cache_control` marker anywhere in the request.
- **You asked and it was ignored.** The prefix is below the model's
  `cache_min_tokens` — 512 tokens on Opus 5, 1024 on Sonnet 5, 4096 on Haiku
  4.5. Below the floor the marker is dropped with no error, no warning and no
  field to say so.
- **You asked, it was honoured, and the key moved.** A byte changed somewhere in
  the prefix, so every request writes a fresh entry and reads none of them.
- **The entry expired.** It lives for a TTL after it is last touched, and the
  next request arrived later than that.

A zero in `cache_read_input_tokens` is consistent with all four.
`cache_creation_input_tokens` splits them one way — non-zero means the marker
was honoured — and then stops. It cannot tell a moved prefix from an expired
entry, because a usage record carries no timing at all. And on a *single*
response it cannot tell either of those from a perfectly healthy cold start,
because the first request of any session also writes and reads nothing.

Four causes. One bit of evidence. The wire halves the search space and stops.

So the instrument has to run the other way round, and that is what
`fsllm.spend.diagnose` is. All four questions are decidable **before** you send
anything, from things you already hold: the policy you passed, the token count
you measured, the model's own published floor, and the clock. No network, no
key, no money. `fsllm.agent.price_loop` has carried a note since Part 13 saying
its numbers are *"the ceiling on what caching can do for a loop"*; this is what
turns that ceiling into a number. It reads like this:

```python
zero = diagnose(model=name, prefix_tokens=611, policy=policy)
zero.causes  # ('below-floor',) on Haiku, () on Opus 5
```

The other half of this part is the clock, and it has the same shape. Every
service-level objective in the pool is written in percentiles and every piece of
monitoring code reports a mean — and the percentile people reach for instead is
usually not measurable on the sample they have, with nothing to tell them.

Two modules, and nothing in either reaches a network, a clock or a model:
`fsllm.spend` takes the bytes and the rate card, `fsllm.latency` takes the
durations. Direction is one-way, from spend to latency and never the reverse.

## Four causes, and what each one costs

The cost column is where the four stop being a taxonomy and start being a
decision. Two of them are free — the marker was never honoured, nothing was
written, so nothing was overcharged and you simply do not save. The other two
are the expensive ones, and they are the only ones that look like they are
working: a fresh write at 1.25x on every request, read back never.

| Cause | Costs | Symptom |
|---|---|---|
| no-marker | 1.00x | none |
| below-floor | 1.00x | none |
| prefix-drift | 1.25x | none |
| expired | 1.25x | none |

Part 13 priced an unstable prefix over one measured trajectory at 1.24x of no
cache at all; the difference is the first call, which a long enough run
amortises away. On the workload this part ships the same failure reads 1.16x,
because not every prompt is prefix. Either way the direction is the point:
**caching a moving prefix costs more than switching caching off**, and no error
is raised at any point.

The fourth cause is the one that is not a bug in your configuration at all.
Whether an entry has expired is a property of your **traffic**, not your prompt,
and it is the cause routing creates. Come back to it in a moment.

## Where the prefix moved

The audited chapter on prompt assembly describes the right instrument and does
not build it. Log a fingerprint of the rendered prefix on every request, it
says, and watch the value across turns — and then, as a *"cheap upgrade"*, log
one per layer alongside it, so that *"the cache broke somewhere"* becomes
*"someone edited a tool description"* in one log line. It is four lines. Nobody
in the pool writes them.

`fsllm.spend` renders the prefix in a pinned order — identity, tools, context,
memory — and `fingerprints` returns one hash per layer plus one for the whole
thing. `localise` walks a session and names the layer that moved.

Part 27 ships a twelve-turn session with four planted events, each in a
different layer, each a real failure somebody has shipped:

- **Turn 2** — the two context files are read in the other order.
- **Turn 4** — a background memory write reaches the running prompt.
- **Turn 7** — a deploy edits one tool description.
- **Turn 10** — somebody adds the current time to the identity block.

Run `localise` over it and it names all four. Two things fall out that reading
the code would not have told you.

The first is that **four of the seven drifted turns change the prefix length by
exactly zero characters**. The context reorder is the obvious one: two files
swapped, same bytes, different order, identical length. The other three are the
timestamp on its second, third and fourth turns, because `14:31` and `14:32` are
the same width. A size check passes every one of them. A diff of the whole
prefix sees a reordering it cannot interpret. Only the per-layer fingerprint
says *context*.

The second is about which failure matters. Three of the four events cost one
cold request each — annoying, self-healing, invisible in a monthly bill. The
timestamp costs one on **every turn from the moment it lands**, forever, and it
is the only one of the four that shows up as money rather than as a blip.

## What caching is worth, and what breaking it costs

The workload is 135 calls derived from forty-one real turns: Part 11's
thirty-three hand-labelled answers with their real assembled contexts, plus
Part 09's chatter and edge probes, driven through the five purposes a chat
product actually calls a model for. Every token count comes from a real prompt.

The same run, priced three ways on Opus 5:

| Arm | Cost | Read share | vs no cache |
|---|---|---|---|
| no cache | $0.6295 | 0% | 1.00x |
| stable prefix | $0.2619 | 70% | 0.42x |
| moving prefix | $0.7327 | 0% | 1.16x |

The third row is the one with no symptom. Every request succeeds. The markers
are exactly where the documentation says to put them. The only thing that
changed is a hit rate nobody is looking at, and the bill went up by a sixth
against the arm that does not cache at all.

## Routing against caching

The audited chapter's headline advice is a routing cascade: pick a profile per
task, send the easy work to a cheap model, escalate only when a quality check
fails. Its own worst-case failure is stated one section later — rotating the
model destroys the prompt cache — and the two are never priced together.

They pull against each other by two independent mechanisms, and both are
arithmetic.

**The floor.** This workload's prefix is 611 tokens. That clears Opus 5's
512-token minimum and sits below Sonnet 5's 1024 and Haiku 4.5's 4096. So the
prefix caches on the expensive model and, silently, on neither of the cheap
ones. **The cheapest model in the published table has the highest cache floor**,
and nothing in the response says that your marker was dropped.

Measure it on the same workload, with the same routing, and the answer depends
entirely on whether the expensive tier's cache was working in the first place:

| Priced | Routing against all-deep |
|---|---|
| at list price | 0.495x |
| against a working cache | 0.858x |

Routing the easy work to cheaper tiers halves the bill at list price and saves a
seventh of it against a cache. Two thirds of the saving went into cache misses
on the work you moved, because you moved it off the only model whose floor the
prefix clears.

The realised hit rate falls with it. Compute what the routed arm *could* have
cached, ignoring floors and TTLs — Part 22's possible-against-realised
distinction, at a new boundary — and the possible read share is 69.1% while the
realised one is 16.8%. Every point of that gap is the floor.

**The TTL.** The second mechanism has nothing to do with the floor and would
bite even if every tier's floor were zero. A cache entry is keyed on the prefix
bytes **and the model**, so each tier owns its own and they do not evict each
other; and it lives for a TTL after it is last touched. Split traffic across
three tiers and each tier's arrival rate divides by its share. Past the point
where the mean gap exceeds the TTL, a tier writes a fresh entry every single
time and reads none of them.

`break_even_share` computes the line, and the surprising thing about it is that
**it does not contain a rate**. How cheap the tier is has nothing to do with it.

| Calls per hour | A tier needs |
|---|---|
| 720 | at least 2% |
| 120 | at least 10% |
| 24 | at least 50% |
| 12 | any share fails |

At a five-minute TTL a service doing twelve calls an hour cannot keep any tier
warm, however cheap that tier is. Routing is a technique for busy services.

**And the router is a cost.** A cascade that asks a small model which model to
use pays for that question on every request and saves only on the share it
successfully routes down. On this workload the classifier runs 135 times for
$0.0324, which is 12.6% of that arm's own bill — and it **gives back 87% of the
saving** the same routing achieves for free when the decision is a lookup on the
call's purpose. This is Part 19's `break_even` in a second costume: a loop that
decides is cheaper than a loop that does not, exactly when deciding is rarely
needed.

## The biggest lever is not calling the model

The audited chapter is right about this and it is the part nobody prices: for a
query with a deterministic answer, the right model is no model. Its table runs
to eleven rows — file search is `ripgrep`, parsing is a parser, arithmetic is
arithmetic.

The question a table cannot answer is *which of your purposes that is true for*.
So Part 27's workload carries a column that is **measured**, not declared: every
purpose has a real non-model implementation already in this repository, the
generator runs it against the labels, and the column records whether it got that
call right.

- **title**, from the first six content words: right 5 of 5.
- **classify**, Part 09's `query_bearing`: right 39 of 41.
- **grade**, Part 11's `SubstringJudge`: right 16 of 33.
- **answer**, Part 09's `ExtractiveReader`: right 13 of 33.
- **summarise**, first sentence of each turn: right 1 of 6.
- **rewrite**: there is no deterministic stand-in at all.

Two of the six need no model, and they are 46 of the 135 calls. Skipping them
costs 1.5 points of accuracy and 8% of the bill.

The third line is the interesting one. A lexical grader looks entirely
plausible, costs nothing, and is right on 16 of 33 — which Part 11 measured
independently at kappa +0.115, *exactly* the majority baseline. Shipping it
would be free and would quietly stop the product knowing anything about its own
quality. The don't-call-the-model rule is right; deciding where it applies is a
measurement.

And before any of that, look at where the money actually is. On the all-deep
arm, `answer` is 43% of the bill and **`grade` is 37.5%** — the judge costs
almost as much as answering. A product spending more than a third of its budget
on an instrument nobody has scored is a product with a cheaper problem than
model selection.

## Latency is a distribution, not a number

The reference monitoring module for this part is four lines of SQL ending
`AVG(response_time)`. The reference chapter's latency budgets are written as
*"under two seconds to first token, under ten seconds total"*. Those are not the
same statistic and they are not even about the same clock.

`fsllm.latency` reports the quantiles an objective is written in, with the mean
beside them and never instead. Four things fall out that the pool does not say.

**A p95 needs twenty observations.** Under the nearest-rank definition every
objective is written in, the p95 of *n* observations is the `ceil(0.95n)`-th
smallest — and for every sample smaller than twenty that index *is* the sample size. The "p95" is the maximum.
It equals the p99, it equals the maximum, and it moves with a single run.
`smallest_n` returns the floor: twenty for a p95, a hundred for a p99, ten for a
p90. It does not move with how fast the service is and no care in the harness
lowers it. This is Part 24's six-discordant-items floor, for the clock, and it
is two lines:

```python
smallest_n(0.95)  # 20
smallest_n(0.99)  # 100
```

**The estimator is part of the measurement.** Of the nine textbook definitions,
nearest rank is the only one that returns an observation that really happened;
the linear interpolation that `numpy.percentile` and `statistics.quantiles`
default to can return a latency nothing ever took. On the 297-sample recording
this part ships, the five estimators agree to within 0.4% — and on the first
eight attempts of the same sample they span 20% of the value. The disagreement
is bounded by the gap between two adjacent order statistics, so it is large
exactly where the tail is sparse, which is exactly where somebody is quoting a
percentile over a handful of runs.

**Percentiles do not average.** Two shards of one service — the same retrieval
pipeline at depth five and depth twenty — produce two p95s, and a dashboard that
aggregates pre-computed percentiles shows their mean. That number is not the p95
of the traffic. On this recording it is out by 6.7% at p95 and 11.2% at p99, and
it sits on the low side, which is the flattering side. Weighting by observation
count does not rescue it. Averaging is exact only when the shards are identical.

**A success-only table has its tail cut off by construction.** A row is written
when a request returns. A request that timed out does not return, so it is not a
row, so it is not in the percentile — and it is the slowest thing that happened.
The interpreter sample this part ships runs two hundred programs under an
operation budget, of which twenty overrun it; the overruns are real, they are
measured with the same clock, and they are slower than every completed run.

| Reported | Successes only | Every attempt |
|---|---|---|
| p95 | 45.05 ms | 218.6 ms |
| p99 | 61.26 ms | 236.4 ms |
| mean | 31.95 ms | 51.96 ms |

Dropping a tenth of the attempts divided the reported p95 by **4.9**. The
correction needs no modelling at all: a request abandoned at the deadline really
did occupy the deadline, so its duration is a measurement rather than an
estimate. Notice too that the mean moved by a factor of 1.6 while the p95 moved
by 4.9 — censoring damages the statistic you were told to use far more than the
one you were told not to.

The recorded samples are sub-millisecond, because they are BM25 retrieval and an
extractive reader over a corpus of a hundred and thirty-eight chunks on one
machine. They are real durations of real work, named and dated; the instruments
are what transfers, not the numbers.

## Which clock a prompt cache moves

A model call is three things: a queue, one batched **prefill** pass over the
prompt, and one sequential **decode** pass per output token. Prefill is a matrix
multiply over the whole prompt at once; decode is memory-bound and runs one
token at a time. On any transformer serving stack the first rate is somewhere
between ten and several hundred times the second.

A prompt cache skips the prefill computation for the cached prefix. It changes
**nothing** about decode, because the reply still has to be generated a token at
a time. So the entire wall-clock saving lands in time to first token — always,
by construction — and what is left of it in the total depends on how long the
reply is.

On a 1,211-token prompt with 90% of it cached, at a typical profile:

| Output | TTFT saved | Total saved |
|---|---|---|
| 10 tokens | 50.2% | 31.1% |
| 100 tokens | 50.2% | 7.0% |
| 1000 tokens | 50.2% | 0.8% |

The money moved identically in every row. The clock did not. And the faster the
prefill, the *less* a cache moves the total: on an aggressive serving profile
the queue is most of what remains, and a cache cannot touch a queue.

`break_even_output` turns that into the number a product owner actually asks
for, which is a length rather than a percentage: above 148 output tokens on the
typical profile, the cache is still halving the bill and is no longer visible on
the clock at all. Quote the money and the clock separately, and say which clock.

Which brings the last instrument, and it is a subtraction. `absent` asks which
of the eight durations a latency investigation wants are recoverable from the
records this repository already produces. `Completion.latency_s` is a total.
`ToolResult.elapsed_s` is a tool. Everything else — queue, prefill, decode,
retry wait, server time, and **time to first token** — is not hidden, it is
absent. There is no field for it here and none in the forty-one repositories the
curriculum audits. It is the number that decides whether a chat feels fast, and
it is the one nobody records.

## The one measurement in the pool

`jamwithai/production-agentic-rag-course` week 6 is the single notebook in the
audited pool that actually times a cache. Its README is unambiguous: *"150-400x
faster (~100ms vs 15-20s)"*, in a benchmark table, with a **Cache Miss** row at
fifteen to twenty seconds.

Its own committed outputs say the first query took 0.24 seconds and the second
took 0.131. Its own summary line prints *"Speed Improvement: 2x faster"*, and the branch
it guards behind a fiftyfold threshold never fires.

`audit_claim` runs two checks and the second is the one that matters. The first
says the improvement was smaller than advertised, by a factor of eighty-two. The
second reads the *baseline* against the same document's own expectation for an
uncached run: 0.24 seconds where fifteen were predicted, sixty-two times faster
than a cold run is supposed to be. The baseline was already warm. The
measurement compares one warm path against another warm path, and the number it
produces is noise with a headline attached.

It is also one sample per arm, which resolves nothing at all — the floor above
says twenty, at any *n*.

None of this is a criticism of caching, and none of it required a key. It is a
criticism of measuring a cache by running one query twice. There is a second
lesson underneath it: the thing that notebook measures is a **response** cache,
which stores whole answers under an exact-match key and skips the model call
entirely. The chapter three folders away is about the **prompt** cache, where
the call still happens and only the prefix is discounted. Both are called "the
cache" in the same course. They share no arithmetic, no failure modes and no
risk profile — a response cache can serve a stale answer and a prompt cache
cannot — and `fsllm.spend.KINDS` names them apart for that reason.

## What to carry out of this part

1. **A hit rate of zero has four causes and one bit of evidence.** Diagnose
   before you pay. The floor, the bytes and the clock are all yours already, and
   the response you would spend money on cannot separate two of the four.
2. **Two of the four cost more than not caching at all**, with no error and no
   symptom but a number nobody is watching.
3. **The cheapest model has the highest cache floor.** Routing for cost moves
   work off the tier that was caching, and on this workload that eats two thirds
   of what routing buys.
4. **A tier below a share of traffic cannot stay warm**, whatever it costs. The
   line contains no rate.
5. **A router that asks a model is a cost.** Here it gave back 87% of the saving
   that the same decision makes for free.
6. **The biggest lever is not calling the model at all** — and which purposes
   that is true for is a measurement, not a table. Two of six here; one of the
   other four has a plausible stand-in that is right less than half the time.
7. **A p95 needs twenty samples, percentiles do not average, and a success-only
   table deletes its own tail** — here by a factor of 4.9.
8. **A prompt cache moves time to first token and almost nothing else.** Quote
   the money and the clock separately, and say which clock you mean.
