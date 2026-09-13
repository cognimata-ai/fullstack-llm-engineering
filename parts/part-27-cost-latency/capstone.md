# Capstone v0.27 — every call is inside a budget, and both clocks are named

**This closes Stage 5 at v4: traced, gated, and inside a budget.**

v0.26 made every wrong answer traceable to the span that caused it. v0.27 asks
the other question a production owner asks — *what is this costing, and does it
feel fast* — and finds that most of it is answerable with no model, no key and
no money at all.

Six new commands. `/warm` is the increment.

```
/spend  /warm  /tier  /skip  /latency  /slo
```

## `/warm` — one zero, four causes

The product has had `CachePolicy` since v0.5 and has been printing a cache line
in its banner ever since. It has never once been able to say **whether the cache
was working**, and neither can the API: `cache_read_input_tokens` comes back
zero for four separately-fixable reasons.

- **no-marker** — you never asked. Costs 1.00x.
- **below-floor** — the prefix is under that model's `cache_min_tokens`, so the
  marker was dropped with no error. Costs 1.00x.
- **prefix-drift** — the bytes moved, so every request writes and none read.
  Costs **1.25x**.
- **expired** — the entry died before the next request. Costs **1.25x**.

The response carries one bit over all four — whether the marker was honoured —
and splits them into two pairs it cannot resolve further. A single response
cannot even separate a broken prefix from a healthy cold start.

`/warm` decides all four **before** the request is sent, from the policy, the
token count, the model's own published floor and the clock. Then it prices the
same run three ways: no cache at $0.6295, a stable prefix at $0.2619, and a
moving one at $0.7327 — **1.16x of not caching at all**, with every request
succeeding and the markers exactly where the documentation says to put them.

## `/spend` — where this product's money actually goes

135 calls over six purposes, and the split neither audited cost record carries:

```
answer     43.0%      classify    7.1%
grade      37.5%      summarise   5.7%
```

The judge `/calibrate` scored at kappa +0.115 costs almost as much as the answer
it is scoring. Six arms are priced beside it, with `earns_its_keep` refusing any
that loses more than two points of accuracy.

The accuracy column is a **fixture** and says so in the table, because nothing
offline knows what a smaller model would have said. The cost columns are
arithmetic. `/skip` is the column that is about this product.

## `/tier` — routing against the cache it was paying for

The same routing is **0.495x at list price and 0.858x against a working cache**.
Two thirds of what routing buys goes into cache misses, by two mechanisms that
are both arithmetic:

**The floor.** This prefix is 611 tokens. It clears Opus 5's 512 and sits below
Sonnet 5's 1024 and Haiku 4.5's 4096. The cheapest model in the published table
has the highest cache floor, so routing for cost moves work off the only tier
that was caching. Possible read share 69.1%, realised 16.8%.

**The TTL.** An entry is per model and dies after a TTL. Split traffic *n* ways
and each tier's arrival rate divides by its share:

```
720 calls/hour: a tier needs   2% of traffic
120 calls/hour: a tier needs  10%
 24 calls/hour: a tier needs  50%
 12 calls/hour: nothing caches at any share
```

There is no rate anywhere in that arithmetic. And a router that asks a model
which model to use runs 135 times for $0.0324 and **gives back 87% of the
saving** the same decision makes for free.

## `/skip` — which purposes need no model, measured

Every purpose has a real non-model implementation already in this repository,
and the column records whether it got each call right:

```
title      5/5      answer     13/33
classify  39/41     summarise   1/6
grade     16/33     rewrite     0/17
```

Two of six need no model — 46 of 135 calls, 8% of the bill for 1.5 points of
accuracy. The third line is the one to look at: a lexical grader costs nothing,
looks entirely plausible, and would quietly stop this product knowing anything
about its own quality.

## `/latency` — the distribution an objective is written in

Five samples taken off a real clock around real work in this repository, on one
named machine.

- **A p95 needs twenty observations.** Below that it *is* the maximum, equal to
  the p99, moving with one run. A p99 needs a hundred. The floor does not move
  with how fast anything is.
- **Five estimators of one quantile** span 20% of its value on eight samples and
  0.4% on 297.
- **Percentiles do not average.** Two shards of one service at two retrieval
  depths: out by 6.7% at p95 and 11.2% at p99, on the flattering side.
- **A success-only table deletes its own tail.** Dropping the tenth of attempts
  that failed divided this product's own p95 by **4.9**.

## `/slo` — which clock a prompt cache moves

A cache removes prefill and cannot make generation faster, so the entire
wall-clock saving lands in time to first token. On a 1,211-token prompt, 90%
cached, at a typical profile: 50.2% off time to first token at every reply
length, and 31.1% / 7.0% / 0.8% off the total at 10 / 100 / 1000 output tokens.
Above 148 output tokens it is under 5%. The money moved identically in all
three.

And the subtraction underneath it: of the eight durations a latency
investigation wants, this product records **two**. `Completion.latency_s` is a
total and `ToolResult.elapsed_s` is a tool. Time to first token — the number
that decides whether a chat feels fast — has no field here and none in the
forty-one repositories the curriculum audits.

`/slo` closes with the pool's only executed cache measurement, audited against
its own committed outputs: claimed 150–400x, measured 1.8x, and the baseline was
sixty-two times faster than the same document's own estimate for a cold run.

## The path bug, seventeenth occurrence

`DATA26` was `parents[1] / "data"` in v0.26 and was correct there. Copied into
Part 27 it resolves to this part's cost fixtures, so `bundles.json`,
`traces.json` and `otlp.json` are all absent and `/trace`, `/span`, `/root`,
`/sample`, `/redact` and `/otlp` would each have printed one line about a file
they could not find, taking the banner's trace row with it. Re-pointed to
`parents[2]`, docstring re-read on the way past.

`DATA27` is the one relative path this file is allowed. Verified the other way
too: with the three fixtures moved aside, each of the six new commands names the
exact path it could not read rather than reporting a plausible zero.
