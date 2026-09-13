% Part 27 — Cost and latency engineering
% Fullstack LLM Engineering

# The complaint, and why it is not quite right

## Nobody in the pool measures a cache

- Forty-one repositories, one prompt-caching section each
- Not one reads `cache_creation_input_tokens`
- Not one reads `cache_read_input_tokens`
- The charge is true

::: notes
This is the ToC's own framing for the part. It is right about the negligence and
wrong about the remedy, which is the whole shape of the next thirty slides.
:::

## Suppose you did read it. It is zero.

- You never asked for a cache
- You asked, and the prefix was under the floor
- You asked, it was honoured, the key moved
- The entry expired before the next request

::: notes
Four separately-fixable things. Four different fixes. One number.
:::

## Four causes, one bit

```
read 0, written 0   -> no-marker OR below-floor
read 0, written >0  -> drift OR expired
read >0             -> it is working

```

- The wire halves the search space and stops
- One response cannot rule out a cold start

## Two of the four cost nothing

```
no-marker      1.00x   nothing was written
below-floor    1.00x   nothing was written
prefix-drift   1.25x   written every request
expired        1.25x   written every request

```

- The expensive two are the ones that look healthy

## So diagnose before you pay

```
diagnose(model=name,
         prefix_tokens=611,
         policy=policy).causes

```

- The floor is in `ModelSpec`, the bytes are yours
- The clock is yours too
- No network, no key, no money

# Where the prefix moved

## One fingerprint says it broke

- A per-layer fingerprint says **who** broke it
- identity / tools / context / memory
- The audited chapter describes this
- Nobody in the pool writes the four lines

## Four planted drifts, one session

```
turn  2  context   +0 chars
turn  4  memory   +57 chars
turn  7  tools    +22 chars
turn 10  identity +28 chars

```

- Then identity again on 11, 12, 13

## The ones a size check misses

- Four of seven drifts change length by **zero**
- Two files swapped: same bytes, new key
- `14:31` and `14:32` are the same width
- Only the per-layer hash names the layer

::: notes
The context reorder is the classic. The other three are the timestamp on its
second, third and fourth turns.
:::

## Three cost a blip. One costs a bill.

- A reorder, a memory write, a deploy: one cold request each
- A timestamp: one on **every turn**, forever
- That is the only one you see in an invoice

# What it is worth, and what breaking it costs

## The same run, three ways

| Arm | Cost | Read | vs none |
|---|---|---|---|
| no cache | $0.6295 | 0% | 1.00x |
| stable | $0.2619 | 70% | 0.42x |
| moving | $0.7327 | 0% | 1.16x |

## The third row has no symptom

- Every request succeeds
- Markers exactly where the docs say
- Hit rate is the only tell
- And nobody is watching a hit rate

# Routing against caching

## The cheapest model has the highest floor

```
opus-5      512 tokens   611 -> caches
sonnet-5   1024 tokens   611 -> silent
haiku-4-5  4096 tokens   611 -> silent

```

- Route for cost, move off the tier that cached

## Same routing, two answers

| Priced | Ratio |
|---|---|
| at list price | 0.495x |
| against a cache | 0.858x |

## Possible against realised

- Could have cached 69.1%
- Actually cached 16.8%
- Every point of the gap is the floor
- Part 22's rule at a new boundary

## The second mechanism: a TTL

```
720 calls/hour: a tier needs   2%
120 calls/hour: a tier needs  10%
 24 calls/hour: a tier needs  50%
 12 calls/hour: nothing caches

```

- The arithmetic contains no rate at all

## A router is a cost

- 135 classifier calls, $0.0324
- 12.6% of that arm's own bill
- Gives back **87%** of the saving
- The same decision is free as a lookup

# The biggest lever

## Do not call the model

| Purpose | Right without one |
|---|---|
| title | 5/5 |
| classify | 39/41 |
| grade | 16/33 |
| summarise | 1/6 |

## Two of six need no model

- 46 of 135 calls, measured not assumed
- Costs 1.5 points of accuracy, 8% of the bill
- The grader's stand-in looks plausible
- Part 11 scored it at kappa +0.115

## And look where the money is

- `answer` 43% of the bill
- `grade` **37.5%** of the bill
- The judge costs as much as answering
- Nobody has scored the judge

# Latency is a distribution

## A p95 needs twenty samples

```
p90 needs n >= 10
p95 needs n >= 20
p99 needs n >= 100

```

- Below that the p95 **is** the maximum
- It does not move with how fast you are

## Percentiles do not average

- Two shards, two p95s, one dashboard
- Out by 6.7% at p95, 11.2% at p99
- And it errs on the flattering side
- Weighting by count does not rescue it

## A success-only table deletes its tail

| Reported | Success | All |
|---|---|---|
| p95 | 45.0 ms | 218.6 ms |
| p99 | 61.3 ms | 236.4 ms |
| mean | 32.0 ms | 52.0 ms |

## Dropping 10% divided the p95 by 4.9

- A timed-out request is not a row
- It is also the slowest thing that happened
- The duration is a measurement, not a guess
- The mean moved 1.6x; the p95 moved 4.9x

# Which clock a cache moves

## Prefill and decode are different things

```
prefill  one batched pass, whole prompt
decode   one pass per output token

```

- A cache removes prefill
- It cannot make generation faster

## So the saving lands in one half

| Output | TTFT | Total |
|---|---|---|
| 10 | 50.2% | 31.1% |
| 100 | 50.2% | 7.0% |
| 1000 | 50.2% | 0.8% |

## The money moved identically in all three

- Above 148 output tokens the clock saving is under 5%
- Faster prefill makes it **worse**, not better
- The queue is what is left, and a cache cannot touch it

## And time to first token is absent

- `Completion.latency_s` is a total
- `ToolResult.elapsed_s` is a tool
- TTFT has no field here or in the pool
- It is the number that decides how it feels

# The one measurement in the pool

## 150-400x faster

- That is the README's benchmark table
- Cache miss: 15-20 seconds
- Cache hit: 50-100 ms
- Its own committed outputs disagree

## What the notebook actually printed

```
First  (no cache): 0.24 seconds
Second (cached):   0.131 seconds
Speed Improvement: 2x faster

```

- The fiftyfold branch never fires

## The baseline was not a baseline

- 0.24s where the same document predicts 15s
- Sixty-two times faster than cold is meant to be
- Warm against warm, so the number is noise
- And n=1 per arm resolves nothing at all

# What to carry

## Four things

- Four causes, one bit: diagnose before you pay
- Two of them cost more than no cache at all
- The cheapest model has the highest floor
- A quiet tier cannot stay warm at any price

## Four more

- A model router gives back most of what it saves
- Which purposes need no model is a measurement
- p95 needs twenty; percentiles do not average
- Quote the money and the clock separately
