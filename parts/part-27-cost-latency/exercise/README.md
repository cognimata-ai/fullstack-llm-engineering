# Exercise 27 — cut the bill without losing the answers, and say which clock

Fifteen functions in `starter.py`, graded by 117 checks.

```bash
make grade PART=part-27-cost-latency
```

Nothing here needs a model, a key, a network or a penny. A rate card is a table,
a prefix is bytes, a latency sample is a list of numbers. That is the argument of
the part rather than a limitation of it: **every question this exercise asks is
answerable before the request is sent**, and the API's own answer afterwards is
worse than the one you can compute for free.

---

## Group one — the cache, diagnosed before you pay

`render_prefix` · `fingerprints` · `moved_layers` · `why_no_read` ·
`what_the_wire_shows`

`cache_read_input_tokens` comes back zero for four separately-fixable reasons:
you never asked, you asked and the prefix was under the model's floor so the
marker was ignored *without an error*, the prefix bytes moved, or the entry
expired before the next request arrived.

Two of the four cost nothing — the marker was never honoured, so nothing was
written. The other two cost **more than switching caching off**: a fresh write
at 1.25× on every request, read back never, with no error and no symptom but a
hit rate nobody is looking at.

The response can tell them apart into two pairs and no further. One bit, four
causes. So the instrument has to run the other way round, and `why_no_read` is
it.

Two things worth being careful about:

- **Render in the pinned order, not the mapping's order.** Iterating a dict is
  one of the ways a prefix moves without anybody editing anything.
- **Compare text, never length.** The drift that costs the most changes no
  characters at all: two files read in the other order, a reformatter
  normalising quotes, a locale-dependent number.

## Group two — the bill

`price_call` · `bill_run` · `min_traffic_share` · `cheapest_that_answers`

`bill_run` is the substantial one. Model the cache the way it behaves: an entry
is keyed on the prefix bytes **and the model**, so each tier owns its own and
they do not evict each other; it lives for a TTL after it is last touched; and a
prefix below that model's floor is never written at all.

That makes the interaction between routing and caching computable rather than
rhetorical. Look at the floors in `RATES`: **the cheapest tier has the highest
one**. Route the easy work to the cheap model and its prefix silently stops
caching, so the saving on the rate is paid back in cache misses.

`min_traffic_share` is the second mechanism and it has nothing to do with the
floor. Split traffic *n* ways and each tier's arrival rate divides by its share;
past the point where the mean gap exceeds the TTL, a tier writes a fresh entry
every single time. The line is set by arrival rate, run length and TTL alone —
there is no rate in the signature, which is the point.

`cheapest_that_answers` is two lines and it is the one that stops the whole
exercise being nonsense. Sorting arms on cost alone always recommends the one
that answers nothing.

## Group three — the clock

`nearest_rank` · `smallest_sample` · `pool_percentile` · `with_failures` ·
`cache_clock` · `audit_speedup`

Every service-level objective is written in percentiles and every piece of
monitoring code in the audited pool reports a mean.

- **A p95 needs twenty observations.** Under nearest rank the p95 reads index
  `ceil(0.95n)`, and while that equals `n` the "p95" *is* the maximum — equal to
  the p99, equal to the maximum, moving with one run. `smallest_sample` is the
  floor, and it does not move with how fast the service is.
- **Percentiles do not average.** Two shards, two p95s, and the dashboard shows
  their mean: that number is not the p95 of the traffic and can sit on either
  side of it.
- **A success-only table has its tail cut off by construction.** The request
  that timed out did not return, so it is not a row, so it is not in the
  percentile — and it is the slowest thing that happened. The correction needs no
  modelling: a request abandoned at a sixty-second deadline really did occupy
  sixty seconds.
- **A prompt cache removes prefill and cannot make generation faster.** So the
  whole wall-clock saving lands in time to first token, always, and on a long
  reply there is nearly nothing for it to speed up. The money moved identically.

`audit_speedup` closes it by pointing all of that at a published claim. Two
checks: was the improvement what was advertised, and — the one that matters —
was the *baseline* a baseline at all?

---

## What you are given

`fixtures.py` holds the records, the vocabulary, a three-tier rate card and two
helpers (`sha12`, `mean`). Read it first. `mean` is there because it is the right
answer to exactly none of the latency questions below it.

## Hints

- `why_no_read` returns **every** cause that holds. Several are usually true of
  one broken setup, and reporting only the first hides work you still have to do.
- The multiplier is decided by whether anything was *written*, not by how many
  causes there are.
- In `bill_run`, a read refreshes the entry: record the touch time on a read as
  well as on a write.
- A healthy cold start has no cause and must not appear in the `causes` count.
- `nearest_rank` sorts. Do not assume the sample arrives in order.
- `pool_percentile` refuses an empty shard rather than skipping it — a shard that
  reported nothing is a shard whose traffic is missing from the pooled answer
  too.
