# References — Part 27

## What we adapted, and what we changed

Three sources. Two are on this repository's adapt-freely list and **both were
re-verified at source on 2026-09-13** by reading each repository's own `LICENSE`
file on `main`. The third has no licence at all and is read-only.

| repository | licence | holder |
|---|---|---|
| `bryanyzhu/agentic-ai-system-course` | MIT | Yi Zhu, 2026 |
| `jamwithai/production-agentic-rag-course` | MIT | Jam With AI, 2025 |
| `DataTalksClub/llm-zoomcamp` | **none** | — |

`DataTalksClub/llm-zoomcamp` was re-checked on 2026-09-13 by requesting
`LICENSE`, `LICENSE.md`, `LICENSE.txt` and `COPYING` on both `main` and
`master`: all eight return 404. That is the most restrictive state, not the
least. Nothing was copied from it; two behaviours were read, characterised in
prose, and re-implemented independently under our own names — the same procedure
Part 20 used for the same repository.

---

### `bryanyzhu/agentic-ai-system-course` — MIT

Read: `course/17-cost-latency-model-strategy.md`, `course/04-prompts-context-cache.md`.

**This is the specification, and it is a good one.** Model profiles rather than
model names, a three-level routing cascade, an auxiliary tier, an eleven-row
*don't call the LLM at all* table, pre-call token budgeting, a latency-budget
table per request shape, the cache mechanics, the layered prefix, the ten ways a
prefix drifts, and a per-layer fingerprint for finding out which. Both chapters
are prose and TypeScript type declarations; there is no runnable Python in
either, and no measurement of anything.

What we implemented and what we changed:

- **`fsllm.spend.LAYERS`, `Rendered`, `fingerprints`, `drift`, `localise`.**
  Ch.04 describes a per-layer fingerprint as a *"cheap upgrade"* and never writes
  it. It is four lines. What the description does not say is which drifts it
  catches that nothing else does: on the session this part ships, **four of the
  seven drifted turns change the prefix length by exactly zero characters**, so
  a size check and a glance both pass them.
- **`CAUSES`, `diagnose`, `evidence`, `COST_MULTIPLIER`.** Ch.04 lists the ways
  a prefix drifts and says to watch the hit rate. It does not say that a hit rate
  of zero has four causes, that two of them cost 1.00x and two cost 1.25x, or
  that a usage record cannot separate either pair. `diagnose` decides all four
  offline; `evidence` reports what the wire could have proved and names the pairs
  it cannot resolve. This is the part's headline and it is ours.
- **`cacheHitRatio` is correct for the provider it is written against, and the
  60–95% target beside it is the thing to be careful about.** Ch.04 recommends
  watching the ratio; Part 05 recorded the rule that *a hit rate is not a
  saving*, and Part 22 measured a possible rate of 0.853 realising as exactly
  0.000. `Bill.read_share` and `read_ceiling` publish both.
- **`TIERS`, `TIER_MODELS`, `ByPurpose`, `ModelRouter`, `Oracle`, `bill`.**
  Ch.17's cascade, implemented and priced. Two things it states separately and
  never puts together: the cascade saves money, and *"letting the main agent
  rotate per call is the most common cost-blowup in agent systems"*. Routing here
  is **0.495x at list price and 0.858x against a working cache**, and the
  mechanism is not the one the chapter names. It is the floor: the cheapest model
  in the published table has the highest `cache_min_tokens`.
- **`break_even_share`.** The second mechanism, and the one we had to derive: a
  cache entry is per model and expires, so splitting traffic divides each tier's
  arrival rate by its share. The line contains no rate. Ch.17 lists the
  preconditions for cross-session amortisation — *"the cadence of requests is
  dense enough to keep the entries warm"* — and does not turn the sentence into
  a number.
- **`SkipDeterministic` and the measured `deterministic_ok` column.** Ch.17's
  largest table is *don't call the LLM at all* and it is right. What it cannot
  tell you is which of *your* purposes it applies to, so the workload measures it
  against real implementations already in this repository rather than asserting
  it. Two of six here; the grader's stand-in is right on 16 of 33 while looking
  entirely plausible.
- **`anomaly`.** Ch.17 owns the *response* policy for the 3x-rolling-7-day alert
  Ch.16 introduces. We implemented the detector to find out what it misses: a
  step change fires **once** and is then the new normal, and a 10%-a-day climb to
  fifteen times the starting spend never fires at any factor. Part 25's
  rolling-versus-pinned baseline, in the cost column.
- **`fsllm.latency.BUDGETS`.** Ch.17's latency table, with the column it is
  missing filled in. *"Interactive chat: under 2s to first token, under 10s
  total"* is one row and two objectives against two different clocks, and a
  single measurement cannot check both. `Budget.metric` makes the caller say
  which.

Nothing was copied. The profile names, the routing levels, the
don't-call-the-LLM table, the drift list and the latency budgets are theirs and
are attributed in place.

---

### `jamwithai/production-agentic-rag-course` — MIT

Read: `notebooks/week6/week6_cache_testing.ipynb`, `notebooks/week6/README.md`.

**This is the only file in the audited pool that executes a cache measurement,
and it is the part's most useful source precisely because its own committed
outputs disprove its headline.** Nothing was copied; the two published numbers
are quoted as facts about a published artifact, which is what
`fsllm.spend.audit_claim` takes as input.

- **The README's benchmark table says 150–400x faster, ~100 ms against 15–20 s.**
  The notebook's committed output says 0.24 s against 0.131 s, its own summary
  line prints *"Speed Improvement: 2x faster"*, and the branch it guards behind a
  fiftyfold threshold never fires.
- **The second failure is the one that matters.** A first query the same document
  predicts at fifteen to twenty seconds returned in 0.24, so the *baseline was
  already warm*: the measurement compares one warm path against another warm
  path. `Audit.baseline_suspect` is that check, and it is why `Claim` carries
  `expected_cold_ms` at all.
- **It is also one sample per arm.** `Audit.resolvable` reads
  `fsllm.latency.smallest_n`, which says twenty at any *n*.
- **It measures a different cache from the one its own course chapter is about.**
  This is a *response* cache — an exact-match key over the whole query, storing
  the answer, skipping the model call. `bryanyzhu` Ch.04, three folders away in
  the same reading list, is about a *prompt* cache, where the call still happens
  and only the prefix is discounted. They share no arithmetic, no failure modes
  and no risk profile: a response cache can serve a stale answer and a prompt
  cache cannot. `fsllm.spend.KINDS` names them apart, and `replay`/`CacheStats`
  price the response one — its hit rate is a property of the traffic and its
  ceiling is fixed by how often users ask the *same* question with the *same*
  parameters.

---

### `DataTalksClub/llm-zoomcamp` — no licence, reference only

Read: `05-monitoring/code/metrics.py`, `05-monitoring/code/db_query.py`. Neither
file was copied. Three behaviours were characterised in prose and re-implemented
independently:

- **A cost function that returns 0 for an unknown model.** `calculate_cost` sets
  `cost = 0`, tests one model name with `in`, and returns the zero otherwise. A
  silent $0.00 on a paid call is a budget that does not bind — the rule
  `fsllm.pricing.spec_for` has enforced since Part 01 by raising on an unknown
  *frontier* model. Independent evidence for a rule this repository already had.
- **A usage record with no cache fields.** `LLMCallRecord` carries
  `prompt_tokens`, `completion_tokens` and `total_tokens`. On the API it reads
  from, cached prompt tokens are *inside* `input_tokens`, so a cache that is
  working is billed at the full input rate and reports no saving whatsoever. The
  monitoring code cannot see the highest-leverage cost technique, by
  construction. `fsllm.types.Usage` has kept the four counts apart since Part 01
  for exactly this reason; `fsllm.spend.Priced` keeps the four *charge lines*
  apart for the same reason one level up.
- **`AVG(response_time)` as the latency statistic.** Four lines of SQL, one
  aggregate, and every latency objective anybody writes is a percentile.
  `fsllm.latency` reports the four quantiles with the mean beside them and never
  instead — and adds the three things a mean cannot tell you: the sample-size
  floor under a p95, the fact that percentiles do not average, and that a table
  populated only on success has its tail cut off by construction. That last one
  is a direct property of this code: a row is inserted when a request returns, so
  a request that timed out is not in the table and it was the slowest thing that
  happened.

---

## What we authored

Most of the runnable content, as the ToC says. Both library modules,
`fsllm.spend` (~1,050 lines) and `fsllm.latency` (~880), the fixture generator
and all three fixtures, the worked example, the exercise and the capstone
increment.

Neither module reaches a network, a clock or a model. Everything takes the facts
it works on as an argument.

---

## Fixtures

Three files under `data/`, each declaring which of its columns is a measurement.

**`workload.json` — derived.** Forty-one real turns (Part 11's thirty-three
hand-labelled answers with their real assembled contexts, plus Part 09's chatter
and edge probes) driven through the six purposes a chat product calls a model
for, producing 135 calls. Token counts come from the real prompts via
`fsllm.tokens.estimate`, which this repository labels an estimate; the file
records that, and every finding published from them is a ratio in which a
uniform bias cancels.

The `deterministic_ok` column is **measured**: `query_bearing`,
`ExtractiveReader`, `SubstringJudge` and two small functions are run against the
labels and the column records what they produced. The per-tier `correct` columns
are **authored** by a rule written into the file, because nothing offline knows
what a smaller model would have said — and Part 18's rule applies, so no finding
in this part rests on them.

**`session.json` — derived.** Twelve turns of one session's stable prefix,
rendered from real strings: the product's own system prompt, Part 13's real tool
schemas, two corpus documents and a frozen memory block. Four events are planted,
one per layer.

**`samples.json` — measured.** Five latency samples taken with
`time.perf_counter()` around real work in this repository on a named machine.
This is the one file here that records something live, so it follows Part 21's
rule: a normal generator run **verifies** it rather than rewriting it, and
`--record-latency` is what re-times it. The two files derived from the fixtures
regenerate byte-identically.

**47 properties are verified before anything is written.** Three of them were
measured rather than guessed and changed the fixture:

- The interpreter's operation budget had to move from 20,000 to 400,000. At the
  smaller budget an overrun costs about twelve milliseconds, close enough to a
  near-budget *success* that scheduling jitter reorders them — and then the
  failures are not the slow attempts and the censoring finding dissolves into
  noise.
- The programs had to stop being a smooth ramp. Real services serve a narrow
  band of ordinary requests quickly and then meet one that is enormous; a hundred
  and eighty ordinary plus twenty pathological makes every abandoned attempt
  slower than every completed one, which makes the censoring exact.
- The session drifts on **seven** turns, not four. A timestamp, once added, moves
  the prefix on every turn after it — which is the finding, and the property had
  to be rewritten to say so.

---

## What this part does not do, and why

- **It spends no money.** There are no API keys on the machine this was written
  on, so a live measurement was not available — but the reason to say it is
  offline is stronger than that. The four questions this part asks about a cache
  are decidable from the bytes, the model's own published table and the clock,
  and the live response is *ambiguous* across two pairs of them. Money buys
  confirmation of an answer you can already compute, and buys it in a form that
  cannot tell you which of two causes you hit. What a live run would add is
  exactly one bit per call — whether the provider's prefix matched — and that
  bit is named in `Evidence` rather than measured. **This is a known gap and it
  is where a reader with a key should start.**
- **The serving profiles in `Speed` are parameters, not measurements.** Nothing
  here can reach a model and inventing a vendor's throughput would be worse than
  asking the caller for it. Every claim about the clock is published as a sweep
  over three profiles, and the structural fact — prefill is batched and decode is
  sequential, so the ratio is large — is what the finding rests on.
- **The recorded latency samples are sub-millisecond**, because they are BM25
  retrieval and an extractive reader over 138 chunks. They are real durations of
  real work, named and dated. The instruments transfer; the numbers do not, and
  the chapter says so.
- **`Bill`'s cache model is a model.** It is per-model keying, a TTL from last
  touch, and a floor — which is what the provider documents, and which is enough
  for every finding here. It does not model eviction under memory pressure, a
  provider's own cache warming, or a gateway that routes you to a different
  instance. Part 20's statelessness finding is the reason the last one matters
  and it is not modelled here.
- **`price_loop` is not re-derived.** Part 13's four caching strategies stand;
  this part supplies the floor check, the drift check and the marker check that
  turn its stated ceiling into a number, and does not replace it.
- **The router's accuracy is a fixture.** See above. `Oracle` is the ceiling and
  it reads the labels, which is why it is named that.
- **No existing module changed.** Not one line of `src/fsllm` outside the two new
  files. `fsllm.caching`, `fsllm.pricing`, `fsllm.meter` and `fsllm.types` are
  read and never edited — and the reason this part needed none of them changed is
  that `Usage` has kept the four token counts apart since Part 01.

---

## The findings, all offline

- **A zero in `cache_read_input_tokens` has four causes and the wire carries one
  bit.** Two cost 1.00x and two cost 1.25x; two pairs are unresolvable on the
  response, and a single response cannot rule out a healthy cold start.
- **Caching a moving prefix costs 1.16x of not caching at all** on this workload,
  with every request succeeding.
- **Four of seven drifted turns change the prefix length by exactly zero
  characters.**
- **Routing is 0.495x at list price and 0.858x against a working cache**, because
  the cheapest model has the highest cache floor. Possible read share 69.1%,
  realised 16.8%.
- **A service doing twelve calls an hour cannot keep any tier warm**, at any
  share, however cheap the tier.
- **A model router gives back 87% of the saving** to pay for its own classifier.
- **Two of six purposes need no model**, measured; the grader's plausible
  stand-in is right on 16 of 33 and `/calibrate` scored it at kappa +0.115.
- **`grade` is 37.5% of this product's bill** and `answer` is 43.0%.
- **A p95 needs twenty observations and a p99 needs a hundred**, at any speed.
- **Five estimators of one quantile span 20% of its value** on eight samples.
- **Averaging two shards' percentiles is out by 11.2% at p99** here, on the
  flattering side.
- **A success-only table divided this product's own p95 by 4.9.**
- **A prompt cache's whole wall-clock saving lands in time to first token**, and
  above 148 output tokens it is under 5% of the total.
- **Time to first token has no field in this repository or in the pool.**
- **The pool's only executed cache measurement claims 150–400x and measured
  1.8x**, against a baseline sixty-two times faster than its own cold estimate.
