# Exercise 22 — four kinds of memory, and the bill for each

Implement the thirteen functions in `starter.py`, then:

```bash
make grade PART=part-22-agent-memory     # 108 checks
```

Nothing here needs a model, a key, a network or anything installed. That is the
point of the part: almost everything worth knowing about a memory policy is
arithmetic over the conversation, a threshold table and a labelled set, and the
one thing that is not — whether the answer is right — is bounded above by
something you can compute.

`fixtures.py` holds the records, four given helpers (`normalise`, `tokens_of`,
`cohen_kappa`, `similarity`) and the committed fixtures: an eighty-message
conversation in four sessions with ten facts stated exactly once each, the
authored rolling summaries, twelve labelled contradictions with their **recorded**
cosines, and a hundred and eleven labelled answers.

## Group one — what reaches the model

`full_buffer`, `sliding_window`, `token_window`, `summary_buffer` — the four
policies every source in the pool reimplements, behind one interface. Then
`folds`, which counts how many times a rolling summary is re-summarised, and
`reachable`, which asks whether a planted fact's answer is in the request at all.

Three things to get right rather than nearly right:

- **Eviction is from the front.** That is what the sources do, and it is where a
  conversation states its facts. Turn zero is where a user says who they are.
- **A single turn larger than the budget must raise.** The audited loop is
  `while total > limit and len(messages) > 1`, so it stops at one message and
  sends it over budget with no error at all.
- **`reachable` matches on token boundaries.** A plain `in` finds `47` inside
  `18,470`. Fold notation first so `18,400` matches `£18,400`, then require a
  non-word character either side.

`reachable` is the **ceiling**. Any measured recall above it is a leak, and a
recall rate published without its ceiling cannot tell you which.

## Group two — what it costs

`common_prefix`, `cache_reads`, `price`, `earns_its_keep`.

A prompt cache is a prefix match over the serialised request, so whether a policy
caches is decidable from the requests it produced — no provider needed. Two
details carry the whole result:

- A policy that evicts from the front has a prefix that **moves every turn**, so
  its possible hit rate can be 0.8 and its realised one exactly 0.000.
- Below `spec.cache_min_tokens` a `cache_control` marker is ignored with **no
  error**, and that floor is 512 on Opus 5 and 4096 on Opus 4.6. Read it from the
  spec.

Then price both ways and compare. The ordering by `prompt_tokens` and the ordering
by `controlled_usd` are different orderings, and the second one is the bill.
`controlled_usd` is prompt plus maintenance, deliberately not the total: output is
most of an answering call and no memory policy changes a token of it.

`earns_its_keep` is the column the sources leave out entirely. They all price the
read. A store that runs an extraction call per turn pays a model call per turn,
which is the same order as the conversation it is compressing.

## Group three — whether the instruments are sound

`band`, `classify`, `recency`, `drift`, `score_grader`, `dominated`.

- **A cosine threshold decides which contradictions a store can see**, and the
  decision is uncorrelated with the size of the conflict. A total reversal sits at
  0.828 and is tested; a one-digit standard swap sits at 0.902 and is absorbed as
  a duplicate, with the stale fact's confidence going *up*. Six of the twelve
  labelled pairs land there. You cannot reason about this; run `band`.
- **A recency term that is a function of the store's size is not about the
  episode.** Under the audited scorer, storing two unrelated episodes at the same
  instant moves an older one's recency from 0.500 to 0.250.
- **A grader is a classifier — the eighth in this curriculum.** Report both error
  rates on their own populations and a kappa rather than an accuracy, with two
  constants bracketing the table. Then score it on each layer separately: the same
  token check reads kappa +1.000 on answers an extractive reader produced and
  +0.071 on answers a model would produce. The blend, +0.766, describes neither.
- **`dominated` is the honest form of "which policy should I use".** A policy that
  is cheaper and reaches fewer facts has made a trade, not won an argument.

## What you should find

The last check composes the lot. On a forty-turn conversation, **nothing
dominates keeping the whole buffer**: every bounded policy in the pool costs more
than having no memory policy at all, because the one that sends the most tokens
is the only one whose prefix does not move.

That is a result about this conversation at this budget on this model, and the
arithmetic tells you exactly which of those three it would stop being true of
first. Part 23 benchmarks memory systems; this part builds and instruments them.
