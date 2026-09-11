% Part 22 — Agent memory: working, episodic, semantic, graph
% Fullstack LLM Engineering

# What remembering costs

## Part 05 built the trimmer and nobody priced it

- `fit()` cuts to a budget, never orphans a tool result
- it takes the smallest cut that **works**
- every version since v0.1 has run it every few turns
- this part asks what that buys

::: notes
Working memory is not a store. It is a policy over a trimmer this repository
already shipped, and the four techniques the sources reimplement are four
configurations of it.
:::

## Four kinds, one question

```
working    the request      the window
episodic   stored sessions  nothing
semantic   stored facts     nothing
graph      stored relations nothing

```

- the question is: what do you pay to re-read?
- only the first lives inside the request
- the other three need retrieval **and** a write cost

## The fixture is the experiment

- 80 messages, 4 sessions, 10 facts
- each fact stated exactly **once**
- one of them the user later corrects
- spread across the whole conversation

::: notes
Put every fact in the last six turns and every policy scores 1.000 — Part 09's
rule about a failure that is really a property of the corpus.
:::

# Retention is a function

## The ceiling needs no model

```
the answer is in the request
  or it is not

that is set membership

```

- any measured recall above it is a leak
- a rate without its ceiling says nothing
- Part 10's rule, third restatement

## Who keeps turn zero

| policy | verbatim | ceiling |
|---|---|---|
| full buffer | 80/80 | 1.000 |
| window, 16 | 16/80 | 0.200 |
| keep the ends | 14/80 | 0.200 |
| rolling summary | 0/80 | 0.800 |
| semantic store | 0/80 | 0.800 |

::: notes
Only keep-the-ends protects turn zero, and no audited source implements it: all
four evict from the front, and turn zero is where a user says who they are.
:::

## A budget and a count are one policy

- until a turn is long
- technique 05's whole case against 02
- 13 messages against 16, with one long turn
- a fixture of even turns cannot test the claim

# The finding

## A cache is a prefix match

```
full buffer   append-only
window        the front moves
summary       the SYSTEM prompt moves
retrieval     the query picks it

```

- only the first has a stable prefix
- all three sources put memory in `system`
- that is the first bytes of the request

## Sends more, costs less

| policy | tokens | hit | ctrl$ |
|---|---|---|---|
| full buffer | 32,205 | 0.844 | 0.0449 |
| window, 16 | 12,512 | 0.000 | 0.0782 |
| keep ends | 13,587 | 0.000 | 0.0849 |
| summary | 3,207 | 0.000 | 0.0403 |
| semantic | 5,031 | 0.000 | 0.0871 |

## The zeros are exact

```
possible hit rate   0.155
realised hit rate   0.000
blocked             41/41

```

- the matched prefix never clears 512 tokens
- below the floor the marker is ignored, no error
- so caching costs them **25% more**
- v0.5: a hit rate is not a saving

## Rank on what a policy controls

- `ctrl$` = prompt + maintenance
- output is **73%** of the total on every arm
- no memory policy changes a token of it
- ranking on the total compresses the lot 4x

# The write side

## Every source prices the read

| store | writes | maint$ | saved$ |
|---|---|---|---|
| summary | 10 | 0.0203 | 0.0249 |
| semantic | 95 | 0.0556 | 0.0135 |
| graph | 80 | 0.0483 | 0.0362 |
| episodic | 3 | 0.0088 | -0.0317 |

::: notes
The baseline is the full buffer — no memory policy at all. Comparing a store
against a window compares it against another thing that already costs more.
:::

## A store you cannot price in advance

```
extraction       1 call per turn
contradiction    1 per near match

```

- the second depends on what was said
- so `write_calls` is a **floor**, not a count
- `Shape.writes_floor` says so

# Summaries and histories

## Retention is a power, not a rate

```
one fold keeps a fact with p
r folds keep it with p**r
r = 9 over eighty turns

```

- the fold is recursive by design
- Part 12's two-hop exponent again
- a two-sentence summary has a fact capacity

## Which two facts it loses

- the **earliest**: salience decays
- the **corrected** one: keeping both contradicts itself
- a summary is a *state*
- an episodic store is a *history*

::: notes
Neither answers the other's question, and no amount of tuning makes one do the
other's job. Only the full buffer reaches the "what did I say first" probe.
:::

## Storing is not recalling

```
k=2   ceiling 0.600
k=3   ceiling 1.000, 41% of tokens
      and still 1.84x the cost

```

- the episode holding it ranks **last** of three
- recency is 0.3 of the score; it is the oldest
- the cache is worth more than the tokens

## A recency term about the store

```
index  0.500 -> 0.250  (moved)
time   0.966 -> 0.966  (stable)

```

- two unrelated episodes, same instant
- no time passed; the score moved anyway
- the `Episode` has timestamps nobody reads
- Part 08's rule, one altitude up

# The band

## Five steps, and step three returns

- embed the arriving statement
- find the nearest stored fact
- at 0.85+ call it a duplicate, confidence **up**
- else at 0.50+ ask whether they conflict
- else store as new

::: notes
Step three returns before step four can run, so the conflicts it cannot see are
the ones most like what it already holds.
:::

## Uncorrelated with the size of the conflict

| conflict | cosine | tested |
|---|---|---|
| 1.12 m vs none | 0.828 | yes |
| Doncaster / London | 0.805 | yes |
| BS-4419 / BS-7671 | 0.902 | no |
| dark / light mode | 0.934 | no |

## Six of twelve, and confidence rises

```
12 pairs
  6 absorbed as duplicates
  6 tested
  blind on 0.500

```

- absorbed means the test never ran
- and the stale fact got **more** confident
- there is no path down in that design
- Part 12: a false merge is worse than a miss

# The grader

## A classifier, the eighth

| grader | layer | kappa |
|---|---|---|
| token check | verbatim | +1.000 |
| token check | paraphrase | +0.071 |
| best lexical | paraphrase | +0.429 |
| constant | either | +0.000 |

::: notes
Gate (09), judge (11), router (12), stop rule (14), detector (15), relevance
grader (19), selector (21), and now a recall grader.
:::

## Validated against the wrong reader

- an extractive reader cannot paraphrase
- so the token check is **exact** on it
- every demo in the pool is made of that layer
- the blend, +0.766, describes neither

## The ceiling is the one you measured

```
false-recall  0.571 -> 0.071
false-forget  0.357 -> 0.500

```

- the best lexical grader reaches +0.429
- it trades one direction for the other
- neither direction is free

# What nothing dominates

## Cheaper AND no less complete

- seven of nine arms are beaten outright
- the full buffer is beaten by nothing
- a cheaper, thinner arm made a trade
- the trade is the reader's

## What would change the answer

```
a longer conversation   T^2 vs T*w
a smaller cache floor   the zeros
sessions nobody reopens the TTL

```

- all three are computable from the forms
- none is a reason to skip the measurement
- all three are reasons to quote what you measured at

## What Part 22 built

- `reach` — a ceiling, no model
- `shape` — a closed form you can check
- `price` — both bases, refusing to average
- `earns_its_keep` — the write side
- `band_blind`, `recency_drift`, `score_grader`

::: notes
Part 23 is the benchmark: Mem0, Letta, Zep and Graphiti, installed into a
throwaway environment, recorded, and not adopted. This part built what it needs.
:::
