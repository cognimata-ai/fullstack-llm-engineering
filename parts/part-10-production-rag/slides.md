% Part 10 — Production RAG: rewrite, fuse, rerank, cite
% Fullstack LLM Engineering

# Five upgrades, measured one at a time

## The part where it gets better

- rewrite the query
- ask it several ways
- fuse the results by rank
- rerank with a cross-encoder
- make the answer cite its sources

::: notes
Every one is a good technique. Four of the five move nothing on this corpus, and
the chapter is mostly about how you would know.
:::

## The rule

- each upgrade goes on **alone**
- Part 09's 22 probes run again
- the tally is compared row to row
- "the reranker helped" becomes
  "four failures left generation"
- or it is not a claim

# Fusion

## The pool's fusion is broken

- bm25 scores in **corpus** order
- vector scores in **similarity** order
- min-max both, add elementwise
- same length, no error
- element *i* is two different documents

## What it returns

```
dense  product-sku-0908#0
bm25   product-sku-0908#0
--
broken delivery-missing#1
       billing-payment-methods#0
       delivery-collection#0

```

::: notes
Both arms agree on the answer. The fusion returns articles about missing parcels
and payment methods. One of five is in either arm's top five.
:::

## The fix is a shape, not a test

```
fuse([Ranked.of("dense", dense_hits),
      Ranked.of("bm25", sparse_hits)])

```

- a `Hit` carries its chunk
- so there is no array to misalign
- a test catches the case you thought of
- a shape catches the ones you did not

## What RRF is

```
score(d) = Σ 1 / (k + rank + 1)
           over arms that returned d

```

- nothing normalised, nothing leaks
- top score identical on every query
- a **union**, never an intersection

::: notes
Part 08 min-maxed each arm because a cosine and a BM25 score are unrelated
scales, and min-max is fitted per query. That is what forced its refusal gate
onto a raw arm score.
:::

## And it scores worse

| retriever | recall | mrr |
|---|---|---|
| dense alone | 0.940 | 0.830 |
| weighted (08) | 0.980 | 0.947 |
| rank fusion | 0.940 | 0.860 |

::: notes
The first two rows reproduce Part 08's published numbers exactly, which is what
makes the third worth reading.
:::

## With an interval

```
rrf - weighted    -0.040 [-0.100, +0.000]
rrf - dense       +0.000 [-0.080, +0.080]

```

- two questions in fifty
- second arm buys zero under RRF
- 89% of the top five: **both** arms
- Part 08's weighted sum: 17/17/66

## So the trade is not quality

- a tuned weight and a moving scale
- against no weight and a fixed one
- RRF is democratic
- it cannot say one arm was surer

## The constant is not tuned either

| k | recall |
|---|---|
| 1 | 0.980 |
| 5 | 0.960 |
| 20 | 0.940 |
| 60 | 0.940 |
| 1000 | 0.940 |

::: notes
Two arms placing a document sixth beat one arm placing another first exactly
when k > 4. So 60 is a bet on consensus. This corpus mildly prefers conviction.
:::

# Rewriting

## The failure Part 09 could not fix

- "How much is it?"
- it *is* a question — the gate is right
- the subject is in the previous turn
- a gate cannot see that
- 2 of 5 without, **5 of 5** with

## The fixtures had to be checked

- first draft: "And for business accounts?"
- reads like a pronoun, names its subject
- 4 of 5 passed by accident
- the generator now verifies the property
- and refuses to write one that works

## Authored, so it is a ceiling

- an encoder is deterministic: record it
- a rewriter is not: author it, say so
- `"source": "authored"` or it is refused
- a hand-written rewrite ≈ the best case
- a ceiling below its latency is a decision

## Fan-out is not monotone

| variants | k=1 | k=5 | retrievals |
|---|---|---|---|
| 1 | 0.933 | 1.000 | 30 |
| 2 | 1.000 | 1.000 | 60 |
| 3 | 0.867 | 1.000 | 90 |

::: notes
A document three variants each rank tenth outscores one a single variant ranks
first. The property that makes RRF prefer consensus between arms makes it prefer
consensus between phrasings.
:::

# Reranking

## What a cross-encoder is

- bi-encoder: embed each side alone
- so the corpus indexes once
- cross-encoder: read the pair together
- better, and impossible to index
- one call per **candidate**, per query

## Depth against benefit

| depth | 1st | kept | calls |
|---|---|---|---|
| off | 0.933 | — | 0 |
| 5 | 0.867 | 0.387 | 75 |
| 20 | 0.867 | 0.253 | 300 |

::: notes
Presence at k=5 is 1.000 either way, so the obvious metric says nothing. A
reranker reorders; measure the order.
:::

## Worse, and specifically how

- **b01** prefers the article *about* the
  Channel Islands to the surcharge table
- **k01** prefers sixty days to thirty
- **k06** promoted correctly
- two wrong, one right
- a topical model, a factual question

## The plan was the opposite

- hypothesis: it fails on bare chunks
- measured: 1.000 both shipped arms
- a 70-word window carries the title
- the failure does not occur here
- the first draft asserted it anyway

## So isolate it: 25 words

| arm | words | retrieved | reranked |
|---|---|---|---|
| structural | 70 | 1.000 | 1.000 |
| fixed | 70 | 1.000 | 1.000 |
| narrow | 25 | 0.333 | 1.000 |

## The rule that falls out

- **a reranker is worth the headroom
  the retriever left it**
- already right: a cost and a risk
- scattered: transformative
- neither is a property of the reranker

# The ladder

## Twenty-two probes, six rows

```
config          ok  bound  dilut
v0.9 (fixed)    11      3      5
+ structural    12      0      7
+ rrf fusion    12      0      7
+ rewrite       12      0      7
+ fan-out       12      0      7
+ rerank        12      0      7

```

## Read row two twice

- 3 boundary → 1 answer + **2 dilutions**
- the chunker put the table in the prompt
- the reader still cannot read a table
- moving down the ladder is not fixing
- without it: "recall up, quality flat"

# Citations

## A citation is a checkable claim

- provenance: this came from that
- a model emits `[3]` as easily as prose
- Part 09 asked: anywhere in the prompt?
- `verify` asks: in the passage you named
- the gap is a whole failure class

## Four outcomes

```
as written       verified 1
cited elsewhere  misattributed 3
fabricated       unsupported 1
dangling         dangling [99]

```

::: notes
Row two is what Part 09 could not see. The figure was in the prompt, in a
different passage from the one the answer pointed at.
:::

## The floor is free

- `CitingReader` cites by construction
- 7 of 7 verify, 0 misattributed
- it took the sentence from that passage
- a model below this is not failing
  at anything hard

## A bug worth keeping

- claims were digits: `\d[\d,]*`
- "5m" gave the claim "5"
- `fact_in` matches token boundaries
- so "5" is never found in "5m"
- 4 of 7 claims failed against their
  own source sentence

# Shipping it

## Four nulls are a result

- fusion: if the arms disagreed more
- fan-out: at a smaller k, it did help
- reranking: at 25 words, 0.333 → 1.000
- rewriting: worked, on the three
  turns that needed it

::: notes
Before this part the honest position on all four was "no idea". After it, each
has a number and the one measurement that would flip it.
:::

## v0.10 ships them behind flags

- `/fuse`, `/rewrite`, `/rerank` toggle
- `/ablate` runs the ladder
- `/cite` verifies the last answer
- deleted code cannot be re-measured
  when the corpus grows

## What Part 11 gets

- an ablation harness
- a probe set that survived four upgrades
- a citation check with a stated domain
- and: the metric decides the conclusion
- presence said free; order said harmful
