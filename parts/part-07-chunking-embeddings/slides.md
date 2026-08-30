% Chunking and embeddings: measure, then choose
% Part 07 · Stage 2 — Giving it your data
% Cognimata · Fullstack LLM Engineering

## Two decisions, and no way to tell if either was right

How to cut the documents up. What to encode the pieces with.

- Both usually copied from a tutorial — 512 tokens, 50 overlap
- Both extremely consequential
- And the obvious way to measure them is **invisibly wrong**

Not one source in the audited pool measures a chunker against another
chunker on a shared eval set — because their eval sets are built out of
chunks.

## The trap

| Chunker | Frozen set | Its own questions |
|---|---|---|
| fixed | 0.920 | 1.000 |
| sliding | 0.940 | 1.000 |
| structural | 0.940 | 1.000 |

::: notes
The standard recipe writes one question per chunk with that chunk as the gold.
Change the chunker and the gold stops existing, so the set is rebuilt from the
new chunks — and now each arm is scored on questions written about its own
output. The right-hand column is the result. Not a small overstatement: a
perfect score for every arm, which should be the tell and is not, because a
perfect score is what everybody hoped for.
:::

## Gold is a span in a document, never a chunk id

```
q02  "does a week in a depot eat into my window?"
gold: returns-window [161:315]
```

That statement is true **whatever the chunker does**.

- So one eval set scores every arm
- So it can be written once, and frozen
- Label against chunk ids and every label dies with the first change

## Scoring is arithmetic on two intervals

```
overlap  = chunk ∩ gold
relevant = same document
           and overlap / len(gold) >= 0.5
```

A chunker that cuts the answering sentence in half is **partly penalised**,
not forgiven. Half an answer is most of the way to a confident wrong one.

# What a chunk is for

## Two jobs, pulling opposite ways

- **Unit of retrieval** — small is better. A 500-word chunk's vector is the
  average of three topics and close to nothing
- **Unit of answering** — large is better. A chunk that stops mid-clause
  makes the model guess the rest

There is no right size. There is a size right for *your* corpus, questions
and k — which is why it is measured, not copied.

## The cheap fix: carry the heading

```
Warranty: making a claim
A warranty replacement is dispatched within
two working days of the unit being received.
```

Stops the chunk being a pronoun with no antecedent.

The heading changes the **text**. It must not change the **span** — that is
the provenance Part 09 cites.

## Three chunkers, at 70 words

| Chunker | chunks | gold whole | gold split |
|---|---|---|---|
| fixed | 113 | 49 | 1 |
| sliding | 150 | 50 | 0 |
| structural | 131 | 50 | 0 |

::: notes
Barely a difference, and that is a finding rather than a disappointment. The
number to look at is not how many chunks an arm makes — it is how many
answering sentences it holds whole.
:::

## The same corpus at 20 words

| Chunker | chunks | gold whole | gold split |
|---|---|---|---|
| fixed | 351 | 9 | 40 |
| structural | 372 | 47 | 3 |

::: notes
The chunker matters most when the chunks are small. So "which chunker" and
"what size" are not independent questions, and a comparison has to hold one of
them still — which is why the bake-off pins the size at seventy.
:::

# The bake-off

## Three chunkers by three retrievers, k=5

| Chunker | Retriever | chunks | recall | mrr |
|---|---|---|---|---|
| sliding | bge | 150 | 0.940 | 0.831 |
| structural | bge | 131 | 0.940 | 0.830 |
| fixed | bge | 113 | 0.920 | 0.818 |
| sliding | bm25 | 150 | 0.880 | 0.728 |
| structural | MiniLM | 131 | 0.840 | 0.773 |

::: notes
BM25 is not a foil. Twenty-five-year-old sparse lexical scoring beats a small
dense model here at two of three chunkers, and a comparison that omits it is a
demonstration rather than a measurement.
:::

## The winner is not one

```
sliding - structural   (both bge)
  +0.000  [-0.060, +0.060]  inside the noise

sliding bge - structural MiniLM
  +0.100  [+0.020, +0.180]  significant
```

Fifty questions is a small eval set. Small eval sets have wide intervals.

## So what do you ship

The two tied arms differ in **cost**: 131 chunks against 150.

- 13% less to store, to search, to rebuild
- for a measured difference of zero questions out of fifty

::: notes
That is the whole return on running the comparison. Not "which is best" but
"which of the ones I cannot tell apart is cheapest" — a question you can only
ask once you know they are tied. A bake-off that reports the top row has sorted
a table, not made a decision.
:::

## Lexical and paraphrase are different tasks

| Retriever | all | lexical | paraphrase |
|---|---|---|---|
| bm25 | 0.860 | 0.944 | 0.812 |
| bge-small | 0.940 | 1.000 | 0.906 |
| all-MiniLM | 0.840 | 0.889 | 0.812 |
| hashing (control) | 0.560 | 0.778 | 0.438 |

::: notes
An eval set of only lexical questions picks BM25; one of only paraphrases picks
the neural model. Both would be measuring the eval set. The last row is a dense
encoder that is purely lexical — so "dense" is a data structure, not a synonym
for "semantic". The fix is hybrid search, in Part 08.
:::

## The encoder is a bi-encoder

Question and passage go through the model **separately**. One vector each,
compared by cosine.

- Fast enough to index a corpus — that is the point
- And it cannot reason about the pair
- "sixty days" and "thirty days" land in nearly the same place

That is why Part 10's reranker is a *cross*-encoder.

## Measure the model card, too

| Query encoding | recall@5 |
|---|---|
| plain question | 0.940 |
| recommended prefix | 0.920 |

::: notes
bge-small's card recommends an instruction prefix on the query side. Here it is
worth one question out of fifty in the wrong direction — inside the noise. The
point is not that the card is wrong; on another corpus it very likely helps. The
point is that this was a one-line experiment.
:::

## top_k is the third axis

| k | recall | mrr | prompt words |
|---|---|---|---|
| 1 | 0.740 | 0.740 | 54 |
| 3 | 0.940 | 0.830 | 162 |
| 5 | 0.940 | 0.830 | 270 |
| 10 | 0.980 | 0.836 | 540 |
| 20 | 0.980 | 0.836 | 1,080 |

::: notes
Recall only ever rises with k, so "tune k for recall" has one answer and it is
"higher". What rises with it is the prompt, and Part 05 priced that. MRR barely
moves after k=3 — the extra chunks are padding the context with near-misses.
:::

## Storing vectors narrower is a measurement

int8 was tried first, at a quarter of the size.

```
top-10 ranking changed on 46% of questions
```

- components of a normalised 384-dim vector sit near 0.05
- an int8 step is a large share of the gap between chunks
- float16 changes nothing, and costs twice as much

The useful part is that the check was **run**. Part 08 runs the same one.

## What to actually do

1. Write the eval set **once**, pinned to spans in documents
2. Fingerprint it; refuse a corpus that has moved
3. Hold one axis still — chunker, size, encoder, k
4. Keep the **per-question** hits, not just the averages
5. Report the interval; overlapping means no difference
6. Among tied arms, take the **cheapest**
7. Split the questions by kind and report both
8. Put BM25 in the bake-off

## v0.7

Answers from 54 articles instead of one document.

- cites the article and chunk it used
- sends ~350 words a turn instead of the corpus
- **"I could not find this, and here is where I looked"**

That last line is the sentence Part 05's capstone named as the thing v0 could
not say. Next: Part 08 measures an approximate index against exactly these
answers.
