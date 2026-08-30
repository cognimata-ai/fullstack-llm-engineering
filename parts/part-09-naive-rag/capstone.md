# Capstone v0.8 → v0.9

**The product that knows when it has failed.**

v0.8 retrieved well and said nothing about whether it had worked. v0.9 adds no
retrieval capability at all — that is Part 10's — and instead adds the three
things that make a retrieval bug findable: a gate with a measured error rate, a
grounding check on every answer, and the failure ladder.

```bash
FSLLM_PATH=local uv run python parts/part-09-naive-rag/capstone/app.py
FSLLM_PATH=fake  uv run python parts/part-09-naive-rag/capstone/app.py --demo
```

## 1. A retrieval gate, measured in both directions

v0.8 retrieved for every turn. "hello" cost an encode, a scan and roughly two
thousand tokens of context whose only possible effect was to steer the reply
away from the greeting it was answering.

```python
if not query_bearing(question):
    return None
self.last_retrieved = True
```

The rule is as cheap as it gets: a content word outside a closed greeting
vocabulary. That is deliberate. A gate is a classifier, and a cheap rule whose
error rate you have measured beats an expensive one whose error rate you have
not. `/gate` prints both directions against Part 09's 26 labelled turns:

```
refused a real question : 0
retrieved needlessly    : 1
    e02  'no thanks, the other one'
```

The one false positive carries the ordinary content word "other". It stays in
the report rather than being tuned away, because a labelled set that contains
only the cases the rule gets right measures the choice of cases.

The two directions are not symmetric in cost, either. A needless retrieval
wastes a scan; a refused question returns nothing to somebody who asked
something the corpus could answer, which is a worse failure than the one the
gate was added to remove. Ship both numbers.

## 2. A grounding check on every answer

Every figure and every name in the reply is looked for in the retrieved context,
on token boundaries. An unsupported claim is flagged in place:

```
   unsupported: 45, Klarna (0/2 claims traced to the retrieved text).
   The check reads figures and names only.
```

Three properties, and the third is the one that matters.

The floor is **1.0**. One fabricated figure is the whole failure; 0.8 on a
two-figure answer permits one invention.

The match is on token boundaries. A plain substring test finds a fabricated `2`
inside `SKU-0902` and inside `150.00`. That was a real bug in the first version
of this check, and it reported a made-up two-day delivery estimate as supported.

And it **abstains** rather than passing when there is nothing checkable.
`support_line()` returns `None` on an abstention, so the product says nothing
rather than saying "grounded". Printing a pass for a check that did not run
teaches a user to trust it. This is Part 06's function-word gate arriving from a
different direction: a metric has a domain of validity.

## 3. `/blame` — the ladder on the last turn

```
last turn: 'How many days do I have to return an unused item?'
    gate: retrieved (5 chunk(s), 2158 chars)
    grounding: abstained -- no figures or names to check
    the other five rungs need to know what the answer should have
    been. Say what you expected -- /blame 14.00 -- to run the whole ladder.
```

This is the asymmetry that a dashboard built on the ladder has to respect. Live,
only the bottom of it is decidable: whether retrieval ran, and whether the
answer's claims are in the context, are facts about the turn. The five rungs
above — is it in the corpus, did the chunker keep it, did top-*k* return it, did
the budget cut it, did the reader use it — all need to know what the answer
should have been, and production traffic has no gold labels.

So the command reports what it can and names what it cannot, and takes the
expected fact as an argument for the rest. `/blame 14.00` runs the whole ladder.
That is the workflow a support engineer actually has, and it is more honest than
inventing a diagnosis to fill a field.

## 4. `/catalogue` — the probes, on every build

```
19 probes through this build:

    stage             failure               n
    before retrieval  needless-retrieval    0
    before retrieval  gate-miss             0
    corpus            unanswerable          3
    chunking          boundary-damage       0
    retrieval         retrieval-miss        0
    assembly          assembly-loss         0
    generation        dilution              0
    generation        ungrounded            0
    —                 answered             16
```

Two deliberate omissions, both stated in the output.

It skips the probes written against Part 09's engineered failure corpus, which
is not part of this product's knowledge base. Reporting them as `unanswerable`
would be correct and useless.

And it does not call a model, so the "answer" is the assembled context and the
two generation rungs read zero. What it measures is therefore the **ceiling**:
whether the pipeline put the answer in front of the model at all. That is the
half you can check on every commit for free, and the half no amount of prompting
recovers.

Sixteen of nineteen, against seven of twenty-two for the naive pipeline the
chapter catalogues. The two runs score different probe subsets, so that is not a
like-for-like margin — but the direction is the product's configuration doing
real work: structural chunks keep a heading attached to its paragraph, and the
hybrid arm's lexical side finds the SKU codes a dense arm averages away. The
three that remain are the three questions nothing in the corpus answers, which
is the correct number.

## The recording, layered

The demo needs vectors for Part 09's 26 probe questions, and Part 07's recording
does not have them. The temptation is to regenerate one file covering both,
which is how two recordings end up claiming the same texts and disagreeing about
them a year later. Instead:

```python
RecordedEncoder(
    VectorStore.read(part07_stem),
    extra=(VectorStore.read(part09_stem),),
)
```

One file per part, stacked, each saying exactly what it covers. `RecordedEncoder`
refuses to layer stores from different models or dimensions, because vectors
from two encoders in one space produce rankings that look ordinary and are
noise.

## What is still broken

Three things, all Part 10's.

The gate cannot resolve `"what about those?"`. It passes — "about" is a content
word — and it should, because it *is* a question. Retrieving for it is still
useless, because the referent is in the previous turn rather than in the words.
That is query rewriting.

The retriever returns the five most similar chunks and similarity is not
relevance. `/catalogue` reaches only the ceiling — no model runs — so the two
generation rows it prints are structurally zero, and the chapter's five
`dilution` rows are the ones a reranker is for.

And the grounding check is lexical, so a fluent, wrong, entirely qualitative
answer passes it. Structural citations are Part 10; a judged groundedness score
is Part 11.

## Files

- `capstone/app.py` — v0.9, from v0.8 with the gate, the check, `/blame`,
  `/catalogue` and `/gate`
- `data/probes.json` — 26 labelled turns, committed
- `data/vectors-bge-small-en-v1.5.{bin,json}` — the layer over Part 07's
  recording
