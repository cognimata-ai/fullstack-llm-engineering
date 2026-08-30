---
title: "Production RAG: five upgrades, and what four of them cost"
subtitle: "Part 10 · Stage 2 — Giving it your data"
author: "Cognimata · Fullstack LLM Engineering"
---

# The part where everything is supposed to get better

Part 09 ended with a naive pipeline, a probe set, and a ladder that says which
stage a wrong answer came from. This is the part where the fixes arrive: rewrite
the query, ask it several ways, fuse the results by rank, rerank with a
cross-encoder, and make the answer cite its sources.

Every one of those is a good technique. Four of the five move nothing on this
corpus, and this chapter is mostly about how you would know.

That is not a complaint about the techniques. It is the thing the ladder was
built for. Each upgrade goes on **alone**, the twenty-two probes run again, and
the tally is compared row to row — so "the reranker helped" has to become "four
failures moved out of generation" or it does not get to be a claim.

## The one the pool gets wrong

Reciprocal Rank Fusion is where to start, because there is a from-scratch
implementation in the audited pool and it is broken.

It takes an array of BM25 scores in **corpus order**, an array of vector scores
in **similarity order**, min-max normalises both, and adds them elementwise. The
arrays are the same length. The arithmetic runs. Element *i* of the sum is one
document's lexical score plus a *different* document's semantic score, and the
ranking that comes out is a plausible-looking list of unrelated chunks.

Reproduced on this corpus, for "How much does the Northgate HDMI Cable 5m
cost?":

```
dense top 3   sku-0908#0  sku-0907#0  sku-0908#3
bm25  top 3   sku-0908#0  sku-0908#3  sku-0908#1
misaligned    delivery-   billing-    delivery-
              missing#1   payment#0   collection#0
```

Both arms agree on the answer. The fusion returns three articles about missing
parcels and payment methods — one of its five results appears in either arm's
own top five. Nothing about the output says so.

**The fix is not a test.** `fuse` takes `Ranked` objects holding `Hit`s, and a
`Hit` carries the chunk it scored, so there is no bare parallel array to
misalign:

```
fuse([Ranked.of("dense", dense_hits),
      Ranked.of("bm25", sparse_hits)])
```

Make the bug unrepresentable rather than testing for it. A test only catches the
instance you thought of; a shape catches the ones you did not.

### What RRF actually is

```
score(d) = Σ 1 / (k + rank + 1)
           over arms that returned d
```

Three properties, and the second is the reason to prefer it to Part 08's
weighted score sum.

**Nothing is normalised, so nothing can leak.** A rank is a rank on every arm
and every query. Part 08 had to min-max each arm because a cosine and a BM25
score are on unrelated scales, and min-max is fitted *per query* — which is what
forced its refusal gate off the combined score and onto an arm's raw cosine.

**The top score is the same on every query.** Two arms agreeing on first place
is `2/(k+1)` whatever else came back. That is a real improvement in
comparability, and it is still not a relevance estimate: both arms always return
something, so a question the corpus cannot answer produces a top RRF score
indistinguishable from one it can. The refusal gate stays where Part 08 put it.

**It is a union, not an intersection.** A document one arm found and the other
missed keeps its place. Discard it and you have thrown away the case for running
two arms.

## And it scores worse

On Part 07's frozen fifty, over the same 131 chunks Part 08 measured:

| retriever | recall | mrr |
|---|---|---|
| dense alone | 0.940 | 0.830 |
| weighted (08) | 0.980 | 0.947 |
| rank fusion | 0.940 | 0.860 |

The first two rows reproduce Part 08's published numbers exactly, which is what
makes the third one worth reading.

```
rrf - weighted:     -0.040 [-0.100, +0.000] p=0.500
rrf - dense alone:  +0.000 [-0.080, +0.080] p=1.000
```

Two questions in fifty, with an interval that touches zero. Not a result — and
not nothing either, because it points the same way as everything else in this
chapter. Under rank fusion the second arm buys exactly zero over the dense arm
alone, and `rescued` says why: over all fifty questions, 89% of the top five
were found by **both** arms, 7% by BM25 alone and 4% by the dense arm alone.
Part 08 asked the same question of its weighted sum and got 17/17/66. The number
is a property of the combination, not of the arms.

So the trade is not quality against quality. It is *a tuned weight and a scale
that moves* against *no weight and a scale that does not*. On a corpus where
one arm is much stronger, RRF's democracy costs you the thing that made it
stronger; where the arms are comparable, it removes a knob nobody could tune
honestly anyway.

### The constant, which is not tuned here either

| k | recall | mrr |
|---|---|---|
| 1 | 0.980 | 0.885 |
| 5 | 0.960 | 0.870 |
| 20 | 0.940 | 0.860 |
| 60 | 0.940 | 0.860 |
| 1000 | 0.940 | 0.860 |

Flat from 20 upwards. The published 60 is not the best value here; `k=1` is, by
two questions.

What the column does show is the *direction*, and it is worth understanding
rather than memorising. At rank *j* a document scores `1/(k+j+1)`, so a small
`k` widens the gap between adjacent ranks and a large one flattens it. Two arms
placing a document sixth beat one arm placing another first exactly when
`k > 4`. So 60 is deep in consensus territory: it is a bet that agreement
between arms is more informative than one arm's conviction. This corpus mildly
prefers conviction. Quote 60 because it is the published default and the
difference is unresolvable at fifty questions, not because it won.

## Rewriting: the one that moves something

Part 09 named a failure it could not fix. A follow-up turn — "How much is it?" —
*is* a question, so a retrieval gate correctly lets it through, and its subject
is in the previous turn rather than in the words.

Five conversations, each ending in a real pronoun, with the fact each turn
needs pinned the way Part 09 pins them:

```
turn    without   with   question
f1t2      False   True   How much is it?
f2t2      False   True   What is the warranty on it?
f3t2       True   True   How long for the money to come back?
f4t2       True   True   How long do I have to buy one?
f5t2      False   True   And what does it cost?
```

Two of five without resolution, five of five with.

The first draft of these conversations did not work, and the reason is the more
useful half of the story. "And for business accounts?" and "What about the
Channel Islands?" *read* like pronoun follow-ups and are not — they name their
subject, so a lexical arm finds the right document with no history at all, and
four of five turns passed the "needs resolution" test by accident. The fixture
generator now **checks** the property instead of assuming it, on BM25 alone,
and refuses to write a conversation whose second turn already works. The two
rows above that still say `True` are ones the dense arm bridges: an embedding of
"How long do I have to buy one?" sits near the warranty documents even without
knowing which product — the semantic arm earning its keep, in a place nobody
would have looked.

### Fan-out, which is not monotone

Asking the same thing several ways and fusing the results, on the fifteen
answerable probes:

```
variants    k=1     k=3     k=5   retrievals
       1  0.933   1.000   1.000           30
       2  1.000   1.000   1.000           60
       3  0.867   0.933   1.000           90
```

Saturated at k=5 before the fan-out is switched on, so the only column with
anything to say is the first — and read it: two variants reach 1.000 and a
**third takes it back down**.

Fan-out is not monotone, and the arithmetic is the same arithmetic as the
constant above. Every extra phrasing is another twenty documents entering the
fusion, and a document that three variants each rank tenth outscores one that a
single variant ranks first. The property that makes RRF prefer consensus
between *arms* makes it prefer consensus between *phrasings*, and the third
phrasing is the one you were least sure about.

The cost is linear and permanent: one retrieval per variant per arm, on every
query, forever.

### Both of those numbers are ceilings

The rewrites behind them are authored, not recorded. Part 07 records its encoder and this part records its cross-encoder, because
both are deterministic functions this repository can run offline. A rewriter is
not: it is a generative call whose output moves when a vendor ships a
checkpoint.

So the rewrites are hand-written, the file says `"source": "authored"`, and
`load_rewrites` refuses a file that does not say. That is weaker than a
recording and it is the more useful experiment: a hand-written rewrite is close
to the best a rewriter could plausibly produce on a fixed probe set, so what it
buys is an **upper bound**. A ceiling worth less than its latency is a decision
you can take without an API key. `ModelRewriter` is the same seam with
`call_structured` behind it; swap it in and the numbers become that model's.

## Reranking, and the headroom it needs

A bi-encoder embeds the query and the passage separately, which is why a corpus
can be indexed once. A cross-encoder reads the pair together in a single forward
pass, which is why it is better and why it cannot be indexed — the cost is one
model call per **candidate**, at query time, on every request.

`Xenova/ms-marco-MiniLM-L-6-v2` through fastembed: 80MB, ONNX, CPU, no torch.
Recorded here as 20,227 query–passage scores so every configuration replays
offline.

Sweeping the depth on the structural arm, over fifteen probes:

| depth | answer 1st | kept | mean move | calls |
|---|---|---|---|---|
| off | 0.933 | — | — | 0 |
| 3 | 0.867 | 0.600 | 0.000 | 45 |
| 5 | 0.867 | 0.387 | 0.000 | 75 |
| 10 | 0.867 | 0.280 | 0.707 | 150 |
| 20 | 0.867 | 0.253 | 3.013 | 300 |

MRR tracks the first column exactly — 0.967 off, 0.933 at every depth — so it is
left out rather than printed twice.

Note first that *presence at k=5* is 1.000 with and without, so the obvious
metric has nothing to say. A reranker reorders; measure the order.

Then note that it makes things **worse**, at every depth, for three hundred
forward passes a query. Three probes move and they are worth naming:

- **b01**, "the delivery surcharge for the Channel Islands" — the reranker
  prefers the article *about* the Channel Islands to the table that holds the
  surcharge. Topically right, factually wrong.
- **k01**, "how many days to return an unused item" — it prefers the
  business-account answer, sixty days, to the consumer one, thirty. The
  near-duplicate trap, and it walks straight into it.
- **k06**, "when is my card actually charged" — promoted correctly, second to
  first.

Two wrong, one right. A cross-encoder makes a *topical* judgement, and these
questions turn on a figure rather than a topic.

### The measurement that changed this chapter

The plan for this part was to show a reranker failing on chunks that do not
carry their own context — a price sentence with no product name in it, so
nothing binds the query to the passage. The hypothesis was reasonable and the
mechanism is real: scored by hand, a bare warranty sentence beats a bare price
sentence for a price question, and a heading-prefixed chunk beats both.

Measured on the corpus, both shipped chunkers scored 1.000 either way.

The reason is arithmetic again. A 70-word window starting at the top of a
200-word product page carries the page's *title*, so even the naive fixed-window
arm hands the reranker a chunk that names its product. The failure the chapter
was going to demonstrate does not occur here, under either arm, and the first
draft asserted it anyway.

Isolating it needed a third chunk size — 25 words, roughly sentence level, which
plenty of pipelines use — where the price parts company with the product name:

| arm | words | retrieved 1st | reranked 1st |
|---|---|---|---|
| structural | 70 | 1.000 | 1.000 |
| fixed | 70 | 1.000 | 1.000 |
| narrow | 25 | 0.333 | 1.000 |

And the answer is the **opposite** of the hypothesis. On the narrow arm
retrieval puts the answering chunk first twice in six, and the same
cross-encoder that changes nothing on the 70-word arms takes it to six in six.

**A reranker is worth exactly the headroom the retriever left it.** Where
retrieval is already right it is a cost and a risk — the depth sweep above.
Where retrieval is scattered it is transformative. Neither half of that sentence
is a property of the reranker, which is why "does reranking help" is not a
question with an answer.

## The ladder

Part 09's twenty-two probes, one upgrade per row:

```
configuration           ok  absent boundary  miss  dilution
v0.9 (fixed chunks)     11       3        3     0         5
+ structural chunks     12       3        0     0         7
+ rrf fusion            12       3        0     0         7
+ query rewrite         12       3        0     0         7
+ fan-out               12       3        0     0         7
+ rerank                12       3        0     0         7
```

One upgrade moves the `ok` column and it is the one Part 10 did not add. Part
07's chunker takes all three boundary failures. Fusion, rewriting, fan-out and
reranking move nothing at all — which is consistent with every measurement
above, and is the reason to have made them.

The three `absent` rows are correct: those questions have no answer in the
corpus, and a pipeline that started answering them would be worse.

The row worth staring at is the second. Three boundary failures become **one
answer and two dilutions**. Fixing the chunker put the table in the prompt, and
the reader still could not read a table. A failure that moves *down* the ladder
has not been fixed; it has been handed to the next stage. Without the ladder
that shows up as "recall improved and quality did not", which is the sentence
that starts a month of tuning the wrong component.

## Citations, and the difference from a footnote

A citation is a **claim about provenance**: this sentence came from that
passage. Like any claim it is either true or false, and the whole value of it is
that it can be checked. A model asked to cite its sources emits `[3]` with no
more difficulty than it emits the sentence.

Part 09's groundedness check asked whether a claim appeared anywhere in the
prompt. `verify` asks whether it appears in the passage the answer *named*, and
the gap between those two questions is a whole category of failure:

```
                 verified  misattr.  unsupp.  dangling
as written              1         0        0
cited elsewhere         0         3        0
fabricated              0         0        1
dangling                0         1        0        [99]
```

Row two is the one Part 09 could not see. The figure was in the prompt — in a
different passage from the one the answer pointed at. A whole-prompt
groundedness score calls that correct. **Locality is what a citation buys that
a groundedness score cannot.**

`CitingReader` produces citations that are correct by construction: it takes a
sentence out of a known passage and appends that passage's number, so seven of
seven claims verify with nothing misattributed. That is the floor, not an
achievement. A citing model scoring below an extractive reader is not failing at
something hard; it is failing at the part that needed no intelligence.

What the check still cannot see is the same thing Part 09's could not: a fluent,
wrong, entirely **qualitative** sentence with a marker on it. It reads figures
and names, and it reports how many claims it was able to check so the number
cannot be read as more than it is. Judged groundedness is Part 11.

## A bug worth keeping

The claim scanner originally matched digits: `\d[\d,]*(?:\.\d+)?`. Given "The
Cable 5m carries a 2-year warranty" it produced the claims `5` and `2` — and
`fact_in` matches on **token boundaries**, so it then looked for a standalone
`5` in a passage that says `5m`, and reported the answer's own source sentence
as unsupported. Four of seven claims failed against the passage they were
literally copied from.

The fix is to capture the unit with the figure, so a claim is extracted in the
shape it will be looked for. Both the citation check and Part 09's groundedness
check had it, and both have a regression test now.

It is the same class of mistake as the fusion bug at the top of this chapter:
two representations of the same thing that agree in type and disagree in
meaning. The fusion version misaligns an index; this one misaligns a token
boundary. Neither errors.

## What to take from a part where nothing worked

Four techniques, correctly implemented, measured on a real corpus with a frozen
probe set, moving nothing. It would be easy to read that as a corpus too small
to reward them, and that is probably true — 57 documents and 145 chunks is not
where fusion and reranking earn their reputations.

But "probably true" is the point. Before this part, the honest position on all
four was *no idea*. After it, the position is: on this corpus, at this size,
with these numbers and these intervals, they cost more than they return, and
here is the one measurement that would flip each of them —

- **fusion**, if the arms disagreed more: 89% of the top five came from both.
- **fan-out**, if `k` were smaller: at `k=1` two variants did help.
- **reranking**, if the chunks were smaller: at 25 words it went 0.333 to 1.000.
- **rewriting**, which did work, on the three follow-ups that needed it.

That is what a measured null result is worth, and it is why every one of them
ships behind a flag in the capstone rather than being deleted.

## What Part 11 gets

An ablation harness, a probe set that survived four techniques without moving,
and a citation check with a stated domain of validity — plus the observation
that made all of it necessary: the metric you are looking at determines the
conclusion you reach. Presence at k=5 said reranking was free. Order said it
was harmful. Both were computed from the same run.

Part 11 is golden sets and honest metrics: what a judged evaluation adds over a
lexical one, how many cases it takes before a judged difference means anything,
and the two failures this part could not see — a fluent wrong answer, and a
corpus that has quietly gone stale.
