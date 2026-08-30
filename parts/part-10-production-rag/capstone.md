# Capstone v0.9 → v0.10

**Every upgrade is a flag, and the flags have numbers on them.**

Part 10 adds five techniques to the product. Four of them measure as worth
nothing on this corpus. All five ship, because a technique measured as worthless
on 145 chunks is a technique you will want to re-measure at 145,000, and code you
deleted cannot be re-measured.

```bash
FSLLM_PATH=local uv run python parts/part-10-production-rag/capstone/app.py
FSLLM_PATH=fake  uv run python parts/part-10-production-rag/capstone/app.py --demo
```

## 1. Rank fusion replaces the weighted score sum

```python
retriever = (
    MultiQueryRetriever(arms=(dense, Bm25Retriever()), depth=RETRIEVAL_DEPTH)
    if fuse
    else HybridRetriever(dense, Bm25Retriever(), weight=HYBRID_WEIGHT)
)
```

On the frozen fifty: 0.940 for rank fusion against 0.980 for the weighted sum,
which is `-0.040 [-0.100, +0.000]` — two questions, with an interval that
touches zero. So this is not a quality decision. It is a choice between *a tuned
weight and a per-query normaliser* and *no weight and a scale that does not
move*, and both are defensible.

Rank fusion is the default because the weight was never honestly tunable — Part
08's sweep was a plateau — and because a scale that means the same thing on
every query is worth having even when it buys no recall. `/fuse` switches back,
and `/kb` names which one is running rather than leaving it implicit.

## 2. Query resolution and fan-out

`/rewrite`, on by default. The failure Part 09 named and could not fix:

```
turn      without   with   question
f1t2        False   True   How much is it?
f2t2        False   True   What is the warranty on it?
f5t2        False   True   And what does it cost?
```

Two of five follow-up turns become answerable, five of five with. The turn *is*
a question, so the retrieval gate is right to let it through; its subject is in
the previous turn rather than in the words, which is not something a gate can
see.

The session hands the conversation to the resolver each turn:

```python
self.knowledge.set_history([m for m in self.history if m.role == "user"][:-1])
```

A `Retriever` takes only a query, and a resolver needs the turns before it. The
session owns the history, so the session hands it over — that seam is the one
piece of plumbing this feature needs.

**The rewrites are authored, not recorded.** `load_rewrites` refuses a file that
does not declare how it was made, so the product cannot quietly report a
hand-written ceiling as a model's number. `ModelRewriter` is the same seam with
`call_structured` behind it.

## 3. Cross-encoder reranking, off by default

`/rerank`. Off, and that is the measured configuration rather than a hedge: on
this corpus at 70-word chunks it changes three of fifteen probes and two of
those changes are wrong, for three hundred forward passes a query.

The two it gets wrong are instructive. Asked for the Channel Islands delivery
*surcharge* it prefers the article about the Channel Islands to the table
holding the number; asked how many days to return an item it prefers the
business-account answer to the consumer one. A cross-encoder makes a topical
judgement and these questions turn on a figure.

At 25-word chunks the same model takes the same six near-duplicate questions
from 0.333 to 1.000. **A reranker is worth exactly the headroom the retriever
left it**, and neither half of that sentence is a property of the reranker —
which is why it is a flag and not a decision.

The reranker scores against the question **as asked**, never against a rewritten
variant. A rewrite is a retrieval aid; relevance is judged against what the user
wanted, and reranking against a rewrite scores the rewriter.

## 4. Citations that are checked

Every answer is verified against the passages it names:

```
Q: How much does the Northgate HDMI Cable 5m cost?
A: The Northgate HDMI Cable 5m supports 4K at 120Hz … [1]
   1/1 claims verified, coverage 100%, 0 misattributed
   same answer, different marker: 0/1 verified, 3 misattributed
```

The second line is what v0.9 could not see. Its groundedness check asked whether
a claim appeared anywhere in the prompt, and it did — in a different passage
from the one the answer pointed at. **Locality is the whole of what a citation
buys over a groundedness score.**

`/cite` prints the per-claim breakdown and names its own domain: figures and
names, nothing else. A fluent, wrong, entirely qualitative answer passes, and
saying so is the part that keeps the number honest.

## 5. `/ablate` — the command that stops a technique shipping on reputation

Every combination of the three flags, over Part 09's probes:

```
configuration                ok   of
none                         16   19
rerank                       16   19
rewrite                      16   19
rewrite+rerank               16   19
fuse                         16   19
fuse+rerank                  16   19
fuse+rewrite                 16   19
fuse+rewrite+rerank          16   19
```

Nothing moves. Eight configurations, the same sixteen answers, the same three
questions the corpus genuinely cannot answer.

Two things about that table. It measures **context sufficiency** — did the
answer reach the prompt — rather than calling a model twenty-two times a row, so
what it reports is the ceiling; that is the half you can afford to check on
every commit. And a flat column is a *result*: before this part the honest
position on all three flags was "no idea", and after it the position is "not on
145 chunks, and here is the measurement that would change my mind".

The follow-up conversations are the exception, and they are not in this table
because a probe with no history cannot exercise a resolver. `/rewrite` earns its
place on the five turns in `data/followups.json` and nowhere else, which is
exactly the shape of an honest feature justification.

## Files

- `capstone/app.py` — v0.10, from v0.9 with the three flags, `/cite` and
  `/ablate`
- `data/rewrites.json`, `data/followups.json` — authored, and they say so
- `data/rerank-ms-marco-MiniLM-L-6-v2.json` — 20,227 recorded scores
- `data/vectors-bge-small-en-v1.5.{bin,json}` — the third layer over Parts 07
  and 09

## What is still broken

Part 11's, all of it. The citation check is lexical, so it cannot tell a fluent
wrong answer from a right one. The ablation measures a ceiling, so it cannot
tell you what the model did with the context it got. And nothing here notices
that the corpus was right when it was indexed and may not be now.
