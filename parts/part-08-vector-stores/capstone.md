# Capstone increment — v0.7 → v0.8

Code: [`capstone/app.py`](capstone/app.py)

```bash
FSLLM_PATH=local uv run python parts/part-08-vector-stores/capstone/app.py
FSLLM_PATH=fake  uv run python parts/part-08-vector-stores/capstone/app.py --demo
```

## What changed

| | v0.7 (Part 07) | v0.8 |
|---|---|---|
| Retrieval | one arm | dense **and** BM25, combined |
| Recall @5 | 0.940 dense / 0.860 bm25 | **0.980** |
| Refusal gate | top score vs floor | an arm's **raw** score vs floor |
| Provenance | article, chunk, score | plus **which arm found it** |
| Index | exact scan, unstated | exact scan, **measured and reported** |
| Corpus | its own `data/` | Part 07's, shared |

```diff
 retriever: Retriever
-if fastembed_available():
-    retriever = DenseRetriever(fastembed_encoder(BGE_SMALL))
+gate: Retriever
+dense = encoder or (fastembed_encoder(BGE_SMALL) if fastembed_available() else None)
+if dense is not None:
+    gate = DenseRetriever(dense)
+    retriever = HybridRetriever(
+        gate, Bm25Retriever(), weight=HYBRID_WEIGHT, depth=RETRIEVAL_DEPTH
+    )
```

## The gain, and its interval

```
retriever              all   lexical   paraphrase
dense (bge)          0.940     1.000        0.906
bm25                 0.860     0.944        0.812
hybrid (w=0.5)       0.980     1.000        0.969

hybrid - bm25:        +0.120 [+0.040, +0.220] significant p=0.031
hybrid - dense (bge): +0.040 [+0.000, +0.100] inside the noise p=0.500
```

Both lines are worth reporting; only one is worth acting on. The version ships
anyway — hybrid never scored *worse* than either arm on any slice, it costs one
extra lexical scan, and the paraphrase column moves six points. But the
changelog says "no measured difference against the dense arm", because a
version note that reports the first line and not the second is how a coin toss
becomes a feature.

## The bug this version had to fix

v0.7 refused when `hits[0].score` fell below a floor. Drop a `HybridRetriever`
into that line and the refusal quietly stops happening:

```
 combined    gate   question
    1.000   0.824   How many days do I have to return an unused item?
    1.000   0.888   How long do business accounts have to return an item?
    0.986   0.695   If a courier leaves my parcel sitting in a warehouse …
```

Min-max normalisation puts each arm's best hit at 1.0 by construction, so the
combined top score is pinned between the weight and 1.0 **whatever was asked**
— including a question the corpus cannot answer at all. A number that does not
move is not a threshold.

So the gate moved off the ranking and onto an arm:

```python
def best_score(self, question: str) -> float:
    """The gate: the best **raw** score from one arm, on its own scale."""
    found = self.gate.search(question, 1)
    return found[0].score if found else 0.0
```

The same change killed v0.7's trailing filter, `score >= floor * 0.8`, which
compared a normalised number in `[0, 1]` against a cosine threshold and would
have cut every chunk or none. The gate is the threshold; above it, the k best
are the k best.

**This is the general shape, not a quirk of this app.** Any score you normalise
per query stops being comparable across queries, and every threshold downstream
of it silently changes meaning. Part 10's rank fusion has the same property and
the same remedy: keep the decision on a scale that means something.

## Provenance now includes the arm

```
where each result came from:
    0.986  returns-window#0           both    dense 0.97 / bm25 1.00
    0.873  returns-window#1           both    dense 0.79 / bm25 0.95
    0.500  delivery-missing#0         dense   dense 1.00 / bm25 0.00
    0.395  billing-payment-methods#0  sparse  dense 0.00 / bm25 0.79
    0.388  recycling-weee#0           both    dense 0.08 / bm25 0.69
    2 of 5 came from one arm alone
```

Over the frozen fifty that ratio is 85 of 250 — about a third. It is the number
that says whether the second arm is doing work: near zero and the combination is
an expensive re-sort, and one arm would do.

## The index it does not have

```
131 chunks, searched exactly: 131 comparisons per query.
    verdict: do not build one (threshold 2,000 chunks)
```

Every retrieval tutorial in the audited pool builds an approximate index. None
of them measures whether it helped. On this corpus it does not: the best
configuration saves a bit over half the comparisons and loses recall doing it,
and probing every cell costs *more* than the flat scan it replaced.

`/index` reports that decision rather than leaving it implicit, with the
threshold the measurements in this part actually support. A product that
silently does not have an index looks the same as one that never considered it.

## What v0.8 still cannot do

It retrieves for **every** turn, including "hello", and it still cannot tell a
good chunk from a plausible one beyond a similarity floor on one arm. The
combination is a score fusion, so a chunk ranked second by both arms can lose to
one ranked first by neither — Part 10's rank fusion is the repair. And nothing
here reranks: the five chunks that go into the prompt are the five the retriever
liked, in the order it liked them.

Part 09 takes the first of those.
