% Vector stores: what an index costs, and what it costs you
% Part 08 · Stage 2 — Giving it your data
% Cognimata · Fullstack LLM Engineering

## An index is one trade

**Recall, sold for comparisons.** That is all it is.

- Exact search: one comparison per stored vector, always right
- Approximate: looks at a fraction — and the fraction it skips is
  where the answer sometimes was
- Both halves of that trade are usually unmeasured

Fourteen hours, free end to end, and the first result is uncomfortable.

## The measurement nobody runs

Across 41 audited repositories, **not one** measures ANN recall against
exact ground truth while sweeping the parameters that control it.

- `dipakkr` asserts numbers in a table — no corpus, no code
- `jamwithai` sets `ef_construction=512`, `m=16`, with the comment
  *"higher value = better recall, slower indexing"*

That comment is a **direction**. It is not a number.

::: notes
jamwithai's code is real, working and MIT-licensed — that is what makes it
instructive rather than a straw man. Its indexer records no build time, no
index size, and never checks after indexing that the index returns what the
exact scan would.
:::

## Ground truth already exists

It feels circular: measuring an index needs a full scan, which is the
thing the index avoids.

It is not. The scan runs **once, offline, over a frozen question set**.
After that every parameter change is scored for free.

```python
wanted = {n.position for n in exact[:k]}
found = {n.position for n in approx[:k]}
recall = len(wanted & found) / len(wanted)
```

## Two numbers, chosen deliberately

- **Quality: recall@k as a set, not a ranking.** A reranker can fix
  order. Nothing can put back a chunk that never came out.
- **Cost: comparisons, not seconds.** Wall-clock is not reproducible;
  a graded test that asserts on timing is a flaky test.

End-to-end recall is at most the chunker's times the index's — which is
why both parts measure the same shape.

## IVF on 131 real chunks

| nprobe | recall | compares | speedup |
|---|---|---|---|
| 1 | 0.640 | 29.3 | 4.5x |
| 2 | 0.880 | 41.3 | 3.2x |
| 4 | 0.972 | 59.8 | 2.2x |
| 8 | 1.000 | 94.3 | 1.4x |
| 16 | 1.000 | 147.0 | 0.9x |

::: notes
nprobe=16 with nlist=16 opens every cell, so it is exact — and costs 147
comparisons against the flat scan's 131, because the centroid comparisons are
pure overhead once nothing is skipped. It is exact and slower than having no
index. Sort by recall and it wins.
:::

## So the decision rule has two clauses

An index must clear a **recall floor** *and* be **enough cheaper** to
repay itself.

```python
gain = flat.comparisons / point.comparisons
if point.recall < floor or gain < min_speedup:
    reject(point)
```

Writing the second clause down is most of what this part is for.

## HNSW: a graph you can walk

| Knob | Controls | Paid at |
|---|---|---|
| `m` | links per node | build, memory |
| `ef_construction` | build beam | build |
| `ef_search` | query beam | query |

::: notes
Every vector is a node linked to some of its near neighbours; a search enters at
a fixed point and walks greedily downhill. The layers make it coarse-to-fine —
each node is in level 0, a sample in level 1, a sample of those in level 2 — so
a query crosses the space in a few hops at the top and refines at the bottom.
These are the three knobs that get copied from a tutorial.
:::

## The bug only recall can see

Keeping a node's **nearest** `m` candidates is the obvious rule.

- Long links between clusters are always the least similar
- So they are always the ones dropped
- The graph separates into islands; the entry point is in one

**55 of 131 nodes unreachable. Recall 0.084.** Every unit test passed.

## The fix is coverage, not closeness

```
for score, other in ranked:
    covered = (
        dot(vectors[other], vectors[c])
        for c in kept
    )
    if all(score > s for s in covered):
        kept.append(other)
```

Keep a candidate only if it is closer to the base than to anything
already kept — plus twice the degree budget on layer 0.

131 of 131 reachable. Recall 0.864–1.000.

## Where approximating starts to pay

| n | index | recall | compares | speedup |
|---|---|---|---|---|
| 500 | ivf-4 | 0.936 | 112.7 | 4.4x |
| 4000 | ivf-4 | 0.944 | 332.5 | 12.0x |
| 500 | hnsw-64 | 1.000 | 287.4 | 1.7x |
| 4000 | hnsw-64 | 0.856 | 320.0 | 12.5x |

::: notes
Two readings. The expected one: the value of approximating grows with n. The
unexpected one: held at a fixed ef_construction=100, HNSW's recall goes 1.000,
0.984, 0.968, 0.856 as n grows. The parameters do not transfer across corpus
sizes — a config lifted from a tutorial was tuned on somebody else's n.
:::

## The number jamwithai's config does not have

| ef_constr. | recall | compares | build cmp |
|---|---|---|---|
| 16 | 0.592 | 214.6 | 2,010,364 |
| 32 | 0.760 | 233.3 | 2,382,477 |
| 64 | 0.928 | 313.3 | 2,951,110 |
| 100 | 0.968 | 324.5 | 3,395,484 |
| 200 | 0.984 | 362.5 | 4,232,639 |

::: notes
"Higher = better recall, slower indexing" is exactly right from 32 to 100:
twenty-one points of recall for forty per cent more build work. It stops being
right from 100 to 200 — one and a half points for a quarter more — and keeps
not being right all the way to 512.
:::

## Hybrid search: why

Part 07 measured the reason. Neither arm dominates.

```
              lexical   paraphrase
bm25            0.944        0.812
dense (bge)     1.000        0.906
```

Real traffic is a mix, so choosing one arm is choosing which half of it
to serve badly.

## Hybrid search: how, and what it buys

```
hybrid (w=0.5)  all 0.980  lex 1.000  para 0.969

hybrid - bm25:  +0.120 [+0.040, +0.220] p=0.031
hybrid - dense: +0.040 [+0.000, +0.100] p=0.500
```

Normalise **each arm separately**, then weight. Merge as a **union** — a
chunk one arm missed keeps its place.

Both lines get reported. Only one gets acted on.

## Is the second arm working?

```
dense only   42  (17%)
bm25 only    43  (17%)
both        165  (66%)
```

A third of the combined list came from one arm alone.

Near zero and the combination is an expensive re-sort — one arm would do.

## The seam that does not close

```
minmax([10.0, 9.0, 8.0])[1] = 0.500
minmax([10.0, 9.0, 1.0])[1] = 0.889
```

Same document, same raw score, two normalised values — the transform
moves per query.

The weight sweep is a **plateau, not a peak**: 0.4/0.5/0.6 all score
0.980. Reading a maximum off it is fitting fifty questions of noise.

::: notes
This broke the capstone's refusal gate. v0.7 refused when the top score fell
below a floor; min-max pins the combined top near 1.0 for every question,
including the ones nothing answers. A number that does not move is not a
threshold, so v0.8 moved the gate onto an arm's raw score. The general repair
is fusing ranks instead of scores — Part 10.
:::

## What the product actually ships

```
131 chunks, searched exactly: 131 comparisons.
    verdict: do not build one
    threshold: 2,000 chunks
```

Not a placeholder — the measured decision. A product that silently has
no index looks identical to one that never considered it.

## What Part 09 gets

A corpus, a frozen eval set, an exact ruler, two index families measured
against it, and a retriever that beats either arm.

Part 09 assembles them into the smallest RAG pipeline that runs — and
catalogues how it fails.

What none of it can do yet: tell a **good** chunk from a **plausible**
one. Similarity is not relevance, and that is Part 10.
