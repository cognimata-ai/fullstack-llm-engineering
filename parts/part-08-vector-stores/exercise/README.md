# Exercise 08 — Measure an index, then decide whether to have one

Building an approximate index is easy and every tutorial does it. Knowing
whether it helped is the part nobody writes, and it is what this exercise is
about. On this repository's own corpus the answer is **no**.

## What to build

Edit `starter.py`. Nothing calls a model or opens a socket.

| Function | Does |
|---|---|
| `recall_at_k(...)` | the ruler: what the index found, against exact search |
| `search_ivf(...)` | probe some cells, and charge honestly for the centroids |
| `select_neighbours(...)` | graph pruning for diversity, not similarity |
| `combine(...)` | fuse a dense and a lexical ranking into one list |
| `choose_index(...)` | decide what to ship, including "no index" |

`fixtures.py` holds the synthetic vectors, the ready-made IVF partition, this
curriculum's real chunks and its frozen fifty questions. You do not edit it.

## Five mistakes the grader is looking for

**Not counting the centroid comparisons.** They are dot products against
vectors of the same width, and leaving them out makes probing every cell look
free. It is not: `nprobe == nlist` is a flat scan *plus* the centroid pass, and
it is measurably slower than having no index. That configuration also has
perfect recall, so it wins any decision rule that sorts on recall — which is
why counting is the difference between a finding and a fiction.

**Pruning graph links by similarity.** Keeping a node's nearest `m` candidates
is the obvious rule and it disconnects the graph. Every node's list fills with
its own tight cluster, the long links between clusters are always the least
similar candidates and so always the ones dropped, and the search can no longer
travel. Writing this part, that version left 55 of 131 nodes unreachable from
the entry point and scored **0.08** recall — while every unit test on the
pruning function itself passed. The grader has a whole-graph connectivity test
because that is the only level at which the bug is visible.

**Intersecting the two arms instead of merging them.** A chunk only the dense
arm found scores zero on the lexical side and keeps its place. Drop it and you
have thrown away the exact case hybrid search exists for: this corpus rescues
about a third of its combined results from one arm alone.

**Combining raw scores.** A cosine sits in about `[0.3, 0.9]`; a BM25 score is
unbounded and corpus-dependent — Part 07 measured 8 to 22 on this corpus.
`0.6 * dense + 0.4 * sparse` on raw numbers is not a weighting, it is an
accident of the second arm's scale. Normalise each arm, per query. Then notice
that this does not actually fix it, which is the next mistake.

**Shipping the highest recall.** The flat scan always has the highest recall,
is always available, needs no build and no memory beyond the vectors, and is
the right answer far more often than the zero examples in the audited pool
suggest. An index has to clear a recall floor **and** be enough cheaper to
repay itself. `choose_index` is where you write that down.

## Running it

```bash
make grade PART=part-08-vector-stores     # red until you finish
```

The whole grader is 63 assertions over five functions and runs in under two
seconds. `fixtures.py` reads Part 07's recorded embeddings, so nothing here
needs a model, a GPU or a network.

Stuck on `select_neighbours`? Read step 2 as a question about coverage — "is
there already a link pointing that way?" — and notice that the comparison is
between two *candidates*, not between each candidate and the base.
