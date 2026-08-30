---
title: "Vector stores: what an index costs, and what it costs you"
subtitle: "Part 08 · Stage 2 — Giving it your data"
author: "Cognimata · Fullstack LLM Engineering"
---

# An approximate answer, and no idea what it approximated

Part 07 left a retriever that compares a question against every chunk in the
corpus and returns the best five. That is exact, it is boring, and on this
corpus it is the right thing to ship.

The reason it does not stay right is arithmetic. Every query costs one
comparison per stored vector, so a corpus that grows tenfold makes every query
ten times more expensive. An approximate nearest-neighbour index breaks that
line by looking at only a fraction of the corpus — and the fraction it skips is
where the answer sometimes was. That is the trade, and it is the only thing an
index is: **recall, sold for comparisons**.

The trade is usually made without measuring either side. Fourteen hours, free
end to end, and the first result is uncomfortable.

## The measurement nobody runs

Across forty-one audited repositories, not one measures ANN recall against exact
brute-force ground truth while sweeping the parameters that control it. The two
sources this part draws on are typical of the two ways that goes wrong.

`dipakkr/ai-engineering-guide` asserts numbers in a table — this index type has
this recall, that one has that latency — with no corpus, no query set and no
code that produced them. `jamwithai/production-agentic-rag-course` is the
opposite and more instructive: it is real, working, MIT-licensed OpenSearch
code, and its HNSW parameters are `ef_construction=512` and `m=16` with the
comment *"higher value = better recall, slower indexing"*. That comment is true
and it is a **direction**, not a number. Nothing in the repository measures
where the direction stops being worth following, and its indexer records no
build time, no index size, and runs no check after indexing that the index
returns what the exact scan would.

This is not sloppiness. It is that measuring properly needs ground truth, and
ground truth for "what are the true five nearest vectors" means a full scan —
which is exactly the thing the index was built to avoid. It feels circular. It
is not: the scan runs **once, offline, over a frozen question set**, and after
that every parameter change is scored against it for free.

Part 07 already built that ground truth. `DenseRetriever` is exact brute force
over the recorded vectors, the corpus is fifty-four articles chunked into 131
pieces, and the eval set is fifty questions frozen with a fingerprint. This part
adds `fsllm.index` — a flat index, an IVF index and an HNSW index in plain
Python — and measures all three against it.

## Two numbers, chosen deliberately

**Quality is recall@k against the exact answer**, treated as a set rather than
a ranking:

```python
def recall_at_k(approximate, exact, k):
    wanted = {n.position for n in exact[:k]}
    found = {n.position for n in approximate[:k]}
    return len(wanted & found) / len(wanted)
```

Order is not scored, because order is recoverable and a miss is not. A reranker
in Part 10 can move a chunk from fifth to first; nothing downstream can put back
a chunk the index never returned. This is the same shape as Part 07's retrieval
recall on purpose, because in production the two multiply: end-to-end recall is
at most the chunker's times the index's.

**Cost is comparisons, not seconds.** Wall-clock on a laptop with a browser open
is not reproducible, CI machines vary by a factor of three, and a graded test
that asserts on timing is a flaky test waiting to happen. The number of vectors
an index chose to look at is deterministic, is the thing the index actually
controls, and scales the same way the latency does. Every index in `fsllm.index`
reports it:

```python
found, stats = index.search(query, k=5)
stats.comparisons  # vectors scored, centroids included
```

The phrase "centroids included" is doing real work there, and the next section
is why.

## Inverted file: partition, then probe

IVF splits the corpus into `nlist` cells by k-means, keeps one centroid per
cell, and at query time scores the query against every centroid, opens the
`nprobe` nearest cells and scans only those. A vector in an unprobed cell is
invisible however close it is. That is not a defect to fix — it is the entire
mechanism.

The partition itself is Lloyd's algorithm — assign every vector to its nearest
centroid, move each centroid to the mean of what it got, repeat — with one
deliberate departure from the textbook. The initial centroids are not random.
`IvfIndex` seeds them at evenly spaced positions in the corpus, because two
runs of a randomly seeded k-means produce two different partitions, and two
different partitions cannot be compared with each other. A benchmark whose
corpus changes between runs is measuring the corpus.

That is a small decision with a large consequence: every number in this part is
reproducible from a seed, which is why the sweeps can be committed as a file
rather than as a claim.

On this corpus's 131 chunks, at k=5, over the fifty frozen questions:

| nprobe | recall | compares | speedup |
|---|---|---|---|
| 1 | 0.640 | 29.3 | 4.5x |
| 2 | 0.880 | 41.3 | 3.2x |
| 4 | 0.972 | 59.8 | 2.2x |
| 8 | 1.000 | 94.3 | 1.4x |
| 16 | 1.000 | 147.0 | 0.9x |

Read the last row twice. `nprobe=16` with `nlist=16` opens every cell, so it
finds the exact answer — and it costs 147 comparisons against the flat scan's
131, because the sixteen centroid comparisons are pure overhead once nothing is
being skipped. **It is exact and it is slower than having no index at all.**

That row is also the one that exposes a decision rule. Sort these configurations
by recall and `nprobe=16` wins; it has perfect recall. Ship it and you have paid
for a data structure, a build step and a rebuild policy to make every query 12%
slower. An index has to clear a recall floor **and** be enough cheaper to repay
itself, and writing that second clause down is most of what this part is for.

## HNSW: a graph you can walk

The other family builds a proximity graph. Every vector is a node linked to some
of its near neighbours; a search enters at a fixed point and walks greedily
downhill until no neighbour is closer. HNSW adds layers — each node appears in
level 0, a sample appears in level 1, a sample of those in level 2 — so a query
descends coarse-to-fine, crossing the space in a few hops at the top and
refining at the bottom.

Three parameters, and they are the ones that get copied:

| Knob | Controls | Paid at |
|---|---|---|
| `m` | links per node | build, memory |
| `ef_construction` | build beam width | build |
| `ef_search` | query beam width | query |

On the same 131 chunks:

| ef_search | recall | compares | speedup |
|---|---|---|---|
| 8 | 0.964 | 78.6 | 1.7x |
| 16 | 1.000 | 91.8 | 1.4x |
| 64 | 1.000 | 143.3 | 0.9x |

Better than IVF at matched recall, and still not worth having: the best row
saves about forty per cent of the comparisons and the corpus is small enough
that forty per cent of nothing is nothing.

### The bug that only recall can see

Building the graph means throwing candidates away, because every node's link
list is capped. The obvious rule is to keep the `m` nearest. It is wrong, and
nothing about the pruning function looks wrong.

Nearest-only pruning fills each node's list with its own tight cluster. The
long-range links — the ones that connect one cluster to another — are always the
least similar candidates, so they are always the ones dropped. The graph
silently separates into islands, the entry point sits in one of them, and every
query returns the best answers *in that island*. Writing this part, that version
left **55 of 131 nodes unreachable** from the entry point and scored **0.08**
recall. Every unit test on the pruning function passed. It has no symptom other
than the number the audited pool never computes.

Malkov and Yashunin's heuristic is the fix, and it selects for coverage rather
than closeness:

```python
for score, other in ranked:  # nearest first
    covered = (dot(vectors[other], vectors[c]) for c in kept)
    if all(score > other_score for other_score in covered):
        kept.append(other)
```

Keep a candidate only if it is closer to the base node than to anything already
kept. A candidate sitting inside an existing neighbour's territory adds nothing;
one in a direction not yet covered is the link that keeps the graph navigable.
Layer 0 also gets twice the degree budget, because it holds every vector and is
the only layer that must stay connected. With both changes, 131 of 131 reachable
and recall from 0.084 to 0.864–1.000 depending on `ef_search`.

The exercise makes you write this function, and the grader's last check builds a
whole graph and asserts it is in one piece.

## Filtering, which is where this gets genuinely hard

An index is only half of a vector store. The other half is everything around
it — persistence, identity, and metadata — and one piece of that interacts
badly enough with approximation to be worth naming here rather than leaving to
the first system that trips over it.

Real queries are rarely "the five nearest". They are "the five nearest **among
documents this user may see**", or "…published this year". There are two ways
to apply that filter and both are compromised.

**Post-filtering** runs the ANN search and then discards results that fail the
predicate. It is simple, it preserves the index, and it returns fewer than k
whenever the filter is selective — ask for five and get one, because the other
four belonged to another tenant. Compensating by retrieving 10k candidates
turns the index back into most of a scan.

**Pre-filtering** restricts the search to the matching subset. On IVF that is
tolerable, because the cells are lists and a list can be filtered as it is
scanned. On a graph it is much worse: the connectivity that makes HNSW work is
a property of the *whole* graph, and walking only through permitted nodes can
strand the search in exactly the way the pruning bug did. Production
implementations handle this and their handling is approximate too.

The honest engineering answer, at the scale most applications are actually at,
is a third option: filter the corpus first and scan it exactly. It costs one
comparison per surviving vector, and if the filter is selective the surviving
set is small — which is the same argument as the rest of this part, arriving
from a different direction.

## Where approximating starts to pay

None of the above says an index is useless — it says it is useless *here*. The
crossover is a property of `n`, so the same measurements run at 500, 1,000,
2,000 and 4,000 synthetic clustered vectors, recorded in `data/sweep.json` by a
committed generator. Clustered rather than uniform on purpose: uniform noise has
no cell boundaries to cut through and no communities to bridge, so it makes
every index look better than it will ever be.

| n | index | recall | compares | speedup |
|---|---|---|---|---|
| 500 | ivf-4 | 0.936 | 112.7 | 4.4x |
| 4000 | ivf-4 | 0.944 | 332.5 | 12.0x |
| 500 | hnsw-64 | 1.000 | 287.4 | 1.7x |
| 4000 | hnsw-64 | 0.856 | 320.0 | 12.5x |

Two things fall out. The first is the expected one: the value of approximating
grows with the corpus, from four times fewer comparisons at 500 vectors to
twelve times at 4,000.

The second is not. Held at a fixed `ef_construction=100`, HNSW's recall goes
1.000, 0.984, 0.968, 0.856 as `n` grows. **The parameters do not transfer across
corpus sizes.** A configuration lifted from a tutorial was tuned, if it was
tuned at all, on somebody else's `n` — and it degrades quietly, because nothing
about a search that returns five results says which two of them are wrong.

### The number jamwithai's config does not have

Build effort against recall, at 2,000 vectors:

| ef_constr. | recall | compares | build cmp |
|---|---|---|---|
| 16 | 0.592 | 214.6 | 2,010,364 |
| 32 | 0.760 | 233.3 | 2,382,477 |
| 64 | 0.928 | 313.3 | 2,951,110 |
| 100 | 0.968 | 324.5 | 3,395,484 |
| 200 | 0.984 | 362.5 | 4,232,639 |

"Higher value = better recall, slower indexing" is exactly right in the top half
of that table: 32 to 100 buys twenty-one points of recall for forty per cent
more build work. It stops being right in the bottom half, where 100 to 200 buys
one and a half points for a quarter more, and it keeps not being right all the
way up to 512. The direction is not wrong. It is just not a number, and a
parameter without a measurement is a guess with a comment attached.

`m` behaves the same way — 4, 8 and 16 links per node score 0.952, 0.968 and
0.992 while the graph's memory goes 73K, 135K and 260K on top of a 375K vector
store. Doubling `m` doubles the graph and buys a recall difference this eval set
cannot resolve.

## Two retrievers, one result list

The second half of the part is a different kind of win, and a cheaper one.

Part 07 measured the fact that makes it necessary. On the frozen fifty, BM25
scores 0.944 on the eighteen questions that reuse the document's wording and
0.812 on the thirty-two paraphrases; the dense encoder scores 1.000 and 0.906.
Neither dominates. Real traffic is a mix, so choosing one arm is choosing which
half of it to serve badly.

Hybrid search runs both and merges the results. `fsllm.hybrid` does it in the
way vector stores actually do it — normalise each arm's scores, then weight:

```python
dense_scores = normalise([h.score for h in dense_hits])
sparse_scores = normalise([h.score for h in sparse_hits])
total = weight * dense + (1 - weight) * sparse
```

Two details in that decide whether it works. First, **each arm is normalised on
its own**: a cosine sits in about `[0.3, 0.9]` and a BM25 score is unbounded —
8 to 22 on this corpus for answerable questions — so combining raw numbers is
not a weighting, it is an accident of the second arm's scale. Second, the merge
is a **union**: a chunk one arm did not return scores zero on that side and
keeps its place, because the document one arm cannot see is the entire reason
for running two.

On this corpus, at k=5:

```
retriever              all   lexical   paraphrase
dense (bge)          0.940     1.000        0.906
bm25                 0.860     0.944        0.812
hybrid (w=0.5)       0.980     1.000        0.969
```

And the discipline Part 03 built, applied to it:

```
hybrid - bm25:        +0.120 [+0.040, +0.220] p=0.031
hybrid - dense (bge): +0.040 [+0.000, +0.100] p=0.500
```

Hybrid beats the weaker arm by a margin fifty questions can see and the stronger
one by a margin they cannot. Both lines belong in the report; only the first
belongs in a decision. The version ships anyway — it never scored worse on any
slice and the paraphrase column moves six points — but "no measured difference
against the dense arm" goes in the changelog, because reporting the first line
and not the second is how a coin toss becomes a feature.

There is one more number worth having, and it is the one that says whether the
second arm is doing work at all:

```
dense only    42   (17%)
bm25 only     43   (17%)
both         165   (66%)
```

A third of the combined list came from one arm and was missed by the other. Near
zero and the combination is an expensive re-sort — one arm would do, and you
would find that out by measuring rather than by believing the architecture
diagram.

## The seam, which does not close

Now the part of hybrid search that is a real limitation rather than a bug.

Min-max normalisation is computed over the result set, so:

```
minmax([10.0, 9.0, 8.0])[1] = 0.500
minmax([10.0, 9.0, 1.0])[1] = 0.889
```

Same document, same raw score of 9.0, two different normalised values —
because what else came back changed. The transform moves per query, so a weight
tuned across queries is averaging over a moving target. Z-scoring keeps more of
the shape and has the same property; on this corpus it scores 0.960 against
min-max's 0.980.

The weight sweep says the same thing in a different voice:

```
0.2   0.3   0.4   0.5   0.6   0.7   0.8
0.900 0.960 0.980 0.980 0.980 0.960 0.960
```

That is a **plateau, not a peak**. Reading a maximum off it and calling it the
tuned weight is fitting fifty questions of noise; `w=0.5` versus `w=0.3` is
`+0.020 [+0.000, +0.060]`, inside the interval.

The capstone hits the same seam somewhere more painful. v0.7 refused to answer
when the top retrieved score fell below a floor. Drop a hybrid retriever into
that line and the refusal stops happening — min-max puts each arm's best hit at
1.0 by construction, so the combined top score is pinned near 1.0 for *every*
question, including ones the corpus cannot answer. A number that does not move
is not a threshold. v0.8 moves the gate onto an arm's raw score, where the scale
still means something.

The general repair is to combine **ranks** instead of scores, which is
Reciprocal Rank Fusion, which is Part 10 — and which the audited pool also gets
wrong, in a way worth waiting for.

## Three free paths, and the one the product uses

Nobody should be blocked on hardware or a key, so there are three local stacks:

```
exact        DenseRetriever     the product
in-repo      fsllm.index        every lab
OpenSearch   compose profile    the real thing
```

The pure-Python indexes are what the labs, the notebook and the grader use:
deterministic, offline, keyless, and slow in a way that does not matter because
comparisons are what is being counted. OpenSearch 2.19.0 is wired into
`compose.yml` behind a `search` profile — `docker compose --profile search up` —
so the same measurements can be run against a real store without putting a
service in CI's path.

And the product's answer, printed by `/index` in v0.8:

```
131 chunks, searched exactly: 131 comparisons per query.
    verdict: do not build one (threshold 2,000 chunks)
```

That is not a placeholder. It is the measured decision, and a product that
silently has no index looks identical to one that never considered it.

## An index is a cache of the corpus

The last thing an index costs is not measured in comparisons: it goes stale.

Whatever is indexed is a copy of a decision — this chunker, this encoder, this
corpus at this moment. Change any of the three and the index is describing
something that no longer exists. A new article is the easy case: HNSW inserts
one node incrementally, and IVF assigns the vector to its nearest existing cell.
The quiet case is drift. IVF's centroids were fitted to the corpus as it was, so
a thousand documents about a new product line all land in whichever cell was
nearest, that cell becomes a third of the corpus, and `nprobe=1` degrades toward
a scan of it. Nothing errors. The recall number that would have caught it is not
being computed, because it was computed once, at launch.

So the rebuild policy is part of the index design, and it has the same shape as
every other decision in this part: measure recall against exact search on the
frozen questions, on a schedule, and rebuild when it drops. That is cheap —
fifty questions against 131 chunks is one flat scan — and it is the only thing
that distinguishes an index from a copy of your data slowly telling you lies.

The same argument applies to the encoder. Changing it invalidates every stored
vector, which is why Part 07 committed the vectors *with* a model name and a
hash of the texts they cover, and why `VectorStore.read` refuses to load a file
whose binary does not match its header.

## What Part 09 gets

A corpus, a frozen eval set, an exact ruler, two index families that have been
measured against it, and a retriever that beats either arm on the questions that
matter. Every piece of a retrieval system, in other words, and each one measured.

Part 09 puts them together into the smallest RAG pipeline that runs, and then
catalogues the ways it fails: a chunk boundary through the middle of a numbered
clause, a question the retriever answers from the wrong document, retrieval
fired at "hello". Those failures are the argument for everything in Part 10 —
query rewriting, rank fusion, reranking and citations — and the reason to name
them before reaching for the fixes.

Two of them are already visible here. The combination is a *score* fusion, so a
chunk ranked second by both arms can lose to one ranked first by neither. And
nothing in this part reranks: the five chunks that reach the prompt are the five
the retriever liked, in the order it liked them. Everything so far is
similarity, and similarity is not relevance.
