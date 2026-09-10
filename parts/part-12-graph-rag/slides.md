% Part 12 — Graph RAG and structured retrieval
% Fullstack LLM Engineering

# The join that vector search cannot make

## Five parts assumed one passage answers

- Part 07: one gold span per question
- Part 09: one fact pinned to one sentence
- Part 11: graded regions of documents
- **What is the lead time on SKU-0907?**
  - one doc says who supplies that SKU
  - another says that supplier's lead time
  - and never mentions the SKU

::: notes
No chunk holds the answer, so no chunker produces one and no retriever ranks
one. Widening top_k does not help: the second document is not slightly below
the cut, it is not similar to the question at all.
:::

## Both rows, or neither

| arm | frozen 50 | 12 joins |
|---|---|---|
| hybrid | 0.980 | 0 |
| graph | 0.040 | 11 |

::: notes
This is the whole honest case. A graph is a second arm, not a better one. The
product is therefore not the graph — it is the decision about which arm a
question goes to, and that is a classifier.
:::

## Four documents, added into the corpus

- supplier terms name **no SKU**
- carrier terms name **no destination**
- so the join exists in no passage
- the generator verifies that, and refuses
  a question its own entry document answers
- it does **not** filter on what BM25 finds
  - dropping those guarantees BM25 scores 0
  - 7 of 12 are already retrievable; kept

# Retrieval was never the hard part

## Every arm showed the reader the answer

| arm | in context | answered |
|---|---|---|
| hybrid | 6 / 12 | 0 |
| bm25 | 7 / 12 | 1 |
| graph | 11 / 12 | 3 |

::: notes
The gap between those two columns is not a retrieval result and it is the most
useful thing in this part.
:::

## The reader returns the near end

```
Q: which certification covers SKU-3383?

It is stocked as SKU-3383 and sells
for 19.50 pounds.        <- 2 tokens
Halloway holds cert BS-6218.
                         <- 1 token

```

- a join's answer sentence is the one
  **least** like the question
- a cross-encoder inherits this too

## Answer from the edge, not the passage

| pipeline | answered |
|---|---|
| hybrid | 0 |
| graph + similarity | 3 |
| graph + edge | 11 |
| pattern graph + edge | 6 |

::: notes
+0.917 [+0.750, +1.000], p=0.001 on twelve questions. Small n and the interval
says so; the mechanism is not statistical. The last row is what extraction cost.
:::

# Extraction is the ceiling

## Recall is a fact about your prose

| layer | docs | recall |
|---|---|---|
| templated | 8 | 1.000 |
| hand-written | 4 | 0.725 |

::: notes
Ten regexes against sixty relations read by hand. Perfect on the templated
articles, three-quarters on the four a person wrote. That is the finding, not a
rigged fixture: a pattern set's recall is a property of how uniformly the
documents were written.
:::

## It enters as a power, not a factor

```
one hop     0.817
two hops    0.667   = 0.817 ** 2
three hops  0.545

measured on the joins: 0.500

```

- both edges or no answer
- failures are correlated, so it is worse
- it arrives again as a **missed route**

## An entity is a set of spans

| resolver | prec | recall | false-merge |
|---|---|---|---|
| normalised | 1.000 | 1.000 | 0.000 |
| + strip variant | 0.455 | 1.000 | 0.545 |

::: notes
The second row reaches perfect recall by merging 24 products into 14. Ask each
graph what the HDMI Cable 2m costs: one row, 9.99; or two rows, 17.49 and 9.99.
A resolver tuned on recall alone arrives here every time.
:::

## Two errors, one of them quiet

- **missed merge** → a join that does not
  happen, and the system says so
- **false merge** → fluent, cited, and
  about a different product
- the second is invisible to every metric
  in Part 11, because retrieval *succeeded*

# Communities

## Louvain returns broken ones

| gamma | runs | split |
|---|---|---|
| 0.5 | 10 | 0 |
| 1.0 | 10 | 0 |
| 2.0 | 10 | 2 |

::: notes
A community whose members are not connected to each other. Every unit test on a
modularity function passes anyway. At the default this graph never trips it —
which is not a reason to delete the check.
:::

## Repairing it *raises* modularity

```
no internal edge is lost, and
((t1+t2)/2m)^2  ->  (t1/2m)^2
                  + (t2/2m)^2

```

- so the Louvain partition was **not**
  a local optimum of its own objective
- aggregation collapsed the two halves
  into one node; nothing can split it
- that is Leiden's entire case

## And what did they tell us?

- ARI against the `Category:` line the
  documents already carry: **+1.000**
- an expensive way to read one line
- drop `in_category` and the graph is
  101 nodes in **two components**
- look at what your edges are before
  paying to summarise forty groups

# The bill, and the decision

## Global search is priced per question

- summarise each community once, at index
- then **every summary, every question**
- 16 model calls before a word is written
- it does not shrink with `top_k`
  because there is no `top_k`
- `k=2` truncated a 3-supplier answer to 2

## A partial graph reports wrong counts

| question | gold | pattern |
|---|---|---|
| Corvin's SKUs | 10 | 10 |
| Halloway's SKUs | 6 | declined |
| Meridian's SKUs | 5 | 3 |

::: notes
Halloway's supplies edges were never extracted, so the filter cannot bind and
the planner declines — visible. Meridian's were extracted in part, so the filter
binds and the count runs. Not partial counts: wrong ones.
:::

## The router is a classifier

| router | acc | kappa | missed | wasted |
|---|---|---|---|---|
| heuristic | 0.986 | +0.965 | 1 | 0 |
| cascade | 0.973 | +0.931 | 1 | 1 |
| naive test | 0.878 | +0.640 | 8 | 1 |

::: notes
Row three is the same cascade with one line changed: it asks whether *a* passage
holding the relation was retrieved, not whether *this entity's* was. It never
escalates, misses 8 of 12 joins, and reports 0.878 while doing it. Only the
missed-join column says so.
:::

## v0.12 — and what it does not claim

- `/graph` `/hop` `/count` `/global` `/route`
- graph **off** by default; the router decides
- 0.986 is agreement with an author, not
  accuracy on a task — read the error columns
- no model wrote a triple here; the lexical
  extractor is a floor

::: notes
Nothing here is a claim about your corpus. What transfers is the shape: measure
extraction before tuning retrieval, score resolution both ways, run the property
check on your communities, price the map step, and treat routing as a classifier.
:::
