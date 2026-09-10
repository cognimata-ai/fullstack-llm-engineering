---
title: "Graph RAG and structured retrieval"
subtitle: "Part 12 · Extension — the join that vector search cannot make"
author: "Cognimata · Fullstack LLM Engineering"
---

# The question five parts never asked

Parts 07 to 11 built a retriever and learned how to tell whether it got better.
Every question they measured shares one property, and none of them says so out
loud: **a single passage answers it.** Part 07's fifty frozen questions each name
one answering span. Part 09's probes pin one fact to one sentence. Part 11's
judgments grade regions of documents. The whole apparatus assumes the answer is
somewhere, findable, in one place.

Here is a question that is not.

> What is the replacement lead time on SKU-0907?

One document says which supplier ships that SKU. A different document says what
that supplier's lead time is, and — this is the entire difficulty — never
mentions the SKU. No chunk contains the answer, so no chunker produces one, so no
retriever ranks one, and every metric in Part 11 scores the failure as a
retrieval miss it has no way to fix. Widening `top_k` does not help: the second
document is not slightly below the cut, it is not similar to the question at all.

A graph answers it because the join is an edge. That is the honest case for this
part, and it is narrower than the case the ecosystem usually makes. Here is the
whole of it, measured on this curriculum's own corpus:

| arm | frozen fifty | twelve joins |
|---|---|---|
| hybrid | hit@5 **0.980** | 0 answered |
| graph | hit@5 **0.040** | 11 answered |

Both rows, or neither. A graph is a **second arm**, not a better one, and the
product this part ships is therefore not the graph. It is the decision about
which arm a question goes to — which is a classifier, with two error rates that
are not interchangeable, like every other gate in this curriculum.

## Four documents, and the property they have to have

The corpus grows from fifty-four articles to fifty-eight. The four new ones state
relations that span each other: which supplier ships which SKU and what that
supplier's terms are; which carrier serves which destination and what that
carrier's terms are. The two halves never mention each other's keys — the
supplier-terms document contains no SKU and the carrier-terms document contains
no destination — so an answer about a SKU's lead time exists in no single
passage.

They go **into** the shared corpus rather than beside it. Part 09 learned that the
expensive way: three engineered documents indexed alone are eleven chunks, so
`top_k=5` retrieves nearly half of them and the effect being demonstrated
disappears. A failure shown on a toy corpus is a property of the corpus size, and
so is a success.

The generator verifies one property and deliberately does not verify another.

**It verifies that every question labelled a join really is one:** the fact it
pins does not appear in any document holding an entity the question names. That
is checkable without running a retriever, and a question failing it is not a
multi-hop question however it is phrased. This is Part 10's discipline —
`make_rewrites.py` refusing to write a conversation whose second turn already
worked — applied to a corpus.

**It does not filter on whether the vector arm answers.** That would be circular:
dropping the questions the cheap arm gets right guarantees the cheap arm scores
zero, and the number would be about the filter. The generator reports instead
that BM25 at `k=5` already retrieves text containing the answer for **seven of
the twelve**, and leaves them in.

That number turns out to matter more than the fixture design did.

## Retrieval was never the hard part

The first run of the measurement produced a table that looked like a
disappointment:

| arm | in context | answered |
|---|---|---|
| hybrid | 6 / 12 | 0 |
| bm25 | 7 / 12 | 1 |
| graph | 11 / 12 | 3 |

Every arm puts the answer *text* in front of the reader most of the time. The
reader returns it almost never. The gap between those two columns is not a
retrieval result, and it is the most useful thing in the part.

`fsllm.rag.ExtractiveReader` returns the context sentence sharing the most
content words with the question. That is a perfectly good rule for a
single-passage lookup, and it is **structurally unable to answer a join**. Ask
*which certification covers SKU-3383* and the retrieved context holds both

```
It is stocked as SKU-3383 and sells for 19.50 pounds including VAT.
Halloway Precision holds certification BS-6218.
```

The first shares two tokens with the question and the second shares one, so the
reader returns the price. This is not the reader being weak. **A join's answer
sentence is, by construction, the sentence in the context least like the
question** — it is about the far end of an edge and the question names the near
end. Any component that ranks passages against the query inherits it, which
includes a cross-encoder reranker, which is why none of Part 10's five upgrades
can rescue a multi-hop question however deep they rerank.

What the graph knows and the passage does not is which edge was crossed. So
`fsllm.graph.EdgeReader` re-walks, finds the edge carrying the relation the
question asks about, and returns that edge's own sentence. It never has to guess
which of three suppliers applies, because it arrived along one.

| pipeline | answered | rate |
|---|---|---|
| hybrid | 0 | 0.000 |
| graph + similarity | 3 | 0.250 |
| graph + edge | 11 | 0.917 |
| pattern + edge | 6 | 0.500 |

Against the hybrid arm, paired over the same twelve questions:

```
graph + edge - hybrid: +0.917 [+0.750, +1.000] significant p=0.001
```

Twelve questions is a small *n* and the interval says so. The mechanism is not
statistical.

The walk depth is worth one line, because it is the one parameter here and it is
swept rather than assumed. One hop answers **none** of the twelve — one hop is
the document you already had. Two answers eleven. Three answers twelve, and the
twelfth is the one question that needs a product name, a SKU, a supplier and a
mark: four nodes, three edges. It costs a wider neighbourhood on every other
question to get it.

## Extraction is the ceiling, and it enters as a power

The last row of that table is the part's second finding. `pattern + edge` is the
same pipeline over a graph the lexical extractor built rather than one a person
corrected, and it answers half as many.

A knowledge graph looks complete. It has nodes, it has edges, and every query it
answers returns something. What it cannot tell you is what it *missed*, and a
missing edge is a join that silently does not happen. So this part ships a gold
standard: sixty relations over twelve documents, in two layers that are labelled
because they support different claims. Four documents were written together with
their relations, which makes their gold **derived**; eight of Part 07's articles
were read by hand, which makes theirs **authored**. A derived gold measures a
pattern against the pattern that produced it, which is not a measurement.

Scored against it, a ten-regex extractor gets precision 1.000 and recall 0.817.
The split is the interesting half:

| layer | documents | recall |
|---|---|---|
| authored | 8 | 1.000 |
| derived | 4 | 0.725 |

Perfect on the templated articles, three-quarters on the four a person wrote.
That is not a rigged fixture; it is the finding. A pattern set's recall is a
property of how uniformly the documents were written, and nobody controls that in
production. The four bridge documents state each relation twice in the obvious
way and once in an unobvious one — "is the source for" rather than "supplies",
"replaces a faulty unit in" rather than "quotes a replacement lead time of",
"are covered by" rather than "serves" — and the extractor has a pattern for the
obvious phrasings only. That is what happens to every pattern set the first time
it meets a document a different person wrote, and it is the honest reason the
audited pool reaches for a model here.

Per relation, one number hides where the loss is:

| relation | found | gold |
|---|---|---|
| supplies | 13 | 21 |
| serves | 4 | 6 |
| lead_time | 2 | 3 |
| everything else | 30 | 30 |

And then the arithmetic that matters. **A two-hop answer needs both edges.** At
0.817 per edge the ceiling on a two-hop question is about 0.667 and on a
three-hop question about 0.545. Independence is an approximation and these
failures are correlated by relation, so the measured number is worse than the
model: 0.500 against the gold graph's 0.917. Extraction recall does not enter a
graph pipeline linearly, and tuning anything downstream of an unmeasured
extractor is tuning the wrong thing.

The same shortfall arrives a second time, further along, and this is the part of
it that is easy to miss. The router in the capstone scores 0.905 on the graph the
extractor built and 0.986 on the graph with those twelve documents corrected —
and every point of the difference is a **missed join**. A question cannot be
routed to an edge nobody read.

## An entity is a set of spans, never a string

Part 07's rule was *gold is a span in a document, never a chunk id*. The same
reasoning applies to a node. A node whose identity is its surface form splits the
moment a second document spells it differently, and merges the moment two
different things spell the same.

Both directions are errors and they cost completely different things.

A **missed merge** costs a join. "Meridian Components Ltd" in one document and
"Meridian Components" in another are two nodes, the walk never crosses between
them, and the system says it does not know. That is the failure mode a user
forgives.

A **false merge** costs the truth. The graph now holds one node where the world
holds two, the walk crosses between them, and the answer comes back fluent,
cited, and about a different product. It is worse than silence and it is
invisible to every metric in Part 11, because the retrieval succeeded.

So resolution is scored as the classifier it is, against sixteen labelled pairs —
labelled by a person, because no rule knows that "Meridian Components" and
"Meridian Logistics" are two companies while "Meridian Components Ltd" and
"Meridian Components" are one.

| resolver | prec | recall | false-merge |
|---|---|---|---|
| normalised | 1.000 | 1.000 | 0.000 |
| + strip variant | 0.455 | 1.000 | 0.545 |

The second row is a one-flag change that also drops a trailing size or variant
token, and it reaches **perfect recall**. It gets there by merging twenty-four
products into fourteen. Ask each graph what the Northgate HDMI Cable 2m costs:

```
normalised     1 row: 9.99
strip_variant  2 rows: 17.49, 9.99
```

One cable, two prices, from a change that improved a metric. A resolver tuned on
recall alone arrives here every time.

## What the graph costs

Now the row the ecosystem does not print. The same graph arm, on Part 07's
frozen fifty:

```
arm      hit@5   linked   empty
hybrid   0.980        3        0
graph    0.040        3       47
graph - hybrid: -0.940 [-1.000, -0.860] significant
```

Three of the fifty questions name an entity the graph holds. The other
forty-seven start a walk from nowhere and return **nothing** — not a bad ranking,
an empty one. This is the mechanism behind every "graph RAG did not help on our
corpus" report, and it is not subtle once the number is in front of you.

There is a null worth recording beside it. Adding four documents to a
fifty-four-document corpus moved the frozen fifty by exactly zero: hit 0.980, MRR
0.947, nDCG 0.882, all unchanged from Part 11. Four documents that answer twelve
new questions and disturb none of the fifty old ones is the result the fixture
design was aiming at, and it is worth checking rather than assuming.

## Communities, and a check nobody runs

Community detection is the half of Graph RAG that the audited pool most
consistently ships without measuring. Louvain — greedy modularity maximisation —
is what almost every implementation means by it. Two phases, repeated: move every
node to whichever neighbouring community raises modularity most, then collapse
each community to a single node and do it again.

It has a defect, and Leiden's entire contribution is fixing it. **Louvain can
return a community that is internally disconnected.** A node gets moved out from
between the two halves it was holding together and nothing ever checks.

This part does not vendor Leiden. It ships the *check* — six lines — and the
*repair*, so the defect is measured on your own graph rather than taken on trust:

```
resolution    runs    with a split community
0.5             10                         0
1.0             10                         0
2.0             10                         2
```

At the default this graph never trips it. At `gamma = 2` two of ten seeds do.
Both halves of that sentence matter: a check that has not fired on your graph is
not a check you can skip.

Look at what the repair does to the score. Splitting the disconnected community
**raises** modularity, by +0.0012 at that resolution, and it always will — no
internal edge is lost, because none joined the two halves, so the numerator does
not move, while the degree penalty falls from `((t1+t2)/2m)²` to
`(t1/2m)² + (t2/2m)²`.

That has a consequence worth stating plainly, because it is Leiden's whole case:
**the partition Louvain returned was not even a local optimum of the objective
Louvain was maximising.** A trivial move improves it, and the algorithm cannot
find that move, because local moving relocates single nodes between existing
communities and the aggregation phase then collapses each community to one node —
after which the two halves can never be separated again.

Then the second question about communities, which is not about the algorithm at
all: *are they telling you anything?*

Every document in this corpus carries a `*Category:*` line, so there is a ground
truth to compare against. Adjusted Rand index between the communities and the
declared category, over the fifty-eight document nodes: **+1.000**. The
communities reproduce the metadata field exactly. That is an expensive way to
read a line that was already in every document.

Remove the `in_category` relation and the graph is 101 entities, 114 relations
and **two components** — not one thing at all. Neither result argues against
community detection. Both argue for looking at what your edges actually are
before paying to summarise forty groups of them.

## Global search, priced

Communities exist to serve the query mode that has nothing to do with joins:
"what does this collection cover", "which carriers are involved at all". No
passage answers those, because the answer is a property of the whole collection,
so retrieval-of-passages is the wrong shape however good the retriever is.

The pattern is map-reduce: summarise every community once at index time, then per
question score every summary, keep the best few, and answer from those. Three
questions, three different lessons.

The first works, and shows what a summary buys: no passage lists three carriers'
claim windows and one community summary does, because a summary is written over
the *edges* rather than over the text.

The second is right and **incomplete**. Three suppliers live in three
communities; `k = 2` returns two of them. A question whose honest answer is the
whole collection gets two thirds of one, and `k` is a truncation on global search
in a way it is not on retrieval, where the answer was in one chunk to begin with.

The third returns nothing at all. The offline map step is bag-of-words overlap
and "kinds of thing" shares no word with any summary. That is the honest floor,
and it is why global search is the one query mode in this part that genuinely
needs a model.

Which brings the number nobody prints. **The map step touches every summary on
every question.** A real scorer is one model call per community per question —
sixteen here, nineteen on the graph the capstone builds — before a word of the
answer is written, and it does not shrink with `top_k`, because there is no
`top_k`. Price that against one cached summary of the whole corpus before
shipping it.

## The structured half

The second half of this part's title is the smallest honest version of it. "How
many SKUs does Meridian Components supply?" has no answer in any passage: the
number is a property of the collection, so retrieval cannot find it, a reader
cannot count it out of five chunks, and a graph query returns it exactly.

`AggregateQuery` is a Pydantic model rather than a string, and that is what makes
it safe to let a model write one — `call_structured` validates the reply, so an
unknown predicate is a validation error rather than a query, and there is no
execution path for text a model invented. This is deliberately **not**
text-to-SQL. A closed vocabulary of ten relations and three operations is a
surface small enough to check; free-form SQL against a real schema is a surface
nobody checks and everybody ships.

The planner also refuses, and refusing is a feature. "Which certification covers
SKU-0455?" names something the graph knows that takes no part in the relation
being asked about, so the filter cannot bind — and an unfiltered aggregate there
answers a question nobody asked, with every certification in the corpus. Returning
nothing is what lets the router send it somewhere useful. That change alone moved
the router from 0.851 to 0.973.

Two rows of the aggregate table are worth reading twice, because together they
say what a partial graph does:

| question | gold | pattern |
|---|---|---|
| Corvin's SKUs | 10 | 10 |
| Halloway's SKUs | 6 | declined |
| Meridian's SKUs | 5 | **3** |

Halloway's `supplies` edges were never extracted, so the filter cannot bind and
the planner declines — the visible failure. Meridian's were extracted in part:
three of five. The filter binds, the aggregate runs, and the answer is a
confident 3. **A partial graph does not report partial counts. It reports wrong
ones.**

## The router is the product

Neither arm is the default, so something has to choose, and the choice is a
classifier over seventy-four labelled questions: Part 07's fifty (all `vector`, by
construction — each was written against a single answering span) plus this part's
twenty-four.

Two routers, because the trade is real. `HeuristicRouter` decides from the
question and the graph's schema, before any retrieval: one pass, no extra cost,
and it guesses. `CascadeRouter` runs the cheap arm first and escalates only when
the retrieved passages do not contain the relation the question asks about: more
evidence, and it pays for a retrieval it sometimes throws away.

| router | acc | kappa | missed | wasted |
|---|---|---|---|---|
| heuristic | 0.986 | +0.965 | 1 | 0 |
| cascade | 0.973 | +0.931 | 1 | 1 |
| naive test | 0.878 | +0.640 | 8 | 1 |

Kappa sits beside accuracy because the set is three-quarters ordinary lookups, so
a router that never routes anything anywhere scores 0.757. The two error columns
are separate because they cost different things: a **missed join** sends a
two-document question to the vector arm, which answers fluently from the one
document it could see and registers as a success in every metric Part 11 has; a
**wasted walk** sends an ordinary lookup to the graph arm, which returns nothing,
which is at least visible.

The third row is why this table has three rows. It is the same cascade with one
line changed. Its escalation test asks whether *a* passage holding the relation
was retrieved, rather than whether *this entity's* was — and on a corpus where
three suppliers state a lead time in three adjacent sentences, the answer is
always yes. So it never escalates, misses eight of twelve joins, and reports
0.878 accuracy while doing it. Only the missed-join column says so, which is the
argument for printing both.

One caveat on the top row, and it is not small. The keyword table the heuristic
routes on and the labels it is scored against were written by the same person in
the same week. 0.986 is agreement with an author, not accuracy on a task; treat
it as a ceiling. What transfers is the shape of the report — kappa beside
accuracy, both error columns, a cost per question — and the third row, which is a
bug that shape caught.

## What this part does not claim

No model wrote a triple here. `ModelExtractor` goes through `call_structured`
like everything else and raises rather than degrading, which is the rule Part 11
settled: degrade where the fallback is safe, raise where it is not. A failed
rewrite costs a worse ranking; an extraction that quietly returns nothing puts a
hole in the graph, and a hole in a graph is a question that gets answered "I
don't know" for a reason nobody will ever find. Every extraction number in this
part is the lexical extractor's, and the lexical extractor is a floor.

Nothing here is a claim about your corpus. The joins were engineered, the router
is measured against labels this repository wrote, and the community result is a
fact about a graph whose edges are mostly one metadata field. The transferable
content is the shape: measure extraction before tuning retrieval, score
resolution in both directions, run the property check on your communities, price
the map step, and treat the routing decision as the classifier it is.

And one thing that is a claim, because it survived every version of the
measurement: **retrieval was never the hard part of a join.** Every arm put the
answer in the context. The difference was whether anything downstream knew which
end of the edge to read.
