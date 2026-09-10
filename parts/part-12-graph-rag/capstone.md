# Capstone v0.12 — the answer that is not in any passage

v0.11 could tell you whether a change made retrieval better. v0.12 adds the two
questions retrieval cannot answer at all, and — more usefully — the decision
about which of them a question is.

```bash
FSLLM_PATH=fake uv run python parts/part-12-graph-rag/capstone/app.py --demo
FSLLM_PATH=local uv run python parts/part-12-graph-rag/capstone/app.py
```

## What changed

| | v0.11 | v0.12 |
|---|---|---|
| arms | dense, BM25, hybrid | + a graph walk, + a structured store |
| picking one | there was one | `/route` — a classifier, both error rates |
| a two-document answer | not possible | `/hop` — 11 of 12, against hybrid's 0 |
| a corpus-level count | not possible | `/count` — a validated query, not SQL |
| a corpus-level question | not possible | `/global` — priced, per question |
| what the index is worth | recall and nDCG | `/graph` — and what it is missing |

The corpus is now **fifty-eight documents**: Part 07's fifty-four with four added
*into* it rather than beside it. Part 09's rule, and it holds for a success as
firmly as for a failure — four documents indexed alone would be eleven chunks,
where `top_k=5` retrieves half the corpus and every effect below disappears.

Nothing on the frozen fifty moved. `/eval` reports the same hit 0.980, MRR 0.947
and nDCG 0.882 that v0.11 did, which is the null this change needed: four
documents that answer twelve new questions and disturb none of the fifty old
ones.

## The five commands

**`/graph`** builds the graph and then does the thing a knowledge graph never
does on its own — says how much of itself is missing.

```
graph: 168 entities, 161 relations, 17 component(s)
    extraction on the 12 hand-read documents: precision 1.000 recall 0.817
        supplies: 13/21   lead_time: 2/3   serves: 4/6
        a two-hop answer therefore survives about 0.667, not 0.817
    resolution (as built):     precision 1.000 recall 1.000 false-merge 0.000
    resolution (strip_variant): precision 0.455 recall 1.000 false-merge 0.545
```

Both halves are the point. A graph looks complete: it has nodes, it has edges,
and every query it answers returns something. A missing edge is a join that
silently does not happen and a count that is silently too small, and nothing in
the store can tell you about it — so the command scores the live extractor
against the twelve documents somebody read by hand and prints the shortfall next
to the size.

The resolution rows are the other error. `strip_variant` reaches perfect recall
by merging seven pairs of products that differ only in a trailing size token,
and the graph it produces holds one cable with two prices. That failure is
invisible to every metric in Part 11, because the retrieval succeeded.

**`/hop`** answers on the graph arm and shows the walk:

```
seeds: SKU-0907
reached 9 entities in 2 hop(s):
  The Northgate HDMI Cable 2m --stocked_as--> SKU-0907
  Meridian Components Ltd --supplies--> SKU-0907
  Meridian Components Ltd --lead_time--> nine working days
answering relation: Meridian Components quotes a replacement lead time of nine
working days.
```

The walk is not debugging output. It is the explanation, and an answer assembled
from a neighbourhood nobody can see is *less* auditable than the vector search it
replaced, which at least named its chunks.

**`/count`** runs a structured query. "How many SKUs does this supplier ship" has
no answer in any passage, because the number is a property of the collection —
so no chunker produces one, no retriever ranks one, and no reader can be blamed
for not returning it. The query is a validated Pydantic object rather than a
string, which is what makes it safe to let a model write one: an unknown
predicate is a validation error and never a query. That is deliberately **not**
text-to-SQL. A closed vocabulary of ten relations and three operations is a
surface small enough to check.

The command prints its evidence and one warning, because the demo shows why:

```
Q: How many SKUs does Corvin Electronics supply?   -> 10   (right)
Q: How many SKUs does Meridian Components supply?  ->  3   (wrong; it is 5)
```

Two of Meridian's five `supplies` edges were stated as "come from the same
supplier" and the pattern extractor has no pattern for that. The filter still
binds, the aggregate still runs, and the answer is a confident 3. **A partial
graph does not report partial counts. It reports wrong ones.**

**`/global`** map-reduces over community summaries and prints the bill: the map
step touches every summary on every question, so a real scorer is nineteen model
calls before a word of the answer is written, and it does not shrink with `top_k`
because there is no `top_k` — the answer is a property of the collection.

**`/route`** is the actual product.

```
scored on 74 labelled questions:
  heuristic:                  accuracy 0.905  kappa +0.719  7 missed joins  0 wasted walks
  cascade:                    accuracy 0.905  kappa +0.719  7 missed joins  0 wasted walks
  heuristic on a gold graph:  accuracy 0.986  kappa +0.965  1 missed join   0 wasted walks
```

Kappa is beside the accuracy because the labelled set is three-quarters ordinary
lookups, so accuracy alone is a number about the set. The two error columns are
separate because they cost different things: sending a join to the vector arm
produces a fluent answer from the one document that *was* retrieved — the
retrieval succeeded, so nothing in Part 11 registers a failure — while sending an
ordinary lookup to the graph arm produces nothing at all, which is at least
visible.

The third row is extraction recall arriving a second time. **A join cannot be
routed to an edge nobody read.** The gap between 0.905 and 0.986 is seven
questions the router had no way to recognise.

## The change that was not obvious

v0.12 puts the answering **relation** into the prompt beside the retrieved
passages, and it is there because of a measurement rather than a design.

Every arm here puts the answer *text* in front of the reader most of the time.
The graph arm does it on 11 of 12 join questions and even plain BM25 does it on
7. Then a reader that ranks context sentences by similarity to the question
returns the wrong one anyway:

```
Q: What is the replacement lead time on SKU-0907?
  hybrid, similarity reader: Corvin Electronics quotes ... fifteen working days.
  graph,  similarity reader: Meridian Components quotes ... nine working days.
  graph,  edge reader:       Meridian Components quotes ... nine working days.
```

The hybrid arm retrieved the right document and quoted the wrong row. It could
not do otherwise: a join's answer sentence is, by construction, the sentence in
the context *least* like the question — it is about the far end of an edge and
the question names the near end. Anything that scores passages against the query
inherits that, a cross-encoder reranker included, which is why none of Part 10's
five upgrades can rescue a multi-hop question however deep they rerank.

The walk knows which row applied because it arrived along one. So the relation
goes into the prompt as `[relation]`, beside the passages and after the cached
prefix, and a model reading both has the thing similarity could not give it.

## The decision v0.12 did not make

The graph is **off by default**, and that is a measurement:

| | frozen fifty | the twelve joins |
|---|---|---|
| hybrid | hit@5 **0.980** | 0 answered |
| graph | hit@5 **0.040** | 11 answered |

Forty-seven of the fifty ordinary questions name no entity the graph holds, so
the walk starts nowhere and returns nothing — and a retriever that returns
nothing scores zero, not badly.

Making the graph the default would be the mistake Part 10 made with rank fusion,
from the same cause: choosing on the questions the new thing was built for. So
neither arm is the default. The router is, and `/route` prices it.

## Try it

```
/graph
/hop What is the replacement lead time on SKU-0907?
/hop Which certification covers the Northgate Monitor Arm Dual?
/count How many SKUs does Meridian Components supply?
/global Which carriers are here, and what claim window does each one give?
/route
/eval
```

The second `/hop` needs three hops — product name, SKU, supplier, mark — and
returns nothing at two. That is the walk depth showing itself, and it is the one
join question the router also misses for the same reason.

## What is still not measured

**No model wrote a triple here.** `ModelExtractor` goes through
`call_structured` and raises rather than degrading, and it is exercised only on
that path. Every extraction number in this part is the lexical extractor's, and
the lexical extractor is a floor.

**The offline map step is bag-of-words overlap.** It answers two of the three
global questions in the demo and returns nothing for the third. Global search is
the one query mode in this product that genuinely needs a model, and the number
that matters about it is the one `/global` prints: nineteen calls a question.

**The router's accuracy is a ceiling, not a score.** The keyword table it routes
on and the labels it is scored against were written by the same person in the
same week. Read the two error columns and the cost; those transfer.
