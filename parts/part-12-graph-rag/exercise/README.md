# Exercise 12 — the graph, the walk, and the decision about which arm

Twelve functions in `starter.py`. Sixty-four graded checks.

```bash
make grade PART=part-12-graph-rag     # red until you finish
```

Everything runs offline. No model, no socket, no environment: every check takes
the facts it needs as arguments, and the six that use the real corpus replay
Part 07's recorded encoder over its committed documents.

## What you are building

The retrieval half of this curriculum answers a question by finding the passage
that contains the answer. This exercise builds the machinery for the questions
where there is no such passage — where the answer is two facts in two documents,
joined through something the question never names.

**Group one — identity.** `normalise_entity`, `resolve_entities`,
`score_resolution`. A node whose identity is its surface form splits the moment
a second document spells it differently, and merges the moment two different
things spell the same. Both directions are errors and they are not
interchangeable: a missed merge costs a join and the system says it does not
know; a false merge costs the truth, and the answer comes back fluent, cited and
about a different product. `score_resolution` reports them separately for that
reason.

The `strip_variant` flag is there to be measured, not used. It takes recall on
this corpus to 1.000 and merges twenty-four products into fourteen.

**Group two — the graph.** `build_adjacency`, `neighbours`, `link`. The walk is
the easy part. `link` is where the mistakes live: match on token boundaries and
not on substrings — a plain `in` links `SKU-0907` out of `SKU-09077` — and take
the longest surface form first, consuming what it matched.

**Group three — the join.** `local_rank` ranks the passages a walk crossed.
`answer_edge` is the one that matters, and it exists because of a measurement.

A reader that returns the context sentence most like the question cannot answer
a join. Ask *which certification covers SKU-3383* and the context holds both
"It is stocked as SKU-3383 and sells for 19.50 pounds" and "Halloway Precision
holds certification BS-6218". The first shares two tokens with the question and
the second shares one, so the reader returns the price. **Any** component that
ranks text against the query inherits this — a cross-encoder reranker included,
which is why none of Part 10's upgrades rescue a multi-hop question however deep
they rerank.

What the graph knows and the passage does not is which edge was crossed.

**Group four — communities.** `modularity` and `internally_split`. The second is
a property check on the first: greedy modularity maximisation can return a
community whose members are not connected to each other, and every unit test on
a modularity function passes anyway. It is a handful of lines and it is the
whole of what Leiden adds over Louvain.

**Group five — the decision.** `aggregate_rows` answers the questions no passage
states — "how many SKUs does this supplier ship" is a property of the collection.
`score_router` scores the routing decision as the classifier it is: both error
columns separately, the majority baseline beside the accuracy, and a cost that
counts a misroute **twice**, because any system that notices and retries pays for
both arms.

**Group six — extraction.** `score_extraction`, matched on the triple and not on
the span. Report recall per relation as well as overall: an extractor can be
perfect on the templated relations and blind to the one your join runs through,
and the two situations have the same average.

## Provided

`fixtures.py` holds the record types you return, a scripted graph of nine edges
over four documents small enough to draw on paper, the labelled entity pairs,
eight routing decisions, and a loader for the real corpus. Do not edit it.

Types come from `fsllm.graph`: `Edge` carries `subject`, `obj`, `predicate`,
`doc_id`, `start`, `end`, `sentence` and the two `*_label` fields; `Mention`
carries a surface form and its span; `Triple.signature` is the normalised
`(subject, predicate, object)` tuple you match on.

## The checks that matter most

Six of the sixty-four run against this part's real fifty-eight-document corpus:

| Check | Why |
|---|---|
| extraction recall is **49/60** | The part's headline: 1.000 on the eight templated articles, 0.725 on the four a person wrote. |
| `supplies` recall is **13/21** | Where the loss is. One number hides it. |
| the walk answers **11 of 12** joins | The twelfth needs three hops, not two. |
| similarity reading answers **≤ 3** | Same retrieval, same passages. The reader is the difference. |
| modularity is **+0.813** | The number the chapter quotes for Louvain at seed 0. |
| no community is split at seed 0 | A result, not a reason to delete the check. |

## Hints

- `Chunk.overlaps(start, end)` returns *characters shared*. `local_rank` wants
  the chunk with the most of them, not the first that touches.
- The distance of an edge is the **smaller** of its two endpoints' distances for
  ranking, and the **larger** for `answer_edge`. Near passages first; far edges
  answer.
- `modularity`'s `in[c]` counts each internal edge twice, once from each end.
  That is what makes it commensurable with `tot[c]`, which is a sum of degrees.
- `internally_split` walks a community using only edges with **both** ends
  inside it. An edge leaving the community is not a connection within it.
- `score_router`'s `majority` uses the commonest **gold** label, not the
  commonest prediction.
- Nothing here needs a sort you did not ask for, but two of them need one you
  did: `link` returns keys in order of appearance, and `aggregate_rows` returns
  sorted rows, so two runs of the same query agree.
