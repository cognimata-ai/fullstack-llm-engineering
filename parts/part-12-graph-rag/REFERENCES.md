# Part 12 — references, and what we changed

## Sources the ToC names

| Source | Files read | Licence | What we did |
|---|---|---|---|
| [`Shubhamsaboo/awesome-llm-apps`](https://github.com/Shubhamsaboo/awesome-llm-apps) | `rag_tutorials/knowledge_graph_rag_citations/knowledge_graph_rag.py`, `docker-compose.yml` | MIT | Adapt-freely list. **Read 2026-09-09.** Nothing taken as code — its whole design is Neo4j and Streamlit, and neither is a dependency here. Read for the shape of local search and citation-through-a-path, and three defects recorded below because they are the defects this part is built around. |
| [`NirDiamant/RAG_Techniques`](https://github.com/NirDiamant/RAG_Techniques) | `all_rag_techniques_runnable_scripts/graph_rag.py` | **Custom non-commercial** | Reference only, nothing derived. Read 2026-09-09. Its "knowledge graph" is a **thresholded similarity graph over chunks** — see below. |
| [`towardsai/ai-tutor-rag-system`](https://github.com/towardsai/ai-tutor-rag-system) | `notebooks/GraphRAG_Implementation.ipynb` | **None** | Reference only — an unlicensed repository is the most restrictive state, not the least. Read 2026-09-09. It is a wrapper around Microsoft's `graphrag` CLI (`pip install graphrag==2.5.0`, `init`, `index`, `query`), Colab-only, and needs an OpenAI key. It demonstrates the product and teaches none of the mechanism, so it fixed nothing in the design here. |

## What the sources actually do, verified

The rule in this repository is that a claim about a source gets checked before a
chapter repeats it. Three claims, checked.

**`Shubhamsaboo` — an entity's identity includes the document it came from.**

```
entity_id = hashlib.md5(f"{e['name']}_{source_doc}".encode()).hexdigest()[:12]
```

The same company mentioned in two documents is two nodes. Relationships are then
attached by `MATCH (a:Entity {name: $source})`, which matches by **name** across
all of them, so the cross-document join this design exists to make happens by
accident through the name match rather than by design through node identity —
and it stops happening the moment two documents spell the name differently.
There is no resolution step at all.

That is exactly the failure this part measures. `fsllm.graph.resolve` decides
which surface forms are one entity, `score_resolution` scores the decision in
**both** directions against labelled pairs, and the part shows what each error
costs: a missed merge is a join that does not happen; a false merge is a graph
holding one cable with two prices.

**`Shubhamsaboo` — entity linking is a substring match.**

```
WHERE toLower(start.name) CONTAINS toLower($name)
   OR toLower(start.description) CONTAINS toLower($name)
```

This is the defect Part 09 fixed in `fact_in`, one layer up: a `CONTAINS` search
for `SKU-090` links `SKU-0907`, and a walk that starts from the wrong seed
returns a confident answer about something else. `fsllm.graph.link` matches on
token boundaries, takes the longest surface form first and consumes what it
matched; `tests/test_graph.py` pins both halves.

Two smaller things from the same file, recorded because they shape what we
built: `initial_results[:3]`, `LIMIT 20` and `LIMIT 10` are three arbitrary caps
on the walk, none of them measured or explained; and there is no community
detection, no global search and no aggregate — it is local search only, which is
about a third of what "Graph RAG" is usually taken to mean.

**`NirDiamant` — the graph's nodes are chunks and its edges are cosine
similarity.**

```
if similarity_score > self.edges_threshold:      # 0.8
    shared_concepts = set(...nodes[node1]['concepts']) & set(...)
    self.graph.add_edge(node1, node2, weight=..., similarity=similarity_score)
```

`_add_nodes(splits)` puts one node per chunk. `_add_edges` connects any two
chunks whose embeddings are more similar than 0.8, weighting the edge by that
similarity plus shared LLM-extracted "concepts".

That is a legitimate structure and it is **not** a knowledge graph, and the
difference is the whole subject of this part. Traversing a similarity graph
cannot make a join a vector search could not, because the edges *are* vector
similarity: a chunk two hops away is a chunk that is similar to something
similar. The join in this part — SKU to supplier to lead time — runs along edges
that exist because a sentence *stated a relation*, and the two documents at
either end have a cosine similarity nowhere near 0.8. Nothing in that file could
answer it.

This is the reason `fsllm.graph.Triple` carries a predicate from a closed
vocabulary and a span, rather than a weight.

## The decisions this part had to make

**The ToC's "we author" field names one thing; the other two are ours.** The
table of contents asks for community detection and community summarisation done
locally — the Leiden-or-hierarchical-clustering step plus the map-reduce
summaries that make global search work — and truncates before naming items (2)
and (3). The truncation is in the artifact's own stored HTML, so the missing
detail is a design decision rather than a fact to recover. The two we chose:

*(2) Extraction and resolution measured as classifiers.* Nothing in the pool
reports what its extractor missed, and a missing edge is a join that silently
does not happen. This part ships a hand-read gold standard of sixty relations
over twelve documents, in two declared layers, and reports precision, recall,
per-relation recall, and the exponent that turns edge recall into join rate.

*(3) The router, scored as a classifier.* The pool treats a graph as a
replacement for retrieval. On this curriculum's own frozen fifty it scores
`hit@5 0.040` against the hybrid retriever's `0.980`, so it is a second arm and
the interesting object is the decision. `fsllm.route` reports kappa beside
accuracy, both error rates separately, and a cost per question.

**Louvain, not Leiden, plus the check Leiden exists for.** `leidenalg` needs
`igraph`, and `graspologic` — what Microsoft's GraphRAG uses — brings a
scientific stack. Neither is a dependency here, for the same three reasons as
`fastembed` and `docling`: `import fsllm` stays clean, CI runs
`uv sync --all-extras` so an extra is not optional where it matters, and a
recording is not available for an algorithm. So `fsllm.graph.louvain` is Blondel
et al. in pure Python, and `internally_split` plus `refine` are the *check* and
the *repair* for the defect Leiden prevents.

Measuring that turned up something better than the plan. Repairing an internally
disconnected community **raises** modularity — no internal edge is lost, and the
degree penalty falls from `((t1+t2)/2m)²` to `(t1/2m)² + (t2/2m)²` — which means
the partition Louvain returned was not even a local optimum of the objective
Louvain was maximising. That is Leiden's entire case, reproduced in six lines of
checking rather than taken on trust.

**Extraction is lexical, and that is the floor rather than the point.**
`PatternExtractor` is ten regular expressions. `ModelExtractor` exists, goes
through `call_structured`, and **raises rather than degrading** — the rule Part
11 settled: degrade where the fallback is safe, raise where it is not. A failed
rewrite costs a worse ranking; an extraction that quietly returns nothing puts a
hole in the graph, and a hole in a graph is a question answered "I don't know"
for a reason nobody will find. No model wrote a triple in this part.

**The bridge documents vary their phrasing on purpose.** Each relation is stated
twice in the obvious way and once in an unobvious one, and the pattern set covers
the obvious phrasings only. That is not a straw man: it is what happens to every
pattern set the first time it meets a document a different person wrote, and the
size of the gap — 1.000 on the eight templated articles, 0.725 on the four a
person wrote — is this part's measurement of why the pool reaches for a model
here.

**Structured retrieval is a typed query, not text-to-SQL.** `AggregateQuery` is a
Pydantic model over a closed vocabulary of ten relations and three operations, so
`call_structured` validates a model's reply and an unknown predicate is a
validation error rather than a query. Free-form SQL against a real schema is a
surface nobody checks and everybody ships; it is out of scope here and recorded
as out of scope rather than attempted.

## What this part changed in the library

`fsllm.graph` and `fsllm.route` are new, and neither is imported by
`import fsllm` — a graph is retrieval-side, like `fsllm.index` and
`fsllm.hybrid`.

One existing module changed. `fsllm.rerank.RecordedCrossEncoder.read` gained an
`extra` parameter that stacks further recordings over the first, the way
`fsllm.embed.RecordedEncoder` already did. Part 12 adds four documents to the
corpus, so the reranker can be handed a passage Part 10 never scored — and it
raises rather than inventing one, which is correct and was inconvenient. The 539
new pairs are recorded in this part's own file and layered; one file per part.

## Two bugs this part found in its own instruments

**A gold triple located by a fragment carried the fragment as its evidence.**
The authored gold names each relation by an exact sentence fragment, so a corpus
change breaks the generator loudly. The first version stored that fragment as the
edge's `sentence`, so `EdgeReader` answered "Halloway Precision holds" — half a
clause — and the hand-read graph scored *below* the extracted one. `sentence_at`
now returns the enclosing sentence and its span. The class is familiar: a
locator is not evidence.

**`refine` scored its repair on a different scale from the run.** Louvain at
`gamma = 2` and modularity recomputed at the default are two numbers, and
subtracting them reported a +0.086 gain that was an artefact. `Communities` now
carries the resolution it was scored at. At the run's own resolution the gain is
+0.0012 — and, as above, the sign turned out to be the interesting part.

## Known gaps, recorded rather than papered over

**No model wrote a triple, a summary, a plan or a route here.** Every number in
this part comes from a deterministic component. The model-backed classes exist,
go through the same facade as everything else, and are exercised only through
their failure paths. What that costs is stated where it bites: the offline map
step for global search is bag-of-words overlap and returns nothing for one of the
three questions the worked example asks it.

**The router's accuracy is a ceiling, not a score.** The keyword table
`HeuristicRouter` routes on and the labels it is scored against were written by
the same person in the same week, so 0.986 is agreement with an author. The two
error columns and the cost transfer; the accuracy does not.

**The gold standard covers twelve of fifty-eight documents.** Extraction is
therefore measured on a sample and the graph the product runs on is the pattern
extractor's over all of them. The comparison in the worked example is between
that graph and the same graph with those twelve corrected, which isolates recall
from coverage — but a relation stated unusually in one of the forty-six unread
documents is a missing edge nobody has counted.

**The join fixture is engineered.** Twelve questions, four documents written to
have the property, and a generator that verifies the property rather than
assuming it. That makes the mechanism demonstrable and the *rate* a fact about
the fixture. Twelve questions is also a small *n*, and the intervals say so.

**No graph database.** Everything here is dictionaries in memory over 169
entities. That is the right size for teaching and it is not a claim that a
million-edge graph behaves the same way: at that size the walk, the community
pass and the summarisation all become engineering problems this part does not
have. `Shubhamsaboo`'s `docker-compose.yml` is the shape to copy when you need
one, and Part 08's rule applies — index parameters do not transfer across corpus
size, and neither will these.

**Nothing measures whether a *model* reader uses the relation.** v0.12 puts the
answering edge into the prompt beside the passages, and the argument for it is a
measurement on the *extractive* reader. On a real path that is a hypothesis, not
a result. The experiment is one ablation — `/hop` with and without the
`[relation]` block, scored on the twelve joins with a model reader — and it needs
a key this repository does not run with.
