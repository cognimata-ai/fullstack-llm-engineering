# Part 08 — references

Source attribution, and what we changed. Licence classes and the full obligation
list live in the root [`THIRD_PARTY_NOTICES.md`](../../THIRD_PARTY_NOTICES.md).

## Adapted here

### `jamwithai/production-agentic-rag-course` — MIT

Read on 2026-08-30. MIT verified from the repository's own `LICENSE` file, which
is the second time this repository has been checked; the table of contents marks
it **Adapt**.

Files read:

- `src/services/opensearch/index_config_hybrid.py`
- `src/services/opensearch/client.py`
- `src/services/opensearch/query_builder.py`
- `src/services/indexing/hybrid_indexer.py`

**What was adapted.** The shape of the OpenSearch service in `compose.yml` — a
single-node `opensearchproject/opensearch:2.19.0` with security disabled and a
named volume — follows theirs, because it is the correct minimal configuration
for a local index and there is no interesting way to differ. Ours is
profile-gated (`--profile search`) so `make up` does not start it and CI never
sees it.

**What was not, and why.** No index code is taken. The reason is the point of
the part: their HNSW parameters are asserted, and ours are measured.

**Two ToC claims this part had to correct after reading the source.** The ToC
says jamwithai sets `ef_construction=512` and `m=16` "with no justification".
That is too strong on both counts:

- the config carries the comment *"higher value = better recall, slower
  indexing"*, which is a direction and is true — for part of the range. The
  chapter says so rather than repeating the ToC's stronger claim, and supplies
  the measurement the comment lacks;
- the same file specifies RRF with `rank_constant: 60`, which is the standard
  value from Cormack et al. and not an arbitrary one.

**What the repository genuinely does not do**, verified in the source rather
than inferred:

- `hybrid_indexer.py` records no build time and no index size, and runs no
  post-index verification — nothing checks that the index returns what an exact
  scan would, so a mis-set parameter has no symptom;
- `query_builder.py` is **lexical only**: a `multi_match` over
  `chunk_text^3, title^2, abstract^1`. The field boosts `3 / 2 / 1` are round
  numbers with no measurement behind them, which is the same class of decision
  as this part's hybrid weight — and the reason the worked example sweeps the
  weight and reports a plateau rather than a peak;
- nothing in the repository measures recall against exact search.

## Read but not copied

Both sources below are **unlicensed**, which is the most restrictive state
rather than the least: no licence means no grant of rights. They were read for
what they claim and cited for what they get wrong. Nothing here derives from
either.

### `dipakkr/ai-engineering-guide` — **no licence**

`03-vector-indexing.md`, `04-vector-databases.md`

Index families are described correctly at the conceptual level — flat, IVF,
HNSW, product quantisation — and then compared in a table of recall and latency
figures with **no corpus, no query set, no parameters and no code that produced
them**. There is nothing to reproduce and nothing to check, and the numbers
cannot transfer, because this part's own sweeps show the same configuration
moving from 1.000 to 0.856 recall as the corpus grows.

The vector-database page is a feature comparison of managed products. Useful as
a shopping list, and orthogonal to whether an index is warranted at all — the
question this part opens with, and the one neither page asks.

### `DataTalksClub/llm-zoomcamp` — **no licence**

`02-vector-search/lessons/08-pgvector.md`,
`02-vector-search/code/vector_search_pgvector.ipynb`

A clear walkthrough of pgvector: extension, column type, `<=>` distance
operator, and an IVFFlat index with `lists` chosen by the usual `rows / 1000`
rule of thumb. It builds the index and queries it. It never measures whether the
index changed the answers, so the `lists` value and the default `probes = 1` are
both unexamined — and `probes = 1` is precisely the configuration this part
measures at 0.640 recall on its own corpus.

Cited in the chapter's framing only. pgvector itself returns in Part 09.

## Authored here

Everything in `src/fsllm/index.py`, `src/fsllm/hybrid.py`, the sweeps in
`data/make_sweep.py` and all three labs.

- **`FlatIndex`, `IvfIndex`, `HnswIndex`** — pure Python, no dependencies.
  Written rather than wrapped so the grader runs offline and keyless, and so the
  cost of a search is *observable*: every index reports the comparisons it made,
  including the centroid pass. `IvfIndex` seeds k-means at evenly spaced
  positions rather than randomly, because an index that differs between builds
  cannot be compared with itself.
- **The HNSW neighbour-selection heuristic** follows Malkov and Yashunin
  (2016), *Efficient and robust approximate nearest neighbor search using
  Hierarchical Navigable Small World graphs*, arXiv:1603.09320 — read for the
  algorithm, implemented independently. The nearest-only version that preceded
  it left 55 of 131 nodes unreachable and scored 0.084 recall; the regression
  test in `tests/test_index.py` documents it.
- **`recall_at_k` and `measure`** — recall as set overlap against exact search,
  cost as comparisons rather than wall-clock. The ToC's central complaint about
  this part's sources, turned into two functions.
- **`fsllm.hybrid`** — per-arm normalisation and weighted combination, with
  `Contribution` keeping each arm's rank so a result can say which arm found it.
  Deliberately **not** RRF: rank fusion is Part 10, and the pool's RRF is the
  known-broken implementation in `NirDiamant/RAG_Techniques` that adds BM25
  scores in corpus-index order to vector scores in similarity order.

## Decisions worth recording

**The corpus is Part 07's, shared rather than copied.** Fifty-four articles,
fifty questions frozen with a fingerprint, and recorded float16 vectors for two
models, all in `parts/part-07-chunking-embeddings/data/`. Duplicating them would
give this part its own numbers, and the two sets would stop being comparable —
which is the entire reason the eval set was frozen. `parts/part-07-.../data` is
an odd home for a fixture that Parts 08 through 11 all use; moving it is worth
doing, and worth doing once, when Part 11 knows what it needs.

**OpenSearch is not in CI.** `make check` is keyless, offline and fast, and a
Docker service is available in none of those senses. The compose profile exists
so the same measurements can be run against a real store; the labs, the notebook
and the grader use the in-repo indexes. Three free local paths, and no learner
is blocked on any of them:

| Path | What it is | Used by |
|---|---|---|
| exact | `DenseRetriever` | the product |
| in-repo | `fsllm.index` | every lab |
| OpenSearch | compose profile | the real thing |

**The large sweeps are a recording.** `data/sweep.json` is committed with its
generator, `data/make_sweep.py`, for the reason Part 06 committed OCR
transcriptions and Part 07 committed embeddings: five minutes of pure-Python
graph building is too slow for a notebook and entirely deterministic, so it is
run once and the result is checked in. The file says `"recorded": true` and the
worked example asserts on it. Timings are the one thing that does not reproduce,
so they are printed by the generator and kept out of the file the chapter
quotes.

**The sweep vectors are 48-dimensional, not 384.** Pure-Python dot products are
linear in the width, and what is being measured — how many vectors an index has
to look at — does not depend on it. Said out loud in the notebook and the
chapter rather than left to look like a real encoder's number.

**`ef_construction=512` was not swept.** The table stops at 200, where the curve
has already flattened: 100 to 200 buys 1.6 points of recall for 25% more build
work. Extending it to 512 would take about two more minutes of build time to
show the same thing further along. That is a bounded measurement rather than an
exhaustive one, and saying so is the point — an unstated cap reads as coverage.
