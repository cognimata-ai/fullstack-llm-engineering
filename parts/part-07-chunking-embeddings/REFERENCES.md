# Part 07 — references

Source attribution, and what we changed. Licence classes and the full obligation
list live in the root [`THIRD_PARTY_NOTICES.md`](../../THIRD_PARTY_NOTICES.md).

## Adapted here

Nothing. All three sources the table of contents nominates for this part are
**reference-only**, and the corpus it nominates cannot be used either — see
below.

## Read but not copied

Every source below was read on 2026-08-30. All are either unlicensed or
non-commercial, so nothing here derives from any of them.

### `NirDiamant/RAG_Techniques` — custom non-commercial

`all_rag_techniques_runnable_scripts/choose_chunk_size.py`

This is the closest thing in the pool to what Part 07 does, and reading it
**corrected a claim this part was about to make**. The table of contents says
every source regenerates its questions per arm. This one does not: it generates
once, in `generate_eval_questions()` via LlamaIndex's `DatasetGenerator`, from
the *documents*, and reuses the same fixed set across every chunk size. That is
the right instinct and it is worth saying so.

What it does instead is measure the wrong thing and report it without an
interval:

- the metrics are `FaithfulnessEvaluator`, `RelevancyEvaluator` and wall-clock
  response time. All three are **generation** metrics. A chunk size can change
  retrieval badly and leave faithfulness unchanged, because a fluent answer from
  the wrong chunk is faithful to that chunk;
- there is **no retrieval metric at all** -- no recall, no MRR, no hit rate;
- there is **no significance testing** of any kind. It prints averages across
  chunk sizes and the reader picks the biggest.

So the comparison is between numbers that do not measure the thing being varied,
with no way to tell a difference from noise. Part 07 measures retrieval directly
and carries Part 03's paired bootstrap and McNemar with it.

### `towardsai/ai-tutor-rag-system` — **no licence**

`notebooks/07-RAG_Improve_Chunking.ipynb`,
`notebooks/Cohere_Better_Embedding_Model.ipynb`,
`notebooks/Open_source_BetterEmbedding_Model.ipynb`,
`notebooks/Cohere_and_Open_Source_Embedding_Model.ipynb`

The chunking notebook is where the pool's eval-set convention is visible, and it
is the convention this part exists to replace. It calls
`generate_question_context_pairs(nodes, llm=llm, num_questions_per_chunk=1)` --
**one question per node, with that node as the gold context** -- producing 108
questions from 108 nodes, saved to `rag_eval_dataset.json` and reused.

Reused across `top_k`, which is fine and correct: it sweeps 2, 4, 6, 8 and 10
against `RetrieverEvaluator`, reporting hit rate and MRR. It does **not** compare
chunk sizes at all; it fixes one `TokenTextSplitter(chunk_size=512,
chunk_overlap=128)` throughout.

That is not an oversight so much as a consequence. With chunk-shaped gold, a
second chunker has nowhere to put its labels: the nodes the eval set names stop
existing. **The convention forecloses the comparison**, which is why no source in
the pool makes it, and it is exactly what pinning gold to document spans fixes.

Worth crediting: the hit-rate and MRR pair is the right pair, and Part 07 uses
the same two for the same reasons.

**The data is not usable either.** The table of contents nominates this
repository's `ai_tutor_knowledge.jsonl` and
`rag_eval_dataset_question_context_subset_50.json` as Part 07's corpus and eval
set, and by extension Parts 08 through 11's. The repository has **no licence**,
which is the most restrictive state and not the least: without a grant, default
copyright reserves all rights, and that covers data as much as code. So the
corpus in `data/` is written here, and every downstream part inherits it.

### `dipakkr/ai-engineering-guide` — **no licence**

`03-retrieval-and-rag/05-chunking-strategies.md`,
`03-retrieval-and-rag/02-embedding-models.md`

Prose. It names the strategies -- fixed, recursive, semantic, document-aware --
and gives the usual size guidance. There is no code, no corpus and no
measurement, so there is nothing to compare against and nothing to adapt. Read
to confirm the gap.

## Written here, with nothing to adapt

| Component | Evidence that it had to be |
|---|---|
| **Gold as a document span** | The pool's eval sets name chunks. That makes a cross-chunker comparison impossible rather than merely inaccurate, and no source in the pool performs one. |
| **A fingerprinted, verified freeze** | Nothing anywhere records what corpus an eval set was written against, or refuses to score when it moves. Gold spans are offsets; a changed corpus silently repoints every one of them. |
| **Leakage detection** | `looks_generated()` catches an eval set whose gold sits on an arm's chunk boundaries. No source checks this, because no source has a reason to suspect it. |
| **Retrieval metrics on a chunker comparison** | The one script that compares chunk sizes measures faithfulness, relevancy and latency -- none of which is retrieval. |
| **Significance on a bake-off** | Neither source computes an interval. On fifty questions the top two arms here differ by `+0.000 [-0.060, +0.060]`, and reporting the top row would be a coin toss written down. |
| **The lexical/paraphrase split** | No source separates questions that reuse the document's wording from those that do not, so no source can tell whether it measured a retriever or an eval set. |
| **BM25 in the bake-off** | The pool compares neural encoders with each other. BM25 beats a small dense model here at two of three chunkers. |
| **Choosing the cheapest of the tied arms** | The decision the comparison exists to enable, and the step every source skips by reporting a ranked table. |
| **Costing the index** | Vectors are four to five times the size of the text they index, and nothing in the pool mentions it. |

## Facts verified by measurement, not assumption

Each of these was a guess that turned out to be checkable in one run, and two of
them were wrong.

- **int8 quantisation of the recorded vectors moved the top-10 ranking on 46% of
  questions.** The components of a normalised 384-dimension vector sit around
  0.05 and an int8 step is a large share of the gap between neighbouring chunks.
  float16 changes nothing on any question. The generator refuses to write a file
  that fails this check, which is how the int8 layout was rejected rather than
  shipped.
- **`bge-small-en-v1.5`'s recommended query instruction prefix made recall
  *worse* here**, 0.920 against 0.940 -- one question out of fifty, inside the
  noise. The model card is not wrong; this corpus simply does not need it, and
  the experiment cost less than reading the discussion about it.
- **The three chunkers are indistinguishable at seventy words and very different
  at twenty** (fixed holds 9 of 50 answering sentences whole; structural holds
  47). "Which chunker" and "what size" are not independent questions.
- **A heading emitted as its own chunk** was a real defect in the first draft of
  `structural_chunks`, found by a test rather than by reading. Two words reading
  "Damaged items" retrieve for every question about damage and answer none.
- **`Path.with_suffix` turns `vectors-bge-small-en-v1.5` into
  `vectors-bge-small-en-v1.bin`**, because it reads `.5` as the suffix. A model
  id with a version number in it is the normal case.

## Promoted from Part 03

`fsllm.stats` is Part 03's `mcnemar_exact` and `bootstrap_delta_ci`, moved into
the library because Part 07 needs exactly the same discipline against a
retrieval comparison and re-deriving statistics per part is how a curriculum
ends up with three subtly different bootstraps. Part 03 keeps its own copies:
building them is what that exercise is for.

## Deliberate gaps, recorded rather than papered over

**`fastembed` is not a dependency.** It brings an ONNX runtime and downloads
model weights; CI runs `uv sync --all-extras`, so an extra is not optional where
it matters most, and `import fsllm` has to stay free of an inference runtime --
the same rule that keeps both provider SDKs and Docling out of the import path.
`fastembed_encoder()` imports it lazily and the code says what to run:

```bash
uv run --with fastembed python parts/part-07-chunking-embeddings/data/make_embeddings.py
```

**The neural encoders in this repository are recordings.** `vectors-*.bin` hold
one float16 vector per text, produced once by the real models, with a header
naming the model, the precision, the count and a SHA-256 of the body. They cover
the three committed chunking arms and the fifty frozen questions, and a text
outside that set raises rather than returning something plausible.

**A recording makes a measurement reproducible; it does not make a product.**
The capstone takes questions nobody wrote down, so it cannot use the recording:
with `fastembed` installed it runs the dense encoder, and without it runs BM25 --
and it prints which. That limitation is stated in the capstone rather than
hidden behind a stand-in that would have quietly degraded every answer.

**No approximate index, and no vector store.** Exact brute-force search over a
few hundred chunks is instant, and it is the ground truth Part 08's ANN recall
has to be measured against. Building the index here would have pre-empted Part
08 and left it nothing to measure.

**No graded relevance and no nDCG.** Every question has exactly one answering
sentence, asserted unique across the corpus, which makes recall and MRR exact
and makes nDCG unnecessary. Graded judgments -- and the IDCG-over-the-full-
judgment-set correction the pool gets wrong -- are Part 11's.

## What this part deliberately does not claim

**The corpus is synthetic.** Fifty-four articles, 6,890 words, generated by
`data/make_corpus.py` from text in that file with the standard library and
nothing else. `evalset.json` records a SHA-256 of the corpus it was written
against, and the generator asserts that every answering sentence appears exactly
once in the whole corpus -- an assertion that failed twice during writing, both
times because a templated paragraph had been reused.

What is fabricated is the content. What is not fabricated is everything measured
from it: the recall figures, the intervals, the containment counts and the
quantisation check are computed from those exact bytes by the code the library
ships.

**Fifty questions is a small eval set, and the part says so repeatedly.** The
intervals it produces are wide, which is the honest consequence and also the
lesson: the top two arms are not first and second, they are tied.

**The corpus is easier than a real one.** Fifty-four short articles with clean
structure, no tables, no code, no PDFs, one language. The near-duplicates are
real and deliberate; the scale is not. A recall of 0.94 here says nothing about a
corpus of a hundred thousand documents, and Part 08's index exists because that
corpus is where this one is going.
