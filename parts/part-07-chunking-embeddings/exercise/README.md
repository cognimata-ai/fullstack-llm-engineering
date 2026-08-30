# Exercise 07 — Run a bake-off you can defend

Fifty-four articles, fifty questions, nine configurations. Producing the table
is easy. Producing a **decision** is what this exercise is about.

## What to build

Edit `starter.py`. Nothing calls a model or opens a socket.

| Function | Does |
|---|---|
| `chunk_structural(...)` | pack whole blocks, never split one |
| `covers(chunk, case, ...)` | the span-overlap rule the whole part rests on |
| `score_arm(...)` | recall, MRR, and the per-question hits |
| `looks_generated(...)` | catch an eval set written from these chunks |
| `choose_arm(...)` | pick a winner you can defend |

`fixtures.py` holds the corpus, the frozen eval set, the recorded encoders and
the record types. You do not edit it.

## Six mistakes the grader is looking for

**Labelling against chunks instead of documents.** A case here says "characters
161 to 315 of `returns-window`". Label against chunk ids and every label dies
the moment the chunker changes. That is why the pool's eval sets — one question
per chunk, with that chunk as the gold — cannot be used to compare two chunkers
at all, and why regenerating them per arm is the natural, ruinous workaround.

**Moving the span when you prepend the heading.** The text is the payload and
the span is the provenance. Prefixing "Returns policy" changes what gets
embedded and must not change where the chunk came from.

**Emitting a heading as a chunk.** Two words reading "Damaged items" retrieve
for every question about damage and answer none of them. Keep a heading with
what it introduces — including when the block that follows is oversized.

**Dropping `per_case`.** Two arms answered the same fifty questions, so they can
be compared *per question* — a paired test, roughly twice as sensitive as
comparing two averages. Keep only the averages and you cannot produce an
interval, which is how a bake-off ends up reporting a winner with none.

**Believing the top row.** On this corpus `sliding x bge` and `structural x bge`
both score 0.940, and the paired comparison is `+0.000 [-0.060, +0.060]`. They
are not first and second. They are tied, and the choice falls to cost.

**Scoring an arm on questions written from its own chunks.** Every arm scores
1.000 that way. It is the most common way a chunking comparison is invalidated
and it produces a table that looks better than the honest one, which is why it
survives review.

## The numbers you are working against

| Arm | recall@5 | chunks |
|---|---|---|
| sliding x bge-small | 0.940 | 150 |
| structural x bge-small | 0.940 | 131 |
| fixed x bge-small | 0.920 | 113 |
| bm25, best chunker | 0.880 | 150 |
| all-MiniLM, best chunker | 0.860 | 113 |

And the split that matters as much as the total: BM25 scores 0.944 on the
eighteen lexical questions and 0.812 on the thirty-two paraphrases. The neural
model scores 1.000 and 0.906.

## Run it

```bash
make grade PART=part-07-chunking-embeddings
```

Then see the whole thing measured end to end:

```bash
uv run python parts/part-07-chunking-embeddings/worked_example.py
```

And the product that uses it:

```bash
FSLLM_PATH=fake uv run python parts/part-07-chunking-embeddings/capstone/app.py --demo
```

## Done when

The grader passes, and you can answer this: your team ships the arm with the
highest recall. Six weeks later somebody swaps the chunker for a better one,
regenerates the eval questions because the old chunk ids no longer resolve, and
reports a four-point improvement.

What exactly is wrong with that number, and which single change to the eval set
would have made the comparison valid?

(The answer is in `covers`, and it is one line.)
