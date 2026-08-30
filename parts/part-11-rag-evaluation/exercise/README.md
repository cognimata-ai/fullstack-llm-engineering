# Exercise 11 — the metrics, and the properties that say they are right

Thirteen functions in `starter.py`. Sixty-three graded checks.

```bash
make grade PART=part-11-rag-evaluation     # red until you finish
```

Everything runs offline. No model, no socket, no environment: every check takes
the facts it needs as arguments, and the two slower groups replay Part 07's
recorded encoder over its committed corpus.

## What you are building

A judgment set says *which regions of which documents answer which question, and
how well*. Your job is to turn that into numbers a decision can rest on — and to
build the one check that would have caught the metric the audited pool ships.

**Group one — grading.** `grade_of` turns a set of judged *regions* into a grade
for one retrieved *chunk*. One rule produces all four grades: cover a region and
you earn it; clip it and you are demoted to `partial`, because you cannot answer
from half a sentence. That demotion is where the boundary damage of Part 09
becomes visible to a metric for the first time.

`ideal_grades` builds the best ranking the **corpus** supports. That argument is
the whole of the fix, and getting it wrong is the exercise's real subject.

**Group two — the metrics.** `dcg`, `ndcg_at_k`, `hit_rate`, `recall_at_k`,
`precision_at_k`, `reciprocal_rank`, `average_precision`. Standard definitions,
and the graders check the parts people get wrong: `k` truncates rather than pads,
recall divides by what *exists* rather than by what was found, precision divides
by `k` rather than by how many results came back, and nDCG returns zero — not one
— when nothing relevant exists.

**Group three — the property.** `rewards_truncation` is not a metric. It takes a
metric as a function of one ranking, deletes the deepest relevant result, and
re-scores. A metric that prefers the shorter list is one a system improves by
returning less.

Run it against your own `ndcg_at_k` two ways:

```python
rewards_truncation(lambda g: ndcg_at_k(g, ideal, 10), grades)  # False
rewards_truncation(lambda g: ndcg_at_k(g, sorted(g, reverse=True), 10), grades)  # True
```

The second line is `ed-donner/llm_engineering`'s `week5/evaluation/eval.py`,
transcribed. On this curriculum's own eval set it fires on **26 of 50
questions**: on half of them, retrieving one fewer correct chunk would have
scored better.

**Group four — pooling.** Nobody labels a whole corpus. `pool` reproduces what
survives when only the top of each participating system was ever assessed. The
detail that matters: pooling is **per question**. A chunk an assessor read while
judging question seven was never judged for question twelve, and pooling globally
is generous enough to hide the effect entirely.

**Group five — the judge.** `cohen_kappa` and `judge_scores`. Accuracy on a
skewed set is a number about the set: a judge that answers "right" every time
scores 0.80 on a set that is 80% right, and only the kappa notices. `judge_scores`
also separates the two error rates, because they are not interchangeable — a
lenient judge ships a wrong answer, a harsh one reverts a real improvement.

## Provided

`fixtures.py` holds the record types you return, a scripted corpus of seven
chunks and four judgments small enough to grade by hand, a labelled answer set,
and a loader for the real pipeline. Do not edit it.

Types come from `fsllm`: `Chunk` carries `overlaps(start, end)`, and `Judgment`
carries `doc_id`, `start`, `end` and `grade`.

## The checks that matter most

Four of the sixty-three run against this curriculum's real corpus:

| Check | Why |
|---|---|
| `hit_rate` is **0.940** | Part 07 published it. A graded metric that does not reproduce it has quietly become a different experiment. |
| `mrr` is **0.830** | Same. |
| `ndcg` is **0.799** | The number the chapter quotes. |
| the broken scorer fires on **26/50** | The defect is not a corner case. |

## Hints

- `Chunk.overlaps(start, end)` returns *characters shared*, not a share. Divide
  by the region's own width, never by the chunk's.
- `dcg` discounts by `log2(rank + 1)` with ranks from **1**, so the first
  position divides by `log2(2) = 1`.
- A judgment with zero width would divide by zero. Skip it.
- `rewards_truncation` truncates at the *last* relevant position, dropping it and
  everything after — not at the first.
- Cohen's kappa with linear weights: scale each disagreement by
  `abs(a - b) / (max_label - min_label)`, and compute the chance rate from the
  same weights over the two marginals.
- `judge_scores.majority` uses the commonest **human** label, not the judge's.
