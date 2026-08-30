% Part 11 — RAG evaluation: golden sets and honest metrics
% Fullstack LLM Engineering

# The part that checks the ruler

## Five parts have quoted two numbers

- Part 07 chose a chunker on recall and MRR
- Part 08 swept an index against them
- Part 09: recall 1.000, answer rate 0.467
- Part 10 declared four upgrades null on them
- **Neither number has ever been examined**

::: notes
The whole stage rests on two binary metrics. This part turns the evaluation on
the evaluation, and on Part 10's own decisions.
:::

## A metric can be wrong, not just limited

The nDCG in the audited pool:

```
relevances = [1 if kw in doc.text else 0
              for doc in retrieved[:k]]
ideal = sorted(relevances, reverse=True)
return dcg(relevances, k) / dcg(ideal, k)

```

- the ideal comes from the **retrieved list**
- that is a rescaling by what is measured

::: notes
Verified by reading week5/evaluation/eval.py on 2026-08-30, not repeated from
the table of contents. A claim about a source gets checked first.
:::

## Retrieving more can score less

| ranking | pool | correct |
|---|---|---|
| one of two relevant | 1.000 | 0.613 |
| both retrieved | 0.832 | 0.832 |
| what the second buys | −0.168 | +0.218 |

::: notes
The ideal grew faster than the ranking because it was built from the ranking. A
system tuned on this learns to return fewer results. On the frozen fifty the
broken version prefers the shorter list on 26 of 50 questions.
:::

## The fix is one argument

```
ideal = ideal_grades(judgments, qid, corpus)
ndcg_at_k(grades, ideal, k)

```

- the ideal is a property of the **corpus**
- `rewards_truncation` is the check, six lines
- run it on your own before anyone else's

# Graded relevance

## Gold is still a span

- a judgment names a **region**, not a chunk id
- so one file scores every chunker
- one rule makes the whole ladder:
  - cover a region → earn its grade
  - clip it → demoted to `partial`
- that demotion is Part 09's boundary damage,
  visible to a metric for the first time

## Two layers, and the file says which

- **derived**: the gold span, the rest of its doc
- **authored**: 63 topical + 8 supporting labels
  - written by reading both documents
  - located by exact sentence, so a corpus
    change breaks the generator loudly
- 49 of 50 questions reach outside their own doc
- the generator refuses an overlay under 20

::: notes
An overlay that changes nothing is decoration. The derived layer alone would
look complete and would be measuring a rule.
:::

## Nothing Stage 2 published moves

| arm | 07 recall | hit | 07 mrr | mrr |
|---|---|---|---|---|
| structural × dense | 0.940 | 0.940 | 0.830 | 0.830 |
| fixed × dense | 0.920 | 0.920 | 0.818 | 0.818 |
| sliding × dense | 0.940 | 0.940 | 0.831 | 0.831 |

::: notes
Asserted in the worked example rather than printed. A finer metric that quietly
disagrees with the old one is a new experiment wearing its name.
:::

## What grades buy

```
hit   +0.040 [+0.000, +0.100]  noise, p=0.500
ndcg  +0.083 [+0.032, +0.141]  significant

```

- hybrid against dense, same fifty questions
- binary sees **2** events; graded sees **27**
- an afternoon of labels, not 300 more questions

## Quote the settings or it is not a result

- `k` — nDCG@5 and nDCG@10 are two metrics
- the **threshold** a binary metric calls relevant
- the **gain** — linear or `2**g - 1`, worth 6 pts
- the judgment **fingerprint**
- loosening the threshold *lowered* recall here:
  the clipped halves joined the denominator

# Pooling, priced

## Nobody labels a whole corpus

- TREC pools the top *d* of each system
- everything outside the pool = irrelevant
- stated in every paper, measured in almost none
- 131 chunks is small enough to judge **all** of

## What the assumption costs

| depth | labels | dense in | hybrid in | bm25 out |
|---|---|---|---|---|
| 1 | 98/171 | +0.059 | +0.049 | +0.032 |
| 5 | 141/171 | +0.048 | +0.052 | +0.037 |
| 10 | 154/171 | +0.029 | +0.031 | +0.025 |

::: notes
Pooling inflates rather than deflates: dropping labels shrinks the ideal, so the
denominator falls faster than the numerator. It inflates the pooled arms more,
which is what makes a leaderboard unfair to a system arriving later.
:::

## Pooling is per question

- a chunk judged for q7 was never judged for q12
- the first version here pooled globally
- it measured a bias of **0.000 at every depth**
- a null produced entirely by the code

# The judge

## Two dimensions, never collapsed

- **correct** — does it state the reference fact
- **grounded** — do the passages shown support it
- right and ungrounded is a real state: the model
  knew it without your corpus, and next time
  it will not
- 1–5 Likert on three axes separates neither

## A lexical judge, measured

| judge | dim | acc | majority | kappa |
|---|---|---|---|---|
| reading B | correct | 0.909 | 0.485 | +0.907 |
| substring | correct | 0.485 | 0.485 | +0.115 |
| substring | grounded | 0.485 | 0.576 | −0.067 |

::: notes
Row two: accuracy exactly at the majority baseline. Lift +0.000. Worth nothing
over answering "right" every time, and only the kappa says so. On grounding it
is worse than the constant, with a negative kappa.
:::

## Both error rates, always

- lenient **12** — wrong answers it passed
  - the suite goes green, the failure ships
- harsh **5** — good answers it failed
  - a real improvement gets reverted
- adding them together loses the only thing
  that distinguishes them

## The ceiling is not 1.000

- row one is a **second reading** of the same
  answers against the same rubric
- it disagrees on 5 of 33, all arguable
- κ +0.907 is the ceiling on any judge
- a judge scoring 0.98 was tuned on the labels

## The failure Part 10 could not see

- 8 fluent, wrong answers, all labelled wrong
- `supported` abstains on 7, passes 1
- the lexical judge grades 6 of 8 **right**
- these documents spell numbers out, so a
  digit check has nothing to look at
- the metric did not change — the prose did

## Validate the instrument

```
reading B      length bias +0.000  (4 pairs)
substring      length bias +0.000
length-biased  length bias +1.000

```

- the third is written to have the bias
- an instrument that never fired is an assertion

# What went stale

## `verify` stops; `audit` repairs

```
corpus MOVED: 46/50 intact, 4 rotted
questions reach 41% of 54 documents
rotted: q01, q02, q03, q04

```

- the evidence was in the file since Part 07
- 32 of 54 documents have no question at all

## The decision this part reversed

```
mrr   rrf - weighted: -0.087 [-0.153, -0.033]
ndcg  rrf - weighted: -0.071 [-0.124, -0.028]
hit   rrf - weighted: -0.040 [-0.100, +0.000]

```

- Part 10 chose RRF on **presence at k**
- weighted puts the answer first 46/50; RRF 40/50
- presence at 5 cannot see rank 1 → rank 3

## v0.11 — retrieval you can prove is better

- `/eval` — six metrics, settings quoted, gated
- `/regress` — paired interval, refuses without
- `/judge` — two dimensions, names its judge
- `/audit` — which questions rotted
- weighted sum back by default; `/fuse` switches

::: notes
"Prove" is narrow and worth stating: a paired interval over fifty questions,
against labels this repository wrote and can re-derive. It is not a claim about
anyone else's corpus, which is why the flags stay.
:::
