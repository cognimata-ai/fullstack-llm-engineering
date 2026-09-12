% Part 24 — Evaluation methodology, and the judge as an instrument
% Fullstack LLM Engineering

# Four of the five problems are not in the judge

## What this part audits

```
the scale it answers on
the statistic you quote about it
what your harness does with a bad reply
whether the benchmark was already inside

```

- Part 11 built a judge and scored it
- everything here is the machinery around that score
- every number below: no model, no key, offline

::: notes
The judge scores are published — GPT-4 and Llama 3 8B over a hundred
instruction-following items, Apache-2.0. The human grades beside them were
written for this curriculum by one reader, twice, and say so.
:::

## Model evaluation and product evaluation

- model: how capable, against everyone else
- product: acceptable here, for us, in our domain
- the metrics are not the same metrics
- **only a product team can run a contamination check**

::: notes
Contamination is an overlap with a corpus. For a model eval that corpus is a
pretraining set nobody outside the lab can hold. For a product eval it is the
documents your retriever indexes — on disk, greppable, twenty lines of work.
:::

# The scale is not the scale

## Count what the judge used

| assessor | used | wasted | ends |
|---|---|---|---|
| GPT-4 | 11 | 0.891 | 0.83 |
| Llama 3 | 21 | 0.792 | 0.03 |
| reader | 3 | 0.000 | 0.89 |

::: notes
Eleven of a hundred and one values, 83% of them on the two ends, and a published
mean of 74.09 quoted to two decimals. The rubric anchored three positions; the
other ninety-eight mean whatever the judge decided on that call.
:::

## Which is why fsllm.judge has three points

- a scale has the resolution its assessor reproduces
- not the resolution its author wrote down
- unanchored positions are not extra information
- they are somewhere for a decision to hide

::: notes
Part 11 chose three points on this argument and is now able to show the
measurement behind it.
:::

# A correlation is not an agreement

## Six ways to ask, one threshold in circulation

| pair | r | kappa |
|---|---|---|
| judge vs judge | 0.805 | 0.682 |
| reader vs GPT-4 | 0.967 | 0.924 |
| reader vs Llama | 0.788 | 0.689 |
| reader twice | 0.973 | 0.950 |

::: notes
Both judges clear the published r > 0.70 bar. Kappa puts them 0.235 apart, which
is the difference between one you would ship and one you would not.
:::

## And they agree on the number 5% of the time

- both on the same hundred-point scale
- same number written: **0.050**
- correlation is invariant to a rescaling
- so it is happy with two assessors who never agree

::: notes
The last row of the table is the ceiling to read everything against: one reader
twice, +0.950. That is intra-reader, so it is an upper bound on what two readers
would reach — Part 11's two readings of one rubric got +0.907.
:::

## The bins are part of the measurement

| cuts | GPT-4 | Llama |
|---|---|---|
| 40/80 | +0.924 | +0.689 |
| 50/90 | +0.938 | +0.681 |
| 20/60 | +0.896 | +0.437 |

::: notes
Span 0.041 against 0.252. The judge that uses more of its scale is the one whose
reported agreement moves most when you choose the cuts — the opposite of what
the extra resolution was meant to buy.
:::

# A judge is a classifier

## The tenth time, and now the subject

| judge | cut | f-accept | f-reject |
|---|---|---|---|
| GPT-4 | 60 | 0.147 | 0.000 |
| GPT-4 | 90 | 0.088 | 0.015 |
| Llama | 60 | 0.412 | 0.000 |
| Llama | 90 | 0.088 | 0.182 |

::: notes
Gate 09, judge 11, router 12, stop rule 14, detector 15, grader 19, selector 21,
memory grader 22, benchmark scorer 23. score_classifier is in fsllm.instrument so
the eleventh one does not write it again.
:::

## Neither judge rejects a good answer

- both pass bad ones, 9% to 41%
- every error is in the direction that stays green
- that is the direction a regression suite cannot see
- accuracy contains neither column

::: notes
A lenient judge passes a wrong answer, so the suite stays green over a broken
pipeline and the failure ships. A harsh judge reverts a real improvement. They
are not symmetric and they are not priced by the same team.
:::

## An operating point does not travel

```
cut 90, tuned on GPT-4
  false-reject 0.015 -> 0.182
cut 70, tuned on Llama
  false-reject 0.030 -> 0.000

```

- same threshold, twelve times the cost
- asymmetric: down is unsafe, up is wasteful

::: notes
A threshold is a decision about which mistake you would rather make, taken
against one instrument's distribution. Carrying it carries the number and not
the decision.
:::

# The reply your harness could not read

## Two audited repos, two wrong answers

```
except ValueError:
    continue          # drops the item

except JSONDecodeError:
    score = 3         # invents a grade

```

- `drop`: honest mean, wrong denominator
- `default`: grades nothing produced

::: notes
And with a pass mark above the substituted value, `default` records the judge's
own failures as failures of the system under test.
:::

## The reply that defeats all three

```
"4"  parses cleanly
     sits inside 0..100
     is a judge answering out of five

```

- nothing failed, so no failure policy reaches it
- a parse that succeeds is not a parse that is right

::: notes
Which is why Parsed carries a suspect flag and Scale carries a floor as well as
a ceiling. One suspect reply is noise; a run where they dominate is a judge on
the wrong scale.
:::

## One dropped grade misaligns half the set

```
99 grades for 100 items
100 possible alignments
pearson [-0.048, +0.836]
zip() reports +0.836

```

- the gap is recorded nowhere
- zip truncates at the end, so it picks the best case

::: notes
The notebook printed "Number of scores: 99 of 100", averaged the survivors and
moved on. The cost of a dropped grade is not the grade.
:::

# Position bias

## The fix computes the number and throws it away

```
if result_1 == result_2_flipped:
    return result_1
return "tie"

```

- 6 of 16 pairs change with the order
- 3 were really ties; debiased() returns 9

::: notes
rerank.rescued, patterns.contributions, govern.attribution — the same instrument
in three earlier costumes. FirstWins and Impartial are the two controls; an
instrument that has never fired is an assertion.
:::

# Contamination is the scope nobody names

## Our own frozen eval set, both scopes

| scope | n | flagged | untestable |
|---|---|---|---|
| prompt | 13 | 0/50 | 43 |
| answer | 13 | 48/50 | 2 |
| answer | 8 | 50/50 | 0 |

::: notes
Gold is a span in a document — this repository's rule since Part 07 — so a gold
answer is corpus text by construction. The eval set was answer-side contaminated
from the day it was frozen.
:::

## An abstention is not a negative

- 43 of 50 questions are under thirteen words
- the check has no gram, so it returns nothing
- every implementation reads that as clean
- `Overlap.testable` keeps the two answers apart

::: notes
A metric has a domain of validity: Part 06's sixty-word floor, fifth instance.
Here the entire population sits below it and the report prints a zero.
:::

## Both error rates, balanced layer

| detector | kappa | f-acc | f-rej |
|---|---|---|---|
| 13/prompt | +0.458 | 0.000 | 0.542 |
| 8/answer | +1.000 | 0.000 | 0.000 |
| 8/both | +1.000 | 0.000 | 0.000 |
| 3/both | +0.917 | 0.083 | 0.000 |

::: notes
Thirteen is long enough to miss a short gold answer. `prompt` is the half that
does not leak. Below five it starts flagging paraphrases. Eight, across both, is
the only defensible default.
:::

## What the leak is worth depends on the system

```
verbatim    1.000 vs paraphrase 0.000
answer-only 0.083 vs paraphrase 0.000

```

- twelve facts, three surfaces each, paired
- a retriever gains from the question side
- a memorising model gains from the answer side

::: notes
So the scope you need depends on how the system could have seen the corpus, and
neither is safe alone. That is the argument for `both`, and nobody uses it.
:::

# Six items, at any size

## The floor under every paired comparison

```
p = 2 * 0.5**b   (b one-sided, none the other)
b = 5  ->  0.0625
b = 6  ->  0.03125

```

- six, whether the suite has 30 items or 10,000
- 40 items cannot show less than 0.150 of itself

::: notes
This is the statistics worked example the ToC says does not exist anywhere in
the forty-one repositories audited, and it is four lines.
:::

## Quote what moved, not what you ran

- 100 items, 68 of them agreed with themselves
- the sample size is 25 plus 7
- a five-point effect needs 120 items to be visible
- decontamination spends power to buy honesty

::: notes
Every clean item a leak detector deletes is an item the suite no longer has to
resolve a difference with. Both sides of that bill are in Decontamination.
:::

# lighteval is not an extra

## Priced, the way Part 17 prices a runtime

```
lighteval 0.13.0
  165 distributions, 6,213 MB
  3.2 GB of nvidia/*, 894 MB of triton

```

- 117x langgraph, 9x crewai
- three of three exclusion reasons — a first

::: notes
langgraph and mcp are in CI because installing them made a check real with no
network and no key. Six gigabytes for a check that still needs a GPU is the
opposite. Its own teaching notebook installs from a git branch and pins
torchvision below 2.5, which admits every version ever published.
:::

# v0.24

## Six commands, none of which calls a model

- `/calibrate` the judge that gates every release
- `/scale` what it did with its hundred points
- `/agree` six statistics, one with a threshold
- `/bias` the probe, both controls, the lost number
- `/leak` our own eval set, wholly contaminated
- `/power` what fifty questions could resolve

::: notes
/regress has printed deltas below 0.12 since v0.11 on a fifty-question set that
cannot resolve anything smaller. /power is the line that should have been beside
it all along.
:::
