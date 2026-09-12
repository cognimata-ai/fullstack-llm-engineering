# Evaluation methodology, and the judge as an instrument

Part 11 built a judge and scored it. This part is about everything around that
score, because **four of the five ways an evaluation goes wrong are not in the
judge at all**: the scale it answers on, the statistic you quote about it, what
your harness does with a reply it cannot read, and whether the benchmark was
already inside the thing you are testing.

None of that needs a model. Every number in this chapter was computed offline,
from two committed files. The first is a hundred instruction-following items
graded by GPT-4 and by Llama 3 8B on a hundred-point scale, published under
Apache-2.0 by `rasbt/LLMs-from-scratch`, plus the same hundred graded on a
three-point scale by one reader, twice, written for this curriculum and labelled
as such. The second is ninety-eight benchmark items labelled by how they sit
against the fifty-four documents Parts 07 to 12 share.

The reason the material is real matters. An audit of an instrument that uses
made-up readings is an assertion about instruments.

## Two evaluations, and only one of them is yours

It is worth separating two things that share a word, because the rest of this
chapter keeps landing on the seam between them.

A **model evaluation** asks how capable a model is in general, and answers it
with a standardised benchmark — MMLU across fifty-seven subjects, HumanEval on
Python functions, GSM8K on arithmetic word problems. Those numbers exist to be
compared across vendors, which is what makes them worth publishing and what
makes them worth gaming. A **product evaluation** asks a narrower question:
*does this system behave acceptably for our use case, with our users, in our
domain?* Its metrics look nothing like the first set. Escalation accuracy.
Policy compliance. How often a decision has to be reversed.

The framing is adapted from `aishwaryanr/awesome-generative-ai-guide`, which
puts it as three columns — the input, what should happen, and what actually
happened — and observes that most evaluation problems live in the first column,
where teams test the obvious user question and never the retrieved context or
the system prompt that changed under it.

The seam matters here for a specific reason. **Only a product team can actually
run a contamination check.** Contamination is an overlap between a benchmark and
a corpus, and for a model evaluation that corpus is a pretraining set nobody
outside the lab can hold — which is why the published rules are approximations
reported by the people who built the model, and why the canary-string
convention exists at all. For a product evaluation the corpus is the pile of
documents your retriever indexes. It is on disk. You can grep it. The check that
is nearly impossible at model scale is twenty lines at product scale, and
essentially nobody runs it, because the word *contamination* arrived attached to
the other kind of evaluation.

The same asymmetry runs the other way through the rest of this part. A judge is
something a product team owns end to end — the rubric, the scale, the harness
that parses its replies, the threshold that turns its grade into a decision —
and every one of those is a place a number gets into a report without a source.

## A hundred-point scale is a three-point scale with a wide label

The rubric those two judges were handed anchors three of its hundred and one
positions: *0 is the worst, 100 is the best, score it*. The other ninety-eight
mean whatever the judge decides they mean on that call. So the first thing to
do with any judge is count what it actually used.

| assessor | used | wasted | on ends |
|---|---|---|---|
| GPT-4 | 11 | 0.891 | 0.83 |
| Llama 3 8B | 21 | 0.792 | 0.03 |
| reader | 3 | 0.000 | 0.89 |

The strong judge reached for **eleven of a hundred and one values** and put
eighty-three per cent of its answers on the two ends. Its published mean is
74.09, quoted to two decimal places over eleven distinct answers.

This is why `fsllm.judge` grades on three points and has since Part 11. A scale
has the resolution its assessor reproduces, not the resolution its author wrote
down, and ninety-eight unanchored positions are not extra information — they are
somewhere for a downstream decision to hide.

## A correlation is not an agreement

The advice in circulation is a threshold: trust a judge once Pearson clears
0.70. Here is that statistic and five others, over the same hundred items.

| pair | r | kappa | same number |
|---|---|---|---|
| judge vs judge | 0.805 | 0.682 | 0.050 |
| reader vs GPT-4 | 0.967 | 0.924 | — |
| reader vs Llama | 0.788 | 0.689 | — |
| reader vs reader | 0.973 | 0.950 | 0.960 |

Both judges clear the published bar against a person, and against each other.
Chance-corrected agreement puts them **0.235 of a kappa apart**, which is the
difference between a judge you would ship and one you would not. The statistic
with the threshold attached to it is the one that cannot separate them.

The last column is the same point from the other side. Two judges answering on
the same hundred-point scale write **the same number five times in a hundred**.
Correlation is invariant to a linear rescaling, so it is perfectly happy with
two assessors who never once agree on a value.

The row to read every other row against is the last one: one reader, twice,
reaching +0.950. That is an *intra*-reader figure and therefore an upper bound
on what two readers would reach — the honest ceiling is somewhere below it, and
Part 11's two independent readings of one rubric reached +0.907. A judge
reported at 0.98 was tuned on the labels.

### The bins are part of the measurement

Kappa needs both assessors on one scale, so a hundred-point reading has to be
folded before it can be compared with a three-point one. That fold is a
decision, and it moves the answer.

| cuts | GPT-4 | Llama |
|---|---|---|
| 40/80 | +0.924 | +0.689 |
| 34/67 | +0.924 | +0.671 |
| 50/90 | +0.938 | +0.681 |
| 25/75 | +0.923 | +0.673 |
| 20/60 | +0.896 | +0.437 |

Across five defensible choices the weak judge's agreement moves by **0.252** and
the strong judge's by 0.041. The judge that uses *more* of its scale is the one
whose reported agreement is least stable — which is the opposite of what the
extra resolution was supposed to buy. `bin_sensitivity` reports the span, so the
number can be published beside the kappa instead of chosen quietly.

## A judge is a classifier, and the threshold does not travel

This is the tenth time this curriculum has written that sentence. A retrieval
gate in Part 09, a judge in Part 11, a router in Part 12, a stop rule in Part 14,
a doom-loop detector in Part 15, a relevance grader in Part 19, a catalogue
selector in Part 21, a memory grader in Part 22, a benchmark scorer in Part 23.
Here it stops being a recurring finding and becomes the subject, which is why
`score_classifier` lives in `fsllm.instrument` rather than being rewritten an
eleventh time.

The constants come first. On this set two thirds of the answers are good, so
always saying "good" scores 0.660 accuracy and a kappa of exactly zero. Then the
operating points:

| judge | cut | false accept | false reject |
|---|---|---|---|
| GPT-4 | 60 | 0.147 | 0.000 |
| GPT-4 | 90 | 0.088 | 0.015 |
| Llama | 60 | 0.412 | 0.000 |
| Llama | 90 | 0.088 | 0.182 |

Two things fall out. **Neither judge ever rejects a good answer, and both pass
bad ones** at between nine and forty-one per cent. Every error an LLM judge makes
on this set is in the direction that leaves a regression suite green over a
broken pipeline. That is the expensive direction, and an accuracy figure
contains neither of these columns.

The second is the bottom two rows. At a cut of 90 the two judges have the *same*
false-accept rate and the weak one pays twelve times the false rejects. An
operating point is a decision about which mistake you would rather make, taken
against one instrument's distribution of scores; carrying it to another
instrument carries the number and not the decision. `transfers` reports it, and
on this data the failure is **asymmetric**: the threshold tuned on the better
judge is unsafe on the worse one, while the reverse is merely wasteful.

## What your harness does with a reply it cannot read

A judge returns text. Some of it is `85`, some of it is `Score: 85`, some of it
is `80-90`, and some of it is `I cannot evaluate this response.` Two of the
repositories this curriculum audits handle the unreadable ones in the two
available wrong ways.

One drops the item, so the grade leaves the report and the list it was going
into stays positional:

```python
except ValueError:
    continue
```

The other substitutes the middle of the scale, in a file whose `passed` field is
`score >= 4` on a five-point rubric:

```python
except (json.JSONDecodeError, KeyError):
    score = 3
```

Priced over the same fourteen replies, the three policies disagree about the
headline. `raise` refuses and is the only one whose number means what it says.
`drop` reports an honest mean over a smaller population than the one it was
asked about, and nothing in the report says which. `default` reports a mean
containing grades nothing produced — and with a pass mark above the substituted
value it records **the judge's own failures as failures of the system under
test**.

One reply defeats all three. `"4"` converts without raising and sits inside
0–100, and it is a judge answering on the five-point scale it uses by habit.
Nothing failed, so no policy for failures reaches it. A parse that succeeds is
not a parse that is right, which is why `Parsed` carries a `suspect` flag and
`Scale` carries a floor as well as a ceiling.

### And the real cost of dropping is not the dropped grade

One of the four committed judge readings holds **ninety-nine grades for a hundred
items**. The notebook that produced it printed `Number of scores: 99 of 100`,
averaged the survivors, and moved on. Which item is missing is recorded nowhere,
because the harness wrote down the grades it kept rather than the items they
were for.

Every grade after the gap therefore sits against the item before the one it
belongs to. With the gap equally likely anywhere, **half the set** carries
somebody else's grade.

The consequence is worse than the mean. The correlation between those two judges
is one of a hundred values consistent with the file, and `spread` enumerates
them: the range runs from **−0.048 to +0.836**. A plain `zip()` of the two lists
returns +0.836, because `zip` truncates at the end — which is the hypothesis that
the gap fell last, chosen by the iteration protocol rather than by anybody, and
it happens to be the most flattering value available.

## Position bias, and the function that throws it away

Ask a judge which of two answers is better and it tends to prefer the one it saw
first. The published fix is to ask both ways round:

```python
if result_1 == result_2_flipped:
    return result_1
return "tie"
```

That is the right call, and it **discards the measurement**. The disagreement it
folds into a tie *is* the position bias. Run `position_bias` over the same pairs
and the number comes back: six of sixteen change their answer with the order,
against three that really were ties. `debiased()` returns nine ties and reports
nothing about the difference.

This is `rerank.rescued`, `patterns.contributions` and `govern.attribution` in a
fourth costume — a value the code computes on its way to something else and then
drops. The two controls are `FirstWins`, whose bias is total by construction, and
`Impartial`, whose bias is zero. An instrument that has never fired is an
assertion.

## Contamination: the scope nobody names

A benchmark item is a question **and** an answer. Every published
decontamination rule this part could find checks the question. GPT-3's report
describes a thirteen-gram collision check against the test example; Llama's uses
eight; the implementations that circulate compare the prompt the model is sent.

Point that at Part 07's frozen fifty — an eval set this repository built, froze,
and has quoted retrieval numbers off since Part 07 — against the corpus that
eval set scores retrieval over.

| scope | n | flagged | untestable |
|---|---|---|---|
| prompt | 13 | 0/50 | 43 |
| prompt | 8 | 0/50 | 13 |
| answer | 13 | 48/50 | 2 |
| answer | 8 | 50/50 | 0 |

**Zero of fifty in the scope everyone uses. Fifty of fifty in the other one.**
Gold is a span in a document — this repository's own rule since Part 07 — so a
gold answer is corpus text by construction. The eval set was answer-side
contaminated from the day it was frozen, and the standard check reports it clean.

The fourth column is the second finding. Forty-three of those fifty questions are
shorter than thirteen words, so the check has no gram to test and returns
nothing, which every implementation reads as *clean*. **An abstention is not a
negative.** A metric has a domain of validity — Part 06's sixty-word floor, and
the fifth instance of that rule since — and here the entire population sits below
it while the report prints a zero.

`Overlap` carries `testable` so that silence and a negative stay different
answers, and `LongestRunDetector` is the repair: it reports the longest verbatim
run on every item whatever its length, at the cost of a threshold nobody has
published a value for.

### Both error rates, on a balanced layer

Scored against twenty-four leaked and twenty-four clean items written for this
part, the published rule is wrong on both axes it never states.

| detector | kappa | false accept | false reject |
|---|---|---|---|
| 13/prompt | +0.458 | 0.000 | 0.542 |
| 13/answer | +0.917 | 0.000 | 0.083 |
| 8/answer | +1.000 | 0.000 | 0.000 |
| 8/both | +1.000 | 0.000 | 0.000 |
| 3/both | +0.917 | 0.083 | 0.000 |

Thirteen is long enough to miss a short gold answer. `prompt` is the half that
does not leak, and misses half of everything. Below five it starts flagging
paraphrases. Around eight, across both halves, is the only defensible default.

## What the leak is worth, and to whom

Twelve facts from the shared corpus, each asked three ways: quoting the document,
answered from it, and neither. Same fact, same document, same information
available — so the comparison is paired, the unit that varies is the surface, and
`fsllm.stats.compare` applies without a further design decision.

Against a lexical retrieve-and-quote system:

```text
verbatim    1.000 vs paraphrase 0.000   +1.000 [+1.000, +1.000]
answer-only 0.083 vs paraphrase 0.000   +0.083 [+0.000, +0.250]
```

Quoting the source takes it from nothing to everything. Putting the leak in the
*answer* buys it almost nothing — because a retriever never sees the answer.

A memorising model is the opposite case, and it is the one the published rules
were written for: there the leak that matters is the gold sentence the model can
reproduce. **So the scope you need depends on how the system could have seen the
corpus**, and neither scope is safe alone. That is the argument for `both`, and
nobody uses it.

It also means an inflation figure is a number about somebody's retriever as much
as about the leak, which is why `Inflation` carries a `scope_note` rather than a
footnote.

## Taking the leaks out costs something too

Decontamination is a classifier, so it ships both error rates — and its cheap
direction is not free. Every clean item it deletes is an item the suite no longer
has to resolve a difference with.

Which brings us to the floor under all of it. McNemar's exact p-value with `b`
disagreements one way and none the other is two times a half raised to the `b`,
so five disagreements give 0.0625 and six give 0.03125.

**Six items must change hands before a paired comparison can clear the
conventional bar, at any number of items whatsoever.**

That is the statistics worked example the ToC says does not exist in any of the
forty-one repositories audited, and it is four lines. Its consequences are not
four lines:

| suite | smallest visible difference |
|---|---|
| 30 items | 0.200 |
| 40 items | 0.150 |
| 50 items | 0.120 |
| 200 items | 0.030 |

A forty-item suite — the sample cap in one audited evaluation pipeline — cannot
show a difference smaller than fifteen per cent of itself however carefully it is
run. A five-point improvement needs a hundred and twenty items before it could be
seen at all. And on the comparison this part ships, sixty-eight of a hundred
items agree with themselves and carry no information about the difference: the
sample size is twenty-five plus seven, not a hundred.

Quote the number of items that moved, never the number of items.

## Would `lighteval` be an extra?

The free path for this part is LightEval on a small model, which raises the
standing question. This repository admits a third-party runtime to CI when
installing it makes a check *real*: `langgraph` at 53 MB and `mcp` at 32 MB are
both in, both pure Python, both checked offline against a spec neither wrote.
Four memory frameworks and `crewai` are out.

Measured in a throwaway venv at a pinned version, the way Part 17 measures every
runtime: **`lighteval` 0.13.0 is 165 distributions and 6,213 MB**, of which 3.2 GB
is `nvidia/*` CUDA libraries and 894 MB is `triton`. It is 117 times the
`langgraph` extra, nine times `crewai`, and seven times the entire five-framework
agent set Part 17 refused.

All three standing exclusion reasons apply — the first time any candidate has
scored three of three since `docling` and `fastembed`. It is an inference
runtime; a CI sync of every extra would pull six gigabytes for a check that
still could not run without a GPU; and only the third reason, a clean import of
the package, is mitigable. Declined, and priced.

Worth recording separately: the notebook that teaches it installs
`git+https://github.com/huggingface/lighteval.git` — not a version, a branch — and
pins `"torch<2.5" "torchvision<2.5" "torchaudio<2.5"` from a CUDA 12.1 index.
Torchvision is on 0.29, so that middle pin admits every version ever published
while looking like a constraint. Part 21's rule with no lower bound at all.

## What the capstone does with it

`/calibrate` scores the judge that has gated `/regress` since v0.11 against a
person, with both error rates, both constants and the reader-against-reader
ceiling beside it. `/scale` counts what that judge did with its scale. `/agree`
prints the six statistics and says which one has a threshold attached. `/bias`
runs the position probe with both controls and prints the number the published
fix discards. `/leak` points a contamination check at the product's own eval set
and finds it wholly contaminated in the scope nobody checks. `/power` says that
a fifty-question eval set cannot resolve anything smaller than 0.12 of itself,
which `/regress` has never mentioned while printing deltas below it.

None of the six calls a model.

## What this leaves for Part 25

Part 25 is agent evaluation and CI regression gates — the harness that runs an
instrument nightly and decides whether a release ships. Everything here is the
instrument. The order is deliberate: a gate built on an uncalibrated judge, a
contaminated suite or a set too small to resolve the change is a gate that will
be green on the day it matters, and it will be green for a reason nobody in the
room can name.
