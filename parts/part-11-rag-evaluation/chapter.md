---
title: "RAG evaluation: golden sets and honest metrics"
subtitle: "Part 11 · Stage 2 — Giving it your data"
author: "Cognimata · Fullstack LLM Engineering"
---

# The part that checks the ruler

Five parts of this stage have quoted a number. Part 07 ran a bake-off and
reported recall and MRR. Part 08 swept index parameters against them. Part 09
built a failure catalogue and found that recall reached 1.000 on a probe set
whose answer rate was 0.467. Part 10 switched five upgrades on one at a time and
reported that four of them moved nothing.

Every one of those conclusions rests on the same two numbers, and neither has
ever been examined. This part examines them, and it finds three things: the
metric the audited pool ships for this job is not merely limited but *wrong*; the
binary metrics this curriculum has been using cannot see a difference that
matters; and one decision Part 10 made on their evidence was the wrong one.

That last is the point of the whole exercise. An evaluation you never turn on
your own past decisions is a ritual.

## A metric that is wrong, not limited

Start with the one you can check by hand.

`ed-donner/llm_engineering` is on this curriculum's adapt-freely list and its
`week5/evaluation/eval.py` computes nDCG. The table of contents flagged the
implementation as defective, and the rule in this repository is that a claim
about a source gets verified before a chapter repeats it. Read on 2026-08-30,
the function is:

```
relevances = [1 if kw in doc.page_content.lower() else 0
              for doc in retrieved_docs[:k]]
dcg = calculate_dcg(relevances, k)
ideal_relevances = sorted(relevances, reverse=True)
idcg = calculate_dcg(ideal_relevances, k)
return dcg / idcg if idcg > 0 else 0.0
```

The ideal ranking is `sorted(relevances, reverse=True)` — the best possible
ordering *of what this system happened to return*. The defect is real, and it is
sharper than "blind to recall".

Take a corpus holding two chunks that answer one question. Retrieve one of them,
at rank one, and nothing else relevant. Now retrieve the second as well, at rank
six — strictly more of what the user asked for.

| ranking | pool nDCG@10 | correct nDCG@10 |
|---|---|---|
| one of two | 1.000 | 0.613 |
| both | 0.832 | 0.832 |
| the second buys | **−0.168** | **+0.218** |

Retrieving one more correct chunk **lowers** the score. The ideal grew from
`[1, 0, …]` to `[1, 1, 0, …]` while the ranking gained one discounted position,
so the denominator outran the numerator. A system tuned on this metric learns to
return fewer results, and the metric agrees with it every time.

This is not a corner case. Run the corrected metric's own property check —
delete the deepest relevant result and re-score — over this curriculum's fifty
frozen questions and the broken version prefers the shorter list on **26 of
them**. On half the eval set, retrieving one fewer correct chunk would have
scored better.

The fix is one argument. The ideal ranking is a property of the corpus and the
labels, not of the ranking:

```
ideal = ideal_grades(judgments, qid, corpus)
ndcg_at_k(grades, ideal, k)
```

`fsllm.metrics.ndcg_at_k` therefore takes `ideal` separately, and
`ideal_grades` builds it by grading every chunk in the corpus. Producing the
broken version now takes a deliberate act — `sorted(grades, reverse=True)` —
rather than a plausible-looking line.

The same defect has a second, quieter form. Compute recall by dividing what you
found by how many relevant results *you returned*, and the score does not become
perverse — it becomes constant. It reports 1.000 for every ranking that found
anything at all. Both are the same mistake: **normalising a metric by the thing
it is measuring.**

## Grades, and why they are spans

The metrics above need graded relevance: 0 to 3 rather than found-or-not. That
means a judgment set, and the shape of one is the decision everything else
depends on.

Every graded set in the audited pool is keyed on document or chunk identifiers.
Part 07 established why that cannot work here: a label naming a chunk dies the
moment the chunker changes, which is exactly why no source in the pool can
compare two chunkers. The rule was **gold is a span in a document, never a chunk
id**, and it holds for grades too.

So a judgment names a *region*:

```
Judgment(qid="q01", doc_id="returns-window",
         start=72, end=159, grade=ANSWERING)
```

and a chunk's grade is computed from the regions it reaches. One rule produces
the whole ladder:

| Grade | Name | What earns it |
|---|---|---|
| 3 | answering | covers ≥ `min_overlap` of the region |
| 2 | partial | clips it, or covers a supporting one |
| 1 | topical | touches a judged region |
| 0 | irrelevant | everything else |

The demotion in row two is one line of code and it is where Part 09's boundary
damage becomes visible to a metric for the first time. At `min_overlap = 0.5` a
chunker that bisects the answering sentence always leaves one side above the
threshold, so a binary `covers()` check calls the cut a clean hit and calls the
other half a clean miss. Grading sees a 3 and a 2, and gives partial credit for
the half that a binary metric throws away.

### Two layers, labelled

The judgment set for the frozen fifty is 171 labels and it comes in two layers,
because they support different claims.

**Derived, by rule.** The eval set already names the answering span, so that is
the grade-3 region by definition; the rest of the same document is topical. Both
are functions of the corpus and the eval set, so both are re-derivable and
neither is anybody's judgement.

**Authored, by hand.** The rule assumes relevance stops at the document
boundary, and on this corpus that is false in a specific way: `returns-window`
says consumers get thirty days and `returns-business` says businesses get sixty,
so a chunk of the second genuinely qualifies an answer to the first. Sixty-three
whole-document topical labels and eight sentence-level supporting ones were
written by reading both documents. Each carries its reason and is located by an
**exact sentence**, so a corpus change breaks the generator loudly rather than
mislabelling a region silently.

Forty-nine of fifty questions end up with a label outside their own document, and
the generator refuses to write the file if fewer than twenty do — an overlay that
changes nothing is decoration.

### The check that keeps five parts comparable

A finer metric that quietly disagrees with the old one is a new experiment
wearing the old one's name. So at threshold 3, `hit_rate` and `mrr` must
reproduce exactly what Part 07 published:

| arm | 07 recall | hit rate | 07 mrr | mrr |
|---|---|---|---|---|
| structural × dense | 0.940 | 0.940 | 0.830 | 0.830 |
| structural × bm25 | 0.860 | 0.860 | 0.728 | 0.728 |
| fixed × dense | 0.920 | 0.920 | 0.818 | 0.818 |
| sliding × dense | 0.940 | 0.940 | 0.831 | 0.831 |

Six arms, no drift. The worked example asserts it rather than printing it.

One number does come apart, and it is instructive: on the sliding arm hit rate is
0.940 and recall is 0.930. Overlapping windows mean a question can have *two*
answering chunks, and finding one of two is a whole hit and half a recall. With
one gold span per question the two coincide; the moment grading admits several
relevant chunks they stop being the same metric, and a report that uses the words
interchangeably has stopped being reproducible.

## What grades buy

Here is the argument, measured. Two arms, the same fifty questions, the same
corpus:

| arm | hit | mrr | map | ndcg |
|---|---|---|---|---|
| dense | 0.940 | 0.830 | 0.830 | 0.799 |
| bm25 | 0.860 | 0.728 | 0.728 | 0.709 |
| hybrid | 0.980 | 0.947 | 0.947 | 0.882 |

Hybrid against dense, paired, with intervals:

```
hit   +0.040 [+0.000, +0.100]  inside the noise, p=0.500
ndcg  +0.083 [+0.032, +0.141]  significant
```

The binary metric has **two** events to reason about across fifty questions — two
questions where one arm found the answer and the other did not — so its interval
touches zero and McNemar shrugs. The graded metric registers a change on
**twenty-seven**, because it sees every chunk that moved rather than only the
ones that crossed the top-five boundary. Same questions, same runs, more
information.

That is what grading is worth: **statistical power on a fixed question budget.**
Authoring the judgment set cost an afternoon. Reaching the same confidence with
binary labels would have cost several hundred more questions.

### Two knobs a report has to quote

Neither is free, and they do not touch the same metrics.

The **threshold** is what a binary metric counts as relevant. Dropping it from
`answering` to `partial` on this corpus does not move hit rate by a single
question — the misses are misses completely, with no clipped chunk in the top
five either. It does move recall, *downwards*: those clipped chunks joined the
denominator, and an arm returning one half is now missing the other. A looser
threshold is not a more generous metric, and assuming it is has two teams quoting
incomparable recalls off one file.

The **gain convention** only moves nDCG. Linear gain is the grade; exponential
gain is `2**grade - 1`, from Burges et al. (2005), and it is what nDCG means in
most modern work because it makes one excellent result worth more than several
mediocre ones. The difference here is about six points, and on a ranking of one
three against two twos the two conventions disagree about which is better.

Quote `k`, the threshold, the gain and the judgment fingerprint, or the number is
not reproducible. `fsllm.metrics.table` prints all four above the rows so it
cannot be forgotten.

## Pooling, priced

Nobody labels a whole corpus against a whole question set. TREC pools the top *d*
results from every participating system, has an assessor judge the pool, and
treats everything outside it as irrelevant.

That assumption is stated in every paper that uses it and measured in almost
none, because measuring it needs the labels you did not collect. This corpus is
small enough to judge exhaustively — 131 chunks, fifty questions — so the number
exists.

Pool the top *d* of the dense and hybrid arms, score all three arms against the
thinned labels, and compare with the complete ones:

| depth | labels kept | dense (in) | hybrid (in) | bm25 (out) |
|---|---|---|---|---|
| 1 | 98/171 | +0.059 | +0.049 | +0.032 |
| 3 | 128/171 | +0.061 | +0.065 | +0.049 |
| 5 | 141/171 | +0.048 | +0.052 | +0.037 |
| 10 | 154/171 | +0.029 | +0.031 | +0.025 |

Three things.

**Pooling inflates, it does not deflate.** The folklore says a pooled evaluation
under-rates systems; on nDCG it over-rates all of them. Dropping labels shrinks
the ideal ranking, so the denominator falls faster than the numerator does.

**It inflates the arms that built the pool more than the one that did not.** At
depth five, +0.048 and +0.052 against +0.037. That differential is the part that
makes a pooled leaderboard structurally unfair to a system arriving later, and
at depth five it is worth about a point and a half of nDCG.

**It shrinks with depth, as it should.** From +0.059 at depth one to +0.029 at
depth ten. Both intervals at depth five exclude zero:

```
hybrid  pooled - complete: +0.053 [+0.034, +0.075]
bm25    pooled - complete: +0.037 [+0.017, +0.063]
```

One implementation detail decides whether any of this is visible. **Pooling is
per question.** A chunk an assessor read while judging question seven was never
judged for question twelve. The first version of `pool` here applied one flat set
of contributed chunks to every question, and measured a bias of exactly 0.000 at
every depth — a null produced entirely by the code, which would have been written
up as a reassuring finding.

## The judge is a component

Everything so far scores retrieval. Part 09 measured the gap between that and
answer quality and named it: recall 1.000, answer rate 0.467. Something has to
score the answer, and past a toy set that something is a model reading it against
a reference.

So the judge is unavoidable — and it is a component nobody evaluates. Part 11
evaluates it against thirty-three answers written to sit in named failure
categories and labelled by hand on two dimensions.

**Two dimensions, never collapsed.** *Correct* asks whether the answer states the
reference fact. *Grounded* asks whether the passages shown support it. An answer
can be right and ungrounded — the model knew it without the corpus, and will be
wrong the next time it does not. `ed-donner`'s judge scores accuracy,
completeness and relevance on 1–5 Likert scales; five ungrounded points per
dimension is more resolution than any assessor reproduces, and none of the three
separates the two failures that matter.

The judge under test is the one `rohitg00/ai-engineering-from-scratch` ships — an
LLM-judge that is a substring check — written out honestly as content-word
overlap. It is deterministic, so its numbers here are measured rather than
authored.

| judge | dimension | accuracy | majority | kappa |
|---|---|---|---|---|
| reading B | correct | 0.909 | 0.485 | +0.907 |
| substring | correct | 0.485 | 0.485 | +0.115 |
| substring | grounded | 0.485 | 0.576 | −0.067 |

Read the second row carefully. Its accuracy is **exactly** the majority baseline:
answering "right" every single time scores the same. Its lift is +0.000, and only
the kappa says so. On grounding it is *worse* than that constant, with a negative
kappa — an assessor that disagrees with the truth more often than a coin weighted
the same way would.

It is lenient twelve times and harsh five. **A judge is a classifier and ships
both error rates**, and they are not interchangeable: each lenient miss is a
wrong answer a regression suite would have reported green, and each harsh one
reverts a real improvement. Twelve of these thirty-three answers were wrong and
passed.

### The ceiling

The first row is not an oracle. It is a **second reading of the same answers
against the same rubric**, disagreeing on five of thirty-three — all of them on
the boundary between *partial* and *right*, or on how to grade a refusal.

That is the ceiling. A judge cannot be more consistent with a rubric than two
people applying the rubric are with each other, so the number to compare a judge
against is +0.907, not 1.000. A judge reporting 0.98 against these labels has
been tuned on them. Both readings here were written by the same author, so even
that ceiling is optimistic; two independent annotators disagree more.

### The failure Part 10 could not see

Part 10 shipped a citation check and stated its limit: it reads figures and
names, so a fluent, wrong, entirely qualitative sentence verifies clean. Eight of
the thirty-three answers are exactly that, every one labelled wrong by a person:

- `fsllm.rag.supported` **abstains** on seven — nothing to check
- it **runs and passes** one — every name in it is in the context
- the lexical judge grades **six of eight** outright right

And a detail that turned out to be about the corpus rather than the check: these
policy documents spell their numbers out — "thirty days", "two hundred pounds",
"twelve per cent". A groundedness check looking for digits has nothing to look
at, so *a fabricated figure is invisible here and a fabricated name is not*. The
metric did not change between Part 09 and this part. The prose did. That is Part
06's domain-of-validity rule arriving from an unexpected direction.

### Validating the instrument

Verbosity bias is the best-attested pathology of model judges, and measuring it
needs a model. Measuring the *probe* does not.

Four matched pairs: the same fact, the same human label, twice the words, padding
drawn from the same passages so it adds nothing. Both real judges read **+0.000**.
A third judge, written to mark terse answers down, reads **+1.000** on all four
pairs.

That third judge exists for one reason: an instrument that has never fired is an
assertion. Note also that the first version of it *promoted* long answers, and
measured 0.000 — a three-point scale saturates, so a judge already saying "right"
cannot be promoted, and the control silently failed to control anything.

## The corpus that quietly went stale

Part 10's second unmeasured failure. `EvalSet.verify` refuses to score against a
corpus whose hash has moved, which is right and not enough: it says *that*
something moved and never *what*, so the only affordable response to a
one-sentence edit is to re-freeze all fifty questions and lose comparability with
every number already published.

The repair was in the file the whole time. Part 07 kept the answering sentence
beside its two offsets "so a failure can be read rather than deduced from two
integers". Slice the document at the offsets and compare. `fsllm.evalset.audit`
does that and never raises:

```
corpus MOVED: 46/50 cases intact, 4 rotted, 0 orphaned;
questions reach 41% of 54 documents (32 unasked)
rotted: q01, q02, q03, q04
```

Four questions to re-write and forty-six still valid, from evidence nothing had
ever compared.

The last clause is the other half of staleness and nobody checks it at all.
**Thirty-two of fifty-four documents have no question about them.** Every
retrieval number in Parts 07 to 11 is measured on the 41% of this corpus that
fifty questions happen to reach. That is not a bug — it is the scope of the
claim, and it belongs in the report rather than in a footnote nobody writes.

## The decision this part reversed

Part 10 replaced Part 08's weighted score sum with reciprocal rank fusion. Its
reasoning is on the record and it was careful: the two were "two questions apart
with an interval that touches zero", so the choice was between a tuned weight and
no weight rather than between quality levels, and the parameter-free version won.

That interval was computed on presence at *k*. Scored on rank instead:

```
mrr   rrf - weighted: -0.087 [-0.153, -0.033]  significant
ndcg  rrf - weighted: -0.071 [-0.124, -0.028]  significant
hit   rrf - weighted: -0.040 [-0.100, +0.000]  inside the noise
```

The weighted sum puts the answering chunk **first** on 46 of 50 questions; RRF on
40. Six answers moved down the list, and presence-at-five cannot see a result
slide from rank one to rank three — by construction, not by accident.

Part 10's own reference notes say *measure the order, never presence at k* —
about the reranker, one section after choosing the fusion on presence at k. The
generalisable lesson is that **a metric chosen for one comparison gets reused for
the next one, where it may be the wrong instrument.** The only defence is the one
this chapter has been building: name the metric, name its threshold, and check it
against a property before trusting it.

So v0.11 ships the weighted sum by default and rank fusion behind `/fuse`.
Nothing is deleted — on a corpus where two arms disagree far more often than
these do, the constant-free version may well win, and `/regress` is how that gets
retaken on someone else's corpus rather than inherited from this one.

## What to take

**A metric can be wrong rather than merely limited, and one property check
catches it.** `rewards_truncation` is six lines. Run it against your own
implementation before you run it against anyone else's.

**Grades cost an authoring pass and buy statistical power.** On fifty questions
they turned an unresolvable difference into a significant one. Quote `k`, the
threshold, the gain convention and the judgment fingerprint, or the number is not
reproducible.

**Pooling is not free, and this is roughly what it costs.** About five points of
nDCG on this corpus, more for the systems that built the pool. Price it or state
it; do not do neither.

**A judge is a classifier.** Report kappa rather than accuracy, ship both error
rates, and compare against the inter-annotator ceiling instead of against 1.000.

**An eval set can rot, and it has been carrying the evidence all along.**

Stage 2 closes here at **v1**: retrieval you can prove is better. What "prove"
means is narrow — a paired interval over fifty questions, against labels this
repository wrote and can re-derive from a committed script — and stating the
narrowness is the difference between an evaluation and a ritual.
