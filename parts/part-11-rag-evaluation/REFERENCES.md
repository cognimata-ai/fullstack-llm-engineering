# Part 11 — references, and what we changed

## Sources the ToC names

| Source | Files read | Licence | What we did |
|---|---|---|---|
| [`ed-donner/llm_engineering`](https://github.com/ed-donner/llm_engineering) | `week5/evaluation/eval.py`, `week5/evaluation/test.py` | MIT | Adapt-freely list. **Read 2026-08-30 and the defect confirmed** — see below. Nothing taken as code; the corrected metric is written here, and `broken_ndcg` in the worked example reproduces the defect from the source's own two lines so the difference can be measured rather than asserted. |
| [`DataTalksClub/llm-zoomcamp`](https://github.com/DataTalksClub/llm-zoomcamp) | `04-evaluation/code/{01-data-gen,02-search-eval,04-llm-judge}.ipynb`, `evaluation_utils.py` | **None** | Reference only — an unlicensed repository is the most restrictive state, not the least. Nothing derived. Its retrieval half is the clearest hit-rate/MRR treatment in the pool and it is binary throughout; its judge is a single 1–5 score with no agreement statistic and no error rates. |
| [`NirDiamant/RAG_Techniques`](https://github.com/NirDiamant/RAG_Techniques) | `evaluation/end-2-end_rag_evaluation.ipynb`, `evaluation/evaluation_deep_eval.ipynb` | **Custom non-commercial** | Reference only, nothing derived. Both delegate to a framework (`deepeval`) and report its numbers; neither states a rubric, an inter-annotator ceiling, or what the judge gets wrong. |

## The ToC claim, verified

The table of contents says ed-donner's nDCG "derives IDCG from the *retrieved*
list, which makes it blind to recall". **Confirmed**, and the ToC understates it.
`calculate_ndcg` builds its ideal as `sorted(relevances, reverse=True)` over
`retrieved_docs[:k]`, so the metric is not merely insensitive to what was missed
— it is **non-monotone in relevance**. Retrieving a second relevant document at
rank six takes the score from 1.000 to 0.832. A system optimising it improves by
returning fewer results.

On this curriculum's fifty frozen questions, the property check fires on 26 of
them: for half the eval set, deleting a correct chunk from the ranking would have
scored better. That is `rewards_truncation`, and it is six lines.

Two further observations from the same file, recorded because they shape what we
built rather than because the ToC asked:

- **Relevance is keyword substring containment** (`keyword_lower in
  doc.page_content.lower()`), which is the same defect Part 09 fixed in
  `fact_in`: a keyword `5` matches inside `150.00`. Our judgments are spans with
  offsets, so the question does not arise.
- **`keyword_coverage` is a percentage while `mrr` and `ndcg` are fractions**,
  in one record. Minor, and the kind of thing that ends up in a chart axis.

## The decisions this part had to make

**The golden set: Part 07's frozen fifty, with a graded layer over it.** The ToC
nominates ed-donner's 150-question Insurellm set and `THIRD_PARTY_NOTICES.md`
carried it as a forward declaration since the first commit. Rejected, for two
reasons that are not about licence — the set is MIT and could have been vendored.

First, its labels are **keywords**, not spans. Vendoring it would import exactly
the shape of label Part 07 established this curriculum cannot use, and it could
not survive the chunker comparison that is the whole reason the frozen fifty
exists. Second, it comes with a 76-document knowledge base, and comparability
with every number in Parts 07 to 10 is worth more than a larger *n* — those five
parts are one continuous measurement, and a second corpus would end it.

The two Insurellm rows in `THIRD_PARTY_NOTICES.md` are now resolved: not
vendored, and the reason recorded there rather than deferred again.

**`fsllm.metrics`, not a top-level `evalrag/`.** The ToC asks for "a real
package, not a notebook", and the complaint behind that phrasing is that the
pool's evaluation code lives in notebooks that cannot be imported, typed or
tested. `fsllm.metrics` and `fsllm.judge` satisfy that: importable,
`mypy --strict` clean, 101 library tests. A second top-level package would mean a
second import root and a second mypy target for code that `fsllm.evalset` and the
capstone both consume — and the harness rule about not adding a second way to
reach a model does not apply to a module that reaches none, but the spirit of one
import root does.

**Graded labels are derived and authored, in two declared layers.** Neither
alone would do. A purely derived set measures the derivation rule; a purely
authored one over 131 chunks × 50 questions is not affordable. `load_judgments`
refuses a file that does not declare its `source`, the same discipline
`load_rewrites` established in Part 10.

**Verdicts are two readings, not an oracle.** This machine has no key and no
local model, so a model judge cannot be run. Part 10's answer to that was to
author a ceiling and label it. Part 11 goes one step further and authors *two*
readings of the same rubric, because the useful ceiling is not "what a perfect
judge would say" but **what two assessors applying the same rubric agree on** —
κ +0.907 here. A judge cannot beat inter-annotator agreement. Both readings were
written by the same author, so even that is optimistic, and `verdicts.json` says
so in its own note.

## What running it found

Four things. Two of them changed the code.

**Part 10's fusion decision was wrong, and this part's metrics say so.** v0.10
replaced Part 08's weighted score sum with RRF because the two were "two
questions apart with an interval that touches zero". That interval was computed
on presence at *k*. On rank:

```
mrr   rrf - weighted: -0.087 [-0.153, -0.033]  significant
ndcg  rrf - weighted: -0.071 [-0.124, -0.028]  significant
hit   rrf - weighted: -0.040 [-0.100, +0.000]  inside the noise
```

The weighted sum puts the answering chunk first on 46 of 50 questions; RRF on 40.
Presence at five cannot see a result slide from rank one to rank three. v0.11
ships the weighted sum by default and keeps `/fuse`, because on a corpus where
the arms disagree far more often the constant-free version may still win.

Part 10's own reference notes say *measure the order, never presence at k* —
about the reranker, one section after choosing the fusion on presence at k.

**Pooling globally instead of per query measures nothing.** The first version of
`fsllm.metrics.pool` applied one flat set of contributed chunks to every
question. It reported a bias of exactly 0.000 at every pool depth from 1 to 10,
which reads as a clean null and would have been written up as one. TREC pools per
*query*: a chunk an assessor read while judging question seven was never judged
for question twelve. Fixed, the bias is +0.048 for pooled arms and +0.037 for the
arm outside the pool at depth five, both with intervals excluding zero.

**A positive control that saturates is not a control.** `LengthBiasedJudge`
originally *promoted* long answers by one grade. On a three-point scale a base
judge already answering "right" cannot be promoted, so the probe measured 0.000
on exactly the four pairs it was built to move. It now demotes short answers
instead, and reads +1.000.

**The lexical groundedness check's blind spot is partly a fact about the
corpus.** Part 09's `supported` looks for digits and proper nouns. These policy
documents spell their numbers out — "thirty days", "two hundred pounds", "twelve
per cent" — so on this prose a fabricated *figure* is invisible and a fabricated
*name* is not. The metric did not change since Part 09; the corpus it is pointed
at did. `answers.json` splits its wrong answers on exactly that line and the
generator verifies both halves.

Also recorded, because it is the same class: `names_in` does not match `RoHS`.
`_PROPER` accepts `[A-Z][a-z]{2,}` or `[A-Z]{2,}`, and an internal-capital
acronym is neither. The fixture that first used it was moved to a name the check
can see, and the gap is here rather than papered over.

## Changes to `src/fsllm/`

**`fsllm.metrics`** is new: `Judgment`/`Judgments` with the four-grade ladder and
`grade_of`, `load_judgments`, `graded`/`ideal_grades`/`relevant_count`, `gain`,
`dcg`, `ndcg_at_k`, `hit_rate`, `recall_at_k`, `precision_at_k`,
`reciprocal_rank`, `average_precision`, `rewards_truncation`,
`QueryScore`/`Metrics`/`score_query`/`score_run`/`table`, and `pool`/`pool_bias`.

**`fsllm.judge`** is new: the `RUBRIC` and `rubric_text`, `AnswerCase`/`Verdict`,
the `Judge` protocol, `SubstringJudge`, `LengthBiasedJudge`, `AuthoredJudge` with
`load_verdicts`, `ModelJudge` over `call_structured`, `load_answers`,
`JudgeReport`/`score_judge`, and `LengthBias`/`length_bias`.

**`fsllm.stats`** gains `Agreement` and `cohen_kappa`, with linear weighting for
ordinal scales. Promoted from Part 03, where kappa lived in the part rather than
the library.

**`fsllm.evalset`** gains `Drift` and `audit`. `verify` is a hard stop and stays
one; `audit` never raises and reports which cases rotted, which are orphaned, and
how much of the corpus no question reaches.

No number Parts 07 to 10 published moves. The worked example asserts that for six
arms rather than printing it.

## Two paths the capstone was carrying

Moving `app.py` from Part 10's directory to Part 11's broke `PART10`, which
resolved to the app's own part. The cross-encoder recording and the authored
rewrites vanished and `/ablate` silently dropped four of its eight rows — no
error, a shorter table. The OCR recordings had the same shape of bug **already in
v0.10**, resolving to a directory that has never held them.

Both fixed. The class is worth naming: *a path that resolves to a directory with
nothing in it fails by producing less output, and less output does not look like
a failure.*

## Known gaps, recorded rather than papered over

**No model judge was ever run.** `ModelJudge` goes through `call_structured` like
everything else and is exercised only through its failure path — it raises rather
than degrading, deliberately. Every judge number in this part is either
deterministic (`SubstringJudge`, and it is measured) or authored (the two
readings, and they are labelled a ceiling).

**Position bias is not measured.** Verbosity bias is probed because a pointwise
judge and matched pairs can do it. Position bias needs a *pairwise* judge — a
second judge interface — and a model to exhibit it. `length_bias` is the shape to
copy; the pairwise version is not written here.

**The judgment set's completeness rests on an assumption.** Every chunk gets a
grade, so nothing is pool-limited and the pooling experiment is possible at all.
But a genuinely relevant chunk in a document nobody read while authoring would
score 0. `qrels.json` records which 22 of 54 documents were read.

**The answer set is balanced by design, so its majority baseline is 0.485.** A
production eval set is 80% good answers, where a constant judge scores 0.800 and
the gap between accuracy and kappa is wider still. The lesson is understated here,
not overstated.

**One measurement is missing that would have been worth having:** the same
pooling experiment on a corpus large enough that exhaustive judging is
impossible — which is, of course, the reason nobody has the number.
