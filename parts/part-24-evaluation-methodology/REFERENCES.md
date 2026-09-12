# References — Part 24

## Sources read, and what happened to each

### `rasbt/LLMs-from-scratch` — Apache-2.0, **adapted, and committed**

Licence re-verified 2026-09-12 by reading `LICENSE.txt` at source: Apache License
2.0, despite GitHub metadata showing NOASSERTION.

- **`ch07/03_model-evaluation/eval-example-data.json`** and the four files in
  **`scores/`** are committed to `data/upstream/`, with their sha256 recorded in
  `make_fixtures.py` so a silent upstream edit is a loud failure. This is the
  *Judge calibration set* the curriculum's table of contents plans for Part 24,
  and it is the only two-assessor judge reading in the pool under a licence this
  work can use. `data/calibration.json` reshapes it into this repository's schema
  and layers one authored human reading over it, both declared.
- **`scores/correlation-analysis.ipynb`** — read. It computes Pearson, Spearman
  and Kendall between two judges and compares them to the Prometheus 2 paper's
  table. What changed is below.
- **`llm-instruction-eval-ollama.ipynb`**, **`llm-instruction-eval-openai.ipynb`**
  — read for the harness. `generate_model_scores` is the source of the defect
  this part measures.

### `huggingface/smol-course` — Apache-2.0, **read, not adapted**

Licence verified 2026-09-12 by reading `LICENSE` at source.

- **`v1/4_evaluation/README.md`, `automatic_benchmarks.md`,
  `custom_evaluation.md`, `notebooks/lighteval_evaluate_and_analyse_your_LLM.ipynb`**
  — read in full for the LightEval material the ToC points at. None of the code
  is adapted, because none of this part runs LightEval; the install was measured
  instead and the verdict is in the chapter. Three characterisations are
  reported as facts about published artifacts, in the defects section below.

### `aishwaryanr/awesome-generative-ai-guide` — MIT, **framing adapted**

Licence verified 2026-09-12 by reading `LICENSE.md` at source (there is no
`LICENSE`).

- **`free_courses/ai_evals_for_everyone/chapters/02_model_vs_product_evaluations.md`**
  and **`03_evaluation_building_blocks.md`** — prose, no code. The
  model-versus-product distinction and the input/expected/actual framing are
  adapted with attribution in the chapter's second section. The consequence drawn
  there is this part's own: only a product team can actually run a contamination
  check, because only a product team can hold the corpus.

### `dipakkr/ai-engineering-guide` — **no licence, reference only**

Checked 2026-09-12: `LICENSE`, `LICENSE.md`, `LICENSE.txt` and `COPYING` all
return 404 on `main`, and on `master`. The default branch is `main`. Absence of a
licence is the most restrictive state, not the least.

- **`05-evaluation/03-llm-as-judge.md`** and
  **`code/05-eval-pipeline/main.py`** — read, characterised in prose, and
  re-implemented independently. `fsllm.instrument.parse_damage`'s ``default``
  policy and `fsllm.instrument.debiased` are written from the characterisation
  under this repository's own names, with docstrings saying so. Its correlation
  threshold is quoted as a claim about a published artifact and argued with.

### `NirDiamant/RAG_Techniques` — **non-commercial, reference only**

`evaluation/*` was not needed: Part 11 already covers RAG-specific evaluation
from the underlying papers, and nothing from this repository appears here.

## What we changed, and why

**The judge's scale is counted rather than quoted.** The source computes a mean
over a hundred-point reading. `resolution` reports that the reading used eleven
of a hundred and one values with 0.83 on the ends, and `Resolution.wasted` puts
the number beside the mean.

**Kappa is reported beside the correlation, and the binning with it.** The source
reports Pearson, Spearman and Kendall between two judges and compares them to a
published table. `concord` adds chance-corrected agreement, the decision
agreement at a threshold, and the share of items the two wrote the *same number*
for — which is 0.050. `bin_sensitivity` reports how much the fold moved the
answer, because kappa across two scales needs one and choosing it is not a
presentation decision.

**Both error rates, on their own populations, with both constants.**
`score_classifier` is the general form of a shape nine earlier parts each wrote
for themselves. Part 24 is where the rule becomes the subject rather than a
recurring finding, so it is written once.

**The threshold is carried rather than assumed to transfer.** `transfers` picks
an operating point on one assessor and prices it on another. No source does this;
the closest is a table of judge models with a single correlation column each.

**The parse policies are priced against each other.** The two audited harnesses
each implement one of the wrong ones. `parse_damage` runs all three over the same
replies and reports `dropped`, `invented` and `misattributed` separately.

**`alignment_damage` and `spread` are new instruments.** No source models the
cost of a silently dropped grade. The cost is not the grade: it is that a
positional list with an unrecorded gap makes every downstream statistic one of
`n` possible values, and `spread` takes the statistic as a function and reports
the range.

**The position probe reports what the published fix discards.** `debiased`
reproduces the both-orders rule and `position_bias` publishes the inconsistency
count it folds into a tie. `FirstWins` and `Impartial` are the controls.

**Contamination is written from scratch.** Nothing in the pool measures it; the
words `contamination`, `decontamination` and `data leakage` appear in none of the
forty-one repositories' code. `fsllm.contaminate` adds the scope axis, the
`testable` flag that keeps an abstention from reading as a negative, the matched
triple design that makes leakage measurable paired, and the decontamination
bill in both directions.

**The statistics floor is written from scratch.** `detectable` is four lines and
the ToC's authoring note is correct that no worked example of it exists in the
pool. `resolvable` is the companion: most of a suite agrees with itself, and
those items are not evidence.

## Verified defects in the sources

Each was reproduced rather than inferred.

1. **`rasbt`'s `generate_model_scores` drops an unparseable reply and keeps a
   positional list.** `try: scores.append(int(score)) except ValueError: continue`.
   The committed `scores/llama3-8b-model-2-response.json` holds **99 entries for
   100 items** — the defect fired and shipped. Which item is missing is recorded
   nowhere, and the notebook prints `Number of scores: 99 of 100` and then
   averages the survivors against a judge whose mean is over all hundred.
   Enumerated here: the Pearson correlation between those two readings is one of
   a hundred values spanning **−0.048 to +0.836**, and `zip()` returns the top of
   that range.
2. **`dipakkr`'s judge substitutes a mid-scale grade on a parse failure**, in a
   file where `passed = score >= 4` on a five-point rubric — so every unreadable
   judge reply is recorded as a failure of the system under test. Two paths reach
   it: `int(data.get("score", 3))` and the `except` branch.
3. **`dipakkr`'s `debiased_pairwise` returns `"tie"` on disagreement** and
   discards the inconsistency count, which is the position-bias measurement.
4. **`dipakkr`'s `TEST_CASES` declares `expected_topics` three times and never
   reads it** — the one programmatic check the file defines is dead code, in a
   document whose own table says not to use LLM judgement for what code can
   verify. Verified by grep: three occurrences, all in the literal.
5. **`dipakkr`'s pairwise comparison runs `test_cases[:2]` and prints "Overall"**
   — a two-item head-to-head reported as a summary, with no both-orders run, in
   the same file whose prose says to run both orders.
6. **`smol-course`'s `automatic_benchmarks.md` pastes results that do not come
   from the code above them.** The tasks are declared `"mmlu|anatomy|0|0"` —
   zero-shot — and the results table below reads
   `leaderboard:mmlu:anatomy:5`, which is five-shot. The few-shot count is the
   third field of LightEval's own task spec, so the two cannot be the same run.
7. **`smol-course`'s example code does not run against LightEval.** Checked
   against the library's own source on 2026-09-12: `lighteval/tasks/__init__.py`
   dynamically loads task *configs* and exports neither `Task` nor `Doc` nor
   `Pipeline`. `Doc` is in `lighteval.tasks.requests`, `Pipeline` and
   `PipelineParameters` are in `lighteval.pipeline`, and a task is built from
   the `LightevalTaskConfig` dataclass rather than by subclassing and passing
   `name=`/`version=`/`metrics=`/`description=`. So
   `custom_evaluation.md`'s `from lighteval.tasks import Task, Doc` and
   `automatic_benchmarks.md`'s `from lighteval.tasks import Task, Pipeline` are
   both wrong, and the latter also uses `EvaluationTracker` without importing it
   and passes a plain dict where `PipelineParameters` is expected.
8. **`smol-course`'s notebook installs an unpinned git branch and a decorative
   pin.** `pip install git+https://github.com/huggingface/lighteval.git` is not a
   version, and `"torch<2.5" "torchvision<2.5" "torchaudio<2.5"` from a CUDA 12.1
   index pins two packages to old releases while leaving the third unbounded —
   torchvision's current version is **0.29.0**, so `<2.5` admits everything ever
   published. Part 21's bare-lower-bound rule with no bound at all. The notebook
   also ships with **zero saved outputs** across eighteen cells.

## The `lighteval` decision

Measured 2026-09-12 in a throwaway venv at the resolved version, the way Part 17
measures a runtime: **`lighteval` 0.13.0 is 165 distributions and 6,213 MB**, of
which `nvidia/*` is 3.2 GB and `triton` is 894 MB. That is 117x the `langgraph`
extra (53 MB), 194x `mcp` (32 MB), 9x `crewai` (654 MB) and 7x the whole
five-framework agent set Part 17 refused.

All three of this repository's standing exclusion reasons apply — the first
candidate to score three of three since `docling` and `fastembed`. It is an
inference runtime; `uv sync --all-extras` in CI would pull six gigabytes for a
check that still could not run without a GPU, which is the opposite of why
`langgraph` and `mcp` were admitted; and only the third reason is mitigable.
Declined, priced, and recorded here rather than in a footnote.

## A collision found by `make check`

`fsllm.tokens` exports a function called `calibrate`, which `fsllm/__init__.py`
re-exports. A submodule named `fsllm.calibrate` binds onto the package the moment
anything imports it, so `from fsllm import calibrate` then returns a **module**
where a function used to be. Nothing raises at import; the failure is a
`TypeError: 'module' object is not callable` in `tests/test_tokens.py`, a file
this part never touched. The module is called `fsllm.instrument` for that reason
and there is a regression test. Part 20 checked the same shape pointing outwards,
where `fsllm.mcp` had to be shown not to shadow the third-party `mcp` package.

## Licence checks performed for this part

| Repository | Checked | Result |
|---|---|---|
| `rasbt/LLMs-from-scratch` | `LICENSE.txt` at source | Apache-2.0 |
| `huggingface/smol-course` | `LICENSE` at source | Apache-2.0 |
| `aishwaryanr/awesome-generative-ai-guide` | `LICENSE.md` at source | MIT |
| `dipakkr/ai-engineering-guide` | four filenames, `main` and `master` | **none** |

## Known gaps

- **No model judge was run.** `fsllm.judge.ModelJudge` exists and is exercised
  through the harness on the fake path, but every number in this part comes from
  published readings and an authored one. That is a deliberate trade: the numbers
  are reproducible and offline, and they do not move when a vendor ships a
  checkpoint. What it costs is a live self-preference measurement, which needs
  two models from two vendors and is stated here rather than estimated.
- **The human layer is one reader, twice.** The intra-reader figure of +0.950 is
  an *upper* bound on what two readers would reach; the honest inter-annotator
  ceiling is below it. Part 11 measured +0.907 from two readings of one rubric
  and that is the closer comparison.
- **The calibration items are arithmetic, grammar and general knowledge.** A
  judge calibrated on them is calibrated for that distribution. The chapter says
  so and the capstone declines to gate on it for the same reason.
- **The contamination corpus is 54 documents and 7,138 tokens.** Every rate here
  is over that; the *design* — matched triples, both scopes, both error rates —
  transfers, and the numbers are the corpus's.
- **The inflation measurement is against a lexical system.** A dense retriever
  would narrow the verbatim gap and would not change its sign. `Inflation`
  carries a `scope_note` so the figure is never quoted without the system that
  produced it.
- **No canary was planted in anything.** `canary_in` is tested both ways against
  the shared corpus, but this curriculum publishes no dataset a canary would
  protect, and the convention's real limits — stripped by cleaning, removed by
  copy-paste — are stated rather than demonstrated.
- **`fsllm.judge` is extended but not changed.** Part 11's rubric, judges and
  `score_judge` are untouched; everything new is in `fsllm.instrument`. A reader
  who wants the two joined — a `ModelJudge` scored by `sweep_threshold` over a
  labelled RAG answer set — has both halves and no glue.
