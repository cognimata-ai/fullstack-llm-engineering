# References — Part 25

## What we adapted, and what we changed

### `oxbshw/LLM-Agents-Ecosystem-Handbook` — MIT

**Licence verified at source 2026-09-12** by reading `LICENSE` on `main`: MIT,
`Copyright (c) 2025 oxbshw`. It is on this repository's adapt-freely list and
was checked anyway.

Read: `evals/README.md`, `evals/eval_design.md`, `evals/tool_call_evals.md`,
`evals/regression_evals.md`, `evals/examples/eval_dataset.jsonl`,
`evals/examples/regression_eval_plan.md`.

**This is the source the ToC calls out** — *"one repo specifies must_call /
forbidden / order / max_steps / arg-match / cost-cap and nobody implements
it"* — and the specification is good. `fsllm.trajectory` is the implementation.

What we changed, and why:

- **Canonical key names.** `evals/examples/eval_dataset.jsonl` spells the same
  assertion three ways across eight rows (`forbidden` in the tool-call and
  memory rows, `forbidden_tools` in the regression row, `forbidden_calls` in the
  safety row). `ALIASES` records the spellings; the canonical name is
  `forbidden_calls`.
- **`forbidden` is refused as ambiguous.** In that same file it lists *tool
  names* in `tc-2026-04-12-001` and *answer substrings* in `mem-recall-1` and
  `mem-nofab-1`. Those are different populations. `AMBIGUOUS` records the
  overload and `normalise_key` raises, naming both readings, because a loader
  that guesses checks the wrong one silently.
- **An unrecognised key raises.** The published schema has no closed key set, so
  a typo is a skipped assertion and a skipped assertion is a green case.
- **Three outcomes.** The published schema is implicitly boolean. `order` over a
  run that called neither tool, and `args_match` for a tool that was never
  called, return `inapplicable`.
- **`must_succeed` added.** `must_call` passes on a call that failed, because a
  failed call still carries the name the model asked for. See below.
- **`max_steps` is model calls.** The document illustrates it as
  `len(spans) <= 12` and never says whether a step is a model call or a tool
  call. `Run` carries both and the assertion reads `steps`.
- **The pass policy is priced rather than quoted.** `regression_evals.md` says
  *"Hard fail: any regression case that previously passed. Period."* and
  `examples/regression_eval_plan.md` gives a 135-case suite. `false_block` and
  `tolerable_flake` compute what that costs; see the findings below.
- **The `>= 95%` thresholds are quantised.** `realised_threshold` reports what
  each suite size can actually express.

Nothing was copied. The assertion values quoted in `worked_example.py`'s
`PUBLISHED_CASE` (`max_steps: 8`, `max_cost_usd: 0.10`) are theirs and are
attributed in place.

### `Shubhamsaboo/awesome-llm-apps` — Apache-2.0

**Licence verified at source 2026-09-12** by reading `LICENSE` on `main`
(re-verified; it was read on 2026-09-11 for Part 21).

Read: `.github/workflows/skill-evals.yml`, `agent_skills/evals/README.md`,
`agent_skills/evals/tools/run_trigger_evals.py`.

Adapted: the **tier model** — structural, security, trigger/routing,
deterministic scripts, behavioural — and specifically its insistence that the
first four tiers run in CI for free and the model tier runs on demand. That is
the same split Part 25 arrives at from the arithmetic: a zero-tolerance gate is
only sound over the free tiers.

Changed: their CI job iterates `evals/*/test_*.py` and fails if none is found,
which is the right shape and is a *file-system* check. `fsllm.gate`'s
preconditions are the same idea over the suite's semantics rather than its
layout — a suite that exists but whose assertions are all vacuous passes their
check and fails `live_enough`.

Not adapted: their lexical selector. Part 21 already adapted it, found the
stemmer defect, and ships both modes under `fsllm.manifest.stem`.

### `aishwaryanr/awesome-generative-ai-guide` — MIT

**Licence verified at source 2026-09-12** by reading `LICENSE.md` on `main`
(there is no `LICENSE`), `Copyright (c) 2024 Aishwarya Naresh Reganti`.

Read: `free_courses/ai_evals_for_everyone/chapters/02_model_vs_product_evaluations.md`,
`chapters/03_evaluation_building_blocks.md`.

Adapted: the model-versus-product distinction, which Part 24 used and this part
inherits — a CI gate is a product evaluation by construction, and the arithmetic
in this chapter is what happens when a product suite is small.

**The asset the ToC names is real, and it is at a different path than the ToC's
source list.** The asset shelf lists *"Agent trajectory eval cases — SOP corpus
(9 versioned docs) + routing and trajectory test cases"*; the Part 25 source
list points at `free_courses/ai_evals_for_everyone/chapters/`, which is ten prose
chapters, `images/` and a `slides.html`. The asset lives at
`resources/agentic_ai_course_lil/data/` — nine versioned SOP documents,
`v1_test_cases.csv` (30 rows) and `v2_test_cases.csv` (22 rows). Found by walking
the repository tree rather than trusting the 404-shaped absence, which is Part
20's rule about fetching the directory listing before concluding the content is
gone.

Read, measured and **not copied**. It turns out to say the part's own thesis in
one directory, which is why it is in the chapter as a measurement:

- `v1_test_cases.csv` is a **routing** set: customer message to
  `expected_department`, over seven departments and thirty distinct categories.
  Exact match on a label, so a deterministic runner asserts it directly. It is
  Part 12's router with a labelled set.
- `v2_test_cases.csv` is the **trajectory** set, and it is the one the ToC names.
  22 cases, `expected_sops` plus `expected_steps` as a pipe-separated list: 121
  steps, 85 of them distinct, a mean of 12.4 words each, between three and eight
  per case. **Zero of the 121 name anything callable** — no tool, no function, no
  identifier of any kind. They are English instructions to a human agent
  (*"Verify customer and order details using email or order number"*).

So not one of the six published assertions can be run against the pool's only
published trajectory test cases. Asserting them needs a model, which is where
this material came out. That is Part 18's `structural` at a fourth boundary —
the format has no slot for the thing the check needs — and it is the honest
answer to why nobody implements the runner.

Not used as a corpus. Part 25's trajectories come from Part 13's real tools over
the corpus Parts 07 to 12 already share, because the release experiment needs
tools that **execute**: a release is a transform re-run against the real
retriever, and a `.txt` SOP has nothing to re-run.

## Read, characterised, and re-implemented independently

### `DataTalksClub/llm-zoomcamp` — **no licence**

Confirmed again for this part: `LICENSE`, `LICENSE.md`, `LICENSE.txt` and
`COPYING` all 404 on `main`. Absence of a licence is the most restrictive state.

Read: `04-evaluation/14-agent-evaluation.md`,
`04-evaluation/data/agent-answers.csv`, `04-evaluation/data/agent-evaluations.csv`.

**Not a byte of it is committed.** What this part publishes about it are
*measurements of a published artifact*, which a licence does not reach — the same
treatment Part 23 gave LoCoMo:

- 50 runs, one tool (`search`), 52 calls, 48 runs of exactly one call, 2 of two.
- 0 of 52 queries are the question verbatim; 0 are a substring of it; mean share
  of question content words reaching the query 0.824; 14 of 52 carry every
  content word.
- 0 runs contain a repeated `(name, arguments)` pair.
- Cost per run: min $0.000932, max $0.003299, mean $0.001399, total $0.069933.
- Judge: `answer_score` 45 good / 5 bad; `trajectory_score` 49 good / 1 bad;
  joint (good, good) 45, (bad, good) 4, (bad, bad) 1. Judge cost $0.053349 over
  29,228 input and 6,984 output tokens.

`worked_example.py` reconstructs that **shape** as `Run` objects — fifty runs,
one tool, the observed call-count distribution and the observed cost extremes —
so `surface` and `headroom` can be pointed at it. No text, no questions, no
answers and no judge reasoning were copied.

The two behaviours we characterised and re-implemented under our own names:

- The trajectory judge is one model call per run that sees the question, the
  reference answer, the agent's answer and the tool calls together and returns
  two scores. `fsllm.trajectory.TrajectoryJudge` is the seam;
  `RecordedJudge`/`AlwaysGood`/`AssertionJudge` are our implementations.
- Their `extract_tool_calls` flattens a provider message list to
  `{name, arguments}`. `Run.from_agent_run` does the same job over this
  repository's `AgentRun`, and reads `Step.results` rather than `Step.calls`
  precisely so a call to a tool that no longer exists keeps its name.

## The findings, with their evidence

Everything here is offline and needs no model.

1. **Four of the six published assertions cannot fail on the corpus the schema
   is illustrated with.** One tool, so `order` and `forbidden` are unreachable;
   the step cap is 4x and the cost cap 30x the worst observed run.
1b. **And none of the six can be run at all against the pool's published
   trajectory test cases.** 121 expected steps across 22 cases, 85 distinct, mean
   12.4 words, and **zero** naming anything callable.
2. **The published trajectory judge produced one discordant judgment in fifty.**
   Part 24's `detectable` says six are needed at any suite size. It cost
   $0.053349.
3. **`must_call` passes on a release that deleted the tool.** Zero of fourteen
   derived cases fail under the six published assertions; eleven fail with
   `must_succeed`.
4. **A zero-tolerance gate over the published 135-case plan blocks 74% of clean
   releases at 1% per-case flake.** A 5% false-block budget demands flake below
   0.00038 — one in 2,632 runs, per case.
5. **Two of the published plan's five suites cannot express their own
   threshold.** `>= 95%` realises as 24/25 and 29/30.
6. **The trajectory suite and the answer suite catch disjoint regressions.**
   Over fourteen labelled releases: trajectory `lift +0.071`, false-ship 1/6,
   false-block 4/8; answer `lift +0.357`, false-ship 1/6, false-block 0/8; the
   union has zero false ships and four false blocks.
7. **The third verdict moves neither error rate.** It changes which artefact the
   message points at. Reported as a null result rather than dropped.
8. **17 of the suite's caps are pinned to their own run's exact count and 14 sit
   at twice anything observed.** Giving the step caps two steps of slack moves
   the trajectory gate from `lift +0.071` to `+0.214` with false ships
   unchanged.
9. **A pinned baseline blocks three releases where a rolling one blocks one**,
   over a single break lasting three releases.

## The fixture

`data/make_fixtures.py` writes three files and **verifies fifty-five properties
before writing any of them**. All three regenerate byte-identically.

- `runs.json` — 20 runs in two declared layers. The 14 **derived** rows are
  built by executing Part 13's real tools (`lookup`, `search`, `calculate`) over
  the shared 58-document corpus; every `evidence` string re-derives
  byte-identically from the real tool and the script checks it back. The 6
  **authored** rows are failures no corpus produces, one assertion each.
- `cases.json` — 34 cases in the published schema across two suites. The derived
  cases deliberately use the `forbidden_tools` spelling so the loader's alias
  table is exercised by the shipped fixture rather than only by a test.
- `releases.json` — 14 releases, each a declared transform re-executed against
  the real tools, each labelled by `label_release`, which is a reach check over
  the evidence. **The label is nowhere in the transform table.**

Three fixture decisions worth recording:

- **The agent's query is phrased the way a person asks, not the way the document
  is written.** Phrased from the documents every one of the six search-bearing
  questions answers at rank one and cutting `k` to a single passage loses
  nothing, which would have made retrieval depth a dead variable. Phrased
  naturally, two of the six land at rank three. Part 21's derived-1.000 /
  authored-0.462 rule, deciding a fixture rather than a table.
- **The answer is rendered from the evidence, not authored beside it.** A
  scripted reader that returns its authored answer whatever the tools returned
  would report every release green, which is Part 18's rule about a fixture that
  cannot see the boundary. `render_answer` returns a refusal when the fact never
  arrived — except on `r11-pasted-catalogue`, where the facts reach the model
  another way, which is the one release the answer suite cannot see.
- **The evidence fact and the answer fact are different strings.** `SKU-1140`
  costs 54.5 and `json.dumps` renders that `54.5`, while a price is written
  `54.50`. Pinning the human form against the evidence reported five of fourteen
  baseline runs broken, against their own correct tool output. Sixth occurrence
  of *extract a claim in the shape it will be looked for*, and the first where
  both shapes are right.

## Known gaps

- **No model judge was run.** `TrajectoryJudge` has a `RecordedJudge` and the
  measurements of the published judge above, but nothing here calls a model, so
  the comparison between an assertion suite and a judge is a comparison of what
  each *can* resolve rather than of two runs on the same data.
- **Fourteen releases is not a lot.** `detectable(14)` says six must change hands
  before a paired comparison of two gates could clear 0.05, and the largest gap
  in the table is four. The confusion matrices are reported and no significance
  claim is made about the difference between two gates.
- **The flake rate is a parameter, not a measurement.** Nothing here measures how
  often a real suite flakes; 1% is the number the published plans assume by
  saying nothing. The arithmetic is exact at whatever rate you supply.
- **The release transforms are deterministic by construction.** Every release is
  a pure function of the baseline plans, so the runs carry no variance at all —
  which is what makes `false_block` an argument rather than a measurement here.
- **`must_succeed` is this repository's addition and has no upstream.** It is
  labelled as such in `ADDED_ASSERTIONS` and separated from `PUBLISHED_ASSERTIONS`
  so a table can never blur the two.
- **The suite has no safety or memory arm.** The published plan has four suites;
  this part builds two, because the other two need fixtures Parts 22 and 28 own.
- **`fsllm.gate` and `fsllm.judge` still have no glue between them.** Part 24
  recorded the same gap between `fsllm.judge` and `fsllm.instrument`. A gate over
  a judged suite would need `calibrated()` wired to a live judge score, and
  nothing here does that.

## Not used

- **TypeScript.** Declined twice already (Parts 20, 21) and not reconsidered
  here: there is nothing language-specific about an assertion runner, and the
  measured price — 7 packages and 96 MB for `typescript` plus `@types/node` plus
  a linter, larger than the `langgraph` and `mcp` extras combined — buys nothing
  a Python implementation does not already have.
- **`promptfoo`, `DeepEval`, `RAGAs`, `TruLens`, `LangSmith`, `Langfuse`,
  `Phoenix`.** Named in the source's tooling list, zero hits across all 41 audited
  trees, and none of them is needed to state the arithmetic in this chapter. Part
  26 takes up tracing; Part 30 takes up the registry.
