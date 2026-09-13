# References — Part 30, LLMOps: registries, pipelines and safe rollout

## Sources, and what each one contributed

Every licence below was read from the repository's own `LICENSE` file at source on
**2026-09-13**, before any of this part was designed. GitHub metadata was not
consulted.

### Adapt, with attribution

| Repository | Licence | Files read | What we took |
|---|---|---|---|
| `oxbshw/LLM-Agents-Ecosystem-Handbook` | MIT (`LICENSE` on `main`, oxbshw 2025) | `evals/regression_evals.md`, `evals/prompt_evals.md`, `evals/eval_design.md`, `evals/README.md`, `evals/examples/eval_dataset.jsonl`, `evals/examples/regression_eval_plan.md`, `evals/examples/eval_rubric.md` | What a score must carry to be comparable — pin the judge model, version the rubric, change one variable at a time — which became `fsllm.registry.Score`'s fingerprints and `comparable` |
| `PacktPublishing/LLM-Engineers-Handbook` | MIT (`LICENSE` on `main`, Packt 2024) | `pipelines/{feature_engineering,training,evaluating,export_artifact_to_json,end_to_end_data,generate_datasets}.py`, `steps/export/serialize_artifact.py`, `steps/feature_engineering/{clean,query_data_warehouse}.py`, `steps/training/train.py`, `steps/evaluating/evaluate.py`, `configs/{training,evaluating}.yaml`, `llm_engineering/model/{evaluation,finetuning}/sagemaker.py`, `llm_engineering/model/{evaluation/evaluate,finetuning/finetune}.py`, `llm_engineering/settings.py` | The shape of a pipeline step with named inputs, outputs and output metadata, which became `PipelineStep` and `cache_key`; and its configuration, as input to the pinning census |

Nothing was copied from either. Both are specifications or production source whose
defects are the findings, and every function in `fsllm.registry` and `fsllm.rollout`
is new.

### Reference only — read, characterised, re-implemented

| Repository | Licence | Files read |
|---|---|---|
| `dipakkr/ai-engineering-guide` | **None** — `LICENSE`, `LICENSE.md`, `LICENSE.txt` and `COPYING` all return 404 on `main` and on `master`, re-checked 2026-09-13 | `06-production-and-ops/06-mlops-for-llms.md`, `06-production-and-ops/00-checklist.md`, `05-evaluation/01-eval-fundamentals.md`, `code/05-eval-pipeline/main.py` |

Not a byte of it is vendored. Five of its behaviours are characterised in prose in
the chapter and re-implemented independently under this repository's own names:

- **The gate reads a symlink and traffic reads an environment variable.** Its CI
  workflow passes `prompts/customer-service/production.txt` to the eval, and its
  blue-green router reads `PROMPT_VERSION` with a default. `fsllm.rollout.PUBLISHED`
  models that as data — a pointer gate, an environment router, a `prompts/**, src/**`
  path filter that no deploy-time change can match — so the consequence is replayed
  rather than argued.
- **"Revert to the last known-good prompt version."** With a directory of numbered
  files and no log, the only computable reading is the next number down.
  `fsllm.registry.numeric_previous` is that reading, kept as a function so
  `resurrection` can put it beside the log's.
- **`--baseline-score 0.847`.** A baseline typed into a workflow carries no record of
  the golden set, judge or rubric it was measured with, while the same document's
  golden set grows from v1 to v2. `comparable` refuses exactly that.
- **`hash(request_id) % 100` under a comment calling it deterministic.** Re-implemented
  as a recording rather than a function, because a per-process hash can only be put in
  a file by recording it: `data/measure.py`, `fsllm.rollout.Recorded` and
  `consistency`.
- **"Deploy with CANARY_TRAFFIC_PCT=5 for 24 hours."** `stage_power` is that procedure
  with the traffic rate it omits put back in.

Its prompt loader was verified not to run by re-typing its body into a scratch
directory outside this repository and calling it on Python 3.12.3: `Path.read_text`
has no `strip` parameter, so every call raises `TypeError`. The characterisation is in
the chapter; the re-typed probe was not committed.

### Read for the census, nothing taken

- **All forty-one audited repositories**, cloned shallowly on 2026-09-13 and searched
  for `mlflow`, `wandb`, `promptfoo` and registry calls. `data/pool.json` records the
  commit each was read at, the method and the counts. No text from any of them is
  recorded.
- **`ed-donner/llm_engineering`** (MIT) — two community notebooks under
  `week7/community_contributions/` are the only Weights & Biases registry calls in the
  pool. Both fetch a model artifact by a version alias (`:v1`, `:v3`).
- **`rohitg00/ai-engineering-from-scratch`** — `phases/11-llm-engineering/13-production-app/code/production_app.py`
  assigns prompt variants with an md5 of the user id and the experiment name, which is
  the correct pattern and the only instance of it in the pool. Cited, not adapted:
  `fsllm.rollout.SaltedDigest` is written independently and uses sha256. The same file
  logs a variant's version, model, output length and latency and no outcome, so its
  experiment has nothing to decide on — recorded here rather than in the chapter.
- **Anthropic's model table**, as reproduced in the `claude-api` reference bundled with
  the tooling this curriculum is written with (cached 2026-06-24): the source for which
  current models carry a dated identifier and for retirement dates.

## What we changed, and why

### The table of contents' grep

The ToC says `mlflow` appears only as a word in two READMEs and `wandb` and
`promptfoo` nowhere. Re-run, it does not reproduce: 14, 15 and 7 repositories
respectively. The difference is almost certainly repositories that grew after the
audit, and the method is recorded so the next reading can be compared. **The
substantive claim survives and is sharper**: three registry calls in forty-one
repositories, none of which versions a prompt.

### Three states, not two

The published advice is binary — pin, or do not. `STATES` has three because the two
ways to fail are opposite: a label stands still while the content moves (Part 29's
`ARG VERSION`, a version file edited in place), and a pointer moves while you think it
is still. `Manifest` refuses the second and reports the first.

### A perfect gate in the design comparison, a real one in the registry

`history.json` hands every design a perfect gate so the replay measures where each
looks and nothing else. `registry.json` hands the registry Part 25's answer suite,
whose verdicts are recomputed from Part 25's own cases and runs by the generator,
because a perfect gate never produces the rollback a registry exists for.

### This product's releases as a fixture

Nothing in the ToC asks for it. It is here because Part 21's rule — point the
instrument at yourself first — found that a path filter fires on every release of this
product and something an answer reads moves in seven of twenty-seven. The tools
component is a digest of the source that defines the tools, not the contract; that is a
proxy and `releases.json` says so.

## The recordings, and what they are not

| File | What it is | Regenerates identically? |
|---|---|---|
| `buckets.json` | `hash()` buckets for 1000 ids in six processes and four uvicorn workers | no |
| `footprints.json` | install cost of mlflow, mlflow-skinny, wandb, zenml and promptfoo | no |
| `pool.json` | mentions and registry calls across the 41 audited repositories, with commits | no |
| `history.json` | 29 authored changes over Part 25's 14 labelled releases, with hand-worked answers | **yes** |
| `registry.json` | that history replayed through a registry gated by Part 25's answer suite | **yes** |
| `releases.json` | this product's 28 releases, read out of git | **yes** |

`data/measure.py` produces the first three and needs `uv`, `npm`, the `serve` extra and
a directory of clones. `data/make_fixtures.py` produces the last three, verifies **44
properties** before writing, and refuses to write if one fails. Nothing in `make check`
runs either. `releases.json` is capped at v0.29 so that later merges do not change it.

## Known gaps

- **No registry service.** The registry is a JSON file and an append-only log. Nothing
  is served, nothing is promoted outside a replay, and there is no locking or
  concurrent writer.
- **The history's operations are authored.** Its labels are derived; its sequence is a
  person's, chosen to exercise every documented path. Six bad releases is a count, not a
  rate, and the kappa figures describe that history.
- **The canary arithmetic is the normal approximation.** Sample sizes and power use the
  standard two-proportion formulas, which are poor at very small failure rates. The
  peeking figure is a seeded simulation.
- **The canary parameters are chosen.** A thousand requests an hour, five per cent
  observed, a four-to-eight per cent regression. Every command that uses them prints
  them.
- **The historical tools component is a source-level proxy.** Capstone v0.30 computes
  the real contract for itself.
- **Nothing pins the local model by digest.** There is no Ollama on the machine this
  part was written on.
- **No TypeScript, for the fifth time.** Everything here is manifest data and
  arithmetic; Part 31 is the front end, where it is finally cashed.

## Prior art this part leans on

- Part 07's frozen eval set and corpus fingerprint are two of the manifest's components,
  and `EvalSet.verify` was already a refusal to compare across a moved corpus.
- Part 13's `prefix_sha` is the counterexample to canonical hashing: there the order is
  part of what the model receives.
- Part 21's `parse_floor` and `unbounded` classify the version ranges.
- Part 24's `score_classifier` scores the three gate designs — the thirteenth classifier.
- Part 25's `fsllm.gate` supplies the real gate in `registry.json`, and its pinned-versus-
  rolling baseline distinction is the same question as a rollback's two readings.
- Part 26's finding that a wrong answer raises nothing is why `Traffic.observed` exists.
- Part 27's prompt-cache pricing is why a mixed conversation is a cost as well as a
  behaviour change.
- Part 29's `ARG VERSION` is the constant v0.30 replaces, and its `--workers 4` is why a
  per-process hash matters.
