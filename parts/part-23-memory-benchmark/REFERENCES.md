# References — Part 23

## Sources read, and what happened to each

### `NirDiamant/Agent_Memory_Techniques` — Apache-2.0, **adapted**

Licence re-verified 2026-09-12 by reading `LICENSE` at source: Apache License
2.0. It is the sole permissive repository in that author's set and the only one
of theirs this curriculum adapts from.

- **`all_techniques/29_memory_benchmarks_LoCoMo/memory_benchmarks_locomo.ipynb`** —
  the part's subject. Read in full. Its structure is adapted: load a benchmark,
  build predictions, score with overlap metrics and a judge, break the result
  down per category, compare against a baseline. What changed is in the section
  below.
- **`all_techniques/25_mem0_patterns`, `26_letta_memgpt_patterns`,
  `24_graph_memory_graphiti`, `27_zep_memory`** — read for the API surface each
  framework presents. None of the notebook code is reproduced: this part
  measures the four packages directly, in throwaway environments, rather than
  running the tutorials.

### `Shubhamsaboo/awesome-llm-apps` — Apache-2.0, **read, not adapted**

Licence verified 2026-09-11 (Part 21) by reading `LICENSE` at source.

- **`advanced_llm_apps/llm_apps_with_memory_tutorials/local_chatgpt_with_memory/`** —
  read for the local mem0 configuration the curriculum plan pointed at. Nothing
  was adapted, because nothing in this part runs mem0. One characterisation is
  reported: its config sets `host: localhost, port: 6333`, so it requires a
  **Qdrant server** — a container the tutorial never mentions — while mem0's own
  `QdrantConfig` also carries `path` and `on_disk` for an embedded store. Its
  `requirements.txt` pins `mem0ai==0.1.29`; the current release is 2.0.20.

### `snap-research/locomo` — **CC BY-NC 4.0, reference only**

**This is the decision that shaped the part.** The licence was read from
`LICENSE.txt` at source on 2026-09-12: Creative Commons
Attribution-NonCommercial 4.0 International. This curriculum is a commercial
work, so redistributing any of the dataset here would be a licensing defect.

LoCoMo therefore joins the reference-only table. It was read, measured and
characterised; none of it is committed. `fsllm.longmem.read_locomo` reads a path
the reader supplies. Everything this part publishes about LoCoMo is a
measurement or a characterisation of a published artifact, which is a fact
rather than expression.

Read for characterisation: `data/locomo10.json`, `task_eval/evaluation.py`,
`task_eval/evaluation_stats.py`, `task_eval/gpt_utils.py`, `task_eval/evaluate_qa.py`,
`README.MD`, `LICENSE.txt`.

### `NirDiamant/agents-towards-production` — reference only

Custom non-commercial licence. `tutorials/agent-memory-with-mem0/` was not read
for this part and nothing from it appears here.

## What we changed, and why

**The benchmark now benchmarks a memory system.** The source notebook's *Memory*
column is `generate_prediction(question, full_context)` — the entire transcript.
Its *No-Memory* column is the same call with no context. Neither is a memory
system, and its own Challenge 3 asks the reader to "run the same LoCoMo eval
suite on two different memory systems". `fsllm.bakeoff` runs eight arms,
including the ones in between.

**The category names are derived rather than asserted.** The notebook's
`CATEGORY_NAMES` maps `{1: single-hop, 2: temporal, 3: multi-hop, 4: open-ended,
5: adversarial}`. Measured over the published release, category 1 cites more than
one evidence turn in 98% of its questions and category 4 in 5%; the dataset's own
`evaluation.py` comments `# multi-hop eval by splitting entire phrase into
sub-answers` directly above `elif line['category'] in [1]`, and `gpt_utils.py`
appends a date instruction to category 2 alone. Three of the five names differ.
`audit_categories` computes the mapping from the evidence so a reader on a
different release gets their own answer.

**The protocol is carried.** LoCoMo's harness rewrites two categories before
asking them; the notebook asks the raw question. `ask()` carries both, and takes
`flip` as an argument rather than randomising, because a benchmark that
randomises silently cannot report its own position bias.

**The adversarial category is scoreable here.** The notebook excludes it as
convention. `abstention_blind` prices what that removes, and the corpus stores
the distractor under a key the scorer reads.

**The overlap metrics are audited rather than used.** `rewards_brevity` is Part
11's `rewards_truncation` at a new boundary: it takes the metric as a function
and reports whether adding something true to a correct answer lowers it. It does,
for token-F1 and BLEU-1 and ROUGE-L.

**`rouge_score` and `nltk` are not dependencies.** The notebook installs both for
one number each. `rouge_l` is a standard dynamic program written out here, which
keeps the grader offline — the rule every exercise in this repository runs under.

**The ceiling is computed before the score.** The notebook has no ceiling. Ours
is set membership and needs no reader.

**The cost column exists.** The notebook reports accuracy only. Every arm here is
priced on both of `fsllm.memory.BASES` using Part 22's `price` unchanged.

## Verified defects in the sources

Each of these was reproduced rather than inferred.

1. **`load_dataset("snap-stanford/LoCoMo")` names a dataset that does not
   exist** — the request returns HTTP 401. The correct Hugging Face identifier,
   `adymaharana/locomo`, declares `cc-by-nc-4.0` and contains `.gitattributes`
   and `README.md` and **no data files**. The notebook does not run as written.
2. **The published LoCoMo harness cannot score the published adversarial
   category.** 444 of 446 category-5 rows carry `adversarial_answer` and no
   `answer` key, while `task_eval/evaluation.py` and `task_eval/gpt_utils.py`
   both index `line['answer']` unconditionally. Running that expression over the
   file raises `KeyError` on 444 rows — verified by doing it on 2026-09-12.
3. **`graphiti-core` 0.30.2 does not import on a clean install.**
   `graphiti_core/llm_client/client.py:23` does `import httpx`; the package's
   `Requires-Dist` never declares httpx and relied on obtaining it transitively
   from `openai`. `openai>=1.91.0` now resolves to openai 2.x, which depends on
   `httpx2`. Verified in a throwaway venv.
4. **`mem0`'s `Memory.add()` defaults to `infer=True`**, which runs an LLM
   extraction per call. The expensive branch is the default — Part 17's rule.
5. **`letta_client.types.LettaUsageStatistics` is not importable from
   `letta_client.types`** on 1.12.1; it lives at
   `letta_client.types.agents.letta_streaming_response`. A first probe of this
   part reported Letta as carrying no usage type at all because of it. The
   careful scan corrected it, and Letta turned out to have the richest accounting
   of the four — which is why the scan walks every submodule instead of the
   top-level namespace.

## Licence checks performed for this part

| Repository | Checked | Result |
|---|---|---|
| `NirDiamant/Agent_Memory_Techniques` | `LICENSE` at source | Apache-2.0 |
| `snap-research/locomo` | `LICENSE.txt` at source | **CC BY-NC 4.0** |
| `adymaharana/locomo` (HF) | dataset card | `cc-by-nc-4.0` |
| `Shubhamsaboo/awesome-llm-apps` | `LICENSE` at source (Part 21) | Apache-2.0 |

## Known gaps

- **No framework was run.** mem0, Letta, Zep and Graphiti have no accuracy column
  here, because every one of them needs a network and a model and this box has
  neither. The install and surface measurements are real; the absence of an
  accuracy row is stated rather than estimated.
- **The reader is weak, and the absolute numbers are its.** `ExtractiveReader`
  returns the context sentence sharing the most content words with the question.
  The *ordering* of the arms, the ceilings and the entire cost side do not depend
  on it; the level does. A run against a frontier reader would raise every score
  and would also stop being reproducible.
- **The corpus is five to ten times smaller than LoCoMo's**, so every cost ratio
  reported is a lower bound on the one a reader would measure there.
- **The crossing past depth twenty is an extrapolation** from measured slopes,
  labelled as one in the return value rather than folded into the headline.
- **Only a lexical store is benchmarked.** A dense retriever would change the
  accuracy column and not the cost column, since cost is a function of how many
  turns an arm sends rather than how it chose them. Part 08 already answered
  which retriever; this part answers whether to retrieve at all.
- **No cross-session identity, forgetting or decay.** Part 22's gaps are
  unchanged and this part does not close them.
