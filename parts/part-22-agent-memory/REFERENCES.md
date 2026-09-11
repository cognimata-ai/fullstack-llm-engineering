# References — Part 22

## Licences, verified at source

Read from each repository's own `LICENSE` file on **2026-09-11**, not from GitHub
metadata. Three of the four `NirDiamant` repositories in the audit pool are
reference-only and only one is permissive; getting that wrong is a licensing
defect, not a shortcut.

| Source | Licence | Verdict |
|---|---|---|
| `NirDiamant/Agent_Memory_Techniques` | Apache-2.0 | adapt, with attribution |
| `langchain-ai/langchain-academy` | MIT | adapt, with attribution |
| `NirDiamant/agents-towards-production` | custom non-commercial | **reference only** |
| `NirDiamant/GenAI_Agents` | custom non-commercial | **reference only** |

The two custom licences are identical in substance: a unilateral agreement
reserving all commercial rights to the author, changeable at will. Reading the
code and characterising its behaviour in prose is fine; taking any of it is not.
Neither was needed — the techniques they cover (Redis-backed memory, a
memory-agent tutorial) are a deployment target and a walkthrough, and this part
needed neither.

## What was adapted

### `NirDiamant/Agent_Memory_Techniques` (Apache-2.0)

Eight notebooks, and a ninth that Part 05 already drew on.

| Notebook | What came across | What changed |
|---|---|---|
| `01_conversation_buffer_memory` | the unbounded baseline | became `FullBuffer`, a `Policy` rather than a class with a `chat()` |
| `02_sliding_window_memory` | `deque(maxlen=k)` eviction | became `SlidingWindow(by="messages")`; the front-eviction and odd-window defects are kept and **reported** |
| `03_summary_memory` | the recursive fold | became `SummaryBuffer(keep=0)`; `folds()` counts the exponent the source does not name |
| `04_summary_buffer_memory` | summary plus recent buffer | became `SummaryBuffer(keep=6)`; one constant apart from the above, which is the point |
| `05_token_buffer_memory` | a token budget rather than a count | became `SlidingWindow(by="tokens")`; the `len(messages) > 1` escape now raises |
| `08_knowledge_graph_memory` | relations as memory | became `GraphMemory` over **Part 12's** `KnowledgeGraph`; a conversation vocabulary, not Part 12's catalogue one |
| `09_episodic_memory` | `Episode`, session boundaries, blended retrieval | became `Episode`/`EpisodicMemory`; index recency kept as a mode, time recency added, and `recency_drift` prices the difference |
| `10_semantic_memory` | `Fact`, the duplicate/contradiction bands | became `Fact`/`Verdict`/`SemanticMemory`; `Verdict.checked` is new and is the finding |
| `20_memory_retrieval_patterns` | BM25 + dense + RRF + cross-encoder over memories | **not adapted.** Parts 07–10 already built all of it properly, and memory retrieval is retrieval |

Four structural changes apply across all of them.

**The tokenizer is not reimplemented.** Every notebook hardcodes `tiktoken`, and
the table of contents assigned this part a tokenizer-agnostic budget layer. Part
05 already wrote it: `fsllm.tokens.count_tokens` is exact on the frontier path
and a *labelled* estimate elsewhere, `TokenCount.exact` says which, and
`calibrate` fits a ratio from calls you already made. Writing a second one would
have been the repository's own duplication rather than the pool's, so this part
records the gap as already closed and uses a deterministic character estimate
(`tokens_of`) wherever a number has to be identical offline and in CI.

**Working memory is a policy over the existing trimmer, not a new one.**
`fsllm.context.fit()` already cuts to a budget without orphaning a tool result and
takes the smallest cut that works. `KeepEnds` is that function wearing the
`Policy` interface, and it is the only arm in the comparison that no audited
source implements — which turns out to be measurable, because it is the only
bounded arm that keeps turn zero.

**`chat()` is gone.** Each source class owns an OpenAI or Anthropic client, a
model name, a system prompt and a message loop. Splitting that into `observe` /
`recall` / `maintenance` is what makes the read path and the write path separately
priceable, and the write path is the half none of the sources counts.

**The extraction and summarisation calls are held fixed.** `RecordedStatements`,
`RecordedRelations` and `RecordedSummariser` replay authored fixtures. Extraction
quality is Part 12's measurement (0.817 per edge on templated prose, 0.725 on
prose a person wrote); mixing it in here would make every failure ambiguous
between the extractor and the store. Part 09's rule: hold the component you are
not measuring fixed.

### `langchain-ai/langchain-academy` (MIT)

`module-5/memoryschema_profile.ipynb` and `module-5/memory_agent.ipynb`.

Two ideas came across and neither as code. **Memory as a typed schema** rather
than free text — a `UserProfile` TypedDict filled by `with_structured_output` —
which is Part 04's `call_structured` in this repository and needed no second
implementation. And `UpdateMemory`, a `Literal['user','todo','instructions']`
decision about *which* store a turn's content belongs in, which is a classifier
and is named as the same shape as the seven before it.

What the notebook is cited *for* is a measurement: `write_memory` is a node in
the graph, so it runs on **every turn**, unconditionally. Together with
technique 10's per-turn extraction that is two independent sources paying a model
call per turn to maintain memory and neither reporting it.

Both notebooks also put the memory in the **system prompt**
(`MODEL_SYSTEM_MESSAGE.format(memory=...)`), which is the first bytes of the
request. Three sources, three designs, the same placement — and it is the one
place in a request that must not change if you want the prompt cache. That
observation is the part's headline and it came from reading all three rather than
from any one of them.

## What was measured rather than adapted

Nothing in this part is a port. The closed forms, the cache accounting, the
threshold-band instrument, the recency drift and the grader scoring are all new,
and all of them are offline. The sources supply the **designs being measured** and
the fixtures supply the conversation.

Three recorded numbers are worth naming because they are the evidence:

- **Six of twelve labelled conflicts sit at or above cosine 0.85** under
  `BAAI/bge-small-en-v1.5`, so the audited store absorbs them as duplicates and
  raises the stale fact's confidence. The split is uncorrelated with the size of
  the conflict.
- **Every moving-prefix arm realises 0.000 of a possible hit rate up to 0.853**,
  because the matched prefix never reaches Opus 5's 512-token cache floor.
- **A token check scores kappa +1.000 on verbatim answers and +0.071 on
  paraphrased ones.** Same grader, same probes.

## Fixtures

`data/conversation_source.py` holds every authored row; `make_fixtures.py`
verifies **55 properties** and regenerates the six derived files byte-identically.
`grades.json` is committed rather than generated, because its labels are a reading.

- `conversation.json` — 80 messages, 4 sessions, 10 facts each stated exactly
  once at a user turn, one superseding another. Placement is checked, not assumed.
- `probes.json` — 20 questions in two declared layers, ten per fact set. `derived`
  lifts the planting turn's vocabulary; `authored` asks the way a person asks.
- `summaries.json` — 14 authored summaries, keyed by folded span. **Authored**, so
  every number computed with them is a ceiling.
- `statements.json` / `relations.json` — the two stores' write paths, held perfect.
- `conflicts.json` — 12 labelled contradicting pairs.
- `grades.json` — 111 labelled (probe, answer) pairs: 83 produced by the nine arms
  through a fixed extractive reader (`verbatim`) and 28 authored to look like a
  model's reply (`paraphrase`).
- `vectors-bge-small-en-v1.5.{bin,json}` — 141 recorded vectors, layered over Part
  07's 371 with `RecordedEncoder(part07, extra=(part22,))`.

## Two things found by running rather than by reading

**The recording covered half of what the code issues.** A retrieving policy embeds
the *current turn* as a query on every turn — that is what makes its prefix
unstable, which is the part's own finding — so a recording covering only the
stored statements and the probe questions broke on turn one. Part 19 recorded the
same class of defect, and there the fallback was silent. Ninth instance of *a
demonstration is a test*.

**The reader was being handed the question.** `ExtractiveReader` ranks candidate
sentences by content-word overlap with the question, so when the whole request was
passed as context the sentence it chose was the question itself — on twenty probes
out of twenty. `Recalled.context()` now excludes the trailing question while
`Recalled.render()` keeps it, because the question is in the request (it costs
tokens and it is part of the prefix comparison) and is not context. Tenth
instance.

## Known gaps, stated rather than papered over

- **No forgetting, and no decay.** Technique 19 (`forgetting_and_decay`) is in the
  pool and not here. A memory that never forgets is unbounded, and the honest
  reason it is absent is scope: a decay function is a fifth classifier over the
  same labelled set and would not change any finding in this part.
- **No procedural memory.** Technique 11 is a different subject — a store of
  *how* rather than *what* — and it belongs next to Part 14's patterns rather than
  here.
- **No cross-session identity.** Every number here is about one user. Technique 21
  (`cross_session_memory`) and the namespace question (`(user_id, "memory")` in
  `langchain-academy`) are a storage-layer concern and Part 23's deployment
  targets all answer it differently.
- **The summaries are authored, so the compression results are ceilings.** A model
  summariser would lose more, and how much more is a question this part cannot
  answer without making every number move with a vendor's checkpoint.
- **The grader's paraphrase layer is 28 authored answers.** Enough to show the gap
  between the layers is large; not enough to put an interval on it. The mechanism
  is the evidence, as it was for Part 21's stemmer.
- **One model's cache floor.** Every zero in the realised-hit column is Opus 5's
  512 tokens. The chapter says so, and says which of three things would move it.
- **No benchmark.** Deliberately. Part 23 owns the bake-off, and spending its
  budget here would have meant building instruments and a benchmark at once with
  nothing left to check either against.

## Prior parts this leans on

| Part | What it supplies |
|---|---|
| 05 | `fsllm.context.fit`, `fsllm.tokens`, `fsllm.caching` |
| 07 | the recorded encoder and the layering rule |
| 09 | `fact_in`, `ExtractiveReader`, the hold-it-fixed rule |
| 10 | the headroom rule, and record-vs-author |
| 11 | `cohen_kappa`, the measured ceiling, the saturated control |
| 12 | `KnowledgeGraph`, `resolve`, the false-merge warning, the exponent |
| 13 | the unstable-prefix price, `prefix_sha` |
| 19 | measure the class, do not inherit it |
| 21 | `@property` on a `Protocol`, one notion of *same* |
