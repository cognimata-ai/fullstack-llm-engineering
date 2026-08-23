# Part 05 — references

Source attribution, and what we changed. Licence classes and the full obligation
list live in the root [`THIRD_PARTY_NOTICES.md`](../../THIRD_PARTY_NOTICES.md).

## Adapted here

### `NirDiamant/Agent_Memory_Techniques` — Apache-2.0

`all_techniques/12_working_memory_context_window/working_memory_context_window.ipynb`
and its `README.md`, `all_techniques/15_memory_compaction/memory_compaction.ipynb`
and its `README.md`

**Licence verified 2026-08-23** by reading the repository's `LICENSE` directly:
plain Apache-2.0, with no non-commercial rider. This matters more here than
usual — it is the **only** permissive repository in that author's set, and the
other four (`RAG_Techniques`, `GenAI_Agents`, `agents-towards-production`,
`Prompt_Engineering`) carry a custom non-commercial licence that this curriculum
treats as reference-only. Confusing them would be the single highest-risk
mistake available in this repo, so the file was read rather than the metadata.

**Taken — the architecture.** The separation of a *policy* (what to keep) from a
*mechanism* (how to evict) from a *store* (where the evicted thing goes) is the
source's, and it is the right shape. `ContextPolicy` / `fit()` /
`Fitted.dropped` is that shape with our names on it. The idea that an evicted
item is archived rather than deleted is likewise theirs, and it is what makes
Part 22 possible.

**Taken — progressive compaction.** `15_memory_compaction`'s levelled
compression (raw → key points → one sentence → tags) is described in the
chapter and credited. It is not implemented here: four levels is more machinery
than a chat session earns, and it belongs where memory outlives the
conversation. Parts 22 and 23 build it.

**Changed — the significant one: the salience scorer did not come with it.**
The source ranks context items by a weighted combination of embedding
similarity to the current query, recency, and importance. That is a good design
and it needs **embeddings**, which arrive in Part 07. Importing them here would
either force Stage 2 machinery into Stage 1 or fake it, so `fit()` scores on
position and role instead — keep the ends, drop the middle — and the chapter says
plainly that relevance-based eviction is the better answer once embeddings
exist. This is a deliberate scoping decision, not an oversight.

**Changed — the token counter.** The source counts with `tiktoken`. That is
OpenAI's tokenizer; against Claude it undercounts by roughly 15–20% on prose and
considerably more on code, which for a module whose entire job is measuring a
budget is not a rounding error. `fsllm.tokens` uses the provider's own
`count_tokens` endpoint where one exists and returns a **labelled estimate**
where none does, so a caller can tell a measurement from a guess.

**Changed — the client.** The source constructs an `OpenAI` client inline and
requires an `OPENAI_API_KEY`; the notebook cannot run at all without one. Ours
runs on all three paths and the whole demonstration works offline.

**Not taken:** the `ExternalMemoryStore` with embedding-based retrieval, the
`CompactionScheduler`, and the cold-storage tier. All three are memory-system
concerns rather than context-window concerns, and all three are Stage 4.

### `microsoft/ai-agents-for-beginners` — MIT

`12-context-engineering/README.md`,
`12-context-engineering/code_samples/vacation_agent_scratchpad.md`

**Licence verified 2026-08-23**: MIT, © Microsoft Corporation.

**Taken — the failure taxonomy.** Poisoning, distraction, confusion and clash,
with the observation that distraction begins *before* the window is full. It is
a genuinely good four-way carve-up of a problem usually described as one thing,
and the chapter uses it with credit.

**Taken — the scratchpad.** Offloading state to a structured note outside the
transcript, so that a changed preference is *overwritten* rather than
contradicted. The source's example file is a markdown scratchpad with dated
preference and task lines; the shape is theirs.

**Changed — what we added to the taxonomy.** The source presents the four modes
and a fix for each. What is added here is that the fixes interact badly: three
of the four are made worse by the naive remedy for the fourth. Keeping
everything avoids clash and guarantees distraction; trimming hard avoids
distraction and creates clash, because the turn that supersedes an instruction
is exactly the short recent-looking turn a summariser flattens. The source does
not say this, and it is the thing that makes the taxonomy actionable rather than
merely tidy.

**Changed — the caching consequence.** The source's scratchpad is re-rendered
into the prompt without comment on where. Here it is explicitly *after* the
cached prefix, because a scratchpad interpolated into the system prompt
invalidates the cache on every edit — a good idea implemented into a bill.

**Not taken:** the tool-loadout-by-RAG remedy for confusion. It is the right
answer and it needs retrieval; Part 15 does it.

## Written here

| Component | Evidence that it had to be |
|---|---|
| **Prompt caching, at all** | The ToC's audit: nothing in the pool implements it. One source has prose and two diagrams. It is the highest-leverage cost technique in production. |
| **`cache_min_tokens` per model** | The floor is per model and not monotonic (512 on Opus 5, 4096 on Opus 4.6 and Haiku 4.5). Below it a marker is ignored with no error. Nothing anywhere records the thresholds. |
| **`CacheReport` and the counterfactual** | A hit rate cannot distinguish a cache that is working from one that is only busy. Pricing the same calls uncached is the only way to see a cache that costs money. |
| **TTL-aware write pricing** | 1.25x at five minutes, 2x at an hour, which moves break-even from two calls to three. |
| **The trim/cache interaction** | Nothing in the pool notices that trimming invalidates the cache, because nothing in the pool caches. The cadence table is ours. |
| **Cut legality under tool pairing** | Follows from Part 04's orphan rule; no source has tools and trimming in the same place. |
| **`TokenCount.exact`** | The distinction between a measurement and a labelled guess. Every source either has an exact count or an estimate, and none says which. |

## Read but not copied

`dipakkr/ai-engineering-guide` → `02-prompt-engineering/02-context-engineering.md`
(**no licence** — the most restrictive state, not the least). This is the source
the ToC identifies as the *only* place in the audited pool where prompt caching
appears at all, and it appears as prose plus two SVG diagrams with no
implementation. Read to confirm that finding. Nothing here derives from it.

## Facts verified against primary sources, not memory

- Prompt caching is a **prefix match on exact bytes**; render order is `tools` →
  `system` → `messages`. A marker on the last system block covers the tools too.
- Minimum cacheable prefix, per model: 512 (Opus 5, Fable 5), 1,024 (Opus 4.8,
  Sonnet 5, Sonnet 4.6), 2,048 (Opus 4.7), 4,096 (Opus 4.6, Haiku 4.5). **Not
  monotonic across generations.** Below the floor the marker is ignored and
  `cache_creation_input_tokens` returns 0 with no error.
- Cache reads cost ~0.1x the input rate. Writes cost 1.25x for the five-minute
  TTL and **2x for the one-hour TTL**, so break-even is two calls at 5m and
  three at 1h.
- Maximum four `cache_control` breakpoints per request.
- `usage.input_tokens` is the **uncached remainder only**. Total prompt size is
  `input + cache_creation + cache_read`.
- Each breakpoint searches backward at most **20 content blocks** for a prior
  entry, which an agentic turn can exceed.
- A cache entry is readable only once the first response begins streaming, so
  parallel requests with an identical prefix all pay full price.
- `max_tokens: 0` runs prefill and writes the cache without generating, which is
  how a prefix is pre-warmed.
- Tool-definition changes and model switches invalidate everything; `tool_choice`
  and thinking toggles do not invalidate tools+system.
- Exact token counts come from `POST /v1/messages/count_tokens`, are
  model-specific, and are free. `tiktoken` is OpenAI's tokenizer and is wrong
  for Claude.

## A correction to Part 03, made here

Part 03's chapter gave the minimum cacheable prefix as "around 1,024 tokens"
without qualification. The conclusion it drew was still right — a 200-token
router system prompt is below every model's floor — but the figure was wrong for
`claude-opus-5`, which is this curriculum's default model and where the floor is
512.

Part 03's chapter, slides and references are corrected, and the value now lives
in `ModelSpec.cache_min_tokens` so the next part that needs it reads a table
rather than a remembered number.

## What this part deliberately does not claim

The 60-turn session in `data/` is **synthetic**, generated by
`data/make_session.py`, and says so in its own metadata. The conversation is
fabricated. The token counts, the costs and the trim behaviour measured from it
are not — they are computed from those exact bytes with the same estimator the
harness uses.

The generator asserts that the session actually overflows an 8,192-token window;
a fixture for "the budget binds" that quietly fits would be the one defect this
part could not survive.

The cache scenarios in the worked example are constructed usage records rather
than recorded traffic, priced through `fsllm.pricing`. What they demonstrate is
the arithmetic, which is exact. What they do not demonstrate is a real cache hit
rate on real traffic, and no claim is made that they do.
