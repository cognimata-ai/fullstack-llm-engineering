# Third-party notices

This repository is MIT-licensed (Cognimata / Artavision UG). It **adapts** code
from several third-party projects and **reads without copying** from several
others. This file records every one of them: the source, the file, its licence,
and what we changed.

Licences were read from each repository's `LICENSE` file, **not** from GitHub's
metadata — which was missing for 15 of the 41 audited repositories and wrong for
one. Two corrections matter and are reflected below:

- `rasbt/LLMs-from-scratch` displays `NOASSERTION` but is plain **Apache-2.0**;
  only the Manning book text is reserved.
- `NirDiamant/Agent_Memory_Techniques` shows no licence in metadata but ships
  **Apache-2.0** — the one permissive repository in that author's set, and the
  only one of theirs we adapt from.
- `aishwaryanr/awesome-generative-ai-guide` keeps its grant in `LICENSE.md`, not
  `LICENSE`; a request for `/LICENSE` returns 404, which is the likeliest reason
  scrapers report it unlicensed. Read directly, it is **MIT**, © 2024 Aishwarya
  Naresh Reganti.

## How to read the tables

| Class | Meaning |
|---|---|
| **Adapt** | Permissive licence. We may adapt the code into this repository with attribution, and this file is that attribution. |
| **Reference only** | Non-commercial, or no licence at all. We read it, then implement independently. Taking code or figures is a licensing defect, not a shortcut. **No file in this repository may be derived from these.** |
| **Avoid** | Copyleft that would relicense this repository. Not read for implementation at all. |

An unlicensed repository is the **most** restrictive state, not the least:
without a grant, default copyright reserves all rights.

---

## Adapted sources

Everything in this table is permissively licensed and attributed here.

| Source | File(s) | Licence | Used in | What we changed |
|---|---|---|---|---|
| [`jamwithai/production-agentic-rag-course`](https://github.com/jamwithai/production-agentic-rag-course) | `src/config.py` | MIT | `src/fsllm/config.py` | Took the pydantic-settings layering shape and `env_nested_delimiter="__"`. The `FSLLM_PATH` selector, the retry/budget blocks, and per-model capability gating are ours. |
| [`jamwithai/production-agentic-rag-course`](https://github.com/jamwithai/production-agentic-rag-course) | `src/services/ollama/client.py`, `.env.example` | MIT | `src/fsllm/providers/ollama.py`, `.env.example` | Rewrote the error path: the source raises the OpenAI SDK's exceptions straight through, so nothing downstream can tell a 429 from a 400. Ours classifies into `TransientError`/`PermanentError`, reads `Retry-After`, normalises usage, disables the SDK's own retry loop, and passes `num_ctx` through. |
| [`jamwithai/production-agentic-rag-course`](https://github.com/jamwithai/production-agentic-rag-course) | `Makefile`, `compose.yml`, `.pre-commit-config.yaml` | MIT | `Makefile`, `compose.yml`, `.pre-commit-config.yaml` | Kept the self-documenting `help` target and the compose shape. Added the artifact-build targets, `OLLAMA_KEEP_ALIVE`, and a secret scanner in place of `nbstripout` — notebook outputs are committed here on purpose. |
| [`rasbt/LLMs-from-scratch`](https://github.com/rasbt/LLMs-from-scratch) | multi-OS notebook CI workflows | Apache-2.0 | `.github/workflows/ci.yml` | Took the principle that CI must **execute** notebooks rather than import them. Our workflow runs them on the offline `fake` path so no key is needed. |
| [`ed-donner/llm_engineering`](https://github.com/ed-donner/llm_engineering) | `setup/diagnostics.py`, `setup/SETUP-new.md` | MIT | Part 01 exercise (`preflight.py`) | Adapted into the graded Part 01 exercise. Added the `.env`-is-gitignored assertion and a dual-path probe; dropped the course-specific checks. |
| [`ed-donner/production`](https://github.com/ed-donner/production) | `guides/09_ai_apis_and_ollama.ipynb` | MIT | Part 01 concept notebook | Restructured around `llm_call()` so the same cell runs on all three paths; outputs committed. |
| [`Haozhe-Xing/agent_learning`](https://github.com/Haozhe-Xing/agent_learning) | its `FakeProvider` | MIT | `src/fsllm/providers/fake.py` | Re-authored in English (the source's canned responses are Chinese-only). Added deterministic hash-derived replies, a scripted-reply queue, and programmable transient/permanent failures so the retry ladder is tested against something that behaves like a rate limiter. |
| [`rasbt/LLMs-from-scratch`](https://github.com/rasbt/LLMs-from-scratch) | `ch05/01_main-chapter-code/ch05.ipynb`, `gpt_generate.py` | Apache-2.0 | Part 02 chapter, notebook, worked example, exercise | Took the nine-token vocabulary and its logits vector verbatim, so chapter, notebook and grader quote the same numbers. Re-implemented the sampler in **stdlib Python instead of `torch`** — the source's tensor does no work a list cannot do, and an ~800 MB dependency for nine floats would exclude constrained machines from a part that has no business requiring one. Extended with top-p and min-p, which the source does not implement. |
| [`aishwaryanr/awesome-generative-ai-guide`](https://github.com/aishwaryanr/awesome-generative-ai-guide) | `resources/agentic_ai_course_lil/action_autonomy.ipynb` | MIT | Part 03 worked example, notebook, capstone | Took the routing task, the seven-department label set and both system prompts. Replaced the inline `OpenAI` client with `llm_call()`; dropped `temperature=0.1` (removed on current Claude models); dropped the Arize Phoenix instrumentation, which cannot run offline. **Added repeats** — the source runs each case once — and the whole statistical layer, which the source has none of. Its `route()` lets a malformed reply raise, which silently unpairs the comparison; ours falls back and keeps the row. |
| [`aishwaryanr/awesome-generative-ai-guide`](https://github.com/aishwaryanr/awesome-generative-ai-guide) | `resources/agentic_ai_course_lil/data/v1_test_cases.csv` | MIT | `parts/part-03-empirical-prompting/data/v1_test_cases.csv` | Verbatim, all thirty rows. Kept unmodified on purpose: it is a small shared benchmark, and a reader who fetches the original should find the same file. |
| [`WenyuChiou/awesome-agentic-ai-zh`](https://github.com/WenyuChiou/awesome-agentic-ai-zh) | `examples/stage-3/06-schema-design/starter_{bad,good}.py`, `examples/stage-3/05-error-handling/starter.py` | MIT | Part 04 worked example, exercise, capstone | Took the bad/good schema pairing -- hold the model and the question fixed, change only the schema -- and the `{"error", "retry_hint"}` structured tool failure. Re-authored in English (the source is Traditional Chinese throughout), widened from two tools to four so a God Tool has other tools to steal from, and moved onto `ToolSpec` so one spec encodes for both providers. The source's `test.py` mocks the client and asserts a canned response parsed; ours checks the schema itself and grades a linter. The ReAct loop was not taken -- that is Part 13. |
| [`jamwithai/production-agentic-rag-course`](https://github.com/jamwithai/production-agentic-rag-course) | `src/services/agents/models.py`, `tests/unit/services/agents/test_models.py` | MIT | Part 04 argument and output models | Took the structured-output model convention: one small Pydantic class per decision, `Field(description=)` on every field so the text reaches the schema, `Literal` rather than `str` for closed sets, bounds declared rather than checked later. Changed: the source validates only where LangChain happens to construct the model, so a malformed reply raises out of the graph; ours feeds `fsllm.structured`, which validates and repairs. |
| [`NirDiamant/Agent_Memory_Techniques`](https://github.com/NirDiamant/Agent_Memory_Techniques) | `all_techniques/12_working_memory_context_window/*`, `all_techniques/15_memory_compaction/*` | Apache-2.0 | `src/fsllm/context.py`, Part 05 | Took the policy / mechanism / store separation, and the rule that an evicted item is archived rather than deleted. **Did not take the salience scorer**: it ranks by embedding similarity, and embeddings arrive in Part 07, so `fit()` scores on position and role instead and the chapter says why. Replaced `tiktoken` -- OpenAI's tokenizer, which undercounts Claude by 15-20% on prose -- with the provider's own `count_tokens` where one exists and a *labelled* estimate where none does. Replaced the inline `OpenAI` client, which makes the source unrunnable without a key. Progressive compaction is credited in prose and deferred to Parts 22-23. |
| [`jamwithai/production-agentic-rag-course`](https://github.com/jamwithai/production-agentic-rag-course) | `src/services/pdf_parser/{parser,docling,factory}.py`, `src/schemas/pdf_parser/models.py` | MIT | `src/fsllm/ingest/`, Part 06 | Licence re-read 2026-08-30 (MIT, © 2025 Jam With AI); the four files were read the same day. Took three things: that the record says **which parser produced it** (`PdfContent.parser_used` → `Reading.rung`, `Document.extractor`); that validation happens **before** parsing (their `%PDF-` header plus size and page limits → our `sniff()` and the per-document cost ceiling); and that `do_ocr=False` is the right default, which we generalise from a flag into a rung. Changed: `ParserType` has one member and there is **no fallback**, so a badly-read document stays badly read — the three-rung ladder is ours; the service is PDF-only and does not dispatch on format at all, so the router is ours; and there is **no quality gate** — `export_to_text()` is returned as-is, so a blank scan, a bad OCR layer and a two-column page all come back as successful parses, which is what `fsllm.ingest.quality` exists to fix. Their limits return `None` and corrupt files raise out of the service; ours records the attempt, carries on, and returns the best reading with `ok=False` attached. `PaperSection` has no page number; `Block.page` does, because Part 09 has to cite it. Not taken: the `async` surface, the arXiv schemas, the `pdfium` dependency. |
| [`microsoft/ai-agents-for-beginners`](https://github.com/microsoft/ai-agents-for-beginners) | `12-context-engineering/README.md`, `12-context-engineering/code_samples/vacation_agent_scratchpad.md` | MIT | Part 05 chapter and slides | Took the four-way failure taxonomy -- poisoning, distraction, confusion, clash -- and the scratchpad as a place to hold state that can be *overwritten* rather than contradicted. Added: the fixes interact badly, so three of the four are made worse by the naive remedy for the fourth; and the scratchpad belongs after the cached prefix, since one in the system prompt invalidates the cache on every edit. The RAG-over-tools remedy for confusion was not taken -- that is Part 15. |
| [`jamwithai/production-agentic-rag-course`](https://github.com/jamwithai/production-agentic-rag-course) | `compose.yml`; read `src/services/opensearch/{index_config_hybrid,client,query_builder}.py`, `src/services/indexing/hybrid_indexer.py` | MIT (verified from `LICENSE`, twice) | Part 08 `compose.yml`, chapter, worked example | Took the shape of a single-node `opensearchproject/opensearch:2.19.0` service; ours is profile-gated (`--profile search`) so CI never starts it. No index code taken -- their HNSW parameters are asserted and ours are measured. Reading it corrected two ToC claims: the `ef_construction=512` comment *is* a stated direction ("higher value = better recall, slower indexing"), and `rank_constant: 60` is the standard RRF value, not an arbitrary one. What it genuinely lacks: `hybrid_indexer.py` records no build time or index size and runs no post-index verification, and `query_builder.py` is lexical-only with unmeasured field boosts (`chunk_text^3, title^2, abstract^1`). |
| [`ed-donner/llm_engineering`](https://github.com/ed-donner/llm_engineering) | `week5/implementation/ingest.py`, `week5/implementation/answer.py` | MIT | Part 09 `fsllm.rag.NaiveRag` | Read 2026-08-30 for the shape of a minimal pipeline; the load-chunk-embed-retrieve-stuff sequence follows it. No code taken -- by Part 09 every stage already exists as a measured `fsllm` module and the pipeline is forty lines of composition over them. What the source has no equivalent of is the diagnostic step: it demonstrates a question that works and never measures one that does not. |
| [`oxbshw/LLM-Agents-Ecosystem-Handbook`](https://github.com/oxbshw/LLM-Agents-Ecosystem-Handbook) | `agents/rag_doc_qa/main.py` | MIT | Part 09 `fsllm.rag.assemble` | Read 2026-08-30. Took the labelled-passage prompt assembly -- each retrieved chunk introduced by an index and a source name -- and generalised it to carry character offsets into the assembled string, which is what makes `signal_share` computable. Its single-file structure is the "under 120 lines, no framework" target the ToC sets. Not taken: the Streamlit surface and the in-memory store. |
| [`ed-donner/llm_engineering`](https://github.com/ed-donner/llm_engineering) | `week5/pro_implementation/{answer,ingest}.py`, `week5/knowledge-base/` | MIT | Part 10 `fsllm.rewrite`, `fsllm.rerank` | Read 2026-08-30 for the shape of a "pro" pipeline over the naive one. No code taken -- by Part 10 every stage is a measured `fsllm` module and the upgrades are composition over them. What it has no equivalent of is switching one upgrade on *alone* and re-scoring: the pro implementation is a second pipeline rather than a measured delta from the first, so nothing in it says which of its five changes paid. |
| [`ed-donner/llm_engineering`](https://github.com/ed-donner/llm_engineering) | `week5/evaluation/eval.py`, `week5/evaluation/test.py` | MIT | Part 11 `fsllm.metrics`, `fsllm.judge` | Read 2026-08-30 to **verify a defect this repository had recorded second-hand**, and it is worse than recorded — see *Known-broken source code*. No code taken. `broken_ndcg` in Part 11's worked example reproduces the faulty ideal from the source's own two lines so the difference can be measured rather than asserted; the corrected metric is written here. Its rubric (accuracy/completeness/relevance, 1--5) is not adopted: five ungrounded points per dimension is more resolution than any assessor reproduces, and none of the three separates a fluent wrong answer from a right but ungrounded one. |
| [`Shubhamsaboo/awesome-llm-apps`](https://github.com/Shubhamsaboo/awesome-llm-apps) | `rag_tutorials/knowledge_graph_rag_citations/{knowledge_graph_rag.py,docker-compose.yml}` | MIT | Part 12 `fsllm.graph`, `fsllm.route` | Read 2026-09-09 for the shape of local search and of a citation that names a *path*. No code taken — its design is Neo4j plus Streamlit and neither is a dependency here. Three verified defects shaped what we built instead. Its entity id is `md5(name + source_doc)`, so one company in two documents is two nodes and the cross-document join happens only accidentally, through a name-based `MATCH` in `add_relationship`; there is no resolution step at all. Its linking is `toLower(name) CONTAINS toLower($name)` — the substring defect Part 09 fixed in `fact_in`, one layer up. And `initial_results[:3]`, `LIMIT 20` and `LIMIT 10` are three unmeasured caps on the walk. It also has no community detection, no global search and no aggregate: local search only. |

## Written here, with nothing to adapt

Each of the following was established by grepping all 41 audited file trees and
opening the candidates. They are gaps in the pool, not gaps we invented.

| Component | Evidence | Where |
|---|---|---|
| The `llm_call()` facade | Every repository in the pool performs the local↔frontier substitution as a manual edit — swap the client, the base URL and the model string, and hope the usage fields line up. None wraps it, so none can report cost across both paths. | `src/fsllm/harness.py` |
| The retry ladder | `tenacity` appears in **zero of 41** repositories, and nothing anywhere retries an LLM call. Bounded backoff, full jitter, retryable-vs-never classification, and `Retry-After` honoured and capped are all ours. | `src/fsllm/retry.py` |
| Pre-call budget enforcement | No repository meters spend at all, let alone refuses a call before sending it. | `src/fsllm/meter.py` |
| Cache-aware usage records | No repository reads `cache_read_input_tokens` off a response. A usage record that collapses cached and uncached input cannot express the saving it is meant to teach. | `src/fsllm/types.py` |
| Request-parameter capability gating | Sampling parameters are *removed* on current Claude models; nothing in the pool accounts for it, so a forwarded `temperature` 400s every frontier call. | `src/fsllm/pricing.py`, `src/fsllm/providers/frontier.py` |
| Top-p and min-p sampling | Absent from all 41 audited repositories; `rasbt` implements top-k only, and one other source names top-p in an exercise without writing it. | Part 02 worked example and exercise |
| Significance testing of an eval result | No repository in the pool runs any significance test on an eval. `"bootstrap"`, `"kappa"` and `"inter-annotator"` return single-sentence mentions across all 41 and no worked example. | Part 03 worked example and exercise |
| Eval power analysis | "How many eval cases do I need" is not asked anywhere in the pool, and it is the question that sets an eval budget. | `power_at()`, Part 03 |
| Feeding a validation error back to the model | The ToC's own grep of all 41 trees for retry/tenacity/backoff returned two irrelevant hits. Nothing repairs structured output; the sources that validate either raise or fall back to a regex. | `fsllm.structured`, Part 04 |
| The retry-versus-repair distinction | Nowhere in the pool is a schema failure told apart from a transport failure. Repairing a 429 costs a call to receive the same 429 and discards its `Retry-After`. | `should_repair`, Part 04 |
| Provider-neutral tool definitions | Every repository writes tools in one provider's format and cannot switch paths without rewriting them. `strict` is also silently downgraded on an open schema, and `model_json_schema()` emits an open one. | `fsllm.tools`, Part 04 |
| Linting a tool schema | No source reviews a tool spec at all -- not the God Tool, not the undescribed parameter, not two tools whose descriptions say the same thing. | Part 04 exercise and capstone |
| Prompt caching, at all | Nothing in the pool implements it; one source has prose and two SVGs. It is the highest-leverage cost technique in production. | `fsllm.caching`, Part 05 |
| Per-model cache minimums | The floor is per model and **not monotonic** (512 on Opus 5, 4096 on Opus 4.6 and Haiku 4.5). Below it a `cache_control` marker is ignored with no error. Nothing records the thresholds. | `ModelSpec.cache_min_tokens` |
| Pricing the cache counterfactual | A hit rate cannot tell a cache that is working from one that is only busy. A run can show 0% hits and cost 25% more than not caching. | `CacheReport`, Part 05 |
| The trim/cache interaction | Nothing in the pool notices that trimming invalidates the prefix cache, because nothing in the pool caches. Trim cadence changes cost fourfold. | Part 05 chapter and capstone |
| Measurement-versus-estimate labelling | Every source either counts exactly or estimates, and none says which it did. | `TokenCount.exact` |
| A format router | Nothing in the pool dispatches on format. The one PDF service in the pool validates a `%PDF-` header and handles nothing else; the crawling notebooks handle HTML and nothing else. | `fsllm.ingest.router`, Part 06 |
| Sniffing the bytes rather than the extension | Every source picks its parser from the file name or from only supporting one format. A download that 404'd and was saved as `.pdf` yields zero characters and no exception from every PDF library there is. | `sniff()`, Part 06 |
| An extraction quality gate | No source measures its own extraction. Four failure modes, three of which return a successful-looking result. | `fsllm.ingest.quality`, Part 06 |
| Reading order as a measurable defect | A two-column page yields identical characters, letters and English words to the correct reading. Every text-only check passes both, and nothing in the pool records *where* a run was found. | `interleave_of()`, Part 06 |
| A metric that knows when it does not apply | A function-word rate over twenty-eight tokens is not a measurement. No source has thresholds, so none has the problem — and any that adopts thresholds acquires it immediately. | `min_words_for_language`, Part 06 |
| A fallback extraction ladder | One source has one parser and no fallback; two others run a top-rung vision model unconditionally on every page. Nothing anywhere chooses. | `fsllm.ingest.ladder`, Part 06 |
| Escalating only to a rung that fixes the failure | OCR does not repair reading order and a layout pass cannot conjure text onto a blank page. Nothing in the pool escalates, so nothing has noticed. | `Rung.fixes`, Part 06 |
| Pricing a ladder against both degenerate policies | A ladder is a claim about money and correctness. Neither "cheapest only" nor "top rung everywhere" is ever priced anywhere in the pool. | `earns_its_keep()`, Part 06 |
| Gold as a document span rather than a chunk id | The pool's eval sets name chunks — `generate_question_context_pairs(nodes)` writes one question per node with that node as the gold — so a second chunker has nowhere to put its labels. That forecloses a cross-chunker comparison rather than merely biasing one, and no source in the pool performs one. | `fsllm.evalset`, Part 07 |
| A fingerprinted eval set that refuses a moved corpus | Nothing anywhere records which corpus an eval set was written against. Gold spans are offsets; a changed corpus silently repoints every one of them. | `EvalSet.verify`, Part 07 |
| Detecting a leaked eval set | `looks_generated()` catches a set whose gold sits on an arm's own chunk boundaries. No source checks it, because no source has reason to suspect it. | Part 07 exercise |
| Retrieval metrics on a chunker comparison | The one script in the pool that compares chunk sizes measures faithfulness, relevancy and latency — none of which is retrieval. | Part 07 worked example |
| Significance on a bake-off | Neither chunking source computes an interval. Here the top two arms differ by `+0.000 [-0.060, +0.060]`, so reporting the top row would be a coin toss written down. | `fsllm.stats`, Part 07 |
| The lexical/paraphrase split | No source separates questions that reuse the document's wording from those that do not, so none can tell whether it measured a retriever or its own eval set. | Part 07 chapter |
| BM25 in an embedding bake-off | The pool compares neural encoders with each other. BM25 beats a small dense model here at two of three chunkers. | `Bm25Retriever`, Part 07 |
| ANN recall against exact ground truth | Not one of the 41 measures it, while sweeping `nprobe` / `ef_search` / `m` or otherwise. One source asserts recall figures with no corpus and no code; the other sets `ef_construction=512` from a comment. | `recall_at_k`, `measure`, Part 08 |
| Comparisons as the cost proxy | Every source that reports index cost reports wall-clock, which is not reproducible and cannot be asserted in a grader. Comparisons are deterministic, are what the index controls, and scale the way latency does. | `SearchStats.comparisons`, Part 08 |
| Counting the centroid pass | An IVF search that omits it makes `nprobe = nlist` look free. It is exact **and slower than the flat scan**, so it wins any decision rule that sorts on recall. | `IvfIndex.search`, Part 08 |
| Graph pruning for diversity | Keeping a node's nearest `m` candidates disconnects the graph — 55 of 131 nodes unreachable, 0.084 recall — with no symptom other than the recall nobody computes. | `HnswIndex._select`, Part 08 |
| Whether to have an index at all | The pool has zero examples of measuring an index and deciding against it. On 131 chunks that is the correct answer, and it is what the capstone ships. | `choose_index`, Part 08 exercise |
| Parameters not transferring across corpus size | At a fixed `ef_construction`, recall falls 1.000 → 0.856 from 500 to 4,000 vectors. A configuration copied from a tutorial was tuned on somebody else's `n`, and degrades silently. | `data/make_sweep.py`, Part 08 |
| Hybrid search measured with an interval | The pool combines arms and reports a total. Here hybrid beats BM25 by `+0.120 [+0.040, +0.220]` and the dense arm by `+0.040 [+0.000, +0.100]` — one is a result and one is not. | `fsllm.hybrid`, Part 08 |
| Whether the second arm earns its keep | `rescued_by()` counts what each arm found alone: 42 / 43 / 165 here. Near zero and the combination is an expensive re-sort. | `rescued_by`, Part 08 |
| Per-query normalisation breaking a threshold | Min-max pins the combined top score near 1.0 for every query, so a refusal floor on it stops refusing. Nothing in the pool has a refusal floor, so nothing has hit it. | Part 08 capstone (v0.8) |
| A naive-RAG failure catalogue | Several sources have a "common pitfalls" paragraph. None has a corpus engineered to fail in a named way, a probe that triggers the failure every time, or a procedure that takes a wrong answer and returns the stage responsible. | `fsllm.rag.CATALOGUE`, Part 09 |
| A triage ladder from symptom to stage | One wrong answer has eight causes at five stages with fixes in four different parts. Nothing in the pool distinguishes them, so every remedy is applied on a hunch. Ordering matters: a span the chunker destroyed is also a span no retrieved chunk holds. | `fsllm.rag.triage`, Part 09 |
| The blindness of span-overlap recall | At `min_overlap = 0.5` one chunk boundary can never fail the check, because cutting a span leaves one side with at least half of it. No source computes span recall at all, so none has noticed that it is a ceiling rather than an estimate. | `fsllm.rag.holds_answer`, Part 09 |
| A retrieval gate scored in both directions | The pipelines read here retrieve on every turn, greetings included. A gate is a classifier and has two error rates; the expensive one -- a refused question -- is worse than the failure the gate removes, and reporting only the cheap one is how a fix becomes a new failure. | `fsllm.rag.query_bearing`, Part 09 capstone |
| Reciprocal Rank Fusion, correctly | The pool's only from-scratch fusion adds BM25 scores in corpus order to vector scores in similarity order. Ours combines ranks, and takes `Hit` objects that carry their chunk so the alignment bug is unrepresentable rather than tested for. | `fsllm.rerank.fuse`, Part 10 |
| A reranker measured on what it moved | Nothing in the pool records whether reranking changed a ranking, or what the depth cost. `promotion` reports the share of results that did not move; on this corpus the cross-encoder changes three probes of fifteen and two of those changes are wrong. | `fsllm.rerank.promotion`, Part 10 |
| A citation checked against the passage it names | The pool's closest equivalent asks a model whether an answer is grounded. `verify` separates *misattributed* (in the prompt, in another passage) from *unsupported* (nowhere), which is the distinction a citation exists to make and a groundedness score cannot. | `fsllm.cite.verify`, Part 10 |
| An ablation ladder with intervals | Each upgrade switched on alone against a frozen probe set, reported with a bootstrap interval. Four of Part 10's five techniques move nothing on this corpus, which is a result rather than a reason not to publish. | Part 10 worked example, `/ablate` |
| A correct nDCG, and the property that proves it | The pool's version derives its ideal from the retrieved list, which makes it reward deleting a relevant result. Ours takes the ideal as an argument and builds it from the corpus; `rewards_truncation` is the check, and it fails the pool's version on 26 of this curriculum's 50 questions. | `fsllm.metrics`, Part 11 |
| Graded relevance keyed on spans | Every graded judgment set in the pool is keyed on chunk or document ids, which cannot survive a chunker change. A judgment here names a region and one rule -- cover it, or be demoted to *partial* -- produces the whole four-grade ladder. | `fsllm.metrics.Judgments`, Part 11 |
| Pooling bias, measured rather than stated | Every source that pools states the unjudged-is-irrelevant assumption and none prices it, because pricing it needs the labels you did not collect. On a corpus small enough to judge exhaustively: about five points of nDCG, more for the arms that built the pool. | `fsllm.metrics.pool`, Part 11 |
| A judge that is itself evaluated | Nothing in the pool scores its own judge. Ours reports kappa against accuracy, the majority baseline beside both, both error rates separately, and an inter-annotator ceiling to compare against instead of 1.000. | `fsllm.judge`, Part 11 |
| An eval set that detects its own rot | `verify` is a hard stop that cannot say what broke. `audit` slices each document at the frozen offsets and compares -- evidence the eval set had carried since Part 07 and nothing had ever read. | `fsllm.evalset.audit`, Part 11 |
| Extraction scored against a hand-read gold | Nothing in the pool reports what its extractor missed, and a missing edge is a join that silently does not happen. Sixty relations over twelve documents, in two declared layers, with per-relation recall and the exponent that turns edge recall into join rate: 0.817 per edge is 0.667 over two hops and 0.500 measured. | `fsllm.graph.score_extraction`, Part 12 |
| Entity resolution as a classifier | The pool either skips resolution or does it by string equality. Ours scores it in **both** directions against labelled pairs, because a missed merge costs a join and a false merge costs the truth — one flag takes recall to 1.000 and gives one product two prices. | `fsllm.graph.score_resolution`, Part 12 |
| The check Leiden exists for, and the repair | Every Graph RAG implementation in the pool that clusters at all uses greedy modularity maximisation and never checks whether a community it returned is internally disconnected. `internally_split` is six lines. Repairing one **raises** modularity, which proves the partition was not a local optimum of the objective it was maximising — Leiden's whole case, measured rather than cited. | `fsllm.graph.internally_split`, `refine`, Part 12 |
| A retrieval arm scored on the questions it is bad at | The pool presents a graph as an upgrade to retrieval. On this curriculum's frozen fifty it scores `hit@5 0.040` against the hybrid retriever's `0.980` and returns nothing at all on 47 of them. Both rows are published, and the router is the product. | Part 12 worked example, `fsllm.route` |
| A router scored as a classifier, with its costs | Kappa beside accuracy on a set that is three-quarters ordinary lookups, both error rates separately, and a cost per question that counts a misroute twice. It caught a bug: an escalation test asking whether *a* passage held the relation rather than whether *this entity's* did misses eight of twelve joins behind 0.878 accuracy. | `fsllm.route.score_router`, Part 12 |

## Reference-only sources — read, never copied

**No file in this repository may be derived from anything in this table.**
Listed so the boundary stays visible rather than implicit.

| Source | Licence | Why restricted |
|---|---|---|
| [`NirDiamant/RAG_Techniques`](https://github.com/NirDiamant/RAG_Techniques) | Custom non-commercial | Reserves all commercial rights; terms changeable unilaterally. Read for Part 07 (`all_rag_techniques_runnable_scripts/choose_chunk_size.py`) on 2026-08-30, and it **corrected a claim this curriculum was about to make**: it generates its eval questions once from the *documents* and reuses them across chunk sizes, which is the right instinct. What it lacks is a retrieval metric — it measures faithfulness, relevancy and latency, all generation metrics — and any significance test. Nothing derived. |
| [`NirDiamant/GenAI_Agents`](https://github.com/NirDiamant/GenAI_Agents) | Custom non-commercial | As above. |
| [`NirDiamant/agents-towards-production`](https://github.com/NirDiamant/agents-towards-production) | Custom non-commercial | As above. |
| [`NirDiamant/Prompt_Engineering`](https://github.com/NirDiamant/Prompt_Engineering) | Custom non-commercial | As above. Read for Part 03 (`evaluating-prompt-effectiveness.ipynb`, `self-consistency.ipynb`); nothing derived. |
| [`DataTalksClub/llm-zoomcamp`](https://github.com/DataTalksClub/llm-zoomcamp) | **None** | No grant; all rights reserved by default. Read for Part 08 (`02-vector-search/lessons/08-pgvector.md`, `code/vector_search_pgvector.ipynb`) on 2026-08-30: a clear pgvector walkthrough that builds an IVFFlat index with `lists` from the `rows / 1000` rule of thumb and never checks whether the index changed the answers — leaving the default `probes = 1`, which this part measures at 0.640 recall on its own corpus. Nothing derived. |
| [`DataTalksClub/llm-zoomcamp`](https://github.com/DataTalksClub/llm-zoomcamp) | **None** | Read for Part 11 (`04-evaluation/code/{01-data-gen,02-search-eval,04-llm-judge}.ipynb`, `evaluation_utils.py`) on 2026-08-30. The clearest hit-rate and MRR treatment in the pool, and binary throughout — no graded relevance, so no nDCG worth the name. Its judge is a single 1--5 score with no agreement statistic, no error rates and no baseline to beat. Nothing derived. |
| [`NirDiamant/RAG_Techniques`](https://github.com/NirDiamant/RAG_Techniques) | Custom non-commercial | Read for Part 11 (`evaluation/end-2-end_rag_evaluation.ipynb`, `evaluation/evaluation_deep_eval.ipynb`) on 2026-08-30. Both delegate to `deepeval` and report its numbers; neither states a rubric, an inter-annotator ceiling, or what the judge gets wrong. Nothing derived. |
| [`curiousily/AI-Bootcamp`](https://github.com/curiousily/AI-Bootcamp) | **None** | As above. Read for Part 06 (`nanonets-ocr-s.ipynb`, `MinerU2.5-2509-1.2B.ipynb`) on 2026-08-30: both are good extractors run **unconditionally** on every page — the OCR one at roughly 66 seconds a page on a GPU — with no quality gate and no cost tracking. Nothing derived. |
| [`dipakkr/ai-engineering-guide`](https://github.com/dipakkr/ai-engineering-guide) | **None** | As above. Confirmed 2026-08-23: no licence file at the repository root. Read for Part 04 (`code/07-structured-output/main.py`), Part 05 (`02-prompt-engineering/02-context-engineering.md`, the pool's only mention of prompt caching -- prose and two SVGs, no implementation) and Part 07 (`03-retrieval-and-rag/05-chunking-strategies.md`, `02-embedding-models.md` -- prose only, no code, no corpus, no measurement) and Part 08 (`03-vector-indexing.md`, `04-vector-databases.md` -- index families described correctly, then compared in a table of recall and latency with no corpus, no query set, no parameters and nothing to reproduce); nothing derived. |
| [`towardsai/ai-tutor-rag-system`](https://github.com/towardsai/ai-tutor-rag-system) | **None** | As above. Read for Part 03 (`notebooks/Prompting_101.ipynb`), Part 06 (`notebooks/Crawl_a_Website.ipynb`, `notebooks/Firecrawl_Scraping.ipynb`) and Part 07 (`notebooks/07-RAG_Improve_Chunking.ipynb` plus the three embedding notebooks) on 2026-08-30. Part 07's finding: `generate_question_context_pairs(nodes, num_questions_per_chunk=1)` makes the gold a **node**, so the eval set cannot survive a change of chunker — which is why that notebook sweeps `top_k` and never compares chunk sizes. **Its data is unusable too**: the ToC nominates `ai_tutor_knowledge.jsonl` and `rag_eval_dataset_question_context_subset_50.json` as the corpus for Parts 07–11, and no licence means no grant to copy data either, so Part 07 writes its own. Nothing derived. |
| [`NirDiamant/RAG_Techniques`](https://github.com/NirDiamant/RAG_Techniques) | Custom non-commercial | Read for Part 12 (`all_rag_techniques_runnable_scripts/graph_rag.py`) on 2026-09-09. Its nodes are **chunks** and its edges are cosine similarity above 0.8, so the structure is a thresholded similarity graph rather than a knowledge graph — and traversing one cannot make a join a vector search could not, because the edges *are* vector similarity. Nothing derived. |
| [`towardsai/ai-tutor-rag-system`](https://github.com/towardsai/ai-tutor-rag-system) | **None** | Read for Part 12 (`notebooks/GraphRAG_Implementation.ipynb`) on 2026-09-09. A wrapper around Microsoft's `graphrag` CLI — `pip install graphrag==2.5.0`, `init`, `index`, `query` — Colab-only and keyed. It demonstrates the product and teaches none of the mechanism. Nothing derived. |

`NirDiamant/Agent_Memory_Techniques` is the exception in that author's set — it
is **Apache-2.0**, verified by reading the file on 2026-08-23, and it is in the
adapted table above from Part 05. Parts 22–23 adapt more of it. Confusing it
with the other four in that set would be the highest-risk mistake available in
this repository, which is why the licence was read rather than the metadata.

## Avoided entirely

| Source | Licence | Why |
|---|---|---|
| [`datawhalechina/hello-agents`](https://github.com/datawhalechina/hello-agents) | CC BY-NC-SA | Share-alike is viral and would relicense this entire repository. |
| [`dipanjanS/mastering-intelligent-agents-langgraph-workshop-dhs2025`](https://github.com/dipanjanS/mastering-intelligent-agents-langgraph-workshop-dhs2025) | GPL-3.0 | Adapting its code would relicense this repository. Its two decks are PDF exports, so nothing is lost. |

## Known-broken source code — never copied, deliberately

Places where copying from an otherwise-recommended repository looks safe and is
not. Each is re-implemented here and the defect is taught in the part that
covers it.

| Source | Defect | Corrected in |
|---|---|---|
| `NirDiamant/RAG_Techniques` → `fusion_retrieval.py` | Adds BM25 scores in **corpus-index order** to vector scores in **similarity order**. The fusion is wrong. | **Done** — `fsllm.rerank.fuse` (Part 10) combines ranks and carries the chunk with the score, so the misalignment cannot be written. Part 10's first lab reproduces the defect from its description and shows one of five results appearing in either arm's own top five. |
| `ed-donner/llm_engineering` → nDCG in `week5/evaluation/eval.py` | Derives IDCG from the *retrieved* list. **Verified 2026-08-30 and worse than recorded**: the metric is non-monotone in relevance, so retrieving a second relevant document at rank six takes the score from 1.000 to 0.832. A system tuned on it improves by returning fewer results. Its relevance test is also keyword substring containment, the defect Part 09 fixed in `fact_in`. | **Done** — `fsllm.metrics.ndcg_at_k` (Part 11) takes the ideal as a separate argument and `ideal_grades` builds it from the corpus. `rewards_truncation` is the property check; on this curriculum's fifty questions the pool's version fails it on 26 of them. |
| `rohitg00/ai-engineering-from-scratch` | Its "NF4" quantizer is uniform int4; its reranker is a lexical heuristic; its HyDE is a canned template; its LLM-judge is a substring check; its LoRA run trains on `torch.randn` inputs against independent random labels. | Track M4, Parts 10, 24 — and the LLM-judge is **measured** in Part 11: `fsllm.judge.SubstringJudge` scores exactly the majority baseline (lift +0.000, κ +0.115) and grades six of eight fluent wrong answers as right. |
| `Haozhe-Xing/agent_learning` | Listings were never executed; the Langfuse snippets use a removed v2 API and the wrong class name (`LangFuse`; the real one is `Langfuse`). | Part 26 |
| `ed-donner/agents`, `ed-donner/llm_engineering` | Notebooks ship with **zero** saved outputs; several week3/week7 notebooks are a single markdown cell holding a Colab link, so the code is not in the repository at all. | Every notebook here commits its outputs, and CI executes them. |

## Brand assets and fonts

The Cognimata logo, wordmark and palette are the property of Cognimata /
Artavision UG and are **not** covered by this repository's MIT licence. They may
not be reused to identify anything other than Cognimata.

| Asset | Origin | Licence | Notes |
|---|---|---|---|
| `assets/brand/cognimata-*.png` | Cognimata | Proprietary — all rights reserved | Logo and wordmark. The palette in `docs/brand/brand.toml` is sampled from the mark's own gradient. |
| `assets/brand/fonts/DMSans-*.ttf` | [DM Sans](https://github.com/googlefonts/dm-fonts) | SIL Open Font License 1.1 (`assets/brand/fonts/OFL.txt`) | Static Regular/Bold/Italic/BoldItalic instances cut from the upstream variable font at `opsz=14`. OFL permits redistribution, bundled or sold, provided the licence travels with the fonts — it does, in the same directory. |
| `docs/templates/reference.{docx,pptx}` | derived from pandoc's defaults | GPL-2.0-or-later applies to pandoc itself, not to its data files | Pandoc's reference documents are inputs it ships for users to restyle; the restyling and all brand content are ours. |

## Asset licences

Datasets and figures used verbatim under their own permissive terms.

| Asset | From | Licence | Used by |
|---|---|---|---|
| Insurellm knowledge base (76 markdown docs) | `ed-donner/llm_engineering` | MIT | **not vendored** — resolved, see note |
| Insurellm eval set (150 questions) | `ed-donner/llm_engineering` | MIT | **not vendored** — resolved, see note |
| Instruction + DPO datasets (1,100 records each) | `rasbt/LLMs-from-scratch` | Apache-2.0 | Track M3, M5 |
| Judge calibration set | `rasbt/LLMs-from-scratch` | Apache-2.0 | Part 24 |
| Agent trajectory eval cases | `aishwaryanr/awesome-generative-ai-guide` | MIT | Part 25 |
| Memory diagrams (Mermaid source) | `NirDiamant/Agent_Memory_Techniques` | Apache-2.0 | Parts 22–23 |

**The two Insurellm rows are resolved as of Part 11: not vendored, and not
planned.** No Insurellm file is in this tree. Parts 06 to 09 each generate their
own corpus deterministically from a committed script, which is what lets a
chunker change be re-derived offline and what lets one frozen eval set carry
across five parts — Part 10 reproduces Part 08's published numbers on it
exactly, and Part 11's graded metrics reproduce Part 07's for six arms.

Part 11 was the part with a reason to want the 150-question set and declined it
for two reasons, neither of them licensing: its labels are **keywords**, which
is the chunk-shaped label Part 07 established this curriculum cannot use; and it
arrives with a second 76-document corpus, which would end the continuous
measurement Parts 07 to 11 are. The reasoning is in
`parts/part-11-rag-evaluation/REFERENCES.md`. The rows stay so that a future part
reaching for the set finds the decision rather than re-taking it.

---

*Maintained per commit. A new adapted file without a row here is an incomplete
change, and a row that points at a reference-only source is a defect to fix
before merge.*
