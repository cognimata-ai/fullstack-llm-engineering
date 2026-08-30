# Part 10 — references, and what we changed

## Sources the ToC names

| Source | Files read | Licence | What we did |
|---|---|---|---|
| [`ed-donner/llm_engineering`](https://github.com/ed-donner/llm_engineering) | `week5/pro_implementation/{answer,ingest}.py`, `week5/implementation/answer.py`, `week5/knowledge-base/` | MIT | Adapt-freely list. Read 2026-08-30 for the shape of a "pro" pipeline over the naive one. Nothing taken as code: by Part 10 every stage is a measured `fsllm` module and the upgrades are composition over them. What it has no equivalent of is switching an upgrade on *alone* and re-scoring — the pro implementation is a second pipeline rather than a measured delta from the first. |
| [`NirDiamant/RAG_Techniques`](https://github.com/NirDiamant/RAG_Techniques) | `all_rag_techniques/reliable_rag.ipynb`, `all_rag_techniques_runnable_scripts/reranking.py` | **Custom non-commercial** | Reference only. Read 2026-08-30, nothing derived. `reranking.py` is a clean LLM-as-reranker demonstration and never measures whether reranking changed a ranking; `reliable_rag.ipynb` has the closest thing in the pool to a citation check, and it asks a model whether an answer is grounded rather than checking the claim against the passage cited. |
| [`curiousily/AI-Bootcamp`](https://github.com/curiousily/AI-Bootcamp) | `rag-contextual-retrieval.ipynb`, `07.advanced-rag-with-llama-3-in-langchain.ipynb` | **None** | Reference only — an unlicensed repository is the most restrictive state, not the least. Read 2026-08-30, nothing derived. The contextual-retrieval notebook prepends a model-written summary to each chunk, which is the same instinct as Part 07's heading prefix at roughly a thousand times the cost, and it is not measured against not doing it. |

## What we authored, and why

The ToC asks for "four things nothing in the pool provides correctly" and names
the first: **Reciprocal Rank Fusion in plain Python**, because the pool's only
from-scratch fusion is broken. The other three are decided here, per the
convention Parts 06–09 set.

**(1) RRF, and a shape the pool's bug cannot take.** The defect is an index
alignment: BM25 scores in corpus order added to vector scores in similarity
order. `fuse` takes `Ranked` objects holding `Hit`s, and a `Hit` carries the
chunk it scored, so there is no bare parallel array to misalign. The bug is
unrepresentable rather than tested for.

**(2) A reranker measured on both axes it has.** Not "is it better" but *how
much did it move the list* (`promotion`) and *what did the movement cost*
(`depth`, in forward passes per query). Nothing in the pool records either. The
finding is that on this corpus it moves three probes of fifteen and two of those
moves are wrong.

**(3) A citation that is checked against the passage it names.** Part 09's
groundedness check asked whether a claim appeared anywhere in the prompt, which
passes a figure lifted from an unrelated passage. `verify` separates
*misattributed* from *unsupported*, and that distinction is the whole of what a
citation buys over a groundedness score.

**(4) An ablation ladder with intervals.** Each upgrade switched on alone,
scored against Part 09's frozen probes and Part 07's frozen fifty, reported with
a bootstrap interval. Four of the five techniques move nothing, and the chapter
reports that as a result rather than quietly shipping them.

## What running it found

Three things, and two of them refuted the plan.

**The reranking hypothesis was backwards.** This part was designed around "a
reranker cannot recover context the chunker threw away", verified by hand on
three constructed passages: a bare warranty sentence outranks a bare price
sentence for a price question, and a heading-prefixed chunk beats both. Measured
on the corpus, **both shipped chunkers scored 1.000 either way** — a 70-word
window starting at the top of a 200-word product page carries the page's title,
so the failure does not occur here. Isolating it needed a third chunk size, 25
words, at which retrieval alone gets the answering chunk first twice in six and
the same cross-encoder takes it to six in six. The honest finding is the
opposite of the hypothesis: **a reranker is worth exactly the headroom the
retriever left it.**

**The follow-up conversations did not need resolving.** "And for business
accounts?" and "What about the Channel Islands?" read like pronoun follow-ups
and name their subject, so a lexical arm finds the right document with no
history at all — four of five turns passed the "needs resolution" test by
accident. `make_rewrites.py` now verifies the property on BM25 alone and refuses
to write a conversation whose second turn already works.

**The claim scanner extracted digits out of alphanumeric tokens.** `5m` yielded
the claim `5`, and `fact_in` matches on token boundaries, so it then looked for
a standalone `5` in a passage that says `5m` — and reported the answer's own
source sentence as unsupported. Four of seven claims failed against the passage
they were copied from. The fix captures the unit with the figure, so a claim is
extracted in the shape it will be looked for. It was present in Part 09's
`supported` too, and both have a regression test now.

Also worth recording: **the float16 quantisation check is not always clean.**
Parts 07 and 09 moved zero rankings; Part 10's query strings moved one in 57 on
the first pass and two in 279 on the second — 1.8% and 0.7%, under the 2% gate
but not zero. The gate is doing work rather than decorating the script.

## The two fixtures, and why they are different kinds

**The cross-encoder is recorded.** `Xenova/ms-marco-MiniLM-L-6-v2` through
fastembed is ONNX on CPU, about 80MB, no torch, and it runs here — so 20,227
query–passage scores are committed and every configuration replays offline. It
is recorded against *every* chunk of both shipped arms rather than the pairs
some configuration produced, because the ablation changes depth, fusion constant
and fan-out width, and a recording that is a function of the pipeline cannot
survive that.

**The rewrites are authored.** A rewriter is a generative call whose output
moves when a vendor ships a checkpoint, and this machine has neither a key nor a
local model. So `rewrites.json` carries `"source": "authored"` and
`load_rewrites` refuses a file that does not declare one. That is weaker than a
recording and it is the more useful experiment: a hand-written rewrite is close
to the best a rewriter could plausibly produce on a fixed probe set, so what it
buys is an **upper bound**. A ceiling worth less than its latency is a decision
you can take without an API key.

The distinction is the point. Record what is deterministic; author what is not,
and say which you did.

## Changes to `src/fsllm/`

**`fsllm.rerank`** is new: `fuse` and its records (`Ranked`, `Fused`),
`rescued`, the `CrossEncoder` protocol with `RecordedCrossEncoder` and
`fastembed_cross_encoder`, `Reranker`/`Reranked`/`promotion`, and
`FusedRetriever`.

**`fsllm.rewrite`** is new: `Rewrite`, the `Rewriter` protocol,
`IdentityRewriter` (the ablation baseline, a real object rather than a `None`
branch), `RecordedRewriter` with `load_rewrites`, `ModelRewriter` over
`call_structured`, and `MultiQueryRetriever`.

**`fsllm.cite`** is new: `parse_citations`, `split_labelled`,
`checkable_items`, `verify` with `Claim`/`CitationReport`, and `CitingReader`.

**`fsllm.rag`** changed in one place: the number pattern behind `supported` now
captures a figure's unit. See the bug above.

No number Parts 07, 08 or 09 published moves. Part 10's Lab 2 reproduces Part
08's 0.940 and 0.980 exactly, which is the check that says so.

## Known gaps, recorded rather than papered over

**The reranker is off by default and that is a corpus-specific decision.** 145
chunks of 70 words is not where cross-encoders earn their reputation. The flag
and `/ablate` exist so the decision can be retaken rather than inherited.

**`/ablate` measures a ceiling.** It does not call a model, so it reports
whether the answer reached the prompt rather than whether the answer was right.
That is deliberate — a regression check costing twenty-two model calls a row is
a regression check that gets turned off — and it is stated in the output.

**The citation check is lexical.** Figures and names, and it says so. A fluent,
wrong, entirely qualitative sentence with a marker on it verifies clean. Judged
groundedness is Part 11.

**`ModelRewriter` is untested against a live model.** No key and no local model
on this machine, so it is exercised only through its failure path (a malformed
reply degrades to the identity rewrite, never to no retrieval). The authored
ceiling is what the numbers here measure.

**One measurement is missing that would have been worth having:** RRF against
the weighted sum on a corpus where the two arms disagree more than 11% of the
time. Everything in this part points at corpus size as the reason four
techniques did nothing, and this repository has one corpus.
