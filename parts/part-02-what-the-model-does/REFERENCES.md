# Part 02 — references

Source attribution, and what we changed. Licence classes and the full obligation
list live in the root [`THIRD_PARTY_NOTICES.md`](../../THIRD_PARTY_NOTICES.md).

## Adapted here

### `rasbt/LLMs-from-scratch` — Apache-2.0

`ch05/01_main-chapter-code/ch05.ipynb`, `ch05/01_main-chapter-code/gpt_generate.py`,
`ch02/01_main-chapter-code/ch02.ipynb`

The nine-token vocabulary and its logits vector are taken directly, so the
chapter, the notebook, the worked example and the grader all quote the same
numbers and a reader can check one against another.

**Changed — the significant one:** re-implemented in **stdlib Python instead of
`torch`**. The source's sampling demonstration uses a nine-element tensor and a
handful of tensor operations; the tensor does no work a list cannot do, and
`torch` is present because the surrounding book is building a transformer. We
are not. Pulling an ~800 MB dependency into the main line so nine floats can be
divided by a scalar would be a poor trade and would exclude anyone on a
constrained machine from a part that has no business requiring one. `torch`
belongs in Track M.

**Extended:** the source implements temperature and **top-k only**. Top-p
(nucleus) and min-p are written here — see below.

**Not taken:** the tokenizer chapter's BPE implementation. Our tokenization
section is prose plus the harness's existing estimator; a from-scratch BPE
belongs in Track M1, where it is the topic rather than an aside.

## Written here

| Component | Evidence |
|---|---|
| **Top-p / nucleus sampling** | Absent from all 41 audited repositories. `rasbt` implements top-k only; one other source names top-p in an exercise and never writes it. |
| **Min-p sampling** | Absent from all 41. |
| **The two top-p bugs** | The empty-nucleus case (`while cumulative < p`) and per-token-versus-cumulative filtering. No source implements the algorithm, so no source documents how it fails. |
| **"Temperature 0 is not determinism"** | The float-non-associativity → batch-composition → argmax-flip chain. No source in the pool addresses it; several assert that `temperature=0` is deterministic without qualification. |
| **The bigram worked example** | Written here, over a corpus written here, so the dials move readable text with no model, no download and no third-party licence on the text. |

## A licence discrepancy, recorded rather than resolved

The table of contents lists `tal7aouy/LLM-Engineering`
(`notebooks/phase-1-foundations/01_token_counter.ipynb`,
`02_prompt_playground.ipynb`) as **Adapt** for this part. That repository appears
in **none** of the three licence lists that govern this curriculum — not
adapt-freely, not reference-only, not avoid.

Since copying from a source whose licence has not been verified is the highest-
risk mistake available here, **nothing in this part is derived from it**. The
material it would have supplied — a token counter and a prompt playground — is
small enough to author outright, and was. If that repository's `LICENSE` is later
read and found permissive, this is a gap to fill, not a defect to fix.

## Read but not copied

`curiousily/AI-Bootcamp` → `05.llms-101.ipynb` (**no licence** — the most
restrictive state, not the least). Read for framing only; no code or figure here
derives from it.

## Facts verified against primary sources, not memory

- Sampling parameters (`temperature`, `top_p`, `top_k`) are **removed** on Claude
  Opus 5, Sonnet 5, Fable 5 and the Opus 4.7/4.8 family — HTTP 400, not a
  warning. They remain available on Opus 4.6, Sonnet 4.6 and Haiku 4.5.
- `output_config.effort` (`low` … `max`) is the current control, and it governs
  thinking depth rather than token selection. It is not a temperature substitute.
- The Claude tokenizer introduced with Opus 4.7 produces roughly 1×–1.35× the
  token counts of its predecessor on the same text, so context budgets do not
  transfer across that boundary unmeasured.

## A defect this part found in the build

Pandoc's `pptx` writer exits `0` while silently rearranging content: text placed
**after** a table starts a new slide with no title. Two slides in Part 01 had
already shipped that way. `tools/build_docs.py` now fails the build on a
titleless or body-less slide — see `check_slides()`. Display math is dropped from
slides entirely, which is why the softmax formula appears as a code block there
and as real math in the chapter.
