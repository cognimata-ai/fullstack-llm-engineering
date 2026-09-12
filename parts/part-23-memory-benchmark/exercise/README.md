# Exercise 23 — benchmark a memory system, and audit the benchmark

```bash
make grade PART=part-23-memory-benchmark      # red until you finish
```

Twelve functions in `starter.py`. **None of them needs a model, a key, a network
or anything installed.** Every number in this part is arithmetic over a question
set, a rate table and a set of recorded requests — which is the point, because a
benchmark you can only run with somebody's credit card is a benchmark nobody
re-runs.

`fixtures.py` holds the records, the constants and six given helpers —
`mentions`, `words`, `tokens_of`, `common_prefix`, `token_f1` and
`category_counts`. The exercise is the benchmark, not notation.

---

## Group one — is the instrument sound?

Before running anything against a benchmark, check the benchmark.

**`derive_names`** — LoCoMo's five question categories are integers in the data
and are named nowhere in it, so every name in circulation is somebody's reading.
Derive your own from what the questions carry. The rule is in the docstring and
it is decidable: no answers at all means adversarial, dated answers mean
temporal, and the rest sort on how many evidence turns they cite.

**`disagreements`** — run your derivation against the mapping in circulation
(`NOTEBOOK_NAMES`). Three of five differ. Per-category scores are the *whole*
diagnostic claim of a benchmark shaped like this one, so with the names wrong a
system weak at multi-hop reads as weak at single-hop and gets the opposite
repair.

**`apply_protocol`** — a benchmark is a dataset **and** a protocol, and only one
of them gets shipped. LoCoMo's own harness appends *"Use DATE of CONVERSATION to
answer with an approximate date"* to every temporal question and turns every
adversarial one into a forced two-way choice. Ask the raw question instead and
the temporal column scores a date the model was never told to produce.

**`rewards_brevity`** — take a prediction that is already perfect, add one more
true and relevant clause, re-score. Token-F1 and BLEU-1 both go **down**, because
both divide by the length of the prediction. Part 11's `rewards_truncation` at a
new boundary: a metric you can improve by saying less is one a system will learn
to say less for. The presence check is the control, and it cannot fall.

## Group two — the ceiling, then the score

**`information_ceiling`** — is the answer in this arm's context *at all*? Set
membership. No reader, no model, nothing that moves when a vendor ships a
checkpoint. Compute it first: a score published without its ceiling cannot say
whose shortfall it is.

An adversarial question counts as reachable for **every** arm. Abstaining is
always available, so an arm that scores badly there has no excuse.

**`verdict`** and **`score_arm`** — two scoring rules, and collapsing them into
one is how a benchmark makes an abstention look like a failure to answer.

**`extraction_gap`** — ceiling minus score. It is the *reader's* loss rather than
the memory's, and it is **not a constant across arms**: it grows with the amount
of context handed over, because a reader ranking four hundred candidate sentences
is choosing among four hundred distractors.

## Group three — the bill

**`hit_tokens`** — a prompt cache is a **prefix** match. Text two requests have
in common further in is worth nothing.

**`price`** — both bases. On the cached basis, a prefix shorter than
`spec.cache_min_tokens` is ignored **with no error**: nothing is read back and
every token is charged at the 1.25x write premium instead. An arm whose prefix
moves therefore pays 25% *more* for caching than for not caching, and the two
fixtures `STABLE` and `MOVING` are there to make you see it.

`cache_min_tokens` is per model and not monotonic — 512 on Opus 5, 4096 on Opus
4.6. Read it from the spec you are handed; never from memory.

**`dominated`** — an arm is beaten outright when another is at least as accurate
and strictly cheaper. Run it on `ROWS` and notice which arm is on that list.

**`crossing`** — two cost curves, and the depth at which they meet. Return `None`
when they do not cross inside the range you were given. `None` is not "they never
cross": extrapolating is a separate question and a separate claim, and mixing the
two is how a projection gets quoted as a measurement.

---

## What you should be able to say afterwards

- Why per-category scores are worthless without the category names being right,
  and how to derive them with no model.
- Why a benchmark's score column and its cost column can order the arms
  differently, and which one the prompt cache decides.
- Why the arm with the most context in front of it is the worst at saying *"that
  was never said"* — and why the category that measures it is the one everybody
  excludes.
- The difference between a ceiling and a score, and why publishing the second
  without the first attributes the reader's failures to the memory.

The reference answer is in `solution.py`. Read it after you have finished, not
before: the second group in particular is easy to get *almost* right.
