---
title: "What the model is actually doing"
subtitle: "Part 02 · Stage 1 — Talking to models"
author: "Cognimata · Fullstack LLM Engineering"
---

# After the network stops

A language model does not choose a word. It emits a score for every word in its
vocabulary, and something else — code you can read, code you are about to
write — picks one.

That code is the sampler, and it is the reason the same model can be a careful
technical assistant at one setting and a fever dream at another. It is also the
part of the stack people reason about worst, because it wears the mystique of
the network it sits behind. It should not. It is arithmetic on a vector, it fits
on one page, and by the end of this part you will have written it.

Eight hours. No GPU, no model download, and — deliberately — no `torch`.

## Why there is no model in this part

rasbt's chapter-5 demonstration of sampling uses a nine-element tensor and a
handful of `torch` operations. The tensor is doing no work that a Python list
cannot do; `torch` is there because the surrounding book is building a
transformer.

We are not, here. Track M is where `torch` belongs. Pulling an 800-megabyte
dependency into the main line so that nine floats can be divided by a scalar
would be a poor trade, and it would quietly exclude anyone on a constrained
machine from a part that has no business requiring one.

So: nine floats, `math`, and `random`. The arithmetic is identical to what a
served model runs. Only the length of the vector differs — 9 here, 128,000 or
more in production — and nothing in the logic cares.

Here is the vector, borrowed from rasbt so that the chapter, the notebook and
the grader all quote the same numbers:

```python
VOCAB = ("closer", "every", "effort", "forward", "inches", "moves", "pizza", "toward", "you")
LOGITS = (4.51, 0.89, -1.90, 6.75, 1.63, -1.62, -1.89, 6.28, 1.79)
```

A model that has just read *"every effort moves"* produced these. Note that they
are not probabilities: two are negative, and they sum to nothing meaningful.

## Before the logits: tokens

One layer sits underneath everything above, and it is the layer you are billed
in.

A model does not read characters and does not read words. It reads **tokens** —
entries in a fixed vocabulary, learned from a corpus before training began. For
current models that vocabulary is built by byte-level BPE: start from raw bytes,
repeatedly merge the most frequent adjacent pair, stop at a target size. The
result is a vocabulary in which common words are single tokens, rare words are
several, and any byte sequence at all can be represented — which is why a
tokenizer never fails on emoji, on Cyrillic, or on a corrupted PDF extraction.

Three consequences that will cost you money or correctness if you skip them.

**A token is not a word.** English prose averages roughly four characters per
token, so a 1,000-word document is not 1,000 tokens; it is closer to 1,300. Code
is worse — punctuation and indentation fragment heavily. Non-Latin scripts are
worse still: text that a byte-level tokenizer must spell out in multiple bytes
per character can run several times the token count of the equivalent English.
If you are pricing a workload from a word count, you are under by a third at
best.

**Token counts are not portable between models.** Each model family has its own
vocabulary. The same paragraph tokenizes differently under Claude's tokenizer
than under a Llama tokenizer, and differently again between Claude generations —
the tokenizer introduced with Opus 4.7 produces roughly 1× to 1.35× the counts of
its predecessor for the same text. A context budget measured against one model
does not transfer to another. Re-measure.

**The boundary is invisible and it matters.** Tokens are what the model attends
over, so a word split across two tokens is two things to the model, not one.
This is the mechanism behind the classic party trick where a model miscounts the
letters in a word: it never saw the letters. It saw two vocabulary entries.

Which brings us back to Part 01. The harness estimates tokens as characters
divided by four, and that estimate is deliberately quarantined — its only
consumer is a worst-case budget reservation that errs toward refusing a call.
Anywhere the number actually matters, you need the real one, and the real one
comes from the tokenizer or from the provider's `count_tokens` endpoint. Part 05
wires that in, when a context budget starts to bind.

The estimate is fine for a gate. It is not fine for a measurement, and the
distinction between the two is worth internalising now: a number that only has
to be *conservative* and a number that has to be *right* are different numbers,
and conflating them is how a budget silently stops working.

## Logits to probabilities

Softmax exponentiates and normalises:

$$p_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}$$

Two things about the implementation matter more than the formula.

**Subtract the maximum first.** Softmax is shift-invariant — adding a constant
to every logit leaves the result unchanged, because the constant factors out of
numerator and denominator alike. That invariance is not a curiosity; it is a
numerical necessity. Real logits reach into the hundreds, `exp(1000)` overflows a
float, and the fix is to subtract the maximum so the largest exponent is exactly
`exp(0) = 1`. Every production softmax does this. Every naive one crashes on its
first unusual input.

**Temperature divides the logits, not the probabilities.** `T` appears inside the
exponent. Dividing the *probabilities* by `T` and renormalising is a different
operation with a different result — it is a valid transformation of a
distribution, just not this one. The mistake survives casual testing because
both versions move in the right direction; they simply move by different amounts.

Run softmax on the vector above and two tokens — `forward` and `toward` — hold
about 96% of the mass. The model is confident. That fact is what the truncation
parameters below are all reacting to.

## Temperature

Temperature is the width of the distribution.

As `T → 0`, the exponent of the largest logit dominates everything else and the
distribution collapses onto a point mass at the argmax. As `T → ∞`, all
exponents converge and the distribution flattens toward uniform. At `T = 1` you
get the distribution the model was trained to produce.

| `T` | Entropy | `p(forward)` | `p(pizza)` |
|---|---|---|---|
| 0.3 | 0.06 | 0.995 | 0.0000000 |
| 1.0 | 0.79 | 0.610 | 0.0002 |
| 2.0 | 1.51 | 0.311 | 0.0106 |
| 5.0 | 2.05 | 0.185 | 0.0653 |

At `T = 5`, `pizza` — a token the model scored at −1.89, well below every
alternative — gets picked roughly one time in fifteen. That is what "creative"
settings actually buy: not novel insight, but a real chance of a token the model
thought was wrong.

The framing to keep is that temperature does not make a model more imaginative.
It makes the model's own low-confidence guesses reachable. Whether that reads as
creativity or as error depends entirely on whether the model had a good reason
for the low score.

## Truncation: three ways to narrow the field

Temperature alone has an unpleasant property: it raises the probability of
*every* unlikely token, including the ones that are unlikely because they are
nonsense. Truncation removes them from consideration first, so that raising the
temperature explores among plausible options rather than among all of them.

### Top-k

Keep the `k` highest-probability tokens, zero the rest, renormalise.

Simple, and its weakness is exactly its simplicity: `k` is fixed regardless of
what the distribution looks like. When the model is certain, `top_k=3` drags in
two candidates it had all but ruled out. When the model is genuinely torn
between eight options, `top_k=3` throws five of them away.

### Top-p, or nucleus sampling

Keep the smallest set of tokens whose **cumulative** probability reaches `p`.

This adapts. A confident distribution reaches `p=0.9` in one or two tokens; a
flat one needs a dozen. The candidate set widens and narrows with the model's
own confidence, which is almost always the behaviour you want.

Two implementation traps, and the grader tests both by name.

*It is cumulative, not per-token.* Keeping tokens whose own probability exceeds
`p` is a different algorithm. It looks correct on peaked distributions — where
the top token often does exceed `p` — and collapses on flat ones, where it can
keep nothing at all.

*It must never return an empty set.* The loop

```python
while cumulative < p:
    keep(next_token)
```

keeps nothing when the top token's probability already exceeds `p`. Set
`p = 0.5` against a distribution whose leader holds 0.9, and you have discarded
the model's most confident prediction precisely because it was confident. The
fix is to add the token *before* testing the threshold, so the token that
crosses it is part of the nucleus — which is also what the parameter means, since
otherwise the surviving mass would be strictly below `p`.

### Min-p

Keep tokens whose probability is at least `min_p × p_max`.

The threshold is relative to the peak, so it scales with confidence in a way
top-p does not quite manage. When the leading token holds 0.9, a `min_p` of 0.1
sets the bar at 0.09 and almost nothing survives. When the leader holds 0.2, the
bar drops to 0.02 and the field stays open.

Neither rasbt nor any other repository in the audited pool implements top-p or
min-p — one names top-p in an exercise and never writes it. Both are written
from scratch here.

### Combining them

Order: `top_k`, then `top_p`, then `min_p`, then draw. Each narrows what the
previous one left, so the result is the intersection. In practice you pick one
truncation method and a temperature; stacking all three is a way of arriving at
`top_k=1` by accident.

And after any filter, **renormalise**. A vector with zeroed entries no longer
sums to one, and a cumulative draw over it is silently biased toward whichever
index the loop reaches first. Nothing crashes. The distribution is simply not
the one you asked for.

## Temperature 0 is not determinism

Set `temperature=0` and your sampler becomes deterministic: it returns the
argmax, no distribution is built, no random number is drawn, and the seed cannot
matter. That much is provable, and there is a test asserting it.

Now set `temperature=0` on a hosted model, send the same prompt twice, and you
may get two different answers. This surprises people, and the explanation is not
that the provider is lying about the parameter.

**Floating-point addition is not associative.** `(a + b) + c` and `a + (b + c)`
can differ in the last bits, because each intermediate result is rounded. This
is not a bug in anyone's code; it is what finite-precision arithmetic is.

```python
>>> sum([1e16, 1.0, -1e16, 1.0])
2.0
>>> sum(reversed([1e16, 1.0, -1e16, 1.0]))
0.0
```

**Batch composition changes the order.** A served model processes many requests
together. The shape of that batch — how many requests, of what lengths, from
whom — determines how the matrix multiplications are tiled and therefore the
order in which partial sums are accumulated. Your request is batched with
whoever else happened to be calling in that millisecond, so the reduction order
is, from your point of view, arbitrary.

**Tiny differences flip argmax on near-ties.** The two effects above perturb
logits in the last bits. Almost always this changes nothing. But when two
candidate tokens are nearly tied — which happens constantly during generation —
a last-bit difference is enough to reverse their order. One token differs, and
because generation is autoregressive, the continuation diverges from there.

There are further contributors: mixture-of-experts routing can depend on batch
composition, and providers deploy new model builds behind stable names. But the
floating-point argument is sufficient on its own, and it is the one that cannot
be engineered away without giving up batching.

So `temperature=0` means *low variance*, not *no variance*. Three practical
consequences:

- Do not build a test that asserts an exact string from a hosted model. It will
  pass for weeks and fail in CI on a Friday.
- When you need bit-exact reproducibility — for a regression test, or a
  committed notebook output — use the fake path from Part 01. That is what it is
  for.
- When you report an eval result, report it over repeats. Part 03 makes this
  precise: a single-run difference between two prompts is frequently noise, and
  there is arithmetic for deciding whether yours is.

## Where the dials actually exist

Part 01 established that a facade hiding a real difference is lying. Here is the
difference it refuses to hide.

| | Local (Ollama) | Claude Opus 4.6 & earlier | Claude Opus 5, Sonnet 5, Fable 5, Opus 4.7/4.8 |
|---|---|---|---|
| `temperature` | yes | yes | **removed — HTTP 400** |
| `top_p` | yes | yes | **removed — HTTP 400** |
| `seed` | yes | no | no |
| `effort` | no | yes | yes |

Sampling parameters were removed on the current generation. The replacement is
`output_config.effort` — `low` through `max` — which controls how much the model
thinks rather than how it samples. They are not equivalent knobs, and pretending
otherwise would be its own kind of lie: `effort` changes the amount of
computation spent reaching an answer; temperature changes how the final token is
drawn.

The harness raises `ConfigError` naming `effort` rather than dropping the
parameter, and this part's capstone refuses at *startup* rather than on the first
turn — because discovering the incompatibility after four turns of a metered
conversation is worse than discovering it before the first.

Note the trap in writing that check yourself: `temperature=0.0` is falsy, so
`if temperature:` lets it through to a 400. The value most likely to be set
deliberately is the one a truthiness test drops.

## Why greedy decoding loops

Run the worked example at `temperature=0` and watch:

```
the agent calls a chunk carries context and the agent calls a chunk carries context and the
```

Greedy decoding is deterministic given the context, and a bigram model's context
is one token — so once it revisits a word, it must produce the same continuation.
The output enters a cycle and stays there.

Real models have longer context and do not cycle this crudely, but the pressure
is the same, and it is why pure greedy decoding is rare outside classification.
The usual answers are a little temperature, a truncation method, or an explicit
repetition penalty that lowers the logit of tokens already emitted.

The bigram model here is bad on purpose, and its badness is the point: it makes
a failure mode visible in twelve words that would take a paragraph to spot in a
good model's output.

## Seeing the distribution

Everything above describes a vector you never normally look at. You can, and it
is worth doing once.

Most providers can return **logprobs** — the log-probability of each chosen
token, and often of the top few alternatives at each position. On the local
path, Ollama's OpenAI-compatible endpoint exposes `logprobs` and `top_logprobs`
on a completion. What comes back is exactly the object this chapter has been
manipulating, sampled at each step of a real generation.

Two things it is genuinely good for:

**Confidence, per token.** A generation where every chosen token had probability
0.99 is a model reciting something it knows. One where the chosen tokens sat at
0.3, with three plausible alternatives each, is a model improvising. That
distinction is invisible in the text and obvious in the logprobs, and it is the
basis of several cheap hallucination heuristics — a factual claim assembled from
low-probability tokens deserves more scepticism than one that was nearly
inevitable.

**Debugging a truncation setting.** If `top_p=0.9` is producing dull output, the
logprobs tell you whether it is because the nucleus collapses to one token most
of the time. You can see the candidate set rather than inferring it from the
prose.

What logprobs are *not* is a calibrated probability that the answer is correct.
The number is the model's confidence in the next token given everything before
it, which is a statement about text continuation, not about the world. A model
can be supremely confident in the next token of a fluent falsehood — indeed that
is precisely what a fluent falsehood is. Part 24 deals with calibration properly.

## What to actually set

For deterministic-ish extraction, classification and structured output: greedy,
or as close as the provider allows. On the local path, `temperature=0`. On
current Claude models you cannot set it, so lean on a schema — Part 04 — rather
than on sampling.

For ordinary assistant prose: the provider default. `temperature=1` with the
model's own defaults is what it was tuned against, and reaching for the dials
before you have an eval that shows a problem is how people spend a week tuning
noise.

When you do reach for them: one truncation method, not three. `top_p` between
0.9 and 0.95, or `min_p` around 0.05 to 0.1, and leave the other disabled.

And measure. Everything above is a statement about distributions, and none of it
tells you whether your users prefer the output. That is Part 03.

## What you have at the end

Softmax, top-k, top-p and min-p written from scratch, in stdlib Python, verified
by 41 assertions including the two top-p bugs almost everyone writes. A bigram
model that shows the dials moving text you can read. And a v0.2 chat product
whose sampling controls refuse, at startup, to pretend they work on a model that
removed them.

Next: prompting as something you measure rather than argue about — and how many
eval cases you need before a 73% to 93% jump means anything at all.
