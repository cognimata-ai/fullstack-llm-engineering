% What the model is actually doing
% Part 02 · Stage 1 — Talking to models
% Cognimata · Fullstack LLM Engineering

## A model does not choose a word

- It emits a **score for every token in its vocabulary**
- Something else — code you are about to write — picks one
- That code is the sampler: arithmetic on a vector, one page long

Same model, two settings: careful technical assistant, or fever dream.

::: notes
The sampler wears the mystique of the network behind it. It should not.
:::

## No model, no GPU, no torch

```python
VOCAB = ("closer", "every", "effort", "forward", "inches", "moves", "pizza", "toward", "you")
LOGITS = (4.51, 0.89, -1.90, 6.75, 1.63, -1.62, -1.89, 6.28, 1.79)
```

- The arithmetic is **identical** to what a served model runs
- Only the vector length differs — 9 here, 128,000+ in production
- `torch` belongs in Track M, not in nine floats ÷ a scalar

## Tokens: the unit you are billed in

- A token is **not** a word — English prose ≈ 4 chars/token, code is worse
- Counts are **not portable** between models; Claude's 4.7 tokenizer runs
  1×–1.35× its predecessor on the same text
- Word split across two tokens = two things to the model. That is why it
  miscounts letters — it never saw letters

Part 01's chars ÷ 4 is a *gate*, not a *measurement*. Part 05 wires in the real one.

## Softmax: two bugs, not one formula

```
p_i  =  exp(z_i / T)  /  Σ_j exp(z_j / T)
```

- **Subtract the max first.** Shift-invariant mathematically; the difference
  between working code and `OverflowError` numerically
- **Temperature divides the logits**, not the probabilities. Applying it after
  softmax is a different operation that moves in the right direction by the
  wrong amount

# The dials

## Temperature is the width of the distribution

| `T` | entropy | `p(forward)` | `p(pizza)` |
|---|---|---|---|
| 0.3 | 0.06 | 0.995 | ~0 |
| 1.0 | 0.79 | 0.610 | 0.0002 |
| 5.0 | 2.05 | 0.185 | 0.065 |

::: notes
At T=5 a token the model scored −1.89 lands about 1 time in 15. Temperature
does not add imagination — it makes the model's own low-confidence guesses
reachable. Whether that reads as creativity or as error depends on whether
the model had a good reason for the low score.
:::

## Top-k vs top-p vs min-p

| | keeps | adapts to confidence? |
|---|---|---|
| `top_k` | fixed count | no |
| `top_p` | smallest set reaching cumulative mass | yes |
| `min_p` | tokens ≥ `min_p × p_max` | yes, relative to peak |

::: notes
Confident model, top_k=3 drags in two near-ruled-out tokens. Genuinely torn
over eight options, top_k=3 throws five away. Top-p and min-p both narrow
when the model is confident and widen when it is not.
:::

## Two top-p bugs almost everyone writes

```python
while cumulative < p:  # returns NOTHING when p_max > p
    keep(next_token)
```

- Discards the most confident prediction **because** it was confident
- Add the token, *then* test — the crossing token is part of the nucleus

Second bug: filtering on `p_i >= p` instead of a running total.
Looks right on peaked distributions, collapses on flat ones.

**And renormalise.** A filtered vector no longer sums to 1 — nothing
crashes, the draw is just silently biased.

# Temperature 0 is not determinism

## Your sampler: deterministic. A hosted model: not quite

- Float addition is **not associative** — each intermediate result rounds
- **Batch composition** decides the reduction order, and depends on who
  else is calling in that millisecond
- Tiny last-bit differences **flip argmax on near-ties**, and generation
  is autoregressive, so it diverges from there

```python
>>> values = [1e16, 1.0, -1e16, 1.0]
>>> sum(values), sum(reversed(values))
(2.0, 0.0)
```

## What follows from that

- Never assert an exact string from a hosted model in a test —
  it passes for weeks and fails in CI on a Friday
- Need bit-exact output? That is what Part 01's **fake path** is for
- Report eval results **over repeats** — Part 03 makes this precise

`temperature=0` means low variance, not no variance.

## Where the dials actually exist

| | local | Opus 4.6 & earlier | Opus 5 / Sonnet 5 / 4.7 / 4.8 |
|---|---|---|---|
| `temperature` | yes | yes | **400** |
| `top_p` | yes | yes | **400** |
| `seed` | yes | no | no |
| `effort` | no | yes | yes |

::: notes
`effort` is not the same knob: it changes how much the model thinks, not how
the token is drawn. Trap: temperature=0.0 is falsy, so `if temperature:`
drops the value most likely to have been set on purpose.
:::

## Why greedy loops

```
the agent calls a chunk carries context and
the agent calls a chunk carries context and the
```

- Deterministic given context; bigram context is one token
- Revisit a word → same continuation → cycle

The bigram model is bad on purpose. It makes the failure visible in twelve
words instead of a paragraph.

## What to actually set

- **Extraction / classification:** greedy where allowed. On current Claude
  you cannot — lean on a schema (Part 04) instead of sampling
- **Ordinary prose:** the provider default. It is what the model was tuned against
- **When you do reach:** one truncation method, not three.
  `top_p` 0.9–0.95 *or* `min_p` 0.05–0.1

Then measure. None of this tells you whether users prefer the output — that is Part 03.
