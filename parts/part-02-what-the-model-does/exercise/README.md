# Exercise 02 — Same prompt, five dials

Implement the sampler that turns a vector of logits into a chosen token.

No model, no GPU, no `torch`. Nine floats and a random draw — which is the point.
Sampling is not an emergent property of a neural network; it is arithmetic
applied *after* the network has finished, and once you have written it you can
predict what a temperature change does instead of guessing.

## What to build

Edit `starter.py`.

| Function | Does |
|---|---|
| `softmax(logits, temperature)` | logits → probabilities, temperature applied **to the logits** |
| `top_k_filter(probs, k)` | keep the k most likely, renormalise |
| `top_p_filter(probs, p)` | keep the smallest set whose **cumulative** mass reaches p |
| `min_p_filter(probs, min_p)` | keep tokens above `min_p × peak` |
| `sample(logits, ...)` | greedy at `temperature=0`, otherwise softmax → filters → draw |

The logits are rasbt's nine-token chapter-5 vector, so the numbers in the
chapter, the notebook and this grader all agree.

## Five bugs the grader is looking for

Each has a test named after it. If you are stuck, read the test name.

**No max subtraction in softmax.** `exp(1000)` overflows. Subtracting the maximum
first changes nothing mathematically — softmax is shift-invariant — and is the
difference between working code and an `OverflowError`.

**Temperature applied after softmax.** Dividing probabilities by `T` and
renormalising is a different, wrong operation. Temperature scales the *logits*.

**Top-p that can return nothing.** `while cumulative < p: keep` drops everything
when the top token's probability already exceeds `p` — discarding the model's
most confident prediction precisely when it is most confident.

**Top-p that is not cumulative.** Keeping tokens whose *own* probability exceeds
`p` is a different algorithm. It happens to look right on peaked distributions
and falls apart on flat ones.

**Forgetting to renormalise.** After zeroing entries the vector no longer sums to
one, and the draw is silently biased toward whatever index the loop reaches
first.

## Order of operations

```
temperature == 0  ->  argmax, no draw, seed irrelevant
otherwise         ->  softmax(T) -> top_k -> top_p -> min_p -> draw
```

Each filter narrows what the previous one left. `top_k=0`, `top_p=1.0` and
`min_p=0.0` each mean "disabled".

## Run it

```bash
make grade PART=part-02-what-the-model-does
```

Then see the dials move real text:

```bash
uv run python parts/part-02-what-the-model-does/worked_example.py
```

## Done when

The grader passes, and you can say — before running it — what `top_k=1` does to
output variety at `temperature=5.0`, and why.
