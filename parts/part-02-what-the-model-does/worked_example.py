"""The five dials, moving real text.

A word-level bigram model over a small embedded corpus. It is a *bad* language
model on purpose: it has no attention, no embeddings and a context of exactly one
token. What it does have is genuine logits, which is all you need to watch
temperature, top-k, top-p and min-p change an output you can read.

Everything is stdlib. No network, no key, no `torch`, no download:

    uv run python parts/part-02-what-the-model-does/worked_example.py

The point is not that this model is good. It is that the sampling layer is
identical whether the logits come from a bigram count or from a 400-billion
parameter transformer -- so you can learn the layer here, for free, in a file you
can read end to end.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict
from itertools import pairwise

# rasbt's chapter-5 demo vector, kept here so the chapter, the notebook and the
# exercise all quote the same nine numbers.
DEMO_VOCAB: tuple[str, ...] = (
    "closer",
    "every",
    "effort",
    "forward",
    "inches",
    "moves",
    "pizza",
    "toward",
    "you",
)
DEMO_LOGITS: tuple[float, ...] = (
    4.51,
    0.89,
    -1.90,
    6.75,
    1.63,
    -1.62,
    -1.89,
    6.28,
    1.79,
)

# A corpus written for this exercise, so nothing here carries a third-party
# licence. Repetitive on purpose: a bigram model needs to see a pair more than
# once before it has an opinion about it.
CORPUS = """
the retrieval system returns documents and the system ranks documents by score .
the agent calls a tool and the agent reads the result and the agent decides .
the model returns tokens and the model returns logits and the sampler picks one .
a budget stops a call before the call is sent and a budget records the cost .
the ladder retries a rate limit and the ladder refuses a bad request .
the evaluation returns a score and the evaluation returns a confidence interval .
the cache returns tokens and the cache reduces the cost of the call .
a chunk carries context and a chunk carries a citation and a chunk carries text .
the trace records a span and the trace records a cost and the trace records time .
the prompt carries instructions and the prompt carries context and the prompt carries examples .
"""


def build_bigram(text: str) -> tuple[list[str], dict[str, Counter[str]]]:
    """Count which words follow which. That is the entire model."""
    words = re.findall(r"[a-z]+|\.", text.lower())
    following: dict[str, Counter[str]] = defaultdict(Counter)
    for current, nxt in pairwise(words):
        following[current][nxt] += 1
    return sorted(set(words)), following


def logits_for(word: str, vocab: list[str], model: dict[str, Counter[str]]) -> list[float]:
    """Turn follow-counts into logits.

    ``log(count + 0.1)`` rather than the raw count: logits live on an additive
    scale, and the smoothing keeps unseen words at a low score instead of
    ``-inf``, so the temperature dial still has something to work with.
    """
    counts = model.get(word, Counter())
    return [math.log(counts.get(candidate, 0) + 0.1) for candidate in vocab]


# --- the sampler (this is Exercise 02's answer, in miniature) ----------------


def softmax(logits: list[float], temperature: float = 1.0) -> list[float]:
    scaled = [value / temperature for value in logits]
    ceiling = max(scaled)  # shift-invariant; prevents exp() overflow
    exponentiated = [math.exp(value - ceiling) for value in scaled]
    total = sum(exponentiated)
    return [value / total for value in exponentiated]


def renormalise(probs: list[float]) -> list[float]:
    total = sum(probs)
    return [value / total for value in probs]


def top_k_filter(probs: list[float], k: int) -> list[float]:
    if k <= 0 or k >= len(probs):
        return probs
    keep = set(sorted(range(len(probs)), key=probs.__getitem__, reverse=True)[:k])
    return renormalise([v if i in keep else 0.0 for i, v in enumerate(probs)])


def top_p_filter(probs: list[float], p: float) -> list[float]:
    if p >= 1.0:
        return probs
    keep: set[int] = set()
    cumulative = 0.0
    for index in sorted(range(len(probs)), key=probs.__getitem__, reverse=True):
        keep.add(index)  # add before testing, so the crossing token survives
        cumulative += probs[index]
        if cumulative >= p:
            break
    return renormalise([v if i in keep else 0.0 for i, v in enumerate(probs)])


def min_p_filter(probs: list[float], min_p: float) -> list[float]:
    if min_p <= 0.0:
        return probs
    bar = min_p * max(probs)
    return renormalise([v if v >= bar else 0.0 for v in probs])


def sample(
    logits: list[float],
    *,
    temperature: float,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    rng: random.Random | None = None,
    seed: int | None = None,
) -> int:
    """Choose one index. Pass ``rng`` to continue a stream, or ``seed`` for a one-shot."""
    rng = rng if rng is not None else random.Random(seed)
    if temperature == 0:
        # Greedy: nothing is drawn, so neither rng nor seed can change the answer.
        return max(range(len(logits)), key=logits.__getitem__)
    probs = min_p_filter(
        top_p_filter(top_k_filter(softmax(logits, temperature), top_k), top_p), min_p
    )
    threshold, cumulative = rng.random(), 0.0
    for index, probability in enumerate(probs):
        cumulative += probability
        if cumulative >= threshold:
            return index
    return max(range(len(probs)), key=probs.__getitem__)


# --- generation -------------------------------------------------------------


def generate(
    start: str,
    vocab: list[str],
    model: dict[str, Counter[str]],
    *,
    n: int = 16,
    seed: int = 0,
    **dials: float,
) -> str:
    rng = random.Random(seed)
    word, out = start, [start]
    for _ in range(n):
        index = sample(logits_for(word, vocab, model), rng=rng, **dials)  # type: ignore[arg-type]
        word = vocab[index]
        out.append(word)
        if word == ".":
            break
    return " ".join(out)


def main() -> None:
    vocab, model = build_bigram(CORPUS)
    print(f"vocabulary: {len(vocab)} words, context: 1 token\n")

    settings: list[tuple[str, dict[str, float]]] = [
        ("greedy (T=0)", {"temperature": 0.0}),
        ("T=0.3  cautious", {"temperature": 0.3}),
        ("T=1.0  as trained", {"temperature": 1.0}),
        ("T=2.0  loose", {"temperature": 2.0}),
        ("T=2.0 + top_k=3", {"temperature": 2.0, "top_k": 3}),
        ("T=2.0 + top_p=0.9", {"temperature": 2.0, "top_p": 0.9}),
        ("T=2.0 + min_p=0.1", {"temperature": 2.0, "min_p": 0.1}),
    ]
    for label, dials in settings:
        print(f"{label:20} {generate('the', vocab, model, seed=7, **dials)}")

    print("\n--- greedy repeats itself forever, which is the whole problem ---")
    print(generate("the", vocab, model, n=24, temperature=0.0))

    print("\n--- same dials, same seed, same text ---")
    for _ in range(3):
        print(generate("the", vocab, model, seed=42, temperature=1.5))

    print("\n--- same dials, different seeds ---")
    for seed in (1, 2, 3):
        print(generate("the", vocab, model, seed=seed, temperature=1.5))


if __name__ == "__main__":
    main()
