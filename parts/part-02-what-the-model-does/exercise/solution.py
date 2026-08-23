"""Exercise 02 — the five dials. Reference solution.

Implement the sampler that turns a vector of logits into a chosen token.

No model, no GPU, no `torch`: everything here is arithmetic over a short list of
floats, which is the whole point. Sampling is not a mysterious property of a
neural network -- it is nine numbers and a random draw, and once you have
written it you can predict what a temperature change will do instead of
guessing.

Read this after your own attempt passes, not before.
"""

from __future__ import annotations

import random

# The vocabulary and logits from rasbt's chapter 5 demo, re-used so the numbers
# in the chapter, the notebook and this grader all agree.
VOCAB: tuple[str, ...] = (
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

LOGITS: tuple[float, ...] = (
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


# --- your work --------------------------------------------------------------


def softmax(logits: list[float], temperature: float = 1.0) -> list[float]:
    """Turn logits into a probability distribution.

    Args:
        logits: Raw scores, one per vocabulary entry.
        temperature: Divides the logits **before** exponentiating. Lower values
            sharpen the distribution, higher values flatten it. Must be > 0;
            temperature 0 is handled by :func:`sample`, not here.

    Returns:
        Probabilities in the same order as ``logits``, summing to 1.0.

    Note:
        Subtract the maximum logit before calling ``exp``. It changes nothing
        mathematically -- softmax is shift-invariant -- and it is the difference
        between working code and an ``OverflowError`` on a large logit.
    """
    if temperature <= 0:
        raise ValueError("temperature must be > 0; temperature 0 is greedy, see sample()")
    scaled = [value / temperature for value in logits]
    # Shift-invariant, so this changes nothing mathematically and everything
    # numerically: exp(1000) overflows, exp(1000 - 1000) does not.
    ceiling = max(scaled)
    exponentiated = [pow(2.718281828459045, value - ceiling) for value in scaled]
    total = sum(exponentiated)
    return [value / total for value in exponentiated]


def top_k_filter(probs: list[float], k: int) -> list[float]:
    """Keep the ``k`` highest probabilities, zero the rest, renormalise.

    Args:
        probs: A probability distribution.
        k: How many candidates survive. ``k <= 0`` or ``k >= len(probs)`` means
            no filtering at all.

    Returns:
        A distribution that still sums to 1.0, with all but ``k`` entries zero.
    """
    if k <= 0 or k >= len(probs):
        return list(probs)
    survivors = sorted(range(len(probs)), key=probs.__getitem__, reverse=True)[:k]
    kept = set(survivors)
    filtered = [value if index in kept else 0.0 for index, value in enumerate(probs)]
    total = sum(filtered)
    return [value / total for value in filtered]


def top_p_filter(probs: list[float], p: float) -> list[float]:
    """Nucleus sampling: keep the smallest set whose probability mass reaches ``p``.

    Sort descending, accumulate, and stop once the running total reaches ``p``.
    The token that crosses the threshold is **kept** -- otherwise the surviving
    mass would be strictly below ``p``, which is not what the parameter means.

    Args:
        probs: A probability distribution.
        p: Cumulative mass to retain, in ``(0, 1]``. ``p >= 1`` keeps everything.

    Returns:
        A renormalised distribution.

    Note:
        The highest-probability token must **always** survive, even when its own
        probability already exceeds ``p``. A naive "keep while cumulative < p"
        loop returns an empty set in exactly that case -- which is the most
        confident prediction the model made, and the one you least want to drop.
    """
    if p >= 1.0:
        return list(probs)
    order = sorted(range(len(probs)), key=probs.__getitem__, reverse=True)

    kept: set[int] = set()
    cumulative = 0.0
    for index in order:
        # Add first, then test. The token that crosses the threshold is part of
        # the nucleus -- stopping before it leaves less than p of the mass.
        kept.add(index)
        cumulative += probs[index]
        if cumulative >= p:
            break

    # The loop above always adds `order[0]`, which is what guarantees the most
    # confident token survives even when its own probability exceeds p.
    filtered = [value if index in kept else 0.0 for index, value in enumerate(probs)]
    total = sum(filtered)
    return [value / total for value in filtered]


def min_p_filter(probs: list[float], min_p: float) -> list[float]:
    """Keep tokens whose probability is at least ``min_p`` times the maximum.

    Unlike top-p, the threshold is **relative to how confident the model is**.
    When one token has 0.9 the bar is high and few survive; when the top token
    has 0.2 the model is unsure and the bar drops with it.

    Args:
        probs: A probability distribution.
        min_p: Fraction of the peak probability, in ``[0, 1]``. ``0`` disables.

    Returns:
        A renormalised distribution. The maximum always survives.
    """
    if min_p <= 0.0:
        return list(probs)
    peak = max(probs)
    threshold = min_p * peak
    filtered = [value if value >= threshold else 0.0 for value in probs]
    total = sum(filtered)
    if total == 0.0:  # pragma: no cover - unreachable while peak >= threshold
        return list(probs)
    return [value / total for value in filtered]


def sample(
    logits: list[float],
    *,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    seed: int | None = None,
) -> int:
    """Choose one index from ``logits``.

    Order of operations, which is the part people get wrong:

    1. ``temperature == 0`` is **greedy** -- return ``argmax`` and draw nothing.
       Dividing by zero is not the answer, and neither is a tiny epsilon.
    2. Otherwise: softmax at ``temperature``, then ``top_k``, then ``top_p``,
       then ``min_p``. Each filter narrows what the previous one left.
    3. Draw from the surviving distribution.

    Args:
        logits: Raw scores.
        temperature: ``0`` for greedy; otherwise a positive scale.
        top_k: Keep the k most likely. ``0`` disables.
        top_p: Keep the smallest set reaching this mass. ``1.0`` disables.
        min_p: Keep tokens above this fraction of the peak. ``0.0`` disables.
        seed: Makes the draw reproducible. ``None`` uses global randomness.

    Returns:
        The chosen index into ``logits``.
    """
    if temperature == 0:
        # Greedy. No distribution is built and no random number is drawn, so a
        # seed cannot change the answer -- which is the point of greedy.
        return max(range(len(logits)), key=logits.__getitem__)

    probs = softmax(logits, temperature)
    probs = top_k_filter(probs, top_k)
    probs = top_p_filter(probs, top_p)
    probs = min_p_filter(probs, min_p)
    return draw(probs, random.Random(seed))


def draw(probs: list[float], rng: random.Random) -> int:
    """Draw one index from a distribution.

    Provided as a hint, and used by the grader to check your filters in
    isolation: walk the cumulative sum until it passes a uniform sample.
    """
    threshold = rng.random()
    cumulative = 0.0
    for index, probability in enumerate(probs):
        cumulative += probability
        if cumulative >= threshold:
            return index
    # Floating-point drift can leave the total a hair under 1.0.
    return max(range(len(probs)), key=probs.__getitem__)
