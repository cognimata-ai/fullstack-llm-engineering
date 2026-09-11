"""Record the encoder for the texts Part 22 adds, and only those.

    uv run --with fastembed python parts/part-22-agent-memory/data/make_embeddings.py

Part 22's texts are a conversation, not a corpus: sixteen extracted statements,
fourteen authored summaries, twenty probe questions and the statements in the
conflict set. None of them is in any earlier recording, and none of the earlier
recordings' texts is needed here.

Layers over Part 07's store the way Parts 09, 10 and 12 do --
``RecordedEncoder(part07, extra=(part09, part22))`` -- rather than regenerating
one big file. Two files claiming the same text is a drift waiting to happen.

The float16 check from Part 07 runs again, and the answer **does not transfer**.
Part 07 measured float16 as moving no top-10 ranking over 371 corpus chunks. Over
*sixteen* extracted statements it moves one of twenty questions at ``k >= 8`` and
none at ``k <= 5`` -- because a memory store's items are near-duplicates of each
other by construction ("the user's courier is X", "the user's courier is Y"), so
the gaps a ranking is made of are smaller than the ones between two articles.
Part 08 wrote the general rule for index parameters: quote a parameter with the
``n`` it was measured at, or do not quote it. The same holds for a quantisation.

So the gate here is at the ``k`` the store actually retrieves (:attr:`
fsllm.memory.SemanticMemory.k`, five), the deeper number is printed rather than
hidden, and a second gate checks the thing this part reports: every labelled
conflict pair must fall the same side of 0.85 stored as it does at full
precision. They all do, to five decimal places, so the headline finding is about
the threshold and not about the file format.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PART07 = REPO / "parts" / "part-07-chunking-embeddings"

sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

import conversation_source as source  # noqa: E402

from fsllm.embed import (  # noqa: E402
    BGE_SMALL,
    Vector,
    VectorStore,
    cosine,
    digest,
    fastembed_encoder,
)

TOP_K = 10
RETRIEVE_K = 5
"""What :class:`fsllm.memory.SemanticMemory` actually retrieves."""
DUPLICATE_AT = 0.85


def wanted_texts() -> list[str]:
    """Every text this part ever asks an encoder about.

    The turn texts are in here, and leaving them out was a real bug found by
    running the generator rather than by reading it. A retrieving policy embeds
    **the current turn as a query on every turn** -- that is what makes its
    prefix unstable, which is the part's own finding -- so a recording covering
    only the stored statements and the probe questions breaks on turn one.
    Part 19 recorded the same class of defect: a recording that covers half of
    what the code issues is worse than none, because the fallback is silent.
    """
    texts: set[str] = set()
    for statements in source.STATEMENTS.values():
        texts.update(statements)
    texts.update(source.SUMMARIES.values())
    texts.update(probe[1] for probe in source.PROBES)
    for left, right in source.CONFLICTS:
        texts.update((left, right))
    texts.update(text for _role, text in source.EXCHANGES)
    return sorted(texts)


def exact_ranking(query: Vector, matrix: list[Vector], k: int) -> list[int]:
    scored = [
        (sum(a * b for a, b in zip(query, vector, strict=True)), position)
        for position, vector in enumerate(matrix)
    ]
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    return [position for _, position in scored[:k]]


def main() -> int:
    already = VectorStore.read(PART07 / "data" / f"vectors-{BGE_SMALL.split('/')[-1]}")
    print(f"Part 07's recording covers {len(already)} texts")

    wanted = wanted_texts()
    texts = [text for text in wanted if text not in already]
    print(f"{len(wanted)} texts wanted, {len(texts)} of them new")

    encoder = fastembed_encoder(BGE_SMALL)
    vectors = dict(zip(texts, encoder.encode(texts), strict=True))
    store = VectorStore.pack(
        model=BGE_SMALL,
        dim=encoder.dim,
        vectors={digest(text): vector for text, vector in vectors.items()},
    )

    # Ranking stability, as Part 07 requires of any stored precision -- but at
    # the depth the store retrieves at, and printed at two other depths so the
    # reader can see that the answer depends on which one you ask about.
    facts = sorted({s for group in source.STATEMENTS.values() for s in group} & set(texts))
    questions = [p[1] for p in source.PROBES if p[1] in vectors]
    full = [vectors[text] for text in facts]
    quantised = [store.get(text) for text in facts]
    print(f"  stored as float16: {len(store.raw):,} bytes over {len(facts)} statements")
    for depth in (RETRIEVE_K, 8, TOP_K):
        moved = sum(
            exact_ranking(vectors[q], full, depth) != exact_ranking(store.get(q), quantised, depth)
            for q in questions
        )
        mark = "  <- the depth the store uses" if depth == RETRIEVE_K else ""
        print(f"    top-{depth:<2d} rankings changed on {moved}/{len(questions)}{mark}")
    moved = sum(
        exact_ranking(vectors[q], full, RETRIEVE_K)
        != exact_ranking(store.get(q), quantised, RETRIEVE_K)
        for q in questions
    )
    share = moved / max(1, len(questions))
    if share > 0.02:
        raise SystemExit(
            f"the stored precision moved {share:.1%} of top-{RETRIEVE_K} rankings. "
            "Widen it. (Part 07 rejected int8 at 46% on its own corpus.)"
        )

    # Band stability. Every conflict pair must land the same side of 0.85 at
    # float16 as at full precision, or the headline finding is about the
    # quantisation rather than about the threshold.
    flipped = []
    for left, right in source.CONFLICTS:
        exact = cosine(vectors[left], vectors[right])
        stored = cosine(store.get(left), store.get(right))
        if (exact >= DUPLICATE_AT) != (stored >= DUPLICATE_AT):
            flipped.append((left, exact, stored))
    print(f"  conflict pairs crossing {DUPLICATE_AT} under quantisation: {len(flipped)}")
    if flipped:
        for text, exact, stored in flipped:
            print(f"    {exact:.4f} -> {stored:.4f}  {text[:60]}")
        raise SystemExit("a conflict pair changed band. Widen the stored precision.")

    stem = HERE / f"vectors-{BGE_SMALL.split('/')[-1]}"
    store.write(stem)
    (HERE / "vectors.json").write_text(
        json.dumps(
            {
                "recorded": True,
                "note": (
                    "The texts Part 22 adds: extracted statements, authored summaries, "
                    "probe questions and the conflict set. Layered over Part 07's "
                    "recording with RecordedEncoder(part07, extra=(part22,)). "
                    "Regenerate after any change to conversation_source.py."
                ),
                "model": BGE_SMALL,
                "texts": len(texts),
                "layers_over": "parts/part-07-chunking-embeddings/data/vectors-bge-small-en-v1.5",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {stem.name}.bin and vectors.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
