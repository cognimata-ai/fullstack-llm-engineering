"""Record the encoder for the texts Part 09 adds, and only those.

    uv run --with fastembed python parts/part-09-naive-rag/data/make_embeddings.py

Part 07 recorded 371 texts: the shared corpus chunked three ways, plus the fifty
frozen questions. Part 09 asks that corpus twenty-two **new** questions and adds
a three-document failure corpus, and none of that is in Part 07's file.

The tempting fix is to regenerate one big recording covering both parts. That is
how two files end up claiming the same texts and disagreeing about them a year
later. Instead this file records only what is new and
:class:`fsllm.embed.RecordedEncoder` stacks it on top of Part 07's --
``RecordedEncoder(part07_store, extra=(part09_store,))``. One file per part,
layered, each saying exactly what it covers.

Only ``BAAI/bge-small-en-v1.5`` is recorded here. Part 07 compared two encoders
and found the difference between them smaller than fifty questions can resolve;
Part 09 is not a bake-off and re-recording the loser would be 100KB of file
nothing reads.

The float16 check from Part 07 runs again on this set, and the script refuses to
write a file that fails it. It is the same discipline for the same reason: a
quantisation that moves a ranking makes every downstream number a number about
the quantisation.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PART07 = REPO / "parts" / "part-07-chunking-embeddings"

sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE.parent))

from worked_example import (  # noqa: E402
    failure_chunk_texts,
    load_probes,
    shared_chunk_texts,
)

from fsllm.embed import (  # noqa: E402
    BGE_SMALL,
    Vector,
    VectorStore,
    digest,
    fastembed_encoder,
)

TOP_K = 10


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

    wanted: set[str] = set(shared_chunk_texts())
    wanted.update(failure_chunk_texts())
    wanted.update(probe.question for probe in load_probes())
    texts = sorted(text for text in wanted if text not in already)
    print(f"{len(wanted)} texts wanted, {len(texts)} of them new")

    encoder = fastembed_encoder(BGE_SMALL)
    vectors = dict(zip(texts, encoder.encode(texts), strict=True))
    store = VectorStore.pack(
        model=BGE_SMALL,
        dim=encoder.dim,
        vectors={digest(text): vector for text, vector in vectors.items()},
    )

    chunk_texts = sorted(set(failure_chunk_texts()) & set(texts))
    questions = [p.question for p in load_probes() if p.question in vectors]
    full = [vectors[text] for text in chunk_texts]
    quantised = [store.get(text) for text in chunk_texts]
    moved = sum(
        exact_ranking(vectors[q], full, TOP_K) != exact_ranking(store.get(q), quantised, TOP_K)
        for q in questions
    )
    share = moved / max(1, len(questions))
    print(f"  stored as float16: {len(store.raw):,} bytes")
    print(f"  top-{TOP_K} rankings changed on {moved}/{len(questions)} questions ({share:.1%})")
    if share > 0.02:
        raise SystemExit(
            f"the stored precision moved {share:.1%} of rankings. Widen it. "
            "(Part 07 rejected int8 here at 46%.)"
        )

    stem = HERE / f"vectors-{BGE_SMALL.split('/')[-1]}"
    store.write(stem)
    (HERE / "vectors.json").write_text(
        json.dumps(
            {
                "recorded": True,
                "note": (
                    "The texts Part 09 adds, and only those. Layered over Part 07's "
                    "recording with RecordedEncoder(part07, extra=(part09,)). "
                    "Regenerate after any change to probes.json or to the failures corpus."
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
    print(f"  wrote {stem.name}.bin, {stem.name}.json and vectors.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
