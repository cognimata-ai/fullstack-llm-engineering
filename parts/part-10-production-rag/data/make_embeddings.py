"""Record the encoder for the query strings Part 10 adds.

    uv run --with fastembed python parts/part-10-production-rag/data/make_embeddings.py

Part 07 recorded 371 texts and Part 09 layered 56 more on top. Part 10 adds
rewritten and fanned-out queries, which are new strings the dense arm has to
encode, and ten follow-up turns.

Only the new ones are recorded. ``RecordedEncoder`` stacks the three files --
``RecordedEncoder(part07, extra=(part09, part10))`` -- so no file claims a text
another file already covers, which is how two recordings end up disagreeing
about the same string a year later.

The chunk texts need no new recording: Part 10 does not add a chunker, and both
of its arms are Part 07's, already covered.

The float16 check from Part 07 runs again, and the script refuses to write a
file that fails it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PART07 = REPO / "parts" / "part-07-chunking-embeddings" / "data"
PART09 = REPO / "parts" / "part-09-naive-rag" / "data"

sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE.parent))

from worked_example import ARM, NARROW_ARM, all_queries, chunk_texts  # noqa: E402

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
    stem = f"vectors-{BGE_SMALL.split('/')[-1]}"
    already = [VectorStore.read(PART07 / stem), VectorStore.read(PART09 / stem)]
    covered = sum(len(store) for store in already)
    print(f"Parts 07 and 09 cover {covered} texts between them")

    wanted = set(all_queries())
    wanted.update(chunk_texts(NARROW_ARM))
    texts = sorted(text for text in wanted if not any(text in store for store in already))
    print(f"{len(wanted)} texts wanted (queries plus the narrow arm's chunks)")
    print(f"  {len(texts)} of them new")
    if not texts:
        print("nothing to record")
        return 0

    encoder = fastembed_encoder(BGE_SMALL)
    vectors = dict(zip(texts, encoder.encode(texts), strict=True))
    store = VectorStore.pack(
        model=BGE_SMALL,
        dim=encoder.dim,
        vectors={digest(text): vector for text, vector in vectors.items()},
    )

    # The quantisation check needs a corpus to rank against, and the corpus is
    # already recorded -- so rank the new queries against Part 07's stored
    # chunk vectors rather than re-encoding them.
    corpus_texts = chunk_texts(ARM)
    layered = VectorStore.read(PART07 / stem)
    ninth = VectorStore.read(PART09 / stem)

    def stored(text: str) -> Vector:
        return ninth.get(text) if text in ninth else layered.get(text)

    matrix = [stored(text) for text in corpus_texts]
    moved = sum(
        exact_ranking(vectors[q], matrix, TOP_K) != exact_ranking(store.get(q), matrix, TOP_K)
        for q in texts
    )
    share = moved / max(1, len(texts))
    print(f"  stored as float16: {len(store.raw):,} bytes")
    print(f"  top-{TOP_K} rankings changed on {moved}/{len(texts)} queries ({share:.1%})")
    if share > 0.02:
        raise SystemExit(
            f"the stored precision moved {share:.1%} of rankings. Widen it. "
            "(Part 07 rejected int8 here at 46%.)"
        )

    store.write(HERE / stem)
    (HERE / "vectors.json").write_text(
        json.dumps(
            {
                "recorded": True,
                "note": (
                    "The query strings Part 10 adds -- rewritten, fanned out, and the "
                    "follow-up turns -- plus the chunk texts of its narrow arm. Layered "
                    "over Parts 07 and 09 with "
                    "RecordedEncoder(part07, extra=(part09, part10)). Regenerate after any "
                    "change to rewrites.json or followups.json."
                ),
                "model": BGE_SMALL,
                "texts": len(texts),
                "layers_over": [
                    "parts/part-07-chunking-embeddings/data/" + stem,
                    "parts/part-09-naive-rag/data/" + stem,
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"  wrote {stem}.bin, {stem}.json and vectors.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
