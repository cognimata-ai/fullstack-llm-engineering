"""Record the encoder for the texts Part 12 adds, and only those.

    uv run --with fastembed python parts/part-12-graph-rag/data/make_embeddings.py

Part 07 recorded 371 texts: its fifty-four articles chunked three ways, plus the
fifty frozen questions. Part 12 adds four documents to the corpus and asks it
twenty-four new questions, so the new strings are the bridge documents' chunks
and those questions. Nothing else moves -- chunking is per document, so adding
four articles does not change a single chunk of the other fifty-four.

Only the new strings are recorded and :class:`fsllm.embed.RecordedEncoder` stacks
the files: ``RecordedEncoder(part07, extra=(part12,))``. Two files claiming the
same text is a drift waiting to happen; one file per part, layered, is not.

Parts 09 and 10 are deliberately **not** layered in here. Their recordings cover
a failure corpus and a set of rewritten queries that this part does not use, and
a layer nothing reads is a dependency for nothing.

Part 07's float16 check runs again and the script refuses to write a file that
fails it: a quantisation that moves a ranking makes every number downstream a
number about the quantisation.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PART07 = REPO / "parts" / "part-07-chunking-embeddings" / "data"

sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE.parent))

from worked_example import all_queries, chunk_texts  # noqa: E402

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
    base = VectorStore.read(PART07 / stem)
    print(f"Part 07 covers {len(base)} texts")

    corpus_texts = chunk_texts()
    wanted = set(corpus_texts) | set(all_queries())
    texts = sorted(text for text in wanted if text not in base)
    print(
        f"{len(wanted)} texts wanted ({len(corpus_texts)} chunks, {len(all_queries())} questions)"
    )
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

    def stored(text: str) -> Vector:
        return store.get(text) if text in store else base.get(text)

    matrix = [stored(text) for text in corpus_texts]
    probes = [t for t in texts if t not in set(corpus_texts)] or texts
    moved = sum(
        exact_ranking(vectors[q], matrix, TOP_K) != exact_ranking(store.get(q), matrix, TOP_K)
        for q in probes
    )
    share = moved / max(1, len(probes))
    print(f"  stored as float16: {len(store.raw):,} bytes")
    print(f"  top-{TOP_K} rankings changed on {moved}/{len(probes)} queries ({share:.1%})")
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
                    "The chunks of Part 12's four bridge documents and its twenty-four "
                    "questions. Layered over Part 07 with "
                    "RecordedEncoder(part07, extra=(part12,)). Regenerate after any change "
                    "to data/bridge or questions.json."
                ),
                "model": BGE_SMALL,
                "texts": len(texts),
                "layers_over": ["parts/part-07-chunking-embeddings/data/" + stem],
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
