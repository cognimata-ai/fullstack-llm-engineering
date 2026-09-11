"""Record the encoder for the strings Part 19 adds, and only those.

    uv run --with fastembed python parts/part-19-agentic-rag/data/make_embeddings.py

Run this **before** ``make_fixtures.py``, which verifies that every string the
part ever retrieves for has a vector and refuses to write a fixture otherwise.

Part 19 adds no documents to the corpus, so every new string is a **query**: the
twelve authored second-hop queries, the five absent probes, the six turns that
need no retrieval and the two adversarial questions the grading set asks about.
The chunks are Part 07's and Part 12's, unchanged -- chunking is per document,
so a part that adds no document changes no chunk.

Three layers, stacked rather than merged::

    RecordedEncoder(part07, extra=(part12, part19))

Two files claiming the same text is a drift waiting to happen; one file per
part, layered, is not. Part 07's float16 check runs again and this script
refuses to write a file that fails it, because a quantisation that moves a
ranking makes every number downstream a number about the quantisation.

This is also where Part 13's rule bites, and why Part 19's second-hop queries are
authored rather than chosen by a model: **a recording is not a product.** The
committed vectors cover the strings somebody recorded. The moment a model picks
the query there is no vector for it, and the honest response is to degrade to the
lexical arm and say which arm answered -- which is what the capstone does.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PART07 = REPO / "parts" / "part-07-chunking-embeddings" / "data"
PART12 = REPO / "parts" / "part-12-graph-rag" / "data"

sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from make_fixtures import query_list  # noqa: E402
from worked_example import chunk_texts  # noqa: E402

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
    bridge = VectorStore.read(PART12 / stem)
    print(f"Part 07 covers {len(base)} texts, Part 12 a further {len(bridge)}")

    corpus_texts = chunk_texts()
    queries = query_list()
    wanted = set(corpus_texts) | set(queries)
    texts = sorted(text for text in wanted if text not in base and text not in bridge)
    print(f"{len(corpus_texts)} chunks and {len(queries)} new queries wanted")
    print(f"  {len(texts)} of them are new")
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
        if text in store:
            return store.get(text)
        return bridge.get(text) if text in bridge else base.get(text)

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
                    "Queries only: Part 19 adds no documents. The twelve authored "
                    "second-hop queries, the five absent probes, the six turns that need "
                    "no retrieval and the two questions the grading set asks about. "
                    "Layered as RecordedEncoder(part07, extra=(part12, part19)). "
                    "Regenerate after any change to the authored constants in "
                    "make_fixtures.py."
                ),
                "model": BGE_SMALL,
                "texts": len(texts),
                "layers_over": [
                    "parts/part-07-chunking-embeddings/data/" + stem,
                    "parts/part-12-graph-rag/data/" + stem,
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
