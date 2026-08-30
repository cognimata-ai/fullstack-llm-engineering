"""Record the two neural encoders once, so every later run is offline and real.

    uv run --with fastembed python parts/part-07-chunking-embeddings/data/make_embeddings.py

This is the only script in the repository that needs a model and a network, and
it is run by an author rather than by a reader. What it commits is the output:
one quantised vector per text, for each of the two models the bake-off compares.

## Why record rather than depend

`fastembed` brings an ONNX runtime and downloads model weights. CI runs
`uv sync --all-extras`, so an optional extra is not optional where it matters
most, and `import fsllm` has to stay free of an inference runtime -- the same
rule that keeps both provider SDKs and Docling out of the import path.

The alternative to recording is a lexical stand-in, and it would make every
number in the chapter a number about a toy. The vectors here came out of the
real models; the arithmetic on top of them is exact; and the file says which
model, which quantisation and which texts it covers.

## Why the stored precision is float16, and how that was decided

A float32 384-dimension vector is 1,536 bytes, and there are 742 of them across
two models. int8 with a per-vector scale would be a quarter of that, so it was
tried first.

The script does not assume it works. It ranks every question against every chunk
with the full-precision vectors, ranks them again with the stored ones, and
refuses to write the file unless the top-k lists agree. int8 **failed that
check** -- it moved the top-10 ranking on 46% of the questions, because the
components of a normalised 384-dimension vector sit around 0.05 and an int8 step
is a large share of the gap between neighbouring chunks. float16 changes nothing
on any question and costs 285KB per model.

That is the same check Part 08 runs against an approximate index, done here on a
smaller thing first -- and it is the reason this file is trustworthy rather than
merely small.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from worked_example import (  # noqa: E402
    MODELS,
    all_texts,
    chunks_for,
    load_documents,
    load_eval,
)

from fsllm.embed import Vector, VectorStore, digest, fastembed_encoder  # noqa: E402

TOP_K = 10
"""Depth the quantisation check compares. Deeper than the bake-off's k on purpose."""


def exact_ranking(query: Vector, matrix: list[Vector], k: int) -> list[int]:
    scored = [
        (sum(a * b for a, b in zip(query, vector, strict=True)), position)
        for position, vector in enumerate(matrix)
    ]
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    return [position for _, position in scored[:k]]


def main() -> int:
    texts = all_texts()
    documents = load_documents()
    questions = [case.question for case in load_eval().cases]
    chunk_texts = sorted(
        {c.text for name in ("fixed", "sliding", "structural") for c in chunks_for(name, documents)}
    )
    print(
        f"{len(texts)} texts: {len(chunk_texts)} chunks across three arms, "
        f"{len(questions)} questions"
    )

    for model in MODELS:
        print(f"\n{model}")
        encoder = fastembed_encoder(model)
        vectors = dict(zip(texts, encoder.encode(texts), strict=True))
        print(f"  encoded {len(vectors)} texts at {encoder.dim} dimensions")

        store = VectorStore.pack(
            model=model,
            dim=encoder.dim,
            vectors={digest(text): vector for text, vector in vectors.items()},
        )

        # Does the quantisation change any answer? Rank every question against
        # every chunk twice and compare the top-k lists.
        full = [vectors[text] for text in chunk_texts]
        quantised = [store.get(text) for text in chunk_texts]
        disagreements = 0
        for question in questions:
            before = exact_ranking(vectors[question], full, TOP_K)
            after = exact_ranking(store.get(question), quantised, TOP_K)
            disagreements += int(before != after)
        share = disagreements / max(1, len(questions))
        print(
            f"  stored as float16: {len(store.raw):,} bytes "
            f"({len(store.raw) / (len(vectors) * encoder.dim * 4):.0%} of float32)"
        )
        print(
            f"  top-{TOP_K} rankings changed on {disagreements}/{len(questions)} questions "
            f"({share:.1%})"
        )
        if share > 0.02:
            raise SystemExit(
                f"the stored precision moved {share:.1%} of rankings, which is too much "
                "to hide in a committed file. Widen it. (int8 with a per-vector scale "
                "failed here at 46%.)"
            )

        stem = HERE / f"vectors-{model.split('/')[-1]}"
        store.write(stem)
        print(f"  wrote {stem.name}.bin and {stem.name}.json")

    manifest = {
        "recorded": True,
        "note": (
            "Vectors produced once by the named models through fastembed, then "
            "quantised. Not an encoder. Regenerate with make_embeddings.py after "
            "any change to the corpus or the chunking arms."
        ),
        "models": list(MODELS),
        "texts": len(texts),
        "chunks": len(chunk_texts),
        "questions": len(questions),
    }
    (HERE / "vectors.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("\nwrote vectors.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
