"""Record the index sweeps that are too slow to run in a notebook.

    uv run python parts/part-08-vector-stores/data/make_sweep.py

Everything here is deterministic and offline -- the vectors are generated from a
seed, the indexes are built from them, and the answers are checked against an
exact scan. Nothing needs a model, a service or a network. What it needs is
**minutes**, because a pure-Python HNSW build over four thousand vectors is
about half a minute and there are twenty of them.

So the results are committed, the way Part 06 committed OCR transcriptions and
Part 07 committed embeddings, and for the same reason: the chapter's numbers
have to be reproducible by a reader who is not prepared to wait ten minutes to
see a table. The generator is here, it is the only thing that produced them, and
re-running it reproduces the file byte for byte.

## Three studies

**Scale.** The same measurements at 500, 1,000, 2,000 and 4,000 vectors. This is
the one that answers "should I even have an index yet", and on this repository's
real corpus of 131 chunks the answer is no.

**ef_construction.** Build effort against recall, at one size. jamwithai's
OpenSearch config sets it to 512 with the comment "higher value = better recall,
slower indexing", which is a direction rather than a number. This measures where
the direction stops being true.

**m.** Links per node: recall, and the memory it costs.

Vectors are 48-dimensional rather than 384. Pure-Python dot products are linear
in the dimension, and what is being measured -- how many vectors an index has to
look at -- does not depend on it. The chapter says so out loud rather than
letting the number look like a real encoder's.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from fsllm.index import (
    FlatIndex,
    HnswIndex,
    IvfIndex,
    SweepPoint,
    clustered_vectors,
    exact_answers,
    measure,
    vector_bytes,
)

HERE = Path(__file__).parent

DIM = 48
CLUSTERS = 40
QUERIES = 25
K = 5
SIZES = (500, 1000, 2000, 4000)
STUDY_SIZE = 2000


def corpus(count: int) -> list[tuple[float, ...]]:
    return clustered_vectors(count, DIM, clusters=CLUSTERS, seed=1)


def probes() -> list[tuple[float, ...]]:
    """Queries drawn from the same cluster structure, with a different seed.

    Queries from a *different* distribution would make every index look good, so
    they come from the same generator: a query near a cell boundary is the case
    an approximate index actually fails on.
    """
    return clustered_vectors(QUERIES, DIM, clusters=CLUSTERS, seed=99)


def row(point: SweepPoint, extra: dict[str, object]) -> dict[str, object]:
    return {
        "label": point.label,
        "recall": point.recall,
        "comparisons": point.comparisons,
        "speedup": point.speedup,
        "build_comparisons": point.build_comparisons,
        "memory_bytes": point.memory_bytes,
        **extra,
    }


def scale_study() -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    queries = probes()
    for count in SIZES:
        vectors = corpus(count)
        truth = exact_answers(vectors, queries, k=K)
        base = vector_bytes(count, DIM)

        flat = FlatIndex()
        flat.build(vectors)
        out.append(
            row(
                measure(flat, queries, truth, k=K, flat_comparisons=count, memory_bytes=base),
                {"n": count, "index": "flat", "param": 0},
            )
        )

        nlist = max(4, int(count**0.5))
        for nprobe in (1, 2, 4, 8):
            if nprobe > nlist:
                continue
            started = time.monotonic()
            index = IvfIndex(nlist=nlist, nprobe=nprobe)
            index.build(vectors)
            elapsed = time.monotonic() - started
            out.append(
                row(
                    measure(
                        index,
                        queries,
                        truth,
                        k=K,
                        flat_comparisons=count,
                        build_comparisons=index.build_comparisons,
                        memory_bytes=base + vector_bytes(nlist, DIM),
                    ),
                    {
                        "n": count,
                        "index": "ivf",
                        "param": nprobe,
                        "build_seconds": round(elapsed, 2),
                    },
                )
            )

        for ef_search in (16, 64):
            started = time.monotonic()
            index = HnswIndex(m=8, ef_construction=100, ef_search=ef_search)
            index.build(vectors)
            elapsed = time.monotonic() - started
            out.append(
                row(
                    measure(
                        index,
                        queries,
                        truth,
                        k=K,
                        flat_comparisons=count,
                        build_comparisons=index.build_comparisons,
                        memory_bytes=base + index.links * 4,
                    ),
                    {
                        "n": count,
                        "index": "hnsw",
                        "param": ef_search,
                        "build_seconds": round(elapsed, 2),
                        "links": index.links,
                    },
                )
            )
        print(f"  scale n={count} done")
    return out


def construction_study() -> list[dict[str, object]]:
    vectors = corpus(STUDY_SIZE)
    queries = probes()
    truth = exact_answers(vectors, queries, k=K)
    out: list[dict[str, object]] = []
    for ef_construction in (16, 32, 64, 100, 200):
        started = time.monotonic()
        index = HnswIndex(m=8, ef_construction=ef_construction, ef_search=64)
        index.build(vectors)
        elapsed = time.monotonic() - started
        out.append(
            row(
                measure(
                    index,
                    queries,
                    truth,
                    k=K,
                    label=f"ef_construction={ef_construction}",
                    flat_comparisons=STUDY_SIZE,
                    build_comparisons=index.build_comparisons,
                    memory_bytes=vector_bytes(STUDY_SIZE, DIM) + index.links * 4,
                ),
                {"ef_construction": ef_construction, "build_seconds": round(elapsed, 2)},
            )
        )
        print(f"  ef_construction={ef_construction} done in {elapsed:.1f}s")
    return out


def degree_study() -> list[dict[str, object]]:
    vectors = corpus(STUDY_SIZE)
    queries = probes()
    truth = exact_answers(vectors, queries, k=K)
    out: list[dict[str, object]] = []
    for m in (4, 8, 16):
        started = time.monotonic()
        index = HnswIndex(m=m, ef_construction=100, ef_search=64)
        index.build(vectors)
        elapsed = time.monotonic() - started
        out.append(
            row(
                measure(
                    index,
                    queries,
                    truth,
                    k=K,
                    label=f"m={m}",
                    flat_comparisons=STUDY_SIZE,
                    build_comparisons=index.build_comparisons,
                    memory_bytes=vector_bytes(STUDY_SIZE, DIM) + index.links * 4,
                ),
                {"m": m, "build_seconds": round(elapsed, 2), "links": index.links},
            )
        )
        print(f"  m={m} done in {elapsed:.1f}s")
    return out


def main() -> int:
    started = time.monotonic()
    print("scale study")
    scale = scale_study()
    print("ef_construction study")
    construction = construction_study()
    print("m study")
    degree = degree_study()

    payload = {
        "recorded": True,
        "note": (
            "Deterministic sweeps over synthetic clustered vectors, produced by "
            "make_sweep.py. Committed because a pure-Python HNSW build is minutes, "
            "not because anything here needs a model or a network. Re-running the "
            "generator reproduces this file exactly, apart from the timings."
        ),
        "settings": {
            "dim": DIM,
            "clusters": CLUSTERS,
            "queries": QUERIES,
            "k": K,
            "seed_corpus": 1,
            "seed_queries": 99,
            "study_size": STUDY_SIZE,
        },
        "scale": scale,
        "construction": construction,
        "degree": degree,
    }
    # Timings are the one thing that will not reproduce, so they are kept out of
    # the file that the chapter quotes and reported here instead.
    for section in ("scale", "construction", "degree"):
        for entry in payload[section]:  # type: ignore[index]
            entry.pop("build_seconds", None)  # type: ignore[union-attr]
    (HERE / "sweep.json").write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(f"wrote sweep.json in {time.monotonic() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
