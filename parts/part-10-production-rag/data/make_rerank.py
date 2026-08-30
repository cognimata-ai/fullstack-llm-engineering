"""Record the cross-encoder once, so every later run is offline and real.

    uv run --with fastembed python parts/part-10-production-rag/data/make_rerank.py

`Xenova/ms-marco-MiniLM-L-6-v2` through fastembed: ONNX, CPU, about 80MB, no
torch. It is the model the table of contents names and it is genuinely runnable
here, which is why reranking gets a **recording** while query rewriting gets an
authored fixture -- a cross-encoder is a deterministic function of its inputs
and a rewriter is not.

## What is recorded, and why it is everything

Every Part 10 query against **every chunk**, not just the ones some
configuration happened to retrieve. Recording only the pairs the default
pipeline produces makes the file a function of the pipeline, so changing the
depth, the fusion constant or the number of variants would ask for a score that
was never taken -- and the ablation table this part exists to produce changes
exactly those things.

Two chunk sets, because Part 10's central finding needs both:

* **structural** (Part 07's chosen arm, heading prepended) -- what the product
  ships and what every ablation row uses;
* **fixed** (the naive arm, bare windows) -- so the chapter can show the same
  reranker on the same questions failing when the chunk does not carry its own
  context.

About 36 pairs a second, so the whole thing is a few minutes, once.

## The format

One row per query, holding a map from the **digest** of a passage to its score.
Writing the passage text out per pair would be megabytes of duplicated corpus;
:meth:`fsllm.rerank.RecordedCrossEncoder.read` rehydrates it against the chunks
and refuses a digest that does not resolve.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]

sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE.parent))

from worked_example import (  # noqa: E402
    ARMS,
    NARROW_ARM,
    all_queries,
    chunk_texts,
    duplicate_probes,
)

from fsllm.embed import digest  # noqa: E402
from fsllm.rerank import MS_MARCO, fastembed_cross_encoder  # noqa: E402


def main() -> int:
    queries = all_queries()
    passages = {arm: chunk_texts(arm) for arm in ARMS}
    everything = sorted({text for texts in passages.values() for text in texts})

    # The narrow arm exists for one measurement -- six near-duplicate probes --
    # so it is recorded against those six questions rather than all 77. A
    # recording is cheap to widen and slow to make; scope it to what is read.
    narrow = sorted(set(chunk_texts(NARROW_ARM)) - set(everything))
    narrow_queries = sorted({probe.question for probe in duplicate_probes()})

    print(f"{len(queries)} queries")
    for arm, texts in passages.items():
        print(f"  {arm:11} {len(texts)} chunks")
    print(f"  {NARROW_ARM:11} {len(narrow)} extra chunks x {len(narrow_queries)} probe questions")
    pairs = len(queries) * len(everything) + len(narrow_queries) * len(narrow)
    print(f"  {len(everything)} shared passages, {pairs:,} pairs in total")

    encoder = fastembed_cross_encoder(MS_MARCO)
    rows: list[dict[str, object]] = []
    started = time.monotonic()
    for position, query in enumerate(queries, start=1):
        wanted = everything + (narrow if query in narrow_queries else [])
        scores = encoder.score(query, wanted)
        rows.append(
            {
                "q": query,
                "scores": {
                    digest(text): round(score, 4)
                    for text, score in zip(wanted, scores, strict=True)
                },
            }
        )
        if position % 10 == 0 or position == len(queries):
            done = sum(len(row["scores"]) for row in rows)  # type: ignore[arg-type]
            rate = done / max(1e-9, time.monotonic() - started)
            print(f"  {position:3}/{len(queries)} queries, {done:,} pairs, {rate:.0f}/s")

    path = HERE / "rerank-ms-marco-MiniLM-L-6-v2.json"
    path.write_text(
        json.dumps(
            {
                "recorded": True,
                "model": MS_MARCO,
                "note": (
                    "Scores produced once by the named cross-encoder through fastembed. "
                    "Not a model. Every committed query against every chunk of both "
                    "committed arms, so any depth, fusion constant or fan-out width "
                    "replays offline. Regenerate after any change to the corpus, the "
                    "chunkers or the query set."
                ),
                "arms": {arm: len(texts) for arm, texts in passages.items()}
                | {NARROW_ARM: len(narrow)},
                "queries_recorded": len(queries),
                "passages": len(everything),
                "pairs": pairs,
                "queries": rows,
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    size = path.stat().st_size
    print(f"\nwrote {path.name} ({size / 1024:.0f}KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
