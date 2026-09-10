"""Record the cross-encoder for the passages Part 12 adds, and only those.

    uv run --with fastembed python parts/part-12-graph-rag/data/make_rerank.py

Part 10 recorded `Xenova/ms-marco-MiniLM-L-6-v2` over every one of its queries
against every chunk of the fifty-four-article corpus -- 20,227 pairs. Part 12
puts four more documents **into** that corpus, so the reranker can now be handed
a passage nobody scored, and it raises rather than inventing one.

This file records the missing half: Part 10's own queries against the new
documents' chunks. ``RecordedCrossEncoder.read(part10, texts, extra=(part12,))``
stacks them. One file per part rather than one regenerated superset, which is
the same rule Part 09 set for the encoder and for the same reason: two files
claiming the same pair is a drift waiting to happen.

The query list is read out of Part 10's own recording rather than rebuilt from
its worked example. A regenerated query list that differs by one string produces
a file that looks complete and is missing a row.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PART10 = REPO / "parts" / "part-10-production-rag" / "data"

sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE.parent))

from worked_example import bridge_documents, chunk_texts  # noqa: E402

from fsllm.chunk import CHUNKERS, ChunkPolicy, chunk_corpus  # noqa: E402
from fsllm.embed import digest  # noqa: E402
from fsllm.rerank import MS_MARCO, fastembed_cross_encoder  # noqa: E402

SOURCE = PART10 / "rerank-ms-marco-MiniLM-L-6-v2.json"


def main() -> int:
    if not SOURCE.is_file():
        raise SystemExit(f"{SOURCE} is missing; Part 10's recording is the base layer")
    payload = json.loads(SOURCE.read_text(encoding="utf-8"))
    if payload["model"] != MS_MARCO:
        raise SystemExit(f"Part 10 recorded {payload['model']}, not {MS_MARCO}")
    queries = [str(row["q"]) for row in payload["queries"]]
    covered = {key for row in payload["queries"] for key in row["scores"]}
    print(f"Part 10: {len(queries)} queries over {len(covered)} passages")

    everything = set(chunk_texts())
    new = sorted(text for text in everything if digest(text) not in covered)
    print(f"corpus now has {len(everything)} chunks, {len(new)} of them unrecorded")
    bridge = {
        chunk.text
        for chunk in chunk_corpus(
            bridge_documents(),  # type: ignore[arg-type]
            CHUNKERS["structural"],
            ChunkPolicy(target_words=70, prepend_heading=True),
        )
    }
    stray = [text for text in new if text not in bridge]
    if stray:
        raise SystemExit(
            f"{len(stray)} unrecorded chunk(s) are not from the bridge documents. "
            "Something else changed the chunking; regenerate Part 10's recording "
            "rather than layering over a corpus that has moved."
        )
    if not new:
        print("nothing to record")
        return 0

    encoder = fastembed_cross_encoder(MS_MARCO)
    started = time.time()
    rows = []
    for index, query in enumerate(queries, 1):
        scores = encoder.score(query, new)
        rows.append(
            {"q": query, "scores": dict(zip([digest(t) for t in new], scores, strict=True))}
        )
        if index % 10 == 0:
            print(f"  {index}/{len(queries)} queries, {time.time() - started:.0f}s")
    out = HERE / "rerank-ms-marco-MiniLM-L-6-v2.json"
    out.write_text(
        json.dumps(
            {
                "recorded": True,
                "note": (
                    "Part 10's queries against the chunks Part 12's four bridge documents "
                    "add. Layered over Part 10's recording with "
                    "RecordedCrossEncoder.read(part10, texts, extra=(part12,)). Regenerate "
                    "after any change to data/bridge or to the chunking policy."
                ),
                "model": MS_MARCO,
                "queries": rows,
                "passages": len(new),
                "layers_over": "parts/part-10-production-rag/data/rerank-ms-marco-MiniLM-L-6-v2",
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(rows)} x {len(new)} = {len(rows) * len(new):,} scores to {out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
