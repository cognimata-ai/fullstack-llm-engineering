"""Three labs: the ruler, the crossover, and the two scores that will not compare.

**Lab one — measure before you optimise.** Build an approximate index over this
curriculum's real corpus and check its answers against the exact ones. On 131
chunks the honest result is that no index is worth having, which is a finding
rather than a failure and is the one the audited pool never reports.

**Lab two — where it starts paying, and what the knobs actually do.** The same
measurements at 500 to 4,000 vectors, plus the two HNSW parameters that get
copied from a tutorial. jamwithai's OpenSearch config sets ``ef_construction``
to 512 with the comment "higher value = better recall, slower indexing". That is
a direction; this lab supplies the number, and shows where the direction stops
being true.

**Lab three — hybrid search, and the scale problem underneath it.** Part 07
measured BM25 winning on keyword questions and losing on paraphrases. Running
both and combining beats either. Then the combination's own weakness: a cosine
and a BM25 score are not on the same scale, normalising is per query, and the
weight you tuned means something different on the next query.

Everything runs offline:

    uv run python parts/part-08-vector-stores/worked_example.py

Lab two reads `data/sweep.json`, a **recording** produced by `data/make_sweep.py`
— deterministic and offline, but minutes of pure-Python graph building. Labs one
and three run live.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path as FilePath
from types import ModuleType

from fsllm.embed import BGE_SMALL, Bm25Retriever, DenseRetriever
from fsllm.evalset import evaluate
from fsllm.hybrid import HybridRetriever, minmax, rescued_by, zscore
from fsllm.index import (
    FlatIndex,
    HnswIndex,
    IvfIndex,
    exact_answers,
    measure,
    vector_bytes,
)
from fsllm.stats import compare

PART07 = FilePath(__file__).resolve().parents[1] / "part-07-chunking-embeddings"


def _part07() -> ModuleType:
    """Part 07's worked example, loaded under an unambiguous name.

    A plain ``import worked_example`` resolves to whichever one is first on
    ``sys.path``, and this file has the same name -- so importing *this* module
    by name makes Part 07's import find Part 08's, half-initialised. Loading it
    from its path under its own name is the fix, and the notebook is what found
    the bug.
    """
    name = "part07_worked_example"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, PART07 / "worked_example.py")
    if spec is None or spec.loader is None:  # pragma: no cover - a missing Part 07
        raise ImportError(f"cannot load Part 07's worked example from {PART07}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_PART07 = _part07()
chunks_for = _PART07.chunks_for
encoders = _PART07.encoders
load_documents = _PART07.load_documents
load_eval = _PART07.load_eval

DATA = FilePath(__file__).parent / "data"
K = 5


def corpus_vectors() -> tuple[list[tuple[float, ...]], list[tuple[float, ...]]]:
    """This curriculum's real chunks and questions, as vectors.

    Part 07's structural chunker and its recorded bge encoder. Nothing new is
    encoded here -- the same 131 chunks and 50 questions the bake-off used, so
    the two parts' numbers are about the same thing.
    """
    documents = load_documents()
    chunks = chunks_for("structural", documents)
    evalset = load_eval()
    encoder = encoders()[BGE_SMALL]
    return (
        encoder.encode([chunk.text for chunk in chunks]),
        encoder.encode([case.question for case in evalset.cases]),
    )


def sweep_data() -> dict[str, object]:
    payload = json.loads((DATA / "sweep.json").read_text(encoding="utf-8"))
    assert payload["recorded"] is True, "a recording that does not say so is a lie"
    return dict(payload)


# --- lab one ------------------------------------------------------------------


def _lab_one() -> None:
    print("LAB 1. The ruler, and whether you need an index at all\n")
    vectors, queries = corpus_vectors()
    print(f"   {len(vectors)} chunks of {len(vectors[0])} dimensions, {len(queries)} questions")
    truth = exact_answers(vectors, queries, k=K)
    flat = FlatIndex()
    flat.build(vectors)
    print(f"   {measure(flat, queries, truth, k=K, flat_comparisons=len(vectors)).summarise()}\n")

    for nprobe in (1, 2, 4, 8, 16):
        index = IvfIndex(nlist=16, nprobe=nprobe)
        index.build(vectors)
        print(
            f"   {measure(index, queries, truth, k=K, flat_comparisons=len(vectors)).summarise()}"
        )
    print()
    for ef_search in (8, 16, 64):
        index = HnswIndex(m=8, ef_construction=100, ef_search=ef_search)
        index.build(vectors)
        print(
            f"   {measure(index, queries, truth, k=K, flat_comparisons=len(vectors)).summarise()}"
        )

    print("\n   Read the speedup column. The best of these saves a bit over half")
    print("   the comparisons for a few points of recall, and probing every cell")
    print("   is *slower* than the flat scan because the centroid comparisons are")
    print("   pure overhead. **On 131 vectors you do not want an index.** That is")
    print("   the measurement almost nobody runs, and the answer is very often")
    print("   this one.\n")


# --- lab two ------------------------------------------------------------------


def _lab_two() -> None:
    print("LAB 2. Where it starts paying, and what the knobs do\n")
    data = sweep_data()
    settings = data["settings"]
    print(
        f"   recorded: {settings['queries']} queries, k={settings['k']}, "  # type: ignore[index]
        f"{settings['dim']}-dimensional clustered vectors\n"  # type: ignore[index]
    )

    print(f"   {'n':>6} {'index':>6} {'param':>6} {'recall':>7} {'compare':>9} {'speedup':>8}")
    for row in data["scale"]:  # type: ignore[union-attr]
        if row["index"] == "ivf" and row["param"] not in (1, 4):
            continue
        if row["index"] == "hnsw" and row["param"] != 64:
            continue
        print(
            f"   {row['n']:>6} {row['index']:>6} {row['param']:>6} "
            f"{row['recall']:>7.3f} {row['comparisons']:>9.1f} {row['speedup']:>8.1f}x"
        )
    print("\n   The flat rows are the ruler: recall 1.000 and no speedup, by")
    print("   definition. What changes with n is the *value* of approximating --")
    print("   at 500 vectors an index buys a few times fewer comparisons, and by")
    print("   4,000 it is an order of magnitude.")
    print("\n   Read the hnsw rows down the page as well. Held at the same")
    print("   ef_construction=100, recall goes 1.000, 0.984, 0.968, 0.856 as the")
    print("   corpus grows. **The parameters do not transfer across corpus")
    print("   sizes.** A configuration lifted from a tutorial was tuned, if it")
    print("   was tuned at all, on somebody else's n.\n")

    print("   ef_construction: build effort against recall, at 2,000 vectors\n")
    print(f"   {'ef_construction':>16} {'recall':>7} {'compare':>9} {'build compares':>16}")
    for row in data["construction"]:  # type: ignore[union-attr]
        print(
            f"   {row['ef_construction']:>16} {row['recall']:>7.3f} "
            f"{row['comparisons']:>9.1f} {row['build_comparisons']:>16,}"
        )
    print("\n   That is the number jamwithai's config does not have. The comment")
    print("   there says 'higher value = better recall, slower indexing', which")
    print("   is true in the first half of this table and stops being true in")
    print("   the second: the build cost keeps climbing and the recall does not.\n")

    print("   m: links per node, and what they cost in memory\n")
    print(f"   {'m':>4} {'recall':>7} {'compare':>9} {'links':>9} {'memory':>10}")
    for row in data["degree"]:  # type: ignore[union-attr]
        print(
            f"   {row['m']:>4} {row['recall']:>7.3f} {row['comparisons']:>9.1f} "
            f"{row['links']:>9,} {row['memory_bytes'] / 1024:>9.0f}K"
        )
    base = vector_bytes(int(settings["study_size"]), int(settings["dim"]))  # type: ignore[index]
    print(f"\n   The vectors alone are {base / 1024:.0f}K. Everything above that is")
    print("   the graph, and doubling m doubles it -- for a recall difference")
    print("   that would need a much larger eval set to call a difference.\n")


# --- lab three ----------------------------------------------------------------


def _lab_three() -> None:
    print("LAB 3. Two retrievers, one result list\n")
    documents = load_documents()
    chunks = chunks_for("structural", documents)
    evalset = load_eval()
    encoder = encoders()[BGE_SMALL]

    def dense() -> DenseRetriever:
        return DenseRetriever(encoder)

    rows: dict[str, object] = {}
    print(f"   {'retriever':22} {'all':>7} {'lexical':>9} {'paraphrase':>12}")
    for name, retriever in (("dense (bge)", dense()), ("bm25", Bm25Retriever())):
        retriever.index(chunks)
        rows[name] = evaluate(retriever, evalset, k=K)
        print(
            f"   {name:22} {rows[name].recall:>7.3f} "  # type: ignore[union-attr]
            f"{evaluate(retriever, evalset.of_kind('lexical'), k=K).recall:>9.3f} "
            f"{evaluate(retriever, evalset.of_kind('paraphrase'), k=K).recall:>12.3f}"
        )
    combined = HybridRetriever(dense(), Bm25Retriever(), weight=0.5)
    combined.index(chunks)
    rows["hybrid"] = evaluate(combined, evalset, k=K)
    print(
        f"   {'hybrid (w=0.5)':22} {rows['hybrid'].recall:>7.3f} "  # type: ignore[union-attr]
        f"{evaluate(combined, evalset.of_kind('lexical'), k=K).recall:>9.3f} "
        f"{evaluate(combined, evalset.of_kind('paraphrase'), k=K).recall:>12.3f}"
    )

    print("\n   And the same discipline Part 07 insisted on:\n")
    for baseline in ("bm25", "dense (bge)"):
        print(
            "   "
            + compare(
                baseline,
                rows[baseline].per_case,  # type: ignore[union-attr]
                "hybrid",
                rows["hybrid"].per_case,  # type: ignore[union-attr]
                binary=True,
            ).summarise()
        )
    print("\n   Hybrid beats the weaker arm by a margin the eval set can see, and")
    print("   beats the stronger one by a margin it cannot. Both are worth")
    print("   reporting; only one is worth acting on.\n")

    counts = rescued_by(combined, [case.question for case in evalset.cases], K)
    total = sum(counts.values())
    print(f"   Where the results came from, over {len(evalset)} questions:")
    print(f"     dense only   {counts['dense']:>4}  ({counts['dense'] / total:.0%})")
    print(f"     bm25 only    {counts['sparse']:>4}  ({counts['sparse'] / total:.0%})")
    print(f"     both arms    {counts['both']:>4}  ({counts['both'] / total:.0%})")
    print("\n   A third of what the combined list returns was found by one arm and")
    print("   missed by the other. If that number were near zero, the combination")
    print("   would be an expensive re-sort and one arm would do.\n")

    print("   The weight, swept:\n")
    print(f"   {'weight':>7} {'recall':>7}")
    scores = {}
    for weight in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        arm = HybridRetriever(dense(), Bm25Retriever(), weight=weight)
        arm.index(chunks)
        scores[weight] = evaluate(arm, evalset, k=K)
        print(f"   {weight:>7.1f} {scores[weight].recall:>7.3f}")
    print(
        "\n   "
        + compare(
            "w=0.3", scores[0.3].per_case, "w=0.5", scores[0.5].per_case, binary=True
        ).summarise()
    )
    print("\n   A plateau, not a peak. Reading a maximum off that column and")
    print("   calling it the tuned weight is fitting fifty questions of noise.\n")

    print("   Why the weight is fragile in the first place:\n")
    print("     minmax([10.0, 9.0, 8.0])[1] = 0.500")
    print("     minmax([10.0, 9.0, 1.0])[1] = 0.889")
    print("\n   Same document, same raw score of 9.0, two different normalised")
    print("   values -- because min-max is computed over whatever else came back.")
    for name, normaliser in (("minmax", minmax), ("zscore", zscore)):
        arm = HybridRetriever(dense(), Bm25Retriever(), weight=0.5, normalise=normaliser)
        arm.index(chunks)
        print(f"     hybrid with {name:7} -> recall {evaluate(arm, evalset, k=K).recall:.3f}")
    print("\n   Both normalisers are per query, so neither fixes it. The repair is")
    print("   to combine *ranks* rather than scores, which is Reciprocal Rank")
    print("   Fusion, which is Part 10.\n")


def main() -> int:
    print("=" * 78)
    print("Vector stores: what an index costs, and what it costs you")
    print("=" * 78)
    print()
    _lab_one()
    _lab_two()
    _lab_three()
    print("What Part 09 gets: a corpus, a frozen eval set, an index whose recall")
    print("against exact search is known, and a retriever that beats either arm --")
    print("which it assembles into the smallest RAG pipeline that runs, and then")
    print("catalogues how that pipeline fails.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
