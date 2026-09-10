"""Seven labs: the join a vector index cannot make, and everything it costs.

    uv run python parts/part-12-graph-rag/worked_example.py

Parts 07 to 11 built a retriever and learned how to tell whether it got better.
Every question they measured has one property in common: a single passage answers
it. This part adds twenty-four questions that break that assumption in two
different ways, and measures what a knowledge graph is worth against them --
including the half of the answer where it is worth nothing.

**Lab one -- extraction is the ceiling, and it enters as a power.** A ten-regex
extractor against sixty relations read by hand. It is perfect on the eight
templated articles and misses a fifth of the relations in the four documents a
person wrote, and because a two-hop answer needs *both* edges, that recall enters
the join rate squared.

**Lab two -- entity resolution, both error rates.** One normalisation flag turns
recall from 0.600 to 1.000 and produces a graph that answers a question about a
two-metre cable with a five-metre cable's price. A missed merge is a shrug; a
false merge is a fluent, cited, wrong answer.

**Lab three -- the join.** Twelve questions whose answer spans two documents.
Hybrid retrieval against graph search against the same graph built by the
pattern extractor, with the reader held fixed and stupid so every difference is
the pipeline's.

**Lab four -- what the graph costs.** The same graph arm on Part 07's frozen
fifty, which are ordinary single-passage lookups. This is the number the
ecosystem does not print.

**Lab five -- communities, and a check nobody runs.** Louvain on this graph, its
modularity, and the property check that finds the communities it returns that are
internally disconnected. Then the same run with one relation removed, which is
where the honest answer about community detection on this corpus lives.

**Lab six -- global search, priced.** Map-reduce over community summaries: what
it answers that nothing else does, and how many model calls a question costs.

**Lab seven -- the router.** Two routers over seventy-four labelled questions,
scored as the classifiers they are: kappa, both error rates and a cost per
question.

Everything runs offline. The encoder is Part 07's recording layered with this
part's, the graph is built from committed documents, and the gold standard is a
file that declares which of its two layers a person wrote.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Sequence
from pathlib import Path as FilePath
from types import ModuleType

from fsllm.chunk import CHUNKERS, Chunk, ChunkPolicy, chunk_corpus, document_text
from fsllm.embed import (
    BGE_SMALL,
    Bm25Retriever,
    DenseRetriever,
    RecordedEncoder,
    Retriever,
    VectorStore,
)
from fsllm.errors import ConfigError
from fsllm.graph import (
    AggregateQuery,
    Communities,
    ExtractiveSummariser,
    KnowledgeGraph,
    PatternExtractor,
    Resolution,
    Triple,
    adjusted_rand,
    aggregate,
    build_graph,
    global_search,
    internally_split,
    link,
    load_pairs,
    load_triples,
    louvain,
    plan_aggregate,
    refine,
    resolve,
    score_extraction,
    score_resolution,
    summarise_communities,
)
from fsllm.hybrid import HybridRetriever
from fsllm.ingest import ingest
from fsllm.ingest.types import Block
from fsllm.rag import ExtractiveReader, assemble, fact_in
from fsllm.route import CascadeRouter, HeuristicRouter, RouteCase, score_router
from fsllm.stats import compare

HERE = FilePath(__file__).resolve().parent
DATA = HERE / "data"
BRIDGE = DATA / "bridge"
PART07 = HERE.parent / "part-07-chunking-embeddings"

ARM = "structural"
"""The product's chunker since Part 08, so the corpus chunks as it always has."""

POLICY = ChunkPolicy(target_words=70, prepend_heading=True)

K = 5
"""Passages every arm returns. The same depth for both, or the comparison is
about how much text each was allowed rather than about the arm."""

HOPS = 2
"""How far a graph search walks. Swept in lab three rather than assumed."""


def _module(name: str, path: FilePath) -> ModuleType:
    """Load a part's worked example under an unambiguous name.

    Six files in this repository are called ``worked_example.py``. A plain
    import resolves to whichever is first on ``sys.path``; Part 08 found that
    out the hard way and the fix is copied rather than re-derived.
    """
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:  # pragma: no cover - a missing part
        raise ImportError(f"cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_PART07 = _module("part07_worked_example", PART07 / "worked_example.py")


def shared_documents() -> list[tuple[str, tuple[Block, ...]]]:
    """Part 07's fifty-four articles, unchanged."""
    return list(_PART07.load_documents())


def bridge_documents() -> list[tuple[str, tuple[Block, ...]]]:
    """This part's four, generated by ``data/make_bridge.py``."""
    return [(path.stem, ingest(path).blocks) for path in sorted(BRIDGE.glob("*.md"))]


def corpus() -> list[tuple[str, tuple[Block, ...]]]:
    """Fifty-eight documents: the shared corpus with the bridge documents **in** it.

    Part 09's rule, and it was learned the expensive way. Three engineered
    documents indexed on their own are eleven chunks, so ``top_k=5`` retrieves
    nearly half the corpus and the effect being demonstrated disappears. A
    failure shown on a toy corpus is a property of the corpus size.
    """
    return shared_documents() + bridge_documents()


def texts() -> dict[str, str]:
    """Every document as one string, which is what an offset indexes into."""
    return {doc_id: document_text(blocks) for doc_id, blocks in corpus()}


def chunks() -> list[Chunk]:
    return chunk_corpus(corpus(), CHUNKERS[ARM], POLICY)


def chunk_texts() -> list[str]:
    """Every string the recording has to cover for the corpus. Used by the recorder."""
    return [chunk.text for chunk in chunks()]


def all_queries() -> list[str]:
    """Every question this part asks that Part 07 did not. Used by the recorder."""
    return [str(item["question"]) for item in _questions()["routes"]]


def encoder() -> RecordedEncoder:
    """Part 07's recording, with this part's layered over it.

    Layered rather than merged: Part 12 records only the strings it adds -- the
    bridge documents' chunks and its own twenty-four questions -- so no two files
    in this repository claim the same text.
    """
    stem = f"vectors-{BGE_SMALL.split('/')[-1]}"
    base = VectorStore.read(PART07 / "data" / stem)
    mine = DATA / f"{stem}.bin"
    extra = (VectorStore.read(DATA / stem),) if mine.exists() else ()
    return RecordedEncoder(base, extra=extra)


def _questions() -> dict[str, object]:
    return json.loads((DATA / "questions.json").read_text(encoding="utf-8"))


def questions(route: str | None = None) -> list[dict[str, object]]:
    """This part's twenty-four, optionally filtered to one labelled arm."""
    items = [dict(item) for item in _questions()["routes"]]  # type: ignore[union-attr]
    return [item for item in items if route is None or item["route"] == route]


def route_cases() -> list[RouteCase]:
    """Seventy-four labelled questions: Part 07's fifty plus this part's twenty-four.

    The fifty carry the label ``vector`` **by construction** rather than by
    judgement -- Part 07 wrote each of them against a single answering span, so a
    passage answers every one. That is stated rather than buried: a labelled set
    whose majority class arrived by construction has a majority baseline that is
    an artefact of how the set was built, which is exactly why the report puts
    kappa beside accuracy.
    """
    cases = [
        RouteCase(qid=case.qid, question=case.question, route="vector", note="Part 07, by span")
        for case in _PART07.load_eval().cases
    ]
    for item in questions():
        cases.append(
            RouteCase(
                qid=str(item["qid"]),
                question=str(item["question"]),
                route=str(item["route"]),  # type: ignore[arg-type]
                note=str(item.get("note", "")),
            )
        )
    return cases


def aliases() -> dict[str, str]:
    payload = json.loads((DATA / "triples.json").read_text(encoding="utf-8"))
    return {str(k): str(v) for k, v in payload["aliases"].items()}


def gold_triples() -> list[Triple]:
    return load_triples(DATA / "triples.json").all()


def pattern_triples() -> list[Triple]:
    """What the lexical extractor finds over all fifty-eight documents."""
    extractor = PatternExtractor()
    body = texts()
    return [triple for doc_id, _ in corpus() for triple in extractor.extract(doc_id, body[doc_id])]


def repaired_triples() -> list[Triple]:
    """The pattern extractor's output with the hand-read documents corrected.

    The comparison in lab three is between *this* and the pattern extractor's own
    graph, which isolates extraction recall on exactly the twelve documents the
    gold covers. Comparing a graph over twelve documents against a graph over
    fifty-eight would confound recall with coverage, and the difference would be
    about neither.
    """
    covered = {triple.doc_id for triple in gold_triples()}
    return [t for t in pattern_triples() if t.doc_id not in covered] + gold_triples()


def graphs() -> tuple[KnowledgeGraph, KnowledgeGraph, Resolution]:
    """``(pattern, repaired, resolution)``, both over the same fifty-eight documents."""
    names = aliases()
    pattern, _ = build_graph(pattern_triples(), aliases=names)
    good, resolution = build_graph(repaired_triples(), aliases=names)
    return pattern, good, resolution


def build(name: str, indexed: Sequence[Chunk], graph: KnowledgeGraph | None = None) -> Retriever:
    """One arm, indexed and ready. ``graph`` satisfies the same protocol."""
    from fsllm.graph import GraphRetriever

    made: Retriever
    if name == "bm25":
        made = Bm25Retriever()
    elif name == "dense":
        made = DenseRetriever(encoder())
    elif name == "hybrid":
        made = HybridRetriever(dense=DenseRetriever(encoder()), sparse=Bm25Retriever())
    elif name == "graph":
        if graph is None:  # pragma: no cover - a typo in a lab
            raise ConfigError("the graph arm needs a graph")
        made = GraphRetriever(graph=graph, hops=HOPS)
    else:  # pragma: no cover - a typo in a lab
        raise ConfigError(f"no arm called {name!r}")
    made.index(indexed)
    return made


def answer_with(
    retriever: Retriever,
    question: str,
    *,
    k: int = K,
    reader: object | None = None,
) -> str:
    """Retrieve, assemble, read. The reader is fixed and stupid on purpose.

    Part 09's rule: a catalogue run against a frontier model measures the model
    and the pipeline at once and cannot say which failed. Every wrong answer
    below is the retrieval's -- with one exception this part had to discover,
    which is what ``reader`` is for. See :class:`fsllm.graph.EdgeReader`.
    """
    context = assemble(retriever.search(question, k))
    use = reader if reader is not None else ExtractiveReader()
    return str(use.read(question, context.text))  # type: ignore[attr-defined]


def in_context(retriever: Retriever, question: str, fact: str, *, k: int = K) -> bool:
    """Whether the retrieved context contains the answer at all.

    A retrieval-level measure, separated from the answer-level one on purpose:
    the two disagree here by a wide margin, and the gap between them is the
    reader's, not the retriever's.
    """
    return fact_in(assemble(retriever.search(question, k)).text, fact)


# --- lab one: extraction is the ceiling ---------------------------------------


def _lab_one() -> None:
    print("\n=== 1. what a lexical extractor finds, and what that costs ===\n")
    gold = gold_triples()
    covered = sorted({triple.doc_id for triple in gold})
    extractor = PatternExtractor()
    body = texts()
    got = [triple for doc_id in covered for triple in extractor.extract(doc_id, body[doc_id])]
    score = score_extraction(gold, got)
    print(f"   {len(gold)} relations read by hand over {len(covered)} documents")
    print(f"   {score.summarise()}\n")
    print(f"   {'relation':<15}{'found':>7}{'gold':>7}{'recall':>9}")
    for predicate, (found, total) in score.by_predicate.items():
        print(f"   {predicate:<15}{found:>7}{total:>7}{found / total:>9.3f}")

    payload = json.loads((DATA / "triples.json").read_text(encoding="utf-8"))
    layers = payload["layers"]
    for layer in ("authored", "derived"):
        docs = set(layers[layer])
        want = [t for t in gold if t.doc_id in docs]
        have = [t for t in got if t.doc_id in docs]
        part = score_extraction(want, have)
        print(f"\n   {layer:<9} {len(docs)} documents: recall {part.recall:.3f} ({part.gold} gold)")
    print(
        "\n   The templated half is perfect and the hand-written half is not, which\n"
        "   is the finding rather than an accident of the fixture: a pattern set's\n"
        "   recall is a property of how uniformly the documents were written, and\n"
        "   nobody controls that in production."
    )
    print(f"\n   A one-hop answer survives {score.recall:.3f} of the time.")
    print(f"   A two-hop answer needs both edges: {score.two_hop_ceiling(2):.3f}.")
    print(f"   Three hops: {score.two_hop_ceiling(3):.3f}.")
    print(
        "   Independence is an approximation and the failures here are correlated\n"
        "   by relation, so treat the exponent as the shape and lab three as the\n"
        "   measurement."
    )


# --- lab two: resolution, both error rates ------------------------------------


def _lab_two() -> None:
    print("\n=== 2. entity resolution is a classifier, and the two errors differ ===\n")
    pairs = load_pairs(DATA / "triples.json")
    triples = repaired_triples()
    names = aliases()
    mentions = [m for triple in triples for m in _mentions_of(triple)]
    careful = resolve(mentions, aliases=names)
    eager = resolve(mentions, aliases=names, strip_variant=True)
    print(
        f"   {len(pairs)} labelled pairs, {sum(1 for *_, s in pairs if s)} of them the same thing\n"
    )
    print(f"   {'resolver':<26}{'entities':>9}{'prec':>7}{'recall':>8}{'false-merge':>13}")
    for label, resolution in (("normalised (default)", careful), ("+ strip_variant", eager)):
        score = score_resolution(pairs, resolution)
        print(
            f"   {label:<26}{len(resolution):>9}{score.precision:>7.3f}"
            f"{score.recall:>8.3f}{score.false_merge_rate:>13.3f}"
        )
    print(
        "\n   The aggressive resolver reaches perfect recall. It gets there by\n"
        "   merging seven pairs of products that differ only in a trailing size or\n"
        "   variant token, and the graph it produces is wrong in a way no retrieval\n"
        "   metric can see."
    )
    good, _ = build_graph(triples, aliases=names)
    bad, _ = build_graph(triples, aliases=names, strip_variant=True)
    print("\n   Ask each graph what the Northgate HDMI Cable 2m costs:\n")
    for label, graph in (("normalised", good), ("strip_variant", bad)):
        result = aggregate(
            graph,
            AggregateQuery(op="list", predicate="priced_at", subject="Northgate HDMI Cable 2m"),
        )
        prices = sorted({obj for _, obj in result.rows}) or ["(nothing)"]
        print(f"     {label:<14} {len(result.rows)} row(s): {', '.join(prices)}")
    print(
        "\n   Two prices for one product, from a merge that raised recall. That is\n"
        "   the shape of the expensive error: the join happens, the answer is\n"
        "   fluent, the citation resolves, and it is about a different cable."
    )


def _mentions_of(triple: Triple) -> list[object]:
    from fsllm.graph import Mention

    return [
        Mention(text=surface, doc_id=triple.doc_id, start=triple.start, end=triple.end)
        for surface in (triple.subject, triple.obj)
    ]


# --- lab three: the join ------------------------------------------------------


def _lab_three(indexed: list[Chunk], pattern: KnowledgeGraph, good: KnowledgeGraph) -> None:
    from fsllm.graph import EdgeReader

    print("\n=== 3. the join a vector index cannot make ===\n")
    cases = questions("graph")
    arms: dict[str, Retriever] = {
        "hybrid": build("hybrid", indexed),
        "bm25": build("bm25", indexed),
        "graph (gold)": build("graph", indexed, good),
        "graph (pattern)": build("graph", indexed, pattern),
    }
    print(f"   {len(cases)} questions whose answer needs two documents\n")
    print(f"   {'arm':<18}{'in context':>12}{'answered':>10}{'rate':>8}")
    scores: dict[str, list[float]] = {}
    for name, arm in arms.items():
        reached = sum(in_context(arm, str(c["question"]), str(c["fact"])) for c in cases)
        scores[name] = [
            1.0 if fact_in(answer_with(arm, str(c["question"])), str(c["fact"])) else 0.0
            for c in cases
        ]
        print(
            f"   {name:<18}{reached:>12}{int(sum(scores[name])):>10}"
            f"{sum(scores[name]) / len(scores[name]):>8.3f}"
        )
    print(
        "\n   Read the first two columns against each other. Every arm puts the\n"
        "   answer *text* in front of the reader most of the time, and the reader\n"
        "   returns it almost never. That gap is not a retrieval result and it is\n"
        "   the most useful thing in this lab."
    )

    sample = cases[5]
    arm = arms["graph (gold)"]
    print(f"\n   {sample['question']}  (want: {sample['fact']})")
    print(f"     extractive -> {answer_with(arm, str(sample['question']))[:100]}")
    print(
        "\n   The reader ranks context sentences by how many content words they\n"
        "   share with the question, and a join's answer sentence is by construction\n"
        "   the sentence in the context *least* like the question: it is about the\n"
        "   far end of an edge and the question names the near end. Every component\n"
        "   that scores passages against the query inherits this, a cross-encoder\n"
        "   reranker included -- which is why none of Part 10's five upgrades can\n"
        "   rescue a multi-hop question however deep it reranks."
    )
    reader = EdgeReader(graph=good, hops=HOPS, fallback=ExtractiveReader())
    print(f"     edge       -> {answer_with(arm, str(sample['question']), reader=reader)[:100]}")
    print(
        "\n   `EdgeReader` answers from the edge rather than from the passage. It\n"
        "   never had to guess which of three suppliers applied, because it arrived\n"
        "   along one relation. Its limit is the vocabulary: a question outside\n"
        "   PREDICATES falls straight through to the extractive reader."
    )
    scores["graph + edge reader"] = [
        1.0
        if fact_in(
            answer_with(arms["graph (gold)"], str(c["question"]), reader=reader), str(c["fact"])
        )
        else 0.0
        for c in cases
    ]
    edge_pattern = EdgeReader(graph=pattern, hops=HOPS, fallback=ExtractiveReader())
    scores["pattern + edge reader"] = [
        1.0
        if fact_in(
            answer_with(arms["graph (pattern)"], str(c["question"]), reader=edge_pattern),
            str(c["fact"]),
        )
        else 0.0
        for c in cases
    ]
    print(f"\n   {'pipeline':<24}{'answered':>10}{'rate':>8}")
    for name in ("hybrid", "graph (gold)", "graph + edge reader", "pattern + edge reader"):
        values = scores[name]
        print(f"   {name:<24}{int(sum(values)):>10}{sum(values) / len(values):>8.3f}")
    print()
    for candidate in ("graph + edge reader", "pattern + edge reader"):
        print(
            "   "
            + compare(
                "hybrid", scores["hybrid"], candidate, scores[candidate], binary=True
            ).summarise()
        )
    print(
        "\n   The last row is what extraction costs, measured rather than modelled:\n"
        "   the same pipeline on a graph the pattern extractor built, where the\n"
        "   missing `supplies` and `serves` edges take the joins that ran through\n"
        "   them with it. Lab one predicted about two thirds from recall squared."
    )

    print("\n   How far to walk:\n")
    print(f"   {'hops':<6}{'answered':>10}{'passages':>10}")
    for hops in (1, 2, 3):
        walker = build("graph", indexed, good)
        walker.hops = hops  # type: ignore[attr-defined]
        deep = EdgeReader(graph=good, hops=hops, fallback=ExtractiveReader())
        answered = sum(
            1
            for c in cases
            if fact_in(answer_with(walker, str(c["question"]), reader=deep), str(c["fact"]))
        )
        reached = sum(len(walker.search(str(c["question"]), K)) for c in cases) / len(cases)
        print(f"   {hops:<6}{answered:>10}{reached:>10.1f}")
    print(
        "\n   One hop answers none of them: one hop is the document you already had.\n"
        "   Three answers the one question that needs a product name, a SKU, a\n"
        "   supplier and a mark -- four nodes, three edges -- and costs a wider\n"
        "   neighbourhood on every other question to get it."
    )


# --- lab four: what the graph costs -------------------------------------------


def _lab_four(indexed: list[Chunk], good: KnowledgeGraph) -> None:
    from fsllm.evalset import rank_of

    print("\n=== 4. the same arm on fifty ordinary questions ===\n")
    cases = _PART07.load_eval().cases
    arms = {
        "hybrid": build("hybrid", indexed),
        "graph": build("graph", indexed, good),
    }
    print(f"   {len(cases)} single-passage lookups, the set Parts 07 to 11 measured\n")
    print(f"   {'arm':<10}{'hit@5':>8}{'linked':>9}{'empty':>8}")
    scores: dict[str, list[float]] = {}
    for name, arm in arms.items():
        hits = [arm.search(case.question, K) for case in cases]
        found = [
            1.0 if rank_of(h, c, 0.5) is not None else 0.0 for h, c in zip(hits, cases, strict=True)
        ]
        empty = sum(1 for h in hits if not h)
        linked = sum(1 for case in cases if link(case.question, good))
        scores[name] = found
        print(f"   {name:<10}{sum(found) / len(found):>8.3f}{linked:>9}{empty:>8}")
    print(
        "\n   "
        + compare("hybrid", scores["hybrid"], "graph", scores["graph"], binary=True).summarise()
    )
    print(
        "\n   This is the number the ecosystem does not print. Most ordinary\n"
        "   questions name no entity the graph holds, so the walk starts nowhere and\n"
        "   returns nothing -- and a retriever that returns nothing scores zero, not\n"
        "   badly. A graph is a second arm. Lab seven is about the decision."
    )


# --- lab five: communities, and the check nobody runs --------------------------


def _lab_five(good: KnowledgeGraph) -> tuple[Communities, Communities]:
    print("\n=== 5. communities, their defect, and what they rediscover ===\n")
    found = louvain(good, seed=0)
    repaired = refine(good, found)
    print(f"   graph: {good.order} entities, {good.size} relations")
    print(f"   louvain(seed=0): {found.summarise()}")
    print(f"   refine():        {repaired.summarise()}")

    print("\n   Is the defect real here? Ten seeds at three resolutions:\n")
    print(f"   {'resolution':<12}{'runs':>6}{'with a split community':>26}")
    split_example: tuple[int, float] | None = None
    for resolution in (0.5, 1.0, 2.0):
        runs = [louvain(good, seed=seed, resolution=resolution) for seed in range(10)]
        broken = [seed for seed, run in enumerate(runs) if run.split]
        if broken and split_example is None:
            split_example = (broken[0], resolution)
        print(f"   {resolution:<12}{len(runs):>6}{len(broken):>26}")
    if split_example is not None:
        seed, resolution = split_example
        run = louvain(good, seed=seed, resolution=resolution)
        fixed = refine(good, run)
        print(
            f"\n   seed={seed}, resolution={resolution}: community {run.split[0]} is in two\n"
            f"   pieces that share no edge. {run.summarise()}\n"
            f"   after refine: {fixed.summarise()}\n"
            f"   modularity gained by the repair: {fixed.modularity - run.modularity:+.4f}"
        )
    print(
        "\n   At the default resolution this graph never trips it, and at 2.0 it does.\n"
        "   Both halves of that sentence matter: a check that never fires on your\n"
        "   graph is not a check you can skip, it is a check that has not fired yet.\n\n"
        "   Look at the sign. Repairing the partition **raised** modularity, and it\n"
        "   always will: no internal edge is lost when you split a community that had\n"
        "   none joining its two halves, while the degree penalty falls from\n"
        "   ((t1+t2)/2m)^2 to (t1/2m)^2 + (t2/2m)^2. So the partition Louvain returned\n"
        "   was not even a local optimum of the objective Louvain was maximising. That\n"
        "   is Leiden's entire case, and it is reproducible in six lines of checking."
    )

    control = _split_control()
    print("\n   The check, validated on a graph built to fail it:")
    print(f"     split communities found: {internally_split(*control)}")
    print(
        "     An instrument that has never fired is an assertion. Part 11 learned\n"
        "     that from a verbosity probe that read 0.000 on the pairs it was built\n"
        "     to move; this one is four nodes and two edges."
    )

    declared = _declared_categories(good)
    shared = {k: v for k, v in repaired.assignment.items() if k in declared}
    print("\n   Against the `*Category:*` line the documents already carry:")
    print(f"     {len(shared)} document nodes, ARI {adjusted_rand(shared, declared):+.3f}")
    content = good.without(["in_category"])
    only = louvain(content, seed=0)
    print(
        f"\n   With `in_category` removed: {content.order} entities, {content.size} "
        f"relations, {len(content.components())} components"
    )
    print(f"     {only.summarise()}")
    print(
        "\n   Read those two rows together. On this corpus most of the graph's edges\n"
        "   are one metadata field, so community detection recovers the field\n"
        "   exactly -- an expensive way to read a line that was already in every\n"
        "   document. Take the field away and the graph is not one thing at all.\n"
        "   Neither result argues against communities. Both argue for looking at\n"
        "   what your edges are before paying to summarise forty groups of them."
    )
    return found, repaired


def _split_control() -> tuple[KnowledgeGraph, dict[str, int]]:
    """A graph and a partition built so ``internally_split`` must fire.

    Two disjoint pairs, labelled as one community. No edge joins them, so the
    community is a claim with nothing behind it -- and every modularity function
    in the world will still score the partition without complaint.
    """
    triples = [
        Triple("a", "supplies", "b", "control", 0, 1, "a supplies b."),
        Triple("c", "supplies", "d", "control", 2, 3, "c supplies d."),
    ]
    graph, _ = build_graph(triples)
    return graph, {"a": 0, "b": 0, "c": 0, "d": 0}


def _declared_categories(graph: KnowledgeGraph) -> dict[str, str]:
    """Each document node's declared category. A ground truth the corpus ships."""
    out: dict[str, str] = {}
    for edge in graph.edges:
        if edge.predicate == "in_category":
            out[edge.subject] = edge.obj
    return out


# --- lab six: global search, priced -------------------------------------------


GLOBAL_QUESTIONS = (
    "Which carriers are here, and what claim window does each one give?",
    "Which suppliers are certified, and what lead time does each quote?",
    "What kinds of thing does this knowledge base cover?",
)


def _lab_six(good: KnowledgeGraph, communities: Communities) -> None:
    print("\n=== 6. global search, and the bill for it ===\n")
    summaries = summarise_communities(good, communities, ExtractiveSummariser(), min_size=2)
    print(f"   {len(communities)} communities, {len(summaries)} of them larger than one node")
    print(f"   indexing cost: {len(summaries)} summarising calls, paid once\n")
    for question in GLOBAL_QUESTIONS:
        result = global_search(question, summaries, k=2)
        print(f"   {question}")
        print(
            f"     considered {result.considered}, kept {len(result.partials)}, {result.calls} calls"
        )
        for partial in result.partials:
            print(f"     [{partial.score:.2f}] c{partial.cid} {partial.text[:88]}")
        if not result.partials:
            print("     (nothing scored above the floor)")
        print()
    print(
        "   Three questions, three different lessons.\n\n"
        "   The first works: no passage lists three carriers' claim windows, and one\n"
        "   community summary does, because a summary is written over the edges\n"
        "   rather than over the text.\n\n"
        "   The second is right and *incomplete*. Three suppliers live in three\n"
        "   communities and `k=2` returns two of them, so a question whose honest\n"
        "   answer is the whole collection gets two thirds of one. `k` is a\n"
        "   truncation on global search in a way it is not on retrieval, where the\n"
        "   answer was in one chunk to begin with.\n\n"
        "   The third returns nothing at all. The offline map step is bag-of-words\n"
        "   overlap, and 'kinds of thing' shares no word with any summary. That is\n"
        "   the honest floor: global search is the one query mode in this part that\n"
        "   genuinely needs a model, and everything below is the price of one."
    )
    print(
        f"\n   Cost, stated rather than demonstrated: the map step touches every\n"
        f"   summary on every question, so a real scorer is {len(summaries)} calls a question\n"
        "   before a word of the answer is written -- and it does not shrink with\n"
        "   `top_k`, because there is no `top_k`. Price it against one cached\n"
        "   summary of the whole corpus before shipping it."
    )


# --- lab seven: the router -----------------------------------------------------


def _lab_seven(indexed: list[Chunk], good: KnowledgeGraph) -> None:
    print("\n=== 7. the router is the product ===\n")
    cases = route_cases()
    hybrid = build("hybrid", indexed)
    routers = [
        HeuristicRouter(graph=good, hops=HOPS),
        CascadeRouter(graph=good, retrieve=lambda q, k: hybrid.search(q, k), k=K),
        CascadeRouter(
            graph=good,
            retrieve=lambda q, k: hybrid.search(q, k),
            k=K,
            entity_aware=False,
            name="cascade (naive test)",
        ),
    ]
    counts = {
        route: sum(1 for c in cases if c.route == route)
        for route in ("vector", "graph", "aggregate")
    }
    print(
        f"   {len(cases)} labelled questions: " + ", ".join(f"{n} {r}" for r, n in counts.items())
    )
    print()
    for router in routers:
        report = score_router(cases, router)
        print("   " + report.summarise())
        print("   " + report.table().replace("\n", "\n   "))
        for route in ("graph", "aggregate"):
            print(
                f"     {route:<10} precision {report.precision_for(route):.3f} "
                f"recall {report.recall_for(route):.3f}"
            )
        print()
    print(
        "   Three rows, and the order of them is the result.\n\n"
        "   The heuristic decides from the question and the schema, costs nothing\n"
        "   extra, and is the most accurate thing here. That is a fact about this\n"
        "   corpus's vocabulary rather than about heuristics: ten relations and a\n"
        "   keyword each is a small enough world to guess in.\n\n"
        "   The cascade pays a retrieval on every question whose relation it\n"
        "   recognises and buys evidence with it. It is more expensive and, here,\n"
        "   less accurate -- it escalates questions the cheap arm answered.\n\n"
        "   The third row is the same cascade with one line changed, and it is why\n"
        "   this lab has three rows instead of two. Its escalation test asks whether\n"
        "   *a* passage holding the relation was retrieved rather than whether *this\n"
        "   entity's* was, and on a corpus where three suppliers state a lead time in\n"
        "   three adjacent sentences the answer is always yes. It therefore never\n"
        "   escalates, misses most of the joins, and reports high accuracy while\n"
        "   doing it -- which is what the missed-join column is for.\n\n"
        "   One caveat, and it is not small. The keyword table the heuristic routes\n"
        "   on and the labels it is scored against were written by the same person\n"
        "   in the same week, so 0.986 is agreement with an author rather than\n"
        "   accuracy on a task. Treat it as a ceiling. What transfers is the shape\n"
        "   of the report -- kappa beside accuracy, both error columns, a cost per\n"
        "   question -- and the third row, which is a bug the shape caught."
    )


# --- the aggregate arm ---------------------------------------------------------


def _lab_aggregates(indexed: list[Chunk], pattern: KnowledgeGraph, good: KnowledgeGraph) -> None:
    print("\n   The aggregate arm, on the six questions no passage answers:\n")
    hybrid = build("hybrid", indexed)
    print(f"   {'question':<48}{'want':>13}{'gold':>13}{'pattern':>13}{'hybrid':>8}")
    for case in questions("aggregate"):
        question, fact = str(case["question"]), str(case["fact"])
        cells: list[str] = []
        for graph in (good, pattern):
            plan = plan_aggregate(question, graph)
            cells.append(aggregate(graph, plan).answer() if plan is not None else "declined")
        reply = "yes" if fact_in(answer_with(hybrid, question), fact) else "."
        trimmed = [cell if len(cell) <= 12 else cell[:11] + "\u2026" for cell in cells]
        print(f"   {question[:46]:<48}{fact[:12]:>13}{trimmed[0]:>13}{trimmed[1]:>13}{reply:>8}")
    print(
        "\n   No passage in fifty-eight documents states any of the first four\n"
        "   numbers, so no retriever can find one and no reader can be blamed for\n"
        "   not returning it. The store computes them, and the query is a validated\n"
        "   object rather than a string, so a predicate the schema does not know is\n"
        "   a validation error and never a query.\n\n"
        "   Two rows are worth reading twice. Halloway's count is `declined`,\n"
        "   because the pattern extractor never read a `supplies` edge for that\n"
        "   supplier and a filter that cannot bind is not a query -- the planner\n"
        "   returns None and the router sends the question somewhere else. Meridian's\n"
        "   is worse: three of its five edges were extracted, so the filter binds,\n"
        "   the aggregate runs, and the answer is a confident 3. A partial graph does\n"
        "   not report partial counts. It reports wrong ones."
    )


def main() -> int:
    indexed = chunks()
    pattern, good, _ = graphs()
    print(
        f"corpus: {len(corpus())} documents, {len(indexed)} chunks ({ARM}, {POLICY.target_words}w)"
    )
    print(
        f"graphs: pattern {pattern.order}/{pattern.size}, repaired {good.order}/{good.size} (nodes/edges)"
    )

    _lab_one()
    _lab_two()
    _lab_three(indexed, pattern, good)
    _lab_aggregates(indexed, pattern, good)
    _lab_four(indexed, good)
    _, repaired = _lab_five(good)
    _lab_six(good, repaired)
    _lab_seven(indexed, good)

    print("\n=== what to take ===\n")
    print("1. A graph answers the question a passage cannot -- 11 of 12 here")
    print("   against the hybrid retriever's 0 -- and answers fifty ordinary")
    print("   questions at 0.040 against its 0.980. Both rows, or neither.")
    print("2. Retrieval was never the hard part of a join. Every arm put the")
    print("   answer text in the context; a reader that ranks sentences by")
    print("   similarity to the question returns the near end of the edge,")
    print("   because that is the end the question names.")
    print("3. Extraction recall is the ceiling and it enters as a power of the")
    print("   path length: 0.817 on the relations, 0.500 on the joins.")
    print("4. Entity resolution has two errors and only one is quiet. One flag")
    print("   takes recall to 1.000 and gives one cable two prices.")
    print("5. Run the property check on your communities. Louvain returns")
    print("   internally disconnected ones -- twice in thirty runs here.")
    print("6. Community detection on this graph reproduces the `Category:` line")
    print("   at ARI +1.000. Look at what your edges are before summarising.")
    print("7. Global search costs one call per community per question, forever.")
    print("8. The router is the product. It is a classifier, its two error")
    print("   rates are not interchangeable, and an escalation test that asks a")
    print("   slightly wrong question hides eight missed joins behind 0.878.")
    return 0


def _for_notebook() -> dict[str, object]:
    """Everything the concept notebook renders, computed once."""
    indexed = chunks()
    pattern, good, _ = graphs()
    gold = gold_triples()
    body = texts()
    extractor = PatternExtractor()
    covered = sorted({t.doc_id for t in gold})
    got = [t for doc in covered for t in extractor.extract(doc, body[doc])]
    return {
        "extraction": score_extraction(gold, got),
        "communities": louvain(good, seed=0),
        "graph": good,
        "pattern": pattern,
        "chunks": indexed,
    }


if __name__ == "__main__":
    raise SystemExit(main())
