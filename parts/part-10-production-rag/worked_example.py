"""Six labs: five upgrades, one at a time, measured after each.

    uv run python parts/part-10-production-rag/worked_example.py

Part 09 left a probe set, a tally and a ladder. Part 10 ships the upgrades every
RAG tutorial reaches for, and the discipline is that each one is switched on
**alone** and scored against that tally, so "the reranker helped" becomes "four
failures moved out of generation".

**Lab one -- the fusion bug, and the shape that prevents it.** The only
from-scratch fusion in the audited pool adds two score arrays that are in
different orders. Here is what that does, and why :func:`fsllm.rerank.fuse`
cannot do it.

**Lab two -- fusing by rank.** What RRF buys over Part 08's weighted score sum,
what the constant does, and the property that makes it comparable across
queries when a per-query normaliser is not.

**Lab three -- reranking, and the chunk it is given.** The depth-versus-benefit
curve, and the finding this part is built around: the same cross-encoder on the
same questions ranks the wrong product first when the chunk does not carry its
own heading. A reranker cannot recover context the chunker threw away.

**Lab four -- rewriting.** Resolution on five follow-up conversations whose
second turn is unanswerable alone, and fan-out on the standalone probes. The
rewrites are **authored**, so what they measure is a ceiling.

**Lab five -- the ablation ladder.** Part 09's catalogue after each upgrade.

**Lab six -- citations.** Producing them for free, checking them properly, and
the failure a whole-prompt groundedness check cannot see.

Everything runs offline: the encoder and the cross-encoder are recordings, the
rewrites are a committed file, and the reader is Part 09's deliberately stupid
extractive one so that every difference below belongs to the pipeline.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path as FilePath
from types import ModuleType
from typing import Protocol, runtime_checkable

from fsllm.chunk import CHUNKERS, Chunk, ChunkPolicy, chunk_corpus
from fsllm.cite import CitingReader, verify
from fsllm.embed import (
    BGE_SMALL,
    Bm25Retriever,
    DenseRetriever,
    Hit,
    RecordedEncoder,
    Retriever,
    VectorStore,
)
from fsllm.evalset import EvalCase, covers, evaluate
from fsllm.hybrid import HybridRetriever
from fsllm.rag import (
    CATALOGUE,
    Answer,
    NaiveRag,
    Reader,
    assemble,
    fact_in,
    query_bearing,
    tally,
)
from fsllm.rerank import (
    Ranked,
    RecordedCrossEncoder,
    Reranker,
    fuse,
    promotion,
    reranked_as_hits,
    rescued,
)
from fsllm.rewrite import (
    IdentityRewriter,
    MultiQueryRetriever,
    RecordedRewriter,
    Rewrite,
    Rewriter,
    load_rewrites,
)
from fsllm.stats import compare
from fsllm.types import Message, user

HERE = FilePath(__file__).resolve().parent
DATA = HERE / "data"
PART07 = HERE.parent / "part-07-chunking-embeddings"
PART09 = HERE.parent / "part-09-naive-rag"

NARROW_WORDS = 25
"""A third chunk size, added by Part 10 and used for one measurement.

Part 07's three arms all target 70 words, and on this corpus that is enough for
a window starting at the top of a 200-word product page to carry the page's
*title* along with its price. So the failure this part wanted to demonstrate --
a reranker handed a chunk that does not say what it is about -- does not occur
under either shipped chunker, and the first draft of this lab asserted it
anyway and measured 1.000 both ways.

Twenty-five words is roughly sentence-level, which plenty of pipelines use, and
it is where the price parts company with the product name. The arm exists to
isolate the mechanism, and it is labelled as constructed rather than shipped.
"""

ARMS = ("structural", "fixed")
"""The chunk sets the cross-encoder is recorded against for *every* query.

``structural`` is the product's and carries every ablation row; ``fixed`` is
Part 09's naive arm. The ``narrow`` arm is recorded for the six near-duplicate
probes only -- it exists for one measurement and recording all 77 queries
against it would be twelve minutes of scoring nothing reads.
"""

NARROW_ARM = "narrow"

ARM = "structural"
K = 5
DEPTH = 20


def _module(name: str, path: FilePath) -> ModuleType:
    """Load a part's worked example under an unambiguous name.

    Four files in this repository are called ``worked_example.py``. A plain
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


_PART09 = _module("part09_worked_example", PART09 / "worked_example.py")
Probe = _PART09.Probe
corpus = _PART09.corpus
corpus_text = _PART09.corpus_text
load_probes = _PART09.load_probes
catalogue_probes = _PART09.catalogue_probes

POLICIES = dict(_PART09.POLICIES)
POLICIES["narrow"] = ChunkPolicy(target_words=NARROW_WORDS)
CHUNKER_FOR = {"narrow": "fixed"}
"""``narrow`` is the fixed-window chunker at a smaller target, not a new one."""


# --- the corpus and the queries -----------------------------------------------


def chunks(arm: str = ARM) -> list[Chunk]:
    return chunk_corpus(corpus(), CHUNKERS[CHUNKER_FOR.get(arm, arm)], POLICIES[arm])


def chunk_texts(arm: str = ARM) -> list[str]:
    return sorted({chunk.text for chunk in chunks(arm)})


@dataclass(frozen=True, slots=True)
class Turn:
    """One turn of a follow-up conversation, scored like a Part 09 probe."""

    pid: str
    cid: str
    question: str
    fact: str
    doc_id: str
    start: int
    end: int
    answer: str
    needs_history: bool
    history: tuple[Message, ...]

    @property
    def case(self) -> EvalCase:
        return EvalCase(
            qid=self.pid,
            question=self.question,
            kind="followup",
            doc_id=self.doc_id,
            start=self.start,
            end=self.end,
            answer=self.answer,
        )


def load_followups() -> list[Turn]:
    """The five conversations, flattened into turns that carry their own history."""
    payload = json.loads((DATA / "followups.json").read_text(encoding="utf-8"))
    assert payload["source"] == "authored", "a fixture that does not say so is a lie"
    out: list[Turn] = []
    for conversation in payload["conversations"]:
        asked: list[Message] = []
        for row in conversation["turns"]:
            out.append(
                Turn(
                    pid=row["pid"],
                    cid=conversation["cid"],
                    question=row["question"],
                    fact=row["fact"],
                    doc_id=row["doc_id"],
                    start=int(row["start"]),
                    end=int(row["end"]),
                    answer=row["answer"],
                    needs_history=bool(row["needs_history"]),
                    history=tuple(asked),
                )
            )
            asked.append(user(row["question"]))
    return out


def rewriter() -> RecordedRewriter:
    return load_rewrites(DATA / "rewrites.json")


def all_queries() -> list[str]:
    """Every string this part ever retrieves for or reranks against.

    The recordings are generated from exactly this list, which is why adding a
    variant means regenerating them rather than getting a plausible wrong
    answer four stages later.
    """
    wanted: set[str] = {probe.question for probe in load_probes()}
    wanted.update(turn.question for turn in load_followups())
    payload = json.loads((DATA / "rewrites.json").read_text(encoding="utf-8"))
    for entry in payload["rewrites"]:
        wanted.add(entry["resolved"])
        wanted.update(entry["variants"])
    return sorted(wanted)


def duplicate_probes() -> list[object]:
    """The six questions about twenty-six near-identical product pages."""
    return [probe for probe in load_probes() if probe.group == "duplicate"]


# --- the models, all recorded -------------------------------------------------


def encoder() -> RecordedEncoder:
    """Three recordings, layered: Part 07's, Part 09's, and this part's."""
    stem = f"vectors-{BGE_SMALL.split('/')[-1]}"
    return RecordedEncoder(
        VectorStore.read(PART07 / "data" / stem),
        extra=(
            VectorStore.read(PART09 / "data" / stem),
            VectorStore.read(DATA / stem),
        ),
    )


def cross_encoder(arm: str = ARM) -> RecordedCrossEncoder:
    return RecordedCrossEncoder.read(DATA / "rerank-ms-marco-MiniLM-L-6-v2.json", chunk_texts(arm))


def arms(indexed: list[Chunk]) -> tuple[DenseRetriever, Bm25Retriever]:
    dense = DenseRetriever(encoder())
    sparse = Bm25Retriever()
    dense.index(indexed)
    sparse.index(indexed)
    return dense, sparse


# --- the configurations under test --------------------------------------------


@dataclass(frozen=True, slots=True)
class Config:
    """One row of the ablation, and what is switched on in it."""

    label: str
    fuse: bool = False
    rewrite: bool = False
    fan_out: bool = False
    rerank: bool = False
    cite: bool = False
    arm: str = ARM


LADDER = (
    Config("v0.9 (fixed chunks)", arm="fixed"),
    Config("+ structural chunks"),
    Config("+ rrf fusion", fuse=True),
    Config("+ query rewrite", fuse=True, rewrite=True),
    Config("+ fan-out", fuse=True, rewrite=True, fan_out=True),
    Config("+ rerank", fuse=True, rewrite=True, fan_out=True, rerank=True),
)
"""One upgrade per row, in the order a team would actually ship them.

The first row is Part 09's shipped product -- gate included -- with its naive
fixed-window chunker, so it scores eleven rather than the seven the chapter
there quotes for the ungated pipeline. It is the baseline this part improves
on, not the one Part 09 catalogued.

The second row is not an upgrade Part 10 adds. It is Part 07's chunker,
switched on before anything else, because a table cut in half is not a problem
fusion or reranking can reach, and crediting them with a gain that belongs to
the chunker is the single easiest way to draw a wrong conclusion here.
"""


@runtime_checkable
class Pipeline(Protocol):
    """What a ladder row has to be able to do. Both shapes below satisfy it."""

    @property
    def retriever(self) -> Retriever: ...

    @property
    def gate(self) -> Callable[[str], bool] | None: ...

    def retrieve(self, question: str) -> list[Hit]: ...

    def answer(self, question: str) -> Answer: ...


def build(config: Config) -> tuple[Pipeline, list[Chunk]]:
    """A pipeline for one row of the ladder. Nothing else varies."""
    indexed = chunks(config.arm)
    dense, sparse = arms(indexed)
    used = (dense, sparse) if config.fuse else (dense,)
    picked: Rewriter = rewriter() if config.rewrite else IdentityRewriter()
    if config.rewrite and not config.fan_out:
        picked = _resolve_only(picked)
    retriever = MultiQueryRetriever(arms=used, rewriter=picked, depth=DEPTH)
    retriever.index(indexed)
    reader = CitingReader() if config.cite else _PART09.naive(indexed).reader
    plain = NaiveRag(retriever=retriever, reader=reader, top_k=K, gate=query_bearing)
    pipeline: Pipeline = plain
    if config.rerank:
        pipeline = _Reranking(plain, Reranker(cross_encoder(config.arm), depth=DEPTH))
    return pipeline, indexed


@dataclass(slots=True)
class _ResolveOnly:
    """A rewriter with the fan-out switched off, so resolution can be scored alone."""

    inner: RecordedRewriter
    name: str = "resolve-only"

    def rewrite(self, question: str, history: Sequence[Message] = ()) -> Rewrite:
        found = self.inner.rewrite(question, history)
        return replace(found, variants=(found.resolved,))


def _resolve_only(inner: Rewriter) -> Rewriter:
    return _ResolveOnly(inner) if isinstance(inner, RecordedRewriter) else inner


@dataclass(slots=True)
class _Reranking:
    """Wraps a pipeline so the reranker sees the *original* question.

    The retriever fans out over rewritten variants; the reranker must score
    against what the user actually asked, because that is the relevance
    judgement being made. Reranking against a rewrite scores the rewriter.
    """

    inner: NaiveRag
    reranker: Reranker

    @property
    def top_k(self) -> int:
        return self.inner.top_k

    @property
    def reader(self) -> Reader:
        return self.inner.reader

    @property
    def retriever(self) -> Retriever:
        return self.inner.retriever

    @property
    def gate(self) -> Callable[[str], bool] | None:
        return self.inner.gate

    def retrieve(self, question: str) -> list[Hit]:
        from fsllm.rerank import reranked_as_hits

        deep = self.inner.retriever.search(question, DEPTH)
        return reranked_as_hits(self.reranker.rerank(question, deep, self.inner.top_k))

    def answer(self, question: str) -> Answer:
        if self.inner.gate is not None and not self.inner.gate(question):
            return self.inner.answer(question)
        hits = self.retrieve(question)
        context = assemble(hits, budget_chars=self.inner.budget_chars)
        return Answer(
            question=question,
            text=self.inner.reader.read(question, context.text),
            context=context,
            retrieved=True,
            reader=self.inner.reader.name,
        )


def set_history(pipeline: Pipeline, history: Sequence[Message]) -> None:
    """Hand a conversation's earlier turns to the retriever behind a pipeline."""
    retriever = pipeline.retriever
    if isinstance(retriever, MultiQueryRetriever):
        retriever.history = list(history)


# --- lab one: the bug --------------------------------------------------------


def _misaligned(dense: list[Hit], sparse: list[Hit], indexed: list[Chunk]) -> list[Chunk]:
    """The pool's fusion, reproduced from its description rather than its code.

    Two arrays of the same length, min-max normalised and added elementwise --
    except one is in corpus order and the other in similarity order, so element
    *i* of the sum is one document's lexical score plus a different document's
    semantic score. The arithmetic runs. Every result is wrong.
    """
    by_position = {id(chunk): n for n, chunk in enumerate(indexed)}
    lexical = [0.0] * len(indexed)
    for hit in sparse:
        lexical[by_position[id(hit.chunk)]] = hit.score
    semantic = [hit.score for hit in dense] + [0.0] * (len(indexed) - len(dense))

    def unit(values: list[float]) -> list[float]:
        low, high = min(values), max(values)
        span = high - low
        return [0.0 if span == 0 else (v - low) / span for v in values]

    total = [a + b for a, b in zip(unit(lexical), unit(semantic), strict=True)]
    order = sorted(range(len(total)), key=lambda n: -total[n])
    return [indexed[n] for n in order[:K]]


def _lab_one() -> None:
    print("LAB 1. The fusion in the pool, and the shape that prevents it\n")
    indexed = chunks(ARM)
    dense, sparse = arms(indexed)
    probe = next(p for p in load_probes() if p.pid == "d01")
    question = probe.question

    dense_hits = dense.search(question, DEPTH)
    sparse_hits = sparse.search(question, DEPTH)
    print(f"   {question!r}\n")
    print(f"   {'dense top 3':34} {'bm25 top 3':34}")
    for n in range(3):
        left = f"{dense_hits[n].chunk.doc_id}#{dense_hits[n].chunk.ordinal}"
        right = (
            f"{sparse_hits[n].chunk.doc_id}#{sparse_hits[n].chunk.ordinal}"
            if n < len(sparse_hits)
            else "-"
        )
        print(f"   {left:34} {right:34}")

    broken = _misaligned(dense_hits, sparse_hits, indexed)
    print("\n   what the misaligned sum returns:")
    for chunk in broken[:3]:
        print(f"     {chunk.doc_id}#{chunk.ordinal}")
    wanted = {(h.chunk.doc_id, h.chunk.ordinal) for h in dense_hits[:5] + sparse_hits[:5]}
    overlap = sum(1 for c in broken if (c.doc_id, c.ordinal) in wanted)
    print(f"\n   {overlap}/{len(broken)} of them are in either arm's own top five.")
    print(
        "   The two arrays are the same length, so nothing errors. Element i of\n"
        "   the sum is one document's lexical score plus another's semantic one.\n"
    )

    fused = fuse([Ranked.of("dense", dense_hits), Ranked.of("bm25", sparse_hits)], limit=K)
    print("   what fuse() returns:")
    for item in fused[:3]:
        print(f"     {item.chunk.doc_id}#{item.chunk.ordinal:<3} {item.ranks}")
    print(
        "\n   fuse() takes Hit objects, which carry the chunk they scored, so there\n"
        "   is no bare parallel array to misalign. The bug is unrepresentable\n"
        "   rather than tested for.\n"
    )


# --- lab two: fusing by rank --------------------------------------------------


def _shared_only() -> list[Chunk]:
    """Part 07's 54 articles, chunked as Part 08 chunked them.

    The frozen fifty were written against these documents and Part 08 published
    hybrid's score on them. Adding Part 09's three engineered documents would
    make the comparison a comparison with a different corpus.
    """
    return chunk_corpus(_PART09.load_documents(), CHUNKERS[ARM], POLICIES[ARM])


def _lab_two() -> None:
    print("LAB 2. Fusing by rank, against Part 08's weighted score sum\n")
    indexed = _shared_only()
    evalset = _PART09.load_eval() if hasattr(_PART09, "load_eval") else None
    if evalset is None:  # pragma: no cover - Part 07 always provides it
        raise SystemExit("Part 07's frozen eval set is missing")
    dense, sparse = arms(indexed)

    weighted = HybridRetriever(dense, sparse, weight=0.5, depth=DEPTH)
    weighted.index(indexed)
    ranked = MultiQueryRetriever(arms=(dense, sparse), rewriter=IdentityRewriter(), depth=DEPTH)
    ranked.index(indexed)
    single = MultiQueryRetriever(arms=(dense,), rewriter=IdentityRewriter(), depth=DEPTH)
    single.index(indexed)

    print(f"   {len(indexed)} chunks, {len(evalset)} frozen questions, k={K}")
    print("   (the first two rows reproduce Part 08's published 0.940 and 0.980)\n")
    results = {}
    for name, retriever in (
        ("dense alone", single),
        ("hybrid, weighted scores (part 08)", weighted),
        ("hybrid, reciprocal rank fusion", ranked),
    ):
        result = evaluate(retriever, evalset, k=K, chunks=len(indexed), name=name)
        results[name] = result
        print(f"   {name:36} recall {result.recall:.3f}  mrr {result.mrr:.3f}")

    weighted_result = results["hybrid, weighted scores (part 08)"]
    rrf = results["hybrid, reciprocal rank fusion"]
    dense_only = results["dense alone"]
    print()
    for name, other in (("weighted", weighted_result), ("dense alone", dense_only)):
        print("   " + compare(name, other.per_case, "rrf", rrf.per_case, binary=True).summarise())
    print(
        "\n   Not the result the technique's reputation predicts, and worth sitting\n"
        "   with. RRF is *democratic*: a rank is a rank, so it cannot express that\n"
        "   one arm was far more confident than the other. Part 08's weighted sum\n"
        "   can, because min-max keeps the magnitudes -- and pays for it with a\n"
        "   normaliser fitted per query, which is what forced the refusal gate off\n"
        "   the combined score.\n"
        "\n   So the trade is not quality against quality. It is a tuned weight and a\n"
        "   scale that moves, against no weight and a scale that does not. Read the\n"
        "   interval before deciding which you want.\n"
    )

    print("   The constant, swept on the same fifty:\n")
    print(f"   {'k':>5} {'recall':>7} {'mrr':>7}")
    for constant in (1, 5, 20, 60, 200, 1000):
        swept = MultiQueryRetriever(
            arms=(dense, sparse), rewriter=IdentityRewriter(), depth=DEPTH, k_rrf=constant
        )
        swept.index(indexed)
        result = evaluate(swept, evalset, k=K, chunks=len(indexed), name=f"rrf-{constant}")
        print(f"   {constant:>5} {result.recall:>7.3f} {result.mrr:>7.3f}")
    print(
        "\n   Flat from 20 upwards and slightly better below it. The published 60 is\n"
        "   not the best value here -- k=1 scores 0.980, which is two questions out\n"
        "   of fifty and inside any interval you could draw. What the column does\n"
        "   show is the direction: small k is one arm's conviction, large k is both\n"
        "   arms' consensus, and this corpus mildly prefers conviction. Quote 60\n"
        "   because it is the published default and the difference is unresolvable,\n"
        "   not because it won.\n"
    )

    counts: dict[str, int] = {}
    for case in evalset.cases:
        fused = fuse(
            [
                Ranked.of("dense", dense.search(case.question, DEPTH)),
                Ranked.of("bm25", sparse.search(case.question, DEPTH)),
            ]
        )
        for arm, count in rescued(fused[:K]).items():
            counts[arm] = counts.get(arm, 0) + count
    total = sum(counts.values())
    shares = ", ".join(f"{arm} {count / total:.0%}" for arm, count in sorted(counts.items()))
    print(f"   where the top {K} came from, over all {len(evalset)} questions: {shares}")
    print(
        "\n   Nine in ten found by both arms, and RRF scores exactly what the dense arm\n"
        "   scores alone. On this corpus, under rank fusion, the second arm is an\n"
        "   expensive re-sort. Part 08 asked the same question of its weighted sum\n"
        "   and got a different answer, which is the point: `rescued` is a property\n"
        "   of the combination, not of the arms.\n"
    )


# --- lab three: reranking ------------------------------------------------------


def _first_rank(hits: list[Hit], probe: object) -> int | None:
    """Where the answering chunk landed, or ``None`` if it did not."""
    for hit in hits:
        if covers(hit.chunk, probe.case, 0.5) and fact_in(hit.chunk.text, probe.fact):  # type: ignore[attr-defined]
            return hit.rank
    return None


def _lab_three() -> None:
    print("LAB 3. Reranking, and the chunk you hand it\n")
    probes = [p for p in load_probes() if p.group in ("duplicate", "control", "boundary")]
    indexed = chunks(ARM)
    dense, sparse = arms(indexed)
    base = MultiQueryRetriever(arms=(dense, sparse), rewriter=IdentityRewriter(), depth=DEPTH)
    base.index(indexed)
    encoder = cross_encoder(ARM)

    print(
        "   Presence at k=5 is already 1.000 before any reranking, so it has\n"
        "   nothing to say. A reranker reorders; measure the order.\n"
    )
    print(
        f"   {'depth':>6} {'answer 1st':>11} {'mrr':>7} {'kept':>7} {'mean move':>10} {'calls':>7}"
    )
    for depth in (0, 3, 5, 10, 20):
        first = 0
        reciprocal = 0.0
        kept: list[float] = []
        moves: list[float] = []
        for probe in probes:
            hits = base.search(probe.question, DEPTH)
            if depth:
                out = Reranker(encoder, depth=depth).rerank(probe.question, hits, K)
                chosen = reranked_as_hits(out)
                stats = promotion(out)
                kept.append(stats["kept"])
                moves.append(stats["mean_move"])
            else:
                chosen = hits[:K]
            rank = _first_rank(chosen, probe)
            first += rank == 0
            reciprocal += 0.0 if rank is None else 1.0 / (rank + 1)
        n = len(probes)
        keep = f"{sum(kept) / len(kept):>7.3f}" if kept else f"{'-':>7}"
        move = f"{sum(moves) / len(moves):>10.3f}" if moves else f"{'-':>10}"
        print(
            f"   {depth or 'off':>6} {first / n:>11.3f} {reciprocal / n:>7.3f} "
            f"{keep} {move} {depth * n:>7}"
        )
    print(
        "\n   Reranking makes it **worse** here, at every depth, for three hundred\n"
        "   forward passes a query. Three probes move and they are worth naming:\n"
        "\n     b01  'delivery surcharge for the Channel Islands' -- the reranker\n"
        "          prefers the article *about* the Channel Islands to the table\n"
        "          that holds the surcharge. Topically right, factually wrong.\n"
        "     k01  'how many days to return an unused item' -- it prefers the\n"
        "          business-account answer (sixty days) to the consumer one\n"
        "          (thirty). The near-duplicate trap, and it walks into it.\n"
        "     k06  'when is my card actually charged' -- promoted correctly,\n"
        "          from second to first.\n"
        "\n   Two wrong, one right. A cross-encoder makes a *topical* judgement, and\n"
        "   these questions turn on a figure rather than a topic. Depth is the whole\n"
        "   cost knob -- one forward pass per candidate, per query, forever -- and\n"
        "   here every one of them is spent going backwards.\n"
    )

    print("   The same reranker and the same six questions, three chunk sizes:\n")
    duplicates = [p for p in load_probes() if p.group == "duplicate"]
    print(f"   {'arm':12} {'words':>6} {'retrieved 1st':>14} {'reranked 1st':>13}")
    for arm in (ARM, "fixed", NARROW_ARM):
        pool = chunks(arm)
        d, s = arms(pool)
        retriever = MultiQueryRetriever(arms=(d, s), rewriter=IdentityRewriter(), depth=DEPTH)
        retriever.index(pool)
        scorer = cross_encoder(arm)
        before = after = 0
        for probe in duplicates:
            hits = retriever.search(probe.question, DEPTH)
            before += _first_rank(hits[:K], probe) == 0
            promoted = reranked_as_hits(
                Reranker(scorer, depth=DEPTH).rerank(probe.question, hits, K)
            )
            after += _first_rank(promoted, probe) == 0
        n = len(duplicates)
        target = POLICIES[arm].target_words
        print(f"   {arm:12} {target:>6} {before / n:>14.3f} {after / n:>13.3f}")
    print(
        "\n   Read the two columns together and the rule falls out.\n"
        "\n   At 70 words a window starting at the top of a 200-word product page\n"
        "   carries the page's *title* along with its price, so retrieval already\n"
        "   puts the right page first and reranking has nothing to add. At 25 words\n"
        "   the price parts company with the product name, retrieval gets it first\n"
        "   on two questions in six -- and the reranker takes it to six in six.\n"
        "\n   **A reranker is worth exactly the headroom the retriever left it.**\n"
        "   Where retrieval is already right it is a cost and a risk, as the depth\n"
        "   sweep above shows. Where retrieval is scattered it is transformative.\n"
        "   Neither half of that sentence is a property of the reranker.\n"
        "\n   Both halves of this lab were the wrong way round in the first draft.\n"
        "   It predicted the reranker would fail on small chunks, measured 1.000\n"
        "   both ways on the two shipped arms -- because neither actually produces\n"
        "   a chunk without its title -- and had to grow a third arm to find out\n"
        "   that the truth was the opposite.\n"
    )


# --- lab four: rewriting -------------------------------------------------------


def _lab_four() -> None:
    print("LAB 4. Rewriting: resolution, then fan-out\n")
    indexed = chunks(ARM)
    dense, sparse = arms(indexed)
    turns = [t for t in load_followups() if t.needs_history]
    written = rewriter()

    print(f"   {len(turns)} follow-up turns whose subject is in the previous turn:\n")
    print(f"   {'turn':6} {'without':>8} {'with':>6}  question")
    without = with_resolution = 0
    for turn in turns:
        plain = MultiQueryRetriever(arms=(dense, sparse), rewriter=IdentityRewriter(), depth=DEPTH)
        plain.index(indexed)
        resolved = MultiQueryRetriever(arms=(dense, sparse), rewriter=written, depth=DEPTH)
        resolved.index(indexed)
        resolved.history = list(turn.history)
        a = fact_in(assemble(plain.search(turn.question, K), budget_chars=6000).text, turn.fact)
        b = fact_in(assemble(resolved.search(turn.question, K), budget_chars=6000).text, turn.fact)
        without += a
        with_resolution += b
        print(f"   {turn.pid:6} {a!s:>8} {b!s:>6}  {turn.question[:44]}")
    n = len(turns)
    print(f"\n   fact in the prompt: {without}/{n} without, {with_resolution}/{n} with\n")
    print(
        "   The generator checks this property on BM25 alone, which found none of\n"
        "   the five. Two of them the dense arm bridges anyway -- an embedding of\n"
        "   'What is the warranty on it?' still sits near the warranty documents,\n"
        "   just not near the right *product*. That is the semantic arm earning its\n"
        "   keep, and it is also why the check is run on the strict arm.\n"
        "\n   This is the failure Part 09 named and could not fix: the turn *is* a\n"
        "   question, so a retrieval gate correctly lets it through, and the words\n"
        "   do not say what it is about. The rewrites are authored, so this is a\n"
        "   ceiling on what a rewriter buys here, not a measurement of one.\n"
    )

    print("   Fan-out on the standalone probes, at three depths:\n")
    probes = [p for p in load_probes() if p.group in ("duplicate", "control", "boundary")]
    print(f"   {'variants':>9} {'k=1':>7} {'k=3':>7} {'k=5':>7} {'retrievals':>11}")
    for width in (1, 2, 3):
        row: list[float] = []
        for top_k in (1, 3, 5):
            found = 0
            for probe in probes:
                arm = MultiQueryRetriever(
                    arms=(dense, sparse), rewriter=_capped(written, width), depth=DEPTH
                )
                arm.index(indexed)
                context = assemble(arm.search(probe.question, top_k), budget_chars=6000)
                found += fact_in(context.text, probe.fact)
            row.append(found / len(probes))
        cells = " ".join(f"{value:>7.3f}" for value in row)
        print(f"   {width:>9} {cells} {width * 2 * len(probes):>11}")
    print(
        "\n   Saturated at k=5 before the fan-out is switched on, so the only column\n"
        "   with anything to say is k=1. Read it: two variants reach 1.000 and a\n"
        "   **third takes it back down to 0.867**. Fan-out is not monotone. Every\n"
        "   extra phrasing is another twenty documents entering the fusion, and a\n"
        "   document three variants each rank tenth outscores one that a single\n"
        "   variant ranks first -- which is the same arithmetic that makes RRF\n"
        "   prefer consensus, arriving as a cost rather than a benefit.\n"
        "\n   And a wider fan-out costs a retrieval per variant per arm on every\n"
        "   query, forever. Reporting the k=5 column alone would make this look\n"
        "   free and pointless at the same time.\n"
        f"\n   Misses on the recorded rewriter: {written.misses} lookups fell through to the\n"
        "   identity rewrite, which is what a rewriter with nothing to say about a\n"
        "   question should do.\n"
    )


@dataclass(slots=True)
class _Capped:
    """A rewriter with the fan-out truncated, so width can be swept."""

    inner: RecordedRewriter
    width: int
    name: str = "capped"

    def rewrite(self, question: str, history: Sequence[Message] = ()) -> Rewrite:
        found = self.inner.rewrite(question, history)
        return replace(found, variants=found.variants[: self.width])


def _capped(inner: RecordedRewriter, width: int) -> _Capped:
    return _Capped(inner, width)


# --- lab five: the ablation ladder ---------------------------------------------


def _lab_five() -> None:
    print("LAB 5. The ladder: one upgrade at a time, scored on Part 09's catalogue\n")
    text = corpus_text()
    probes = catalogue_probes()
    ids = [f.id for f in CATALOGUE]
    short = {
        "needless-retrieval": "needless",
        "gate-miss": "gate",
        "unanswerable": "absent",
        "boundary-damage": "boundary",
        "retrieval-miss": "miss",
        "assembly-loss": "assembly",
        "dilution": "dilution",
        "ungrounded": "ungrnd",
    }
    print(f"   {'configuration':22} {'ok':>3} " + " ".join(f"{short[i]:>8}" for i in ids))
    for config in LADDER:
        pipeline, indexed = build(config)
        verdicts = []
        for probe in probes:
            set_history(pipeline, ())
            verdicts.append(_PART09.diagnose(probe, pipeline, indexed, text)[1])
        counted = tally(verdicts)
        print(
            f"   {config.label:22} {counted.correct:>3} "
            + " ".join(f"{counted.counts.get(i, 0):>8}" for i in ids)
        )
    print(
        "\n   Read down the `ok` column. One upgrade moves it, and it is the one this\n"
        "   part did not add: Part 07's chunker takes all three boundary failures\n"
        "   and turns one of them into an answer. **Fusion, rewriting, fan-out and\n"
        "   reranking move nothing at all.**\n"
        "\n   That is the result, and it is consistent with every lab above -- RRF\n"
        "   scored what the dense arm scored alone, fan-out was saturated at k=5,\n"
        "   and the reranker went backwards on the questions it changed. Four\n"
        "   techniques whose reputation is built on corpora bigger and messier than\n"
        "   this one, measured on this one, and honestly reported.\n"
        "\n   Look at the boundary column with the dilution column. Three boundary\n"
        "   failures become one answer and two dilutions: fixing the chunker put\n"
        "   the table in the prompt, and the reader still could not read a table.\n"
        "   A failure that moves down the ladder has not been fixed. It has been\n"
        "   handed to the next stage, and the ladder is what makes that visible\n"
        "   instead of showing up as 'recall improved and quality did not'.\n"
    )


# --- lab six: citations --------------------------------------------------------


def _lab_six() -> None:
    print("LAB 6. Citations, and the check that makes them worth having\n")
    config = replace(LADDER[-1], cite=True)
    pipeline, _ = build(config)
    probes = [p for p in load_probes() if p.group in ("control", "duplicate")]

    verified = checked = 0
    misattributed = 0
    for probe in probes:
        answer = pipeline.answer(probe.question)
        report = verify(answer.text, answer.context.passages)
        verified += report.verified
        checked += report.checked
        misattributed += len(report.misattributed)
    print("   the extractive reader, citing what it extracted from:")
    print(f"     {verified}/{checked} claims verified, {misattributed} misattributed")
    print(
        "\n   Perfect by construction: it took the sentence out of that passage. That\n"
        "   is the floor, not an achievement -- a citing model scoring below it is\n"
        "   failing at the part that needed no intelligence.\n"
    )

    probe = next(p for p in probes if p.group == "duplicate")
    answer = pipeline.answer(probe.question)
    passages = answer.context.passages
    print("   The three ways a citation fails, on this context:\n")
    wrong_passage = _moved_marker(answer.text, len(passages))
    for label, text in (
        ("correct", answer.text),
        ("misattributed", wrong_passage),
        ("fabricated", "The price is 99.99 pounds [1]."),
        ("dangling", "The price is 17.49 pounds [99]."),
    ):
        report = verify(text, passages)
        print(
            f"   {label:14} verified {report.verified}  misattributed "
            f"{len(report.misattributed)}  unsupported {len(report.unsupported)}  "
            f"dangling {list(report.dangling)}"
        )
    print(
        "\n   The second row is the one Part 09 could not see. Its groundedness check\n"
        "   asked whether a claim was anywhere in the prompt, and it was -- in a\n"
        "   different passage from the one the answer named. Locality is what a\n"
        "   citation buys that a groundedness score cannot.\n"
    )


def _moved_marker(answer: str, passages: int) -> str:
    """The same answer citing a different passage. Everything else unchanged."""
    import re

    def bump(match: re.Match[str]) -> str:
        n = int(match.group(1))
        return f"[{n % passages + 1}]"

    return re.sub(r"\[(\d+)\]", bump, answer)


def main() -> int:
    _lab_one()
    _lab_two()
    _lab_three()
    _lab_four()
    _lab_five()
    _lab_six()
    print("Done. Everything above is offline and reproducible from the committed data.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
