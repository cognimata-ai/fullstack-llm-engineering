"""Five labs: build the naive pipeline, then find out how it lies.

    uv run python parts/part-09-naive-rag/worked_example.py

**Lab one — the whole pipeline.** Retrieve, assemble, read. Forty lines of
library, no framework, running on the corpus Parts 07 and 08 measured.

**Lab two — the catalogue, run.** Twenty-two probes through the ladder, tallied
by stage. This is the part no source in the audited pool has: not a list of
things that can go wrong, but a run that assigns each wrong answer to the stage
that caused it.

**Lab three — boundary damage, and the metric that cannot see it.** The finding
that reorganised this part: at ``min_overlap = 0.5`` a single chunk boundary can
never fail :func:`fsllm.evalset.covers`, so Parts 07 and 08's recall numbers are
*structurally blind* to a cut that takes the answer out of the retrieved chunk.
Three engineered documents, three chunkers, and the price of each.

**Lab four — dilution, and the constant nobody chose.** ``top_k`` swept: recall
rises, the answer's share of the prompt collapses, and the reader stops finding
it. Two curves that move in opposite directions and one number that is usually
reported alone.

**Lab five — the reader, swapped.** The same probes with a real model behind the
same seam. On the offline path the ladder lands everything on ``dilution``,
which is not a bug in the ladder -- it is what a model that ignores its context
looks like from the outside, and being able to say that is the point.

Everything runs offline. The encoder is a **recording**: Part 07's, with Part
09's new questions layered on top of it by ``RecordedEncoder(..., extra=...)``.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path as FilePath
from types import ModuleType

from fsllm.chunk import CHUNKERS, Chunk, ChunkPolicy, chunk_corpus, document_text
from fsllm.embed import BGE_SMALL, DenseRetriever, RecordedEncoder, VectorStore
from fsllm.evalset import EvalCase, covers
from fsllm.ingest import ingest
from fsllm.ingest.types import Block
from fsllm.rag import (
    CATALOGUE,
    Answer,
    Failure,
    ModelReader,
    NaiveRag,
    Tally,
    evidence_for,
    fact_in,
    query_bearing,
    signal_share,
    supported,
    tally,
    triage,
)

HERE = FilePath(__file__).resolve().parent
DATA = HERE / "data"
FAILURES = DATA / "failures"
PART07 = HERE.parent / "part-07-chunking-embeddings"

TARGET_WORDS = 70
POLICIES: dict[str, ChunkPolicy] = {
    "fixed": ChunkPolicy(target_words=TARGET_WORDS),
    "sliding": ChunkPolicy(target_words=TARGET_WORDS, overlap_words=25),
    "structural": ChunkPolicy(target_words=TARGET_WORDS, prepend_heading=True),
}
"""Part 07's policies exactly. Part 09 measures those chunkers, it does not add one."""

ARM = "structural"
"""What the product ships after Part 07's bake-off. The baseline everything else moves from."""

K = 5


def _part07() -> ModuleType:
    """Part 07's worked example, loaded under an unambiguous name.

    A plain ``import worked_example`` resolves to whichever one is first on
    ``sys.path``, and this file has the same name. Part 08 found this the hard
    way; the fix is copied rather than re-derived.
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
load_documents = _PART07.load_documents
chunks_for = _PART07.chunks_for
load_eval = _PART07.load_eval


# --- the probes ---------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Probe:
    """One question, the fact its answer must carry, and where that fact lives.

    Attributes:
        pid: Stable identifier.
        group: ``boundary``, ``duplicate``, ``absent``, ``chatter`` or
            ``control``. What the probe was written to provoke.
        corpus: ``shared`` (Part 07's 54 articles) or ``failures`` (the three
            engineered documents).
        question: What is asked.
        fact: The one figure, code or name the answer must carry. **Scoring on
            a fact rather than on similarity to a reference is what makes a
            failure legible** -- "14.00 is missing" names the damage.
        doc_id: Which document holds it, empty when nothing does.
        start: Character offset of the answering span.
        end: Offset, exclusive.
        answer: The span itself, so a failure can be read.
        expected: The failure this probe was built to provoke, where the
            construction guarantees one. Empty for the groups that are
            measurements rather than assertions.
        should_retrieve: Whether a gate ought to let this turn through. The
            label a gate is scored against, including for the turns it gets
            wrong -- an error rate measured only on easy cases measures the
            choice of cases.
    """

    pid: str
    group: str
    corpus: str
    question: str
    fact: str
    doc_id: str
    start: int
    end: int
    answer: str
    expected: str
    should_retrieve: bool

    @property
    def case(self) -> EvalCase:
        return EvalCase(
            qid=self.pid,
            question=self.question,
            kind=self.group,
            doc_id=self.doc_id,
            start=self.start,
            end=self.end,
            answer=self.answer,
        )


def catalogue_probes() -> list[Probe]:
    """The probes the ladder is run over. Excludes the gate's own test set.

    Diagnosing "is that a yes?" as a *retrieval* failure would be a category
    error: those turns test a classifier, not a pipeline, and they are scored
    against their own label in lab four.
    """
    return [p for p in load_probes() if p.group != "edge"]


def load_probes() -> list[Probe]:
    payload = json.loads((DATA / "probes.json").read_text(encoding="utf-8"))
    assert payload["synthetic"] is True, "a generated probe set that does not say so is a lie"
    return [
        Probe(
            pid=p["pid"],
            group=p["group"],
            corpus=p["corpus"],
            question=p["question"],
            fact=p["fact"],
            doc_id=p["doc_id"],
            start=int(p["start"]),
            end=int(p["end"]),
            answer=p["answer"],
            expected=p["expected"],
            should_retrieve=bool(p["should_retrieve"]),
        )
        for p in payload["probes"]
    ]


def probes_json() -> dict[str, object]:
    return dict(json.loads((DATA / "probes.json").read_text(encoding="utf-8")))


# --- the two corpora ----------------------------------------------------------


def failure_documents() -> list[tuple[str, tuple[Block, ...]]]:
    """The three engineered documents, through the same ingestion as everything else."""
    out: list[tuple[str, tuple[Block, ...]]] = []
    for path in sorted(FAILURES.glob("*.md")):
        document = ingest(path)
        assert document.ok, f"{path.name} did not survive ingestion"
        out.append((path.stem, document.blocks))
    return out


def failure_chunks(arm: str = ARM) -> list[Chunk]:
    return chunk_corpus(failure_documents(), CHUNKERS[arm], POLICIES[arm])


def failure_chunk_texts() -> list[str]:
    """Every string the recording has to cover for the failures corpus."""
    return sorted({c.text for arm in POLICIES for c in failure_chunks(arm)})


def shared_chunk_texts() -> list[str]:
    return sorted({c.text for c in chunks_for(ARM, load_documents())})


def corpus() -> list[tuple[str, tuple[Block, ...]]]:
    """The knowledge base Part 09 indexes: Part 07's 54 articles plus three more.

    The engineered documents go **into** the corpus rather than beside it, and
    that is a decision the first draft got wrong. Indexed alone they are eleven
    chunks, so ``top_k=5`` retrieves nearly half of them -- including the chunk
    holding the other half of the cut table -- and the boundary damage is
    invisible. A failure demonstrated on a corpus of three documents is a
    property of the corpus size.

    Part 07's fifty frozen questions are **not** re-scored against these 57
    documents, and no number Part 07 or 08 published moves. Part 09 asks its own
    questions, and says so.
    """
    return load_documents() + failure_documents()


def chunks(arm: str = ARM) -> list[Chunk]:
    return chunk_corpus(corpus(), CHUNKERS[arm], POLICIES[arm])


def corpus_text() -> str:
    """The whole knowledge base as one string, for the ``in_corpus`` check."""
    return "\n\n".join(document_text(blocks) for _, blocks in corpus())


def encoder() -> RecordedEncoder:
    """Part 07's recording with Part 09's new texts stacked on top of it."""
    stem = f"vectors-{BGE_SMALL.split('/')[-1]}"
    return RecordedEncoder(
        VectorStore.read(PART07 / "data" / stem),
        extra=(VectorStore.read(DATA / stem),),
    )


NAIVE_ARM = "fixed"
"""What everybody writes first, and what the ToC asks this part to build.

A stride-free word window. Part 07 measured that structural chunking beats it
and the product switched; the catalogue is run against the naive configuration
because that is the thing being catalogued.
"""


def naive(indexed: list[Chunk], *, top_k: int = K, gate: object = None) -> NaiveRag:
    """Naive RAG: fixed windows, one dense arm, a constant k, no gate, stuff and ask."""
    rag = NaiveRag(retriever=DenseRetriever(encoder()), top_k=top_k, gate=gate)  # type: ignore[arg-type]
    rag.index(indexed)
    return rag


# --- lab one ------------------------------------------------------------------


def _lab_one() -> tuple[NaiveRag, list[Chunk]]:
    print("LAB 1. The whole pipeline\n")
    indexed = chunks(NAIVE_ARM)
    rag = naive(indexed)
    print(
        f"   {len(indexed)} chunks from {len(corpus())} articles, "
        f"top_k={rag.top_k}, reader={rag.reader.name}"
    )

    probe = next(p for p in load_probes() if p.group == "control")
    answer = rag.answer(probe.question)
    print(f"\n   Q: {probe.question}")
    print(f"   retrieved: {' '.join(p.label for p in answer.context.passages)}")
    print(f"   context:   {answer.context.chars} chars, {answer.context.dropped} dropped")
    print(f"   A: {answer.text}")
    print(f"\n   the fact {probe.fact!r} reached the answer: {fact_in(answer.text, probe.fact)}")
    print(
        "\n   That is the whole system. Nothing below adds a component; everything\n"
        "   below is a way of finding out what this one already gets wrong.\n"
    )
    return rag, indexed


# --- lab two ------------------------------------------------------------------


def diagnose(
    probe: Probe, rag: NaiveRag, indexed: list[Chunk], text: str
) -> tuple[Answer, Failure | None]:
    """Run one probe and put the result on the ladder.

    ``hits`` is passed separately from the answer's passages on purpose: the
    passages are what survived the context budget, so evidence built from them
    alone can never report ``assembly-loss``. The ranking is what the retriever
    returned.
    """
    hits = (
        []
        if rag.gate is not None and not rag.gate(probe.question)
        else rag.retrieve(probe.question)
    )
    answer = rag.answer(probe.question)
    evidence = evidence_for(
        answer,
        probe.case,
        fact=probe.fact,
        chunks=indexed,
        corpus_text=text,
        hits=hits,
        query_bearing_fn=query_bearing,
    )
    return answer, triage(evidence)


def _lab_two(rag: NaiveRag, indexed: list[Chunk]) -> None:
    print("LAB 2. The catalogue, run\n")
    text = corpus_text()
    diagnoses: list[Failure | None] = []
    rows: list[tuple[str, str, str, str]] = []
    for probe in catalogue_probes():
        _, verdict = diagnose(probe, rag, indexed, text)
        diagnoses.append(verdict)
        rows.append(
            (probe.pid, probe.group, probe.expected or "—", "—" if verdict is None else verdict.id)
        )

    print(f"   {'probe':6} {'group':10} {'expected':19} {'diagnosed':19}")
    for pid, group, expected, got in rows:
        flag = "" if expected in ("—", got) else "   <-- not what it was built for"
        print(f"   {pid:6} {group:10} {expected:19} {got:19}{flag}")

    counted = tally(diagnoses)
    print(f"\n{counted.table()}")
    print(f"\n   {counted.correct}/{counted.total} answered ({counted.accuracy:.0%})")
    print(
        "\n   Every one of those is the same symptom -- a wrong answer -- and they\n"
        "   have five different causes with five different fixes in four different\n"
        "   parts of this curriculum. That is what the ladder is for.\n"
    )

    print("   The same corpus and the same probes, three configurations:\n")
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
    print(f"   {'configuration':18} {'ok':>3} " + " ".join(f"{short[i]:>8}" for i in ids))
    for label, top_k, budget in (
        ("k=5, 6000 chars", 5, 6000),
        ("k=1, 6000 chars", 1, 6000),
        ("k=5,  700 chars", 5, 700),
    ):
        run = pipeline_run(indexed, text, top_k=top_k, budget_chars=budget)
        print(
            f"   {label:18} {run.correct:>3} " + " ".join(f"{run.counts.get(i, 0):>8}" for i in ids)
        )
    print(
        "\n   Starving top_k moves failures into `retrieval-miss`; starving the\n"
        "   context budget moves them into `assembly-loss`. Same corpus, same\n"
        "   questions, same wrong answers -- and a different thing to go and fix.\n"
    )


def pipeline_run(
    indexed: list[Chunk], text: str, *, top_k: int = K, budget_chars: int = 6000
) -> Tally:
    """Every probe through one configuration, tallied."""
    rag = naive(indexed, top_k=top_k)
    rag.budget_chars = budget_chars
    return tally([diagnose(p, rag, indexed, text)[1] for p in catalogue_probes()])


# --- lab three ----------------------------------------------------------------


def _lab_three() -> None:
    print("LAB 3. Boundary damage, and the metric that cannot see it\n")
    print(
        "   At min_overlap=0.5 one boundary can never fail covers(): cutting a span\n"
        "   in two leaves one side with at least half of it. So span recall is\n"
        "   structurally blind to the cut that takes the answer out of the chunk.\n"
    )
    boundary = [p for p in load_probes() if p.group == "boundary"]
    documents = corpus()

    print(f"   {'probe':6} {'arm':11} {'span recall':>11} {'fact in the hit':>15} {'chunks':>7}")
    for probe in boundary:
        for arm in POLICIES:
            indexed = chunk_corpus(documents, CHUNKERS[arm], POLICIES[arm])
            covering = [c for c in indexed if covers(c, probe.case, 0.5)]
            carries = [c for c in covering if probe.fact in c.text]
            print(
                f"   {probe.pid:6} {arm:11} {float(bool(covering)):>11.3f} "
                f"{float(bool(carries)):>15.3f} {len(indexed):>7}"
            )
        print()
    print(
        "   Every row scores 1.000 on span recall. The chunker decides whether the\n"
        "   retrieved chunk can answer, and the retrieval metric never moves.\n"
    )

    print("   End to end, through the pipeline:\n")
    text = corpus_text()
    print(f"   {'probe':6} {'arm':11} {'fact in prompt':>15} {'in answer':>10} {'verdict':20}")
    for probe in boundary:
        for arm in POLICIES:
            indexed = chunk_corpus(documents, CHUNKERS[arm], POLICIES[arm])
            rag = naive(indexed)
            answer, verdict = diagnose(probe, rag, indexed, text)
            print(
                f"   {probe.pid:6} {arm:11} "
                f"{fact_in(answer.context.text, probe.fact)!s:>15} "
                f"{fact_in(answer.text, probe.fact)!s:>10} "
                f"{'—' if verdict is None else verdict.id:20}"
            )
        print()
    print(
        "   b01 and b02 stay wrong under every chunker, for a different reason: an\n"
        "   extractive reader cannot answer from a table or a clause list at all,\n"
        "   because neither is a sentence. The chunker put the answer in the prompt\n"
        "   and the reader could not take it out. That is the next rung down, and\n"
        "   the ladder says so rather than blaming the chunker twice.\n"
    )

    print("   The same three probes against a corpus of only the three documents:\n")
    small = failure_chunks("fixed")
    small_rag = naive(small)
    small_text = "\n\n".join(document_text(b) for _, b in failure_documents())
    for probe in boundary:
        answer, verdict = diagnose(probe, small_rag, small, small_text)
        print(
            f"   {probe.pid:6} {'fixed':11} "
            f"{fact_in(answer.context.text, probe.fact)!s:>15} "
            f"{fact_in(answer.text, probe.fact)!s:>10} "
            f"{'—' if verdict is None else verdict.id:20}"
        )
    print(
        f"\n   {len(small)} chunks, so top_k=5 retrieves {5 / len(small):.0%} of the corpus --\n"
        "   including the chunk holding the other half of the cut table. The damage\n"
        "   is real and the demonstration is not. A failure shown on a toy corpus is\n"
        "   a property of the corpus size.\n"
    )


# --- lab four -----------------------------------------------------------------


def _lab_four(indexed: list[Chunk]) -> None:
    print("LAB 4. Dilution, and the constant nobody chose\n")
    answerable = [p for p in load_probes() if p.group in ("control", "duplicate", "boundary")]

    print(
        f"   {'top_k':>5} {'span recall':>11} {'fact in ctx':>11} "
        f"{'in answer':>10} {'signal share':>12} {'chars':>7}"
    )
    for top_k in (1, 2, 3, 5, 10, 20):
        rag = naive(indexed, top_k=top_k)
        found = in_context = in_answer = chars = 0
        share = 0.0
        for probe in answerable:
            answer = rag.answer(probe.question)
            hits = rag.retrieve(probe.question)
            found += any(covers(h.chunk, probe.case, 0.5) for h in hits)
            in_context += fact_in(answer.context.text, probe.fact)
            in_answer += fact_in(answer.text, probe.fact)
            share += signal_share(answer.context, probe.case)
            chars += answer.context.chars
        total = len(answerable)
        print(
            f"   {top_k:>5} {found / total:>11.3f} {in_context / total:>11.3f} "
            f"{in_answer / total:>10.3f} {share / total:>12.4f} {chars // total:>7}"
        )

    print(
        "\n   Read the first and third columns together. Span recall climbs from\n"
        "   0.667 to 1.000; the answer rate ends exactly where it started, at\n"
        "   0.467, having dipped in the middle. **recall@k is a ceiling, not an\n"
        "   estimate.** Every question this pipeline gets wrong above k=5 was\n"
        "   retrieved perfectly, and no amount of further k fixes one of them.\n"
        "   Meanwhile the prompt grows fifteenfold and the answer's share of it\n"
        "   falls by a factor of ten. Past k=5 a larger k here is pure cost.\n"
    )

    print("   The gate, against the labelled set:\n")
    probes = load_probes()
    truth_retrieve = [p for p in probes if p.should_retrieve]
    truth_refuse = [p for p in probes if not p.should_retrieve]
    wrong_refuse = [p for p in truth_retrieve if not query_bearing(p.question)]
    wrong_retrieve = [p for p in truth_refuse if query_bearing(p.question)]
    print(f"   should retrieve, would not : {len(wrong_refuse)}/{len(truth_retrieve)}")
    for probe in wrong_refuse:
        print(f"        {probe.pid}  {probe.question!r}")
    print(f"   should not, would         : {len(wrong_retrieve)}/{len(truth_refuse)}")
    for probe in wrong_retrieve:
        print(f"        {probe.pid}  {probe.question!r}")
    print(
        "\n   A gate is a classifier and a classifier has two error rates. The easy\n"
        "   direction is free; the hard one costs a refused question, which is a\n"
        "   worse failure than the one being fixed. Ship the number, both ways.\n"
    )


# --- lab five -----------------------------------------------------------------


def _lab_five(indexed: list[Chunk]) -> None:
    print("LAB 5. The same pipeline with a model behind the reader\n")
    from fsllm import get_settings

    path = get_settings().path.value
    text = corpus_text()
    rag = naive(indexed)
    rag.reader = ModelReader()

    print(f"   FSLLM_PATH={path}\n")
    print(f"   {'probe':6} {'verdict':20} answer")
    for probe in [p for p in load_probes() if p.group == "control"][:3]:
        answer, verdict = diagnose(probe, rag, indexed, text)
        print(f"   {probe.pid:6} {'—' if verdict is None else verdict.id:20} {answer.text[:56]}")

    islands = next(p for p in load_probes() if p.fact == "five")
    context = rag.answer(islands.question).context.text
    invented = "Delivery to the Channel Islands takes 12 working days and Evri handles it."
    check = supported(invented, context)
    print("\n   The `ungrounded` rung, on a constructed answer:\n")
    print(f"   answer:      {invented}")
    print(f"   checked:     {check.checked} claims, {check.share:.0%} supported")
    print(f"   unsupported: {', '.join(check.unsupported)}")
    print(
        "\n   The extractive reader cannot reach that rung -- it returns sentences\n"
        "   verbatim, so it can be wrong and never ungrounded. The rung exists for\n"
        "   the reader that can write, and the check only sees figures and names.\n"
        "   A fluent, wrong, entirely qualitative answer scores 1.0 here, which is\n"
        "   the reason Part 10 makes the check structural and Part 11 makes it\n"
        "   judged."
    )

    if path == "fake":
        print(
            "\n   Every row above is `dilution`, and the ladder is right. The offline provider\n"
            "   returns a deterministic sentence derived from a hash of the prompt, so\n"
            "   the fact is in the context and not in the answer -- which is exactly\n"
            "   what that rung means. A model that ignores its context looks like this\n"
            "   from the outside, and the instrument says so without being told which\n"
            "   model it is talking to.\n"
        )
    else:
        print(
            "\n   Run this again with FSLLM_PATH=fake and every row becomes `dilution`.\n"
            "   The pipeline did not change; the reader did. That is why the reader is\n"
            "   held fixed and stupid everywhere else in this part.\n"
        )


def main() -> int:
    rag, indexed = _lab_one()
    _lab_two(rag, indexed)
    _lab_three()
    _lab_four(indexed)
    _lab_five(indexed)
    print("Done. Everything above is offline and reproducible from the committed data.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
