"""A frozen eval set, and the bake-off that is only meaningful because it is frozen.

The eval sets in the audited pool are defined in terms of **chunks**. The
standard recipe -- ``generate_question_context_pairs(nodes)`` -- writes one
question per node and takes that node as the gold context. Such a set is
reusable across ``top_k``, and it cannot survive a change of chunker at all,
because the gold it names stops existing. That is why no source in the pool
compares two chunkers against one eval set: with chunk-shaped labels it is not
possible.

Regenerating per arm is the natural workaround and it destroys the comparison:
each arm is then measured on questions written about its own output, so each arm
looks good and the numbers cannot be put in the same table.

The fix is one design decision, made once:

**Gold is a span in a document, never a chunk id.**

A case says "the answer is characters 1,204 to 1,331 of `returns-window`". That
statement is true whatever the chunker does, so a single eval set survives every
arm, and the set can be written once and frozen. Label against chunk ids and the
labels die the moment the chunker changes -- which is precisely why the pool
regenerates, and precisely why nothing in the pool can compare two arms.

Freezing is then enforced rather than remembered. :class:`EvalSet` carries a
fingerprint of its own cases and a hash of the corpus they were written
against, and :meth:`EvalSet.verify` refuses to score against a corpus that has
moved. An eval set you can silently regenerate is an eval set that will be
silently regenerated, three months from now, by somebody who is in a hurry.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from fsllm.chunk import Chunk, Chunker, ChunkPolicy, chunk_corpus, document_text
from fsllm.embed import Hit, Retriever
from fsllm.errors import ConfigError
from fsllm.ingest.types import Block

DEFAULT_K = 5
"""How many chunks a retriever is asked for. Swept separately; never assumed."""


@dataclass(frozen=True, slots=True)
class EvalCase:
    """One question, and the span of the sentence that answers it.

    Attributes:
        qid: Stable identifier, so a result can be traced to a question.
        question: What is asked.
        kind: ``"lexical"`` when the question reuses the document's wording,
            ``"paraphrase"`` when it deliberately does not. **Report the split.**
            An eval set made only of the first kind measures string overlap and
            calls the number retrieval quality.
        doc_id: Which document holds the answer.
        start: Character offset of the answering span, into the document text.
        end: Character offset, exclusive.
        answer: The sentence itself, kept so a failure can be read rather than
            deduced from two integers.
    """

    qid: str
    question: str
    kind: str
    doc_id: str
    start: int
    end: int
    answer: str

    @property
    def span(self) -> int:
        return self.end - self.start


@dataclass(frozen=True, slots=True)
class EvalSet:
    """Questions pinned to spans, with the corpus they were written against.

    Attributes:
        cases: The questions, in a fixed order.
        min_overlap: Share of the gold span a chunk must cover to count. A
            chunker that cuts the answering sentence in half is partly
            penalised rather than let off, which is the boundary damage Part 09
            comes back to.
        corpus_sha256: What the corpus hashed to when these questions were
            written.
        fingerprint: Hash of the cases themselves. Two runs quoting different
            fingerprints are two experiments, whatever the tables say.
    """

    cases: tuple[EvalCase, ...]
    min_overlap: float = 0.5
    corpus_sha256: str = ""
    fingerprint: str = ""

    def __len__(self) -> int:
        return len(self.cases)

    def of_kind(self, kind: str) -> EvalSet:
        """The subset of one kind, keeping the fingerprint of the parent."""
        return EvalSet(
            cases=tuple(c for c in self.cases if c.kind == kind),
            min_overlap=self.min_overlap,
            corpus_sha256=self.corpus_sha256,
            fingerprint=self.fingerprint,
        )

    def verify(self, corpus_sha256: str) -> None:
        """Refuse to score against a corpus this set was not written against.

        Raises:
            ConfigError: The corpus has changed since the questions were
                written, so the offsets may point at different sentences and
                every score would be quietly wrong.
        """
        if self.corpus_sha256 and corpus_sha256 != self.corpus_sha256:
            raise ConfigError(
                "the corpus has changed since this eval set was frozen "
                f"({corpus_sha256[:12]}… against {self.corpus_sha256[:12]}…). "
                "Gold spans are offsets into the document text, so they now point "
                "at different sentences. Re-freeze the eval set deliberately, and "
                "do not compare the new numbers with the old ones."
            )


def fingerprint_cases(cases: Sequence[EvalCase]) -> str:
    """A hash of the questions and their spans. Quote it beside every result."""
    payload = "\n".join(f"{c.qid}\t{c.question}\t{c.doc_id}\t{c.start}\t{c.end}" for c in cases)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def corpus_fingerprint(paths: Sequence[Path]) -> str:
    """Hash of the corpus files, in sorted order. Matches the generator's."""
    return hashlib.sha256(b"".join(p.read_bytes() for p in sorted(paths))).hexdigest()


def load_evalset(path: Path) -> EvalSet:
    """Read a frozen eval set from disk."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    cases = tuple(
        EvalCase(
            qid=case["qid"],
            question=case["question"],
            kind=case["kind"],
            doc_id=case["doc_id"],
            start=int(case["start"]),
            end=int(case["end"]),
            answer=case["answer"],
        )
        for case in payload["cases"]
    )
    return EvalSet(
        cases=cases,
        min_overlap=float(payload.get("min_overlap", 0.5)),
        corpus_sha256=str(payload.get("corpus_sha256", "")),
        fingerprint=fingerprint_cases(cases),
    )


# --- staleness ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Drift:
    """What has moved between a frozen eval set and the corpus in front of it.

    :meth:`EvalSet.verify` is a hard stop: the hash moved, so nothing may be
    scored. That is right and it is not enough, because it says *that*
    something moved and never *what*, so the only affordable response to a
    one-sentence edit in one document is to re-freeze all fifty questions and
    lose comparability with every number already published.

    The repair is already in the file. Each case carries the answering sentence
    **as text** beside its two offsets -- Part 07 kept it "so a failure can be
    read rather than deduced from two integers", and its second use is this:
    slice the document at the offsets and compare. A case whose slice still
    matches is intact whatever the hash says.

    The other two fields are the staleness nobody checks at all. An eval set is
    written once and a corpus grows, so the questions end up describing a
    shrinking share of what the product retrieves over -- and every metric
    computed from them keeps reporting confidently on the part that has not
    changed.

    Attributes:
        moved: Whether the corpus hash differs from the frozen one.
        rotted: Cases whose span no longer holds the sentence they name. These
            are the ones to re-write; the rest are still valid.
        missing: Documents a case names that the corpus no longer has.
        unasked: Documents in the corpus that no case asks about. Not an error
            -- a number to look at. Retrieval quality is being reported on the
            share of the corpus these questions reach.
        cases: How many cases were checked.
        documents: How many documents were in the corpus.
    """

    moved: bool
    rotted: tuple[str, ...]
    missing: tuple[str, ...]
    unasked: tuple[str, ...]
    cases: int
    documents: int

    @property
    def intact(self) -> int:
        """Cases still pinned to the sentence they were written against."""
        return self.cases - len(self.rotted) - len(self.missing)

    @property
    def coverage(self) -> float:
        """Share of the corpus's documents at least one case asks about."""
        if not self.documents:
            return 0.0
        return round((self.documents - len(self.unasked)) / self.documents, 4)

    @property
    def usable(self) -> bool:
        """Whether every case still points at its own sentence."""
        return not self.rotted and not self.missing

    def summarise(self) -> str:
        state = "unchanged" if not self.moved else "MOVED"
        return (
            f"corpus {state}: {self.intact}/{self.cases} cases intact, "
            f"{len(self.rotted)} rotted, {len(self.missing)} orphaned; "
            f"questions reach {self.coverage:.0%} of {self.documents} documents "
            f"({len(self.unasked)} unasked)"
        )


def audit(
    evalset: EvalSet,
    documents: Sequence[tuple[str, Sequence[Block]]],
    *,
    corpus_sha256: str = "",
) -> Drift:
    """Check a frozen eval set against the corpus actually in front of it.

    Unlike :meth:`EvalSet.verify` this never raises. It is the report you want
    *after* the hard stop fires, and the one worth running on a schedule
    before it ever does.

    Args:
        evalset: The frozen set.
        documents: ``(doc_id, blocks)``, as :func:`run_bakeoff` takes them.
        corpus_sha256: The corpus's current hash, if you have it. Without it
            ``moved`` is reported as ``False``, because unknown is not moved.
    """
    texts = {doc_id: document_text(blocks) for doc_id, blocks in documents}
    rotted: list[str] = []
    missing: list[str] = []
    asked: set[str] = set()
    for case in evalset.cases:
        text = texts.get(case.doc_id)
        if text is None:
            missing.append(case.qid)
            continue
        asked.add(case.doc_id)
        if text[case.start : case.end] != case.answer:
            rotted.append(case.qid)
    return Drift(
        moved=bool(
            corpus_sha256 and evalset.corpus_sha256 and corpus_sha256 != evalset.corpus_sha256
        ),
        rotted=tuple(rotted),
        missing=tuple(missing),
        unasked=tuple(sorted(set(texts) - asked)),
        cases=len(evalset.cases),
        documents=len(texts),
    )


# --- scoring ------------------------------------------------------------------


def covers(chunk: Chunk, case: EvalCase, min_overlap: float) -> bool:
    """Whether a chunk carries enough of the answering span to count."""
    if chunk.doc_id != case.doc_id or case.span <= 0:
        return False
    return chunk.overlaps(case.start, case.end) / case.span >= min_overlap


def rank_of(hits: Sequence[Hit], case: EvalCase, min_overlap: float) -> int | None:
    """Where the answer first appears in a ranking, or ``None`` if it does not."""
    for hit in hits:
        if covers(hit.chunk, case, min_overlap):
            return hit.rank
    return None


@dataclass(frozen=True, slots=True)
class ArmResult:
    """What one configuration scored, with enough detail to compare it.

    Attributes:
        arm: The configuration's name.
        chunks: How many chunks it indexed. Half the cost story; the other half
            is the encoder.
        recall: Share of questions whose answer appeared in the top ``k``. With
            one gold span per question this is also the hit rate, and
            precision@k carries no extra information -- it is recall divided by
            ``k``.
        mrr: Mean reciprocal rank over the same questions. Recall says whether
            the answer was found; MRR says how far down, which is what decides
            whether it survives a context budget.
        per_case: Per-question 0/1 hit, in eval-set order. **This is what makes
            a paired comparison possible** -- two arms answered the same
            questions, so the difference can be tested per question rather than
            per arm.
        ranks: Per-question rank of the first covering chunk, or ``None``.
    """

    arm: str
    chunks: int
    recall: float
    mrr: float
    per_case: tuple[float, ...]
    ranks: tuple[int | None, ...]

    def summarise(self) -> str:
        return f"{self.arm:34} {self.chunks:4} chunks  recall {self.recall:.3f}  mrr {self.mrr:.3f}"


def evaluate(
    retriever: Retriever,
    evalset: EvalSet,
    *,
    k: int = DEFAULT_K,
    chunks: int = 0,
    name: str = "",
) -> ArmResult:
    """Score one indexed retriever against a frozen eval set."""
    hits_at: list[int | None] = []
    for case in evalset.cases:
        hits = retriever.search(case.question, k)
        hits_at.append(rank_of(hits, case, evalset.min_overlap))
    per_case = tuple(1.0 if rank is not None else 0.0 for rank in hits_at)
    reciprocal = [1.0 / (rank + 1) if rank is not None else 0.0 for rank in hits_at]
    total = len(evalset.cases) or 1
    return ArmResult(
        arm=name or retriever.name,
        chunks=chunks,
        recall=round(sum(per_case) / total, 4),
        mrr=round(sum(reciprocal) / total, 4),
        per_case=per_case,
        ranks=tuple(hits_at),
    )


# --- the bake-off -------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Arm:
    """One cell of the bake-off: a chunker, its policy, and a retriever.

    Attributes:
        chunker_name: Appears in the result table.
        chunker: The chunking function.
        policy: Its settings. Two arms with the same chunker and different
            policies are two arms.
        retriever_name: Appears in the result table.
        build: Makes a fresh retriever. A factory rather than an instance,
            because a retriever holds an index and reusing one across arms
            scores the wrong chunks -- an error that produces plausible numbers.
    """

    chunker_name: str
    chunker: Chunker
    policy: ChunkPolicy
    retriever_name: str
    build: Callable[[], Retriever]

    @property
    def name(self) -> str:
        return f"{self.chunker_name} x {self.retriever_name}"


@dataclass(frozen=True, slots=True)
class BakeOff:
    """Every arm's result, and the fingerprint they all share.

    The fingerprint is not decoration. It is the evidence that these numbers can
    be put in one table: they answered the same questions, pinned to the same
    spans, over the same corpus.
    """

    results: tuple[ArmResult, ...]
    fingerprint: str
    cases: int
    k: int
    _by_name: dict[str, ArmResult] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self._by_name.update({r.arm: r for r in self.results})

    def __getitem__(self, arm: str) -> ArmResult:
        return self._by_name[arm]

    def best(self, *, by: str = "recall") -> ArmResult:
        """The top arm by one metric.

        **Read the comparison before believing this.** On fifty questions the
        gap between first and second is usually inside the noise, and a bake-off
        that reports a winner without an interval has picked one by coin toss.
        """
        return max(self.results, key=lambda r: getattr(r, by))

    def table(self) -> str:
        rows = [f"{'arm':34} {'chunks':>7} {'recall':>7} {'mrr':>7}"]
        rows += [
            f"{r.arm:34} {r.chunks:>7} {r.recall:>7.3f} {r.mrr:>7.3f}"
            for r in sorted(self.results, key=lambda r: -r.recall)
        ]
        return "\n".join(rows)


def run_bakeoff(
    arms: Sequence[Arm],
    documents: Sequence[tuple[str, Sequence[Block]]],
    evalset: EvalSet,
    *,
    k: int = DEFAULT_K,
    corpus_sha256: str = "",
) -> BakeOff:
    """Every arm against one frozen eval set.

    Args:
        arms: The configurations to compare.
        documents: ``(doc_id, blocks)``, straight from Part 06's ingestion.
        evalset: Frozen, and verified against ``corpus_sha256`` before anything
            is scored.
        k: How many chunks each retriever returns.
        corpus_sha256: The corpus these documents hash to. Passing it is what
            turns "we froze the eval set" from an intention into a check.

    Returns:
        A :class:`BakeOff`.

    Raises:
        ConfigError: The corpus has moved since the eval set was frozen.
    """
    if corpus_sha256:
        evalset.verify(corpus_sha256)
    results = []
    cache: dict[tuple[str, ChunkPolicy], list[Chunk]] = {}
    for arm in arms:
        key = (arm.chunker_name, arm.policy)
        if key not in cache:
            cache[key] = chunk_corpus(documents, arm.chunker, arm.policy)
        chunks = cache[key]
        retriever = arm.build()
        retriever.index(chunks)
        results.append(evaluate(retriever, evalset, k=k, chunks=len(chunks), name=arm.name))
    return BakeOff(
        results=tuple(results),
        fingerprint=evalset.fingerprint,
        cases=len(evalset),
        k=k,
    )


__all__ = [
    "DEFAULT_K",
    "Arm",
    "ArmResult",
    "BakeOff",
    "Drift",
    "EvalCase",
    "EvalSet",
    "audit",
    "corpus_fingerprint",
    "covers",
    "evaluate",
    "fingerprint_cases",
    "load_evalset",
    "rank_of",
    "run_bakeoff",
]
