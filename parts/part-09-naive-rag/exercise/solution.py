"""Exercise 09 -- reference solution. Generated from ``starter.py``.

Do not read this before attempting the exercise; the value is in getting the
ladder's order wrong first, and in finding out why a chunk that scores as a
hit cannot answer.

Six functions. The first two are what a retrieved chunk actually costs and
whether it can actually answer; the third is the ladder that turns one symptom
into one stage; the fourth is a groundedness check that knows what it cannot
see; the fifth scores a retrieval gate in both directions; the sixth wires them
together over the real corpus.

Nothing here calls a model, opens a socket or reads the environment. The
encoder is a recording and every check takes its facts as arguments.

Run `make grade PART=part-09-naive-rag` to see how you are doing.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

from fixtures import GateReport, Probe

from fsllm.chunk import Chunk
from fsllm.embed import Hit
from fsllm.errors import ConfigError
from fsllm.evalset import EvalCase, covers
from fsllm.rag import (
    BY_ID,
    Context,
    Evidence,
    Failure,
    Passage,
    Support,
    fact_in,
    names_in,
    normalise_fact,
)

NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
"""A figure, with thousands separators and a decimal part. Matches the library's."""

__all__ = [
    "assemble",
    "diagnose",
    "holds_answer",
    "score_gate",
    "supported",
    "triage",
]

SEPARATOR = "\n\n"
"""What joins two passages in the assembled prompt."""

SUPPORT_FLOOR = 1.0
"""Share of an answer's checkable claims that must appear in its context.

One, not something softer: a single fabricated figure is the whole failure, and
a floor of 0.8 on a two-figure answer permits one invention.
"""


# --- your work ----------------------------------------------------------------


def assemble(hits: Sequence[Hit], *, budget_chars: int) -> Context:
    """Turn a ranking into one prompt-ready block, cutting at chunk boundaries.

    Each passage is introduced by a label ``"[<rank+1>] <doc_id>"`` on its own
    line, then the chunk text. Passages are joined by :data:`SEPARATOR`.

    Three things the grader checks beyond the obvious:

    * **Whole chunks only.** A chunk that does not fit is dropped, never
      truncated. Half a chunk reads as a whole one.
    * **Dropping is per hit, not a stop.** A small chunk behind a large one that
      did not fit still goes in, and the large one counts towards ``dropped``.
    * **``Passage.start`` and ``Passage.end`` locate the chunk text inside
      the assembled string**, so ``context.text[p.start:p.end] == p.text``.
      Without that, nothing downstream can measure how much of the prompt is
      the answer.

    Args:
        hits: The retrieved ranking, in rank order.
        budget_chars: Characters of assembled context to allow, separators and
            labels included.

    Returns:
        The assembled context, the passages that fitted, and how many did not.
    """
    if budget_chars <= 0:
        raise ConfigError(f"budget_chars must be positive, got {budget_chars}")
    parts: list[str] = []
    passages: list[Passage] = []
    used = 0
    dropped = 0
    for hit in hits:
        label = f"[{hit.rank + 1}] {hit.chunk.doc_id}"
        body = f"{label}\n{hit.chunk.text}"
        cost = len(body) + (len(SEPARATOR) if parts else 0)
        if used + cost > budget_chars:
            dropped += 1
            continue
        start = used + (len(SEPARATOR) if parts else 0) + len(label) + 1
        parts.append(body)
        used += cost
        passages.append(
            Passage(
                label=label,
                text=hit.chunk.text,
                chunk=hit.chunk,
                score=hit.score,
                rank=hit.rank,
                start=start,
                end=start + len(hit.chunk.text),
            )
        )
    return Context(
        text=SEPARATOR.join(parts),
        passages=tuple(passages),
        dropped=dropped,
        budget_chars=budget_chars,
    )


def holds_answer(chunk: Chunk, case: EvalCase, fact: str, min_overlap: float) -> bool:
    """Whether one chunk can actually answer the question.

    Two conditions, and the conjunction is the point of this part.

    :func:`fsllm.evalset.covers` says the chunk carries enough of the answering
    span. That is not sufficient: at ``min_overlap = 0.5`` **one boundary can
    never fail it**, because cutting a span in two leaves one side with at least
    half. So the chunk holding the larger half counts as a hit while the figure
    sits in the other one, and every recall number in Parts 07 and 08 is blind
    to the cut.

    :func:`fsllm.rag.fact_in` says the chunk carries the figure. That is not
    sufficient either: the chunk holding the tail of a cut table contains
    ``14.00`` and does not contain the header row saying what ``14.00`` is.

    Args:
        chunk: The chunk to judge.
        case: The question, with the span that answers it.
        fact: The figure, code or name the answer must carry.
        min_overlap: Share of the span a chunk must cover.
    """
    return covers(chunk, case, min_overlap) and fact_in(chunk.text, fact)


def triage(evidence: Evidence) -> Failure | None:
    """The earliest stage that failed, or ``None`` when nothing did.

    Walk :data:`fsllm.rag.CATALOGUE` in pipeline order and return the first
    failure whose tell is true, looking up each by id in
    :data:`fsllm.rag.BY_ID`:

    1. ``needless-retrieval`` -- retrieval ran on a turn carrying no query.
    2. ``gate-miss`` -- the turn was a query and retrieval did not run.
    3. ``unanswerable`` -- the fact is nowhere in the corpus.
    4. ``boundary-damage`` -- no chunk holds the answer.
    5. ``retrieval-miss`` -- a chunk does, and no retrieved chunk does.
    6. ``assembly-loss`` -- a retrieved chunk does, and the prompt does not.
    7. ``dilution`` -- the prompt carries the fact and the answer does not.
    8. ``ungrounded`` -- support is below :data:`SUPPORT_FLOOR`.

    **The order is the exercise.** Several rungs are true of the same turn: a
    span the chunker destroyed is also a span no retrieved chunk holds. Report
    the later one and you spend a sprint reranking to fix a chunk size. The
    grader has cases with two, three and six tells true at once.

    Two rungs are also *pairs* rather than single flags, and the first pair
    **short-circuits**. A turn that is not a question either retrieved (which is
    ``needless-retrieval``) or did not (which is correct, and the answer is
    ``None``) -- and nothing below applies to it. Fall through instead and a
    greeting a gate correctly refused arrives at rung 3 with no fact, so it is
    "not in the corpus", so every "hello" in the log is reported as a coverage
    gap. Behaving correctly is not a failure with a different name.
    """
    if not evidence.query_bearing:
        return BY_ID["needless-retrieval"] if evidence.retrieved else None
    if not evidence.retrieved:
        return BY_ID["gate-miss"]
    if not evidence.in_corpus:
        return BY_ID["unanswerable"]
    if not evidence.chunk_holds_answer:
        return BY_ID["boundary-damage"]
    if not evidence.retrieved_holds_answer:
        return BY_ID["retrieval-miss"]
    if not evidence.fact_in_context:
        return BY_ID["assembly-loss"]
    if not evidence.fact_in_answer:
        return BY_ID["dilution"]
    if evidence.support < SUPPORT_FLOOR:
        return BY_ID["ungrounded"]
    return None


def supported(answer: str, context: str) -> Support:
    """Whether an answer's checkable claims appear in the context it was given.

    Checkable means a **figure** or a **name**:

    * every number in the answer, found with a digit-aware scan, and
    * every capitalised term, from :func:`fsllm.rag.names_in`, which already
      skips the first word of each sentence because capitalisation there is
      orthography rather than a claim.

    Compare each against the context with :func:`fsllm.rag.fact_in`, which
    matches on token boundaries -- a plain ``in`` finds a fabricated ``2``
    inside ``SKU-0902`` and passes every single-digit invention there is.

    De-duplicate claims by their normalised form, so an answer that says
    ``£15.00`` and ``15.00 pounds`` is not charged twice.

    **When nothing is checkable, abstain.** ``Support.abstained`` is ``True``
    and ``share`` is ``0.0``. Returning 1.0 for an answer with no figures and no
    names would report "fully grounded" for a fluent paragraph of invention,
    which is the exact mistake Part 06's quality gate exists to avoid.

    Returns:
        The share supported, the claims that were not, how many were checked,
        and whether the check abstained.
    """
    claims: list[str] = []
    seen: set[str] = set()
    for claim in [m.group(0) for m in NUMBER.finditer(answer)] + names_in(answer):
        key = normalise_fact(claim)
        if key and key not in seen:
            seen.add(key)
            claims.append(claim)
    if not claims:
        return Support(share=0.0, unsupported=(), checked=0, abstained=True)
    missing = tuple(claim for claim in claims if not fact_in(context, claim))
    return Support(
        share=round((len(claims) - len(missing)) / len(claims), 4),
        unsupported=missing,
        checked=len(claims),
        abstained=False,
    )


def score_gate(probes: Sequence[Probe], gate: Callable[[str], bool]) -> GateReport:
    """Score a retrieval gate against a labelled set, in both directions.

    A gate is a classifier and a classifier has two error rates. The cheap
    direction is a needless retrieval; the expensive one is a refused question,
    which is a worse failure than the one the gate was added to prevent.
    Reporting only the first is how a fix becomes a new failure.

    Args:
        probes: Turns carrying a ``should_retrieve`` label.
        gate: The rule under test.

    Returns:
        The probe ids in each error direction, in input order, and the total
        judged.
    """
    missed = tuple(p.pid for p in probes if p.should_retrieve and not gate(p.question))
    needless = tuple(p.pid for p in probes if not p.should_retrieve and gate(p.question))
    return GateReport(missed=missed, needless=needless, total=len(probes))


def diagnose(
    probe: Probe,
    *,
    hits: Sequence[Hit],
    context: Context,
    answer: str,
    chunks: Sequence[Chunk],
    corpus_text: str,
    retrieved: bool = True,
    query_bearing: bool = True,
    min_overlap: float = 0.5,
) -> Failure | None:
    """Build the evidence for one turn and put it on the ladder.

    Every fact arrives as an argument -- no network, no subprocess, no reading
    the environment -- which is what makes a diagnosis reproducible.

    Fill in an :class:`fsllm.rag.Evidence` and hand it to your :func:`triage`:

    * ``in_corpus`` -- the fact appears in ``corpus_text``.
    * ``chunk_holds_answer`` -- some chunk in ``chunks`` holds the answer.
    * ``retrieved_holds_answer`` -- some chunk in ``hits`` does. **Read the
      ranking, not the assembled passages**: the passages are what survived the
      budget, so evidence built from them can never report ``assembly-loss``.
    * ``fact_in_context`` / ``fact_in_answer`` -- the fact survived that far.
    * ``support`` -- :attr:`Support.share`, or ``1.0`` when the check abstained.
      An abstention is not a failure; it is the absence of a measurement.
    """
    check = supported(answer, context.text)
    evidence = Evidence(
        retrieved=retrieved,
        query_bearing=query_bearing,
        in_corpus=fact_in(corpus_text, probe.fact),
        chunk_holds_answer=any(
            holds_answer(c, probe.case, probe.fact, min_overlap) for c in chunks
        ),
        retrieved_holds_answer=any(
            holds_answer(h.chunk, probe.case, probe.fact, min_overlap) for h in hits
        ),
        fact_in_context=fact_in(context.text, probe.fact),
        fact_in_answer=fact_in(answer, probe.fact),
        support=1.0 if check.abstained else check.share,
    )
    return triage(evidence)
