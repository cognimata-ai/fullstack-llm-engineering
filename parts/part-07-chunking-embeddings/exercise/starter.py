"""Exercise 07 -- run a bake-off you can defend. Edit this file.

Fifty-four articles, fifty questions, nine configurations. The measurement is
easy. The three things that are hard are all in this file:

* cutting a document without destroying the sentence somebody will ask about,
* scoring an arm in a way that lets it be *compared* with another arm,
* and choosing a winner when three of them are tied inside the noise.

Nothing here calls a model, opens a socket or reads the environment. The two
neural encoders are recordings, so the grader runs offline in a second.

Run `make grade PART=part-07-chunking-embeddings` to see how you are doing.
"""

from __future__ import annotations

from collections.abc import Sequence

from fixtures import Choice, Leakage, Scored

from fsllm.chunk import Chunk, ChunkPolicy, block_spans, document_text
from fsllm.embed import Retriever
from fsllm.evalset import EvalCase, EvalSet
from fsllm.ingest.types import Block
from fsllm.stats import compare

__all__ = [
    "choose_arm",
    "chunk_structural",
    "covers",
    "looks_generated",
    "score_arm",
]

SEPARATOR = "\n\n"
"""What blocks are joined by, and what :func:`document_text` uses. Offsets
depend on it, so use this rather than writing the literal twice."""

BOUNDARY_SLACK = 2
"""Characters of tolerance when asking whether a span sits on a chunk edge."""

LEAKAGE_THRESHOLD = 0.5
"""Above this share of boundary-aligned cases, an eval set is not independent."""


# --- your work ----------------------------------------------------------------


def chunk_structural(
    doc_id: str,
    blocks: Sequence[Block],
    policy: ChunkPolicy,
) -> list[Chunk]:
    """Pack whole blocks up to the target size, and never split one.

    A heading stays with what it introduces, a list stays a list, a table stays
    a table. This is the arm that is only possible because Part 06 kept the
    document's structure instead of returning a string.

    Use the two provided helpers:

    * :func:`document_text` -- the canonical text, non-boilerplate blocks joined
      by a blank line. Every offset you record is an offset into *this*.
    * :func:`block_spans` -- each content block with its ``(start, end)`` in that
      text, boilerplate already excluded.

    The algorithm:

    1. Walk the blocks in order, accumulating them into a buffer while the
       running word count stays inside ``policy.target_words``.
    2. When the next block would push you past the target, emit the buffer as a
       chunk and start a new one. The chunk's text is the buffered blocks joined
       by a blank line; its span runs from the first block's start to the last
       block's end.
    3. A single block **larger** than the target is the one case where you must
       break something. Break it at a sentence end rather than a word count.
    4. When ``policy.prepend_heading`` is set, put the nearest heading above the
       chunk in front of its text.

    Args:
        doc_id: Which document these blocks came from.
        blocks: The document's blocks, in order, boilerplate included.
        policy: Target size and options.

    Returns:
        Chunks with contiguous ``ordinal`` values from 0.

    Note:
        Three traps, and the grader has a test for each.

        **The span is the provenance; the text is the payload.** When you
        prepend a heading, the text changes and the span must not -- it still
        points at the source characters. Move the span to cover the prefix and
        every gold-span score in the next function becomes subtly wrong.

        **Never emit a heading on its own.** A chunk reading "Damaged items" is
        two words that retrieve for every question about damage and answer none
        of them. If the buffer holds only headings, keep going -- including when
        the block that arrives next is the oversized one.

        **Fold a short tail back.** A final chunk under ``policy.min_words``
        should join its predecessor rather than be indexed alone, for the same
        reason.
    """
    raise NotImplementedError


def covers(chunk: Chunk, case: EvalCase, min_overlap: float) -> bool:
    """Whether a chunk carries enough of the answering span to count as relevant.

    The rule the whole part rests on. A case pins its answer to a character
    span in a *document*; a chunk carries the span it came from; so relevance is
    arithmetic on two intervals and needs no labelling per arm.

    A chunk counts when it is from the same document **and** the characters it
    shares with the gold span are at least ``min_overlap`` of that span.

    Args:
        chunk: A retrieved chunk. ``chunk.overlaps(start, end)`` gives the shared
            character count.
        case: The question and its gold span.
        min_overlap: Share of the gold span required, typically 0.5.

    Returns:
        Whether this chunk should count as a hit for this question.

    Note:
        Two documents in this corpus can contain very similar sentences -- the
        consumer and business returns policies, and twenty-five product pages.
        A chunk from the wrong document is never a hit however well its text
        matches, which is why ``doc_id`` is checked before any arithmetic.

        The proportional rule is deliberate. A chunker that cuts the answering
        sentence in half is *partly* penalised rather than forgiven, because
        half an answer in the prompt is most of the way to a wrong answer with a
        citation.
    """
    raise NotImplementedError


def score_arm(
    retriever: Retriever,
    evalset: EvalSet,
    *,
    k: int,
    arm: str,
    chunks: Sequence[Chunk],
) -> Scored:
    """Measure one indexed arm, keeping what a comparison will need.

    For each case in ``evalset`` -- **in order** -- ask the retriever for ``k``
    chunks and find the rank of the first one that :func:`covers` the gold span.

    Compute:

    * ``recall`` -- share of questions where such a chunk was found. With one
      gold span per question this is the hit rate, and precision@k adds nothing:
      it is recall divided by ``k``.
    * ``mrr`` -- mean of ``1 / (rank + 1)``, counting a miss as zero. Recall says
      whether the answer was found; MRR says how far down, which is what decides
      whether it survives a context budget.
    * ``per_case`` -- the 0/1 hits **in eval-set order**.
    * ``chunks`` and ``median_words`` -- the cost side, from ``chunks``.

    Args:
        retriever: Already indexed with ``chunks``.
        evalset: The frozen questions.
        k: How many chunks to ask for.
        arm: Name for the result.
        chunks: What was indexed, for the cost fields.

    Returns:
        A :class:`Scored`.

    Note:
        ``per_case`` is the field that matters and the one people drop. Two arms
        that answered the same fifty questions can be compared *per question*,
        which is a paired test and roughly twice as sensitive as comparing two
        averages. Keep only the averages and the comparison in
        :func:`choose_arm` becomes impossible -- which is how a bake-off ends up
        reporting a winner with no interval.

        Round the two rates to four decimal places.
    """
    raise NotImplementedError


def looks_generated(evalset: EvalSet, chunks: Sequence[Chunk]) -> Leakage:
    """Detect an eval set that was written from these very chunks.

    The failure this part exists to prevent, turned into a check you can run.

    A question written from a document has a gold span that falls wherever the
    answering sentence happens to be -- almost never exactly on a chunk edge. A
    question written *from a chunk* inherits that chunk's boundaries, so its
    gold span starts and ends on them.

    So: count the cases whose gold span both **starts** within
    :data:`BOUNDARY_SLACK` characters of some chunk's start *and* **ends** within
    the same tolerance of that same chunk's end. Divide by the number of cases.
    Past :data:`LEAKAGE_THRESHOLD`, the set is not independent of this arm.

    Args:
        evalset: The questions under suspicion.
        chunks: One arm's chunks.

    Returns:
        A :class:`Leakage` whose ``reason`` is a sentence, not a code.

    Note:
        A positive result does not mean somebody cheated. It means the numbers
        from this eval set cannot be compared with numbers from another arm,
        because each arm would be scored on its own questions. That is the
        quiet, common, entirely sincere mistake.

        An empty eval set is not leaky. It is empty; say so rather than
        dividing by zero.
    """
    raise NotImplementedError


def choose_arm(
    results: Sequence[Scored],
    *,
    k: int,
    budget_words: int,
) -> Choice:
    """Pick the arm to ship, and be able to defend the choice.

    "It had the highest recall" is not a defence when three arms are tied inside
    the noise and one of them has a third of the index. The decision has three
    steps and the middle one is the part everybody skips.

    1. **Rule out what does not fit.** An arm whose ``prompt_words(k)`` exceeds
       ``budget_words`` is not a candidate however well it scores. Record those
       in ``over_budget``.
    2. **Find what is genuinely tied.** Take the surviving arm with the highest
       recall. Compare every other survivor with it using
       :func:`fsllm.stats.compare` on ``per_case`` with ``binary=True``. An arm
       whose comparison is **not** ``significant`` is tied with the best -- the
       measurement cannot tell them apart.
    3. **Among the tied, take the cheapest.** Fewest ``chunks``: a smaller index
       is less storage, less query work and less to rebuild. Break a remaining
       tie on the higher ``mrr``.

    Args:
        results: The scored arms. All must have answered the same questions.
        k: Chunks retrieved per query, for the budget arithmetic.
        budget_words: Words the prompt can spare for retrieved context.

    Returns:
        A :class:`Choice`. ``tied_with`` lists the other arms the measurement
        could not separate from the winner, and ``reason`` is a sentence that
        says which of the three steps decided it.

    Raises:
        ValueError: Nothing fits the budget. That is a real answer -- shrink the
            chunks or raise the budget -- and it is not a winner.

    Note:
        Step 2 is what makes this defensible. Skip it and you will ship the
        400-chunk arm over the 150-chunk arm because it won by two questions out
        of fifty, which is a coin toss you have written down as a finding.
    """
    raise NotImplementedError


# --- provided -----------------------------------------------------------------


def median_words(chunks: Sequence[Chunk]) -> int:
    """Median chunk size. Provided."""
    sizes = sorted(c.words for c in chunks)
    return sizes[len(sizes) // 2] if sizes else 0


def render(results: Sequence[Scored], *, k: int) -> str:
    """A result table. Provided."""
    lines = [f"{'arm':28} {'chunks':>7} {'recall':>7} {'mrr':>7} {'prompt':>7}"]
    lines += [
        f"{r.arm:28} {r.chunks:>7} {r.recall:>7.3f} {r.mrr:>7.3f} {r.prompt_words(k):>7}"
        for r in sorted(results, key=lambda r: -r.recall)
    ]
    return "\n".join(lines)


# The names below are what the stubs above need.
_HINTS = (Choice, Leakage, Scored, block_spans, compare, document_text)
